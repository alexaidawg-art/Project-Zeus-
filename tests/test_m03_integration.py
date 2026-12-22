"""End-to-end M03 flow with replaceable offline providers and M02 tasks."""

from pathlib import Path

import pytest

from zeus.agent import create_zeus_agent
from zeus.approval_manager import ApprovalManager
from zeus.config import Config
from zeus.connectome import Connectome
from zeus.event_log import EventLog
from zeus.llm_interface import (
    LLM_PROVIDER_SWITCHED,
    LLM_REQUEST_COMPLETED,
    LLM_REQUEST_FAILED,
    LLMClient,
    LLMConfig,
    LLMProviderUnavailableError,
    LLMRequest,
    LLMResponseFormatError,
    LLMTimeoutError,
)
from zeus.llm_proposals import (
    LLM_PROPOSAL_ACCEPTED,
    LLM_PROPOSAL_REJECTED,
    create_proposal_task_handler,
    validate_response_proposals,
)
from zeus.mock_provider import ManualClock, MockProvider
from zeus.models import Node
from zeus.proposal import ProposalValidator
from zeus.task import Task, TaskStatus
from zeus.task_events import (
    TASK_APPROVAL_REQUESTED,
    TASK_APPROVED,
    TASK_COMPLETED,
    TASK_CREATED,
    TASK_FAILED,
    TASK_STARTED,
    TASK_VALIDATED,
    submit_task,
)
from zeus.task_executor import TaskExecutor
from zeus.task_queue import TaskQueue

FORBIDDEN_IMPORT_MARKERS = (
    "openai",
    "anthropic",
    "httpx",
    "requests",
    "urllib",
    "http.client",
    "aiohttp",
    "socket",
    "subprocess",
)


def snapshot(connectome: Connectome) -> tuple[dict, int]:
    graph = connectome.to_graph()
    return (
        {
            "nodes": sorted(
                (node, dict(data))
                for node, data in graph.nodes(data=True)
            ),
            "edges": sorted(
                (source, target, dict(data))
                for source, target, data in graph.edges(data=True)
            ),
        },
        connectome.event_log.event_count(),
    )


def make_connectome() -> Connectome:
    graph = Connectome()
    graph.add_node(Node("a", "concept", "Alpha"))
    graph.add_node(Node("b", "concept", "Beta"))
    return graph


def make_config(**overrides: object) -> LLMConfig:
    values: dict[str, object] = {
        "provider_name": "mock-a",
        "model_name": "mock-model",
        "max_tokens": 64,
        "temperature": 0.0,
        "timeout_seconds": 2.0,
        "max_prompt_chars": 200,
        "max_response_chars": 500,
    }
    values.update(overrides)
    return LLMConfig(**values)  # type: ignore[arg-type]


def make_request(request_id: str = "req-001") -> LLMRequest:
    return LLMRequest(
        request_id=request_id,
        prompt="Propose a graph change",
        model="mock-model",
        expected_json=True,
    )


VALID_NODE_PROPOSAL = (
    '{"operation": "create_node", "id": "c", "node_type": "concept", '
    '"label": "Gamma"}'
)


def test_switching_providers_does_not_modify_connectome_core() -> None:
    connectome = make_connectome()
    before = snapshot(connectome)
    first = MockProvider("mock-a", responses="from-a")
    second = MockProvider("mock-b", responses="from-b")
    client = LLMClient(make_config(), provider=first)
    client.register_provider(second)

    first_response = client.generate(
        LLMRequest(
            request_id="req-a",
            prompt="Propose a graph change",
            model="mock-model",
        )
    )
    client.switch_provider("mock-b")
    second_response = client.generate(
        LLMRequest(
            request_id="req-b",
            prompt="Propose a graph change",
            model="mock-model",
        )
    )

    assert first_response.text == "from-a"
    assert second_response.text == "from-b"
    assert first_response.provider_name == "mock-a"
    assert second_response.provider_name == "mock-b"
    assert snapshot(connectome) == before


def test_valid_mock_proposal_passes_validator_without_mutation() -> None:
    connectome = make_connectome()
    before = snapshot(connectome)
    provider = MockProvider("mock-a", responses=VALID_NODE_PROPOSAL)
    client = LLMClient(make_config(), provider=provider)
    validator = ProposalValidator(Config())

    response = client.generate(make_request())
    batch = validate_response_proposals(response, connectome, validator)

    assert batch.all_accepted is True
    assert batch.accepted[0].proposal["operation"] == "create_node"
    assert snapshot(connectome) == before
    assert not connectome.has_node("c")


@pytest.mark.parametrize(
    ("text", "error_type"),
    [
        ("not-json", LLMResponseFormatError),
        ('{"operation": "delete_node"}', None),
        (
            (
                '{"operation": "create_node", "id": "c", '
                '"node_type": "concept", "label": "Gamma", '
                '"unexpected": true}'
            ),
            None,
        ),
        (
            (
                '{"operation": "create_edge", "source": "a", '
                '"target": "b", "edge_type": "related_to", "weight": 4.2}'
            ),
            None,
        ),
    ],
)
def test_malformed_and_invalid_proposals_are_rejected(
    text: str,
    error_type: type[Exception] | None,
) -> None:
    connectome = make_connectome()
    before = snapshot(connectome)
    provider = MockProvider("mock-a", responses=text)
    client = LLMClient(make_config(), provider=provider)
    validator = ProposalValidator(Config())
    response = client.generate(
        LLMRequest(
            request_id="req-invalid",
            prompt="Propose a graph change",
            model="mock-model",
        )
    )

    if error_type is not None:
        with pytest.raises(error_type):
            validate_response_proposals(response, connectome, validator)
    else:
        batch = validate_response_proposals(response, connectome, validator)
        assert batch.all_accepted is False
        assert batch.rejected[0].reason

    assert snapshot(connectome) == before


def test_timeout_and_unavailable_provider_fail_safely() -> None:
    clock = ManualClock()
    timeout_provider = MockProvider(
        "mock-a",
        clock=clock,
        latency_seconds=3.0,
        responses=VALID_NODE_PROPOSAL,
    )
    timeout_client = LLMClient(
        make_config(timeout_seconds=2.0),
        provider=timeout_provider,
        clock=clock,
    )
    with pytest.raises(LLMTimeoutError):
        timeout_client.generate(make_request())

    unavailable = MockProvider("mock-a", available=False)
    unavailable_client = LLMClient(make_config(), provider=unavailable)
    with pytest.raises(LLMProviderUnavailableError):
        unavailable_client.generate(make_request())
    assert unavailable.call_count() == 0


def test_m02_task_flow_runs_mock_llm_proposal_handler() -> None:
    zeus = create_zeus_agent()
    connectome = make_connectome()
    before = snapshot(connectome)
    event_log = EventLog()
    clock = ManualClock()
    provider = MockProvider(
        "mock-a",
        responses=VALID_NODE_PROPOSAL,
        clock=clock,
    )
    client = LLMClient(
        make_config(),
        provider=provider,
        event_log=event_log,
        clock=clock,
    )
    validator = ProposalValidator(Config())
    manager = ApprovalManager(event_log=event_log)
    queue = TaskQueue(event_log=event_log)
    executor = TaskExecutor(
        approval_manager=manager,
        event_log=event_log,
        clock=clock,
    )
    executor.register_handler(
        "development",
        create_proposal_task_handler(
            client,
            connectome,
            validator,
            event_log=event_log,
        ),
    )
    task = Task(
        task_id="task-m03",
        task_type="development",
        description="Generate a validated graph proposal",
        assigned_agent="zeus",
        priority=1,
        input_data={
            "prompt": "Create concept node Gamma",
            "request_id": "req-m03",
        },
    )

    submit_task(task, zeus, manager, event_log)
    assert task.status is TaskStatus.AWAITING_APPROVAL
    manager.approve(task, "operator", reason="proposal generation allowed")
    queue.enqueue(task, zeus)
    claimed = queue.claim_next()
    assert claimed is task
    executor.execute(task, zeus)

    assert task.status is TaskStatus.COMPLETED
    assert task.result["connectome_mutated"] is False
    assert task.result["accepted"][0]["proposal"]["id"] == "c"
    assert snapshot(connectome) == before
    assert not connectome.has_node("c")
    event_types = [event.event_type for event in event_log.get_events()]
    assert TASK_CREATED in event_types
    assert TASK_VALIDATED in event_types
    assert TASK_APPROVAL_REQUESTED in event_types
    assert TASK_APPROVED in event_types
    assert TASK_STARTED in event_types
    assert LLM_REQUEST_COMPLETED in event_types
    assert LLM_PROPOSAL_ACCEPTED in event_types
    assert TASK_COMPLETED in event_types
    assert LLM_PROVIDER_SWITCHED not in event_types
    assert event_types.index(TASK_STARTED) < event_types.index(
        LLM_REQUEST_COMPLETED
    )
    assert event_types.index(LLM_PROPOSAL_ACCEPTED) < event_types.index(
        TASK_COMPLETED
    )


def test_m02_handler_records_failure_for_malformed_model_output() -> None:
    zeus = create_zeus_agent()
    connectome = make_connectome()
    event_log = EventLog()
    provider = MockProvider("mock-a", responses="not-json")
    client = LLMClient(
        make_config(),
        provider=provider,
        event_log=event_log,
    )
    manager = ApprovalManager(
        auto_approve_task_types=frozenset({"development"}),
        event_log=event_log,
    )
    executor = TaskExecutor(
        approval_manager=manager,
        event_log=event_log,
    )
    executor.register_handler(
        "development",
        create_proposal_task_handler(
            client,
            connectome,
            ProposalValidator(Config()),
            event_log=event_log,
        ),
    )
    task = Task(
        task_id="task-bad-json",
        task_type="development",
        description="Reject malformed model output",
        assigned_agent="zeus",
        priority=1,
        input_data={"prompt": "Create concept node Gamma"},
    )

    submit_task(task, zeus, manager, event_log)
    executor.execute(task, zeus)

    assert task.status is TaskStatus.FAILED
    assert task.result["error_type"] == "LLMResponseFormatError"
    assert event_log.get_events_by_type(TASK_FAILED)
    assert event_log.get_events_by_type(LLM_REQUEST_FAILED)
    assert not connectome.has_node("c")


def test_rejected_proposal_is_inspectable_in_handler_result() -> None:
    connectome = make_connectome()
    event_log = EventLog()
    client = LLMClient(
        make_config(),
        provider=MockProvider(
            "mock-a",
            responses='{"operation": "delete_node", "id": "a"}',
        ),
        event_log=event_log,
    )
    handler = create_proposal_task_handler(
        client,
        connectome,
        ProposalValidator(Config()),
        event_log=event_log,
    )
    task = Task(
        task_id="task-reject",
        task_type="development",
        description="Inspect rejected proposal",
        assigned_agent="zeus",
        priority=1,
        input_data={"prompt": "Delete node Alpha"},
    )

    result = handler(task)

    assert result["accepted"] == []
    assert result["rejected"][0]["reason"]
    assert event_log.get_events_by_type(LLM_PROPOSAL_REJECTED)
    assert connectome.has_node("a")


def test_zeus_source_contains_no_network_or_provider_sdk_imports() -> None:
    source_root = Path(__file__).resolve().parents[1] / "src" / "zeus"
    stdlib_allowlist = {
        "dashboard_server.py": frozenset({"urllib"}),
        "dashboard.py": frozenset({"urllib"}),
        "openai_compatible_provider.py": frozenset({"urllib"}),
        "chat_bridge.py": frozenset({"urllib"}),
        "video_studio.py": frozenset({"subprocess"}),
        "live_runner.py": frozenset({"subprocess"}),
        # Scheduling is an explicit loopback-only dashboard adapter.
        "live_schedule.py": frozenset({"http.client"}),
    }
    offenders: list[str] = []
    for path in sorted(source_root.glob("*.py")):
        contents = path.read_text(encoding="utf-8")
        allowed = stdlib_allowlist.get(path.name, frozenset())
        for marker in FORBIDDEN_IMPORT_MARKERS:
            if marker in allowed:
                continue
            if f"import {marker}" in contents or f"from {marker}" in contents:
                offenders.append(f"{path.name}:{marker}")

    assert offenders == []
    dashboard_server = (source_root / "dashboard_server.py").read_text(encoding="utf-8")
    assert "from urllib.parse import" in dashboard_server
    assert "urllib.request" not in dashboard_server
    assert "http.client" not in dashboard_server
    provider_source = (source_root / "openai_compatible_provider.py").read_text(
        encoding="utf-8"
    )
    assert "urllib.request" in provider_source
    live_host = (source_root / "live_host.py").read_text(encoding="utf-8")
    assert "urllib.request" not in live_host
    chat_bridge = (source_root / "chat_bridge.py").read_text(encoding="utf-8")
    assert "urllib.request" in chat_bridge
    urllib_request_allowlist = {"openai_compatible_provider.py", "chat_bridge.py"}
    for path in sorted(source_root.glob("*.py")):
        if path.name in urllib_request_allowlist:
            continue
        assert "urllib.request" not in path.read_text(encoding="utf-8")


def test_timeout_failure_is_logged() -> None:
    event_log = EventLog()
    provider = MockProvider("mock-a", timeout=True)
    client = LLMClient(
        make_config(),
        provider=provider,
        event_log=event_log,
    )

    with pytest.raises(LLMTimeoutError):
        client.generate(make_request())

    failed = event_log.get_events_by_type(LLM_REQUEST_FAILED)
    assert failed
    assert failed[0].payload["error_type"] == "LLMTimeoutError"
