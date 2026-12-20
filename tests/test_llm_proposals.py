"""Tests for untrusted structured output parsing and proposal validation."""

import pytest

from zeus.config import Config
from zeus.connectome import Connectome
from zeus.event_log import EventLog
from zeus.llm_interface import (
    LLMClient,
    LLMConfig,
    LLMProposalValidationError,
    LLMResponse,
    LLMResponseFormatError,
    TokenUsage,
)
from zeus.llm_proposals import (
    LLM_OUTPUT_PARSED,
    LLM_PROPOSAL_ACCEPTED,
    LLM_PROPOSAL_REJECTED,
    StructuredProposalBatch,
    ValidatedProposal,
    create_proposal_task_handler,
    parse_structured_output,
    response_schema,
    validate_response_proposals,
)
from zeus.mock_provider import MockProvider
from zeus.models import Edge, Node
from zeus.proposal import ProposalValidator
from zeus.task import Task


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


@pytest.fixture
def connectome() -> Connectome:
    graph = Connectome()
    graph.add_node(Node("a", "concept", "Alpha"))
    graph.add_node(Node("b", "concept", "Beta"))
    return graph


@pytest.fixture
def validator() -> ProposalValidator:
    return ProposalValidator(Config())


def make_response(text: str, **overrides: object) -> LLMResponse:
    values: dict[str, object] = {
        "request_id": "req-001",
        "provider_name": "mock",
        "model": "mock-model",
        "text": text,
        "usage": TokenUsage(1, 1, 2),
        "latency_seconds": 0.0,
    }
    values.update(overrides)
    return LLMResponse(**values)  # type: ignore[arg-type]


def test_validated_proposal_copies_payload() -> None:
    payload = {"operation": "create_node", "id": "c"}
    result = ValidatedProposal(
        index=0,
        proposal=payload,
        accepted=True,
        reason=None,
    )
    payload["id"] = "changed"

    assert result.proposal["id"] == "c"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"index": True, "proposal": {}, "accepted": True, "reason": None},
        {"index": -1, "proposal": {}, "accepted": True, "reason": None},
        {"index": 0, "proposal": [], "accepted": True, "reason": None},
        {"index": 0, "proposal": {}, "accepted": "yes", "reason": None},
        {"index": 0, "proposal": {}, "accepted": True, "reason": 1},
    ],
)
def test_validated_proposal_rejects_invalid_fields(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        ValidatedProposal(**kwargs)  # type: ignore[arg-type]


def test_structured_batch_separates_accepted_and_rejected() -> None:
    accepted = ValidatedProposal(
        0,
        {"operation": "create_node"},
        True,
        None,
    )
    rejected = ValidatedProposal(
        1,
        {"operation": "delete_node"},
        False,
        "Unsupported proposal operation: delete_node",
    )
    batch = StructuredProposalBatch(
        request_id="req-001",
        provider_name="mock",
        model="mock-model",
        proposals=(accepted, rejected),
    )

    assert batch.accepted == (accepted,)
    assert batch.rejected == (rejected,)
    assert batch.all_accepted is False
    payload = batch.as_result()
    assert payload["accepted"][0]["index"] == 0
    assert payload["rejected"][0]["reason"].startswith("Unsupported")


def test_structured_batch_rejects_invalid_fields() -> None:
    with pytest.raises(ValueError, match="request_id"):
        StructuredProposalBatch("", "mock", "mock-model", ())
    with pytest.raises(ValueError, match="provider_name"):
        StructuredProposalBatch("req-001", " ", "mock-model", ())
    with pytest.raises(ValueError, match="model"):
        StructuredProposalBatch("req-001", "mock", "", ())
    with pytest.raises(TypeError, match="tuple"):
        StructuredProposalBatch(
            "req-001",
            "mock",
            "mock-model",
            [],  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="ValidatedProposal"):
        StructuredProposalBatch(
            "req-001",
            "mock",
            "mock-model",
            ({"operation": "create_node"},),  # type: ignore[arg-type]
        )


def test_parse_structured_output_accepts_object_and_list() -> None:
    single = parse_structured_output(
        '{"operation": "create_node", "id": "c", "node_type": "concept", '
        '"label": "Gamma"}'
    )
    multiple = parse_structured_output(
        '[{"operation": "create_node", "id": "c", "node_type": "concept", '
        '"label": "Gamma"}]'
    )

    assert single[0]["id"] == "c"
    assert multiple[0]["operation"] == "create_node"


@pytest.mark.parametrize(
    "text",
    [
        "not-json",
        "{",
        '"plain"',
        "[]",
        "[1]",
        '{"id": "c"}',
        '{"operation": 1}',
    ],
)
def test_parse_structured_output_rejects_invalid_payloads(text: str) -> None:
    with pytest.raises(LLMResponseFormatError):
        parse_structured_output(text)


def test_parse_structured_output_enforces_schema() -> None:
    parse_structured_output(
        '{"operation": "create_node"}',
        {"type": "object", "required": ["operation"]},
    )
    parse_structured_output(
        '{"operation": "create_node"}',
        {"type": "object"},
    )

    with pytest.raises(LLMResponseFormatError, match="object schema"):
        parse_structured_output(
            '[{"operation": "create_node"}]',
            {"type": "object"},
        )
    with pytest.raises(LLMResponseFormatError, match="array schema"):
        parse_structured_output(
            '{"operation": "create_node"}',
            {"type": "array"},
        )
    with pytest.raises(LLMResponseFormatError, match="missing required"):
        parse_structured_output(
            '{"operation": "create_node"}',
            {"required": ["operation", "id"]},
        )
    with pytest.raises(LLMResponseFormatError, match="type must be"):
        parse_structured_output(
            '{"operation": "create_node"}',
            {"type": "string"},
        )
    with pytest.raises(LLMResponseFormatError, match="required must be"):
        parse_structured_output(
            '{"operation": "create_node"}',
            {"required": [""]},
        )


def test_valid_proposal_is_accepted_without_mutating_connectome(
    connectome: Connectome,
    validator: ProposalValidator,
) -> None:
    before = snapshot(connectome)
    log = EventLog()
    response = make_response(
        '{"operation": "create_node", "id": "c", "node_type": "concept", '
        '"label": "Gamma"}'
    )

    batch = validate_response_proposals(
        response,
        connectome,
        validator,
        event_log=log,
    )

    assert batch.all_accepted is True
    assert batch.accepted[0].proposal["id"] == "c"
    assert snapshot(connectome) == before
    assert not connectome.has_node("c")
    assert [event.event_type for event in log.get_events()] == [
        LLM_OUTPUT_PARSED,
        LLM_PROPOSAL_ACCEPTED,
    ]


@pytest.mark.parametrize(
    "text",
    [
        '{"operation": "delete_node", "id": "a"}',
        (
            '{"operation": "create_node", "id": "c", '
            '"node_type": "concept", "label": "Gamma", "extra": true}'
        ),
        (
            '{"operation": "create_edge", "source": "a", "target": "b", '
            '"edge_type": "related_to", "weight": 1.5}'
        ),
        (
            '{"operation": "create_node", "id": "a", '
            '"node_type": "concept", "label": "Duplicate"}'
        ),
    ],
)
def test_invalid_proposals_are_rejected_without_mutation(
    connectome: Connectome,
    validator: ProposalValidator,
    text: str,
) -> None:
    before = snapshot(connectome)
    log = EventLog()

    batch = validate_response_proposals(
        make_response(text),
        connectome,
        validator,
        event_log=log,
    )

    assert batch.all_accepted is False
    assert batch.rejected[0].reason
    assert snapshot(connectome) == before
    assert log.get_events_by_type(LLM_PROPOSAL_REJECTED)


def test_require_all_valid_raises_for_rejected_proposal(
    connectome: Connectome,
    validator: ProposalValidator,
) -> None:
    with pytest.raises(LLMProposalValidationError, match="Unsupported"):
        validate_response_proposals(
            make_response('{"operation": "delete_node"}'),
            connectome,
            validator,
            require_all_valid=True,
        )


def test_validate_response_proposals_rejects_invalid_arguments(
    connectome: Connectome,
    validator: ProposalValidator,
) -> None:
    response = make_response('{"operation": "create_node"}')

    with pytest.raises(TypeError, match="LLMResponse"):
        validate_response_proposals(
            "response",  # type: ignore[arg-type]
            connectome,
            validator,
        )
    with pytest.raises(TypeError, match="Connectome"):
        validate_response_proposals(
            response,
            "graph",  # type: ignore[arg-type]
            validator,
        )
    with pytest.raises(TypeError, match="ProposalValidator"):
        validate_response_proposals(
            response,
            connectome,
            "validator",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="require_all_valid"):
        validate_response_proposals(
            response,
            connectome,
            validator,
            require_all_valid="yes",  # type: ignore[arg-type]
        )


def test_response_schema_reads_optional_metadata() -> None:
    assert response_schema(make_response("{}")) is None
    schema = response_schema(
        make_response("{}", metadata={"expected_schema": {"type": "object"}})
    )
    assert schema == {"type": "object"}

    with pytest.raises(LLMResponseFormatError, match="expected_schema"):
        response_schema(
            make_response("{}", metadata={"expected_schema": ["operation"]})
        )


def test_validate_uses_schema_from_response_metadata(
    connectome: Connectome,
    validator: ProposalValidator,
) -> None:
    response = make_response(
        '{"operation": "create_node", "id": "c", "node_type": "concept", '
        '"label": "Gamma"}',
        metadata={"expected_schema": {"required": ["operation", "id"]}},
    )

    batch = validate_response_proposals(response, connectome, validator)

    assert batch.all_accepted is True


def test_create_proposal_handler_returns_validated_results(
    connectome: Connectome,
    validator: ProposalValidator,
) -> None:
    before = snapshot(connectome)
    provider = MockProvider(
        responses=(
            '{"operation": "create_node", "id": "c", "node_type": "concept", '
            '"label": "Gamma"}'
        )
    )
    client = LLMClient(
        LLMConfig(provider_name="mock", model_name="mock-model"),
        provider=provider,
    )
    handler = create_proposal_task_handler(client, connectome, validator)
    task = Task(
        task_id="task-001",
        task_type="development",
        description="Propose a node",
        assigned_agent="zeus",
        priority=1,
        input_data={
            "prompt": "Create node Gamma",
            "expected_schema": {"type": "object", "required": ["operation"]},
        },
    )

    result = handler(task)

    assert result["task_id"] == "task-001"
    assert result["connectome_mutated"] is False
    assert result["accepted"][0]["proposal"]["id"] == "c"
    assert snapshot(connectome) == before


def test_create_proposal_handler_rejects_invalid_setup_and_input(
    connectome: Connectome,
    validator: ProposalValidator,
) -> None:
    client = LLMClient(
        LLMConfig(provider_name="mock", model_name="mock-model"),
        provider=MockProvider(responses='{"operation": "create_node"}'),
    )

    with pytest.raises(TypeError, match="LLMClient"):
        create_proposal_task_handler(
            "client",  # type: ignore[arg-type]
            connectome,
            validator,
        )
    with pytest.raises(TypeError, match="Connectome"):
        create_proposal_task_handler(
            client,
            "graph",  # type: ignore[arg-type]
            validator,
        )
    with pytest.raises(TypeError, match="ProposalValidator"):
        create_proposal_task_handler(
            client,
            connectome,
            "validator",  # type: ignore[arg-type]
        )

    handler = create_proposal_task_handler(client, connectome, validator)
    with pytest.raises(TypeError, match="Task"):
        handler("task")  # type: ignore[arg-type]

    missing_prompt = Task(
        task_id="task-002",
        task_type="development",
        description="Missing prompt",
        assigned_agent="zeus",
        priority=1,
    )
    with pytest.raises(ValueError, match="prompt"):
        handler(missing_prompt)

    bad_request_id = Task(
        task_id="task-003",
        task_type="development",
        description="Bad request id",
        assigned_agent="zeus",
        priority=1,
        input_data={"prompt": "Create node", "request_id": " "},
    )
    with pytest.raises(ValueError, match="request_id"):
        handler(bad_request_id)

    bad_flag = Task(
        task_id="task-004",
        task_type="development",
        description="Bad flag",
        assigned_agent="zeus",
        priority=1,
        input_data={"prompt": "Create node", "expected_json": "yes"},
    )
    with pytest.raises(TypeError, match="expected_json"):
        handler(bad_flag)

    bad_schema = Task(
        task_id="task-005",
        task_type="development",
        description="Bad schema",
        assigned_agent="zeus",
        priority=1,
        input_data={"prompt": "Create node", "expected_schema": ["operation"]},
    )
    with pytest.raises(TypeError, match="expected_schema"):
        handler(bad_schema)


def test_weight_update_proposal_does_not_mutate_edge(
    connectome: Connectome,
    validator: ProposalValidator,
) -> None:
    connectome.add_edge(Edge("a", "b", "related_to", 0.4))
    before = snapshot(connectome)

    batch = validate_response_proposals(
        make_response(
            '{"operation": "update_edge_weight", "source": "a", '
            '"target": "b", "weight": 0.8}'
        ),
        connectome,
        validator,
    )

    assert batch.all_accepted is True
    assert snapshot(connectome) == before
    edge = connectome.get_edge("a", "b")
    assert edge is not None
    assert edge.weight == 0.4


def test_parse_schema_rejects_non_dictionary_schema() -> None:
    with pytest.raises(LLMResponseFormatError, match="dictionary"):
        parse_structured_output(
            '{"operation": "create_node"}',
            ["operation"],  # type: ignore[arg-type]
        )


def test_schema_required_fields_apply_to_list_items() -> None:
    with pytest.raises(LLMResponseFormatError, match="missing required"):
        parse_structured_output(
            '[{"operation": "create_node"}]',
            {"type": "array", "required": ["operation", "id"]},
        )


def test_schema_required_rejects_non_object_payload() -> None:
    with pytest.raises(LLMResponseFormatError, match="object or list"):
        parse_structured_output('"text"', {"required": ["operation"]})


def test_schema_required_rejects_non_object_list_items() -> None:
    with pytest.raises(LLMResponseFormatError, match="must be an object"):
        parse_structured_output("[1]", {"required": ["operation"]})


def test_handler_uses_explicit_request_id_and_event_log(
    connectome: Connectome,
    validator: ProposalValidator,
) -> None:
    log = EventLog()
    client = LLMClient(
        LLMConfig(provider_name="mock", model_name="mock-model"),
        provider=MockProvider(
            responses=(
                '{"operation": "create_node", "id": "c", '
                '"node_type": "concept", "label": "Gamma"}'
            )
        ),
        event_log=log,
    )
    handler = create_proposal_task_handler(
        client,
        connectome,
        validator,
        event_log=log,
    )
    task = Task(
        task_id="task-010",
        task_type="development",
        description="Propose a node",
        assigned_agent="zeus",
        priority=1,
        input_data={
            "prompt": "Create node Gamma",
            "request_id": "req-custom",
        },
    )

    result = handler(task)

    assert result["request_id"] == "req-custom"
    assert log.get_events_by_type(LLM_OUTPUT_PARSED)
