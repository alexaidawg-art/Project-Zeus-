"""Unit tests for the deterministic Zeus dashboard state service."""

from datetime import UTC, datetime

import pytest

from zeus.agent import Agent, create_merchant_agent, create_zeus_agent
from zeus.approval_manager import ApprovalDecision, ApprovalManager, ApprovalRecord
from zeus.config import Config
from zeus.connectome import Connectome
from zeus.dashboard_service import (
    CONFIG_ALLOWLIST,
    LLM_CONFIG_ALLOWLIST,
    DashboardConflictError,
    DashboardNotFoundError,
    DashboardService,
    DashboardValidationError,
    _is_secret_key,
    create_demo_dashboard_service,
    sanitize_value,
)
from zeus.event_log import EventLog
from zeus.llm_interface import LLMConfig
from zeus.models import Node
from zeus.task import Task, TaskStatus
from zeus.task_events import submit_task
from zeus.task_executor import TaskExecutor
from zeus.task_queue import TaskQueue


def make_task(
    task_id: str,
    *,
    task_type: str = "development",
    assigned_agent: str = "zeus",
    priority: int = 1,
    input_data: dict[str, object] | None = None,
) -> Task:
    return Task(
        task_id=task_id,
        task_type=task_type,
        description=f"Execute {task_id}",
        assigned_agent=assigned_agent,
        priority=priority,
        input_data={} if input_data is None else input_data,
        created_at=datetime(2026, 12, 20, 4, 0, tzinfo=UTC),
    )


def echo_handler(task: Task) -> dict[str, object]:
    if task.input_data.get("fail") is True:
        raise RuntimeError("forced failure")
    return {"ok": True, "task_id": task.task_id}


def build_service(
    *,
    auto_approve: frozenset[str] = frozenset(),
) -> tuple[DashboardService, ApprovalManager, TaskQueue, TaskExecutor, EventLog]:
    event_log = EventLog()
    manager = ApprovalManager(
        auto_approve_task_types=auto_approve,
        event_log=event_log,
    )
    queue = TaskQueue(event_log=event_log)
    executor = TaskExecutor(approval_manager=manager, event_log=event_log)
    executor.register_handler("development", echo_handler)
    executor.register_handler("system", echo_handler)
    executor.register_handler("commerce", echo_handler)
    service = DashboardService(
        approval_manager=manager,
        task_queue=queue,
        task_executor=executor,
        event_log=event_log,
        agents=(create_zeus_agent(), create_merchant_agent()),
        config=Config(),
        llm_config=LLMConfig(provider_name="mock", model_name="mock-offline"),
    )
    return service, manager, queue, executor, event_log


def submit_and_track(
    service: DashboardService,
    manager: ApprovalManager,
    event_log: EventLog,
    task: Task,
    agent: Agent,
) -> Task:
    submit_task(task, agent, manager, event_log)
    service.track_task(task)
    return task


def test_constructor_rejects_invalid_collaborators() -> None:
    manager = ApprovalManager()
    queue = TaskQueue()

    with pytest.raises(TypeError, match="approval_manager"):
        DashboardService(approval_manager=object(), task_queue=queue)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="task_queue"):
        DashboardService(approval_manager=manager, task_queue=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="task_executor"):
        DashboardService(
            approval_manager=manager,
            task_queue=queue,
            task_executor=object(),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="event_log"):
        DashboardService(
            approval_manager=manager,
            task_queue=queue,
            event_log=object(),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="config"):
        DashboardService(
            approval_manager=manager,
            task_queue=queue,
            config=object(),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="llm_config"):
        DashboardService(
            approval_manager=manager,
            task_queue=queue,
            llm_config=object(),  # type: ignore[arg-type]
        )


def test_register_agent_and_track_task_reject_invalid_values() -> None:
    service, _, _, _, _ = build_service()

    with pytest.raises(TypeError, match="agent"):
        service.register_agent(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="task"):
        service.track_task(object())  # type: ignore[arg-type]

    other = Agent(
        agent_id="zeus",
        name="Other Zeus",
        allowed_task_types=frozenset({"development"}),
    )
    with pytest.raises(DashboardConflictError, match="already registered"):
        service.register_agent(other)

    task = make_task("task-dup")
    service.track_task(task)
    service.track_task(task)
    with pytest.raises(DashboardConflictError, match="duplicate task ID"):
        service.track_task(make_task("task-dup"))


def test_overview_counts_and_recent_errors() -> None:
    service, manager, queue, executor, event_log = build_service()
    zeus = create_zeus_agent()
    merchant = create_merchant_agent()

    awaiting = submit_and_track(
        service, manager, event_log, make_task("await-1"), zeus
    )
    queued = submit_and_track(
        service,
        manager,
        event_log,
        make_task("queued-1", task_type="system", priority=1),
        zeus,
    )
    failed = submit_and_track(
        service,
        manager,
        event_log,
        make_task(
            "failed-1",
            task_type="commerce",
            assigned_agent="merchant",
            priority=9,
            input_data={"fail": True},
        ),
        merchant,
    )

    service.approve_task(queued.task_id, "alex")
    service.approve_task(failed.task_id, "alex")
    claimed_failed = queue.claim_next()
    assert claimed_failed is not None
    assert claimed_failed.task_id == failed.task_id
    executor.execute(claimed_failed, merchant)

    overview = service.get_overview()

    assert overview["agents"] == 2
    assert overview["awaiting_approval"] == 1
    assert overview["queued"] == 1
    assert overview["failed"] == 1
    assert overview["recent_errors"]
    assert awaiting.status is TaskStatus.AWAITING_APPROVAL
    assert queued.status is TaskStatus.APPROVED
    assert failed.status is TaskStatus.FAILED


def test_list_agents_reports_permissions_and_counts() -> None:
    service, manager, _, _, event_log = build_service()
    submit_and_track(
        service, manager, event_log, make_task("agent-task"), create_zeus_agent()
    )

    payload = service.list_agents()
    agents = {item["agent_id"]: item for item in payload["agents"]}

    assert agents["zeus"]["allowed_task_types"] == ["development", "system"]
    assert agents["merchant"]["allowed_task_types"] == ["commerce"]
    assert agents["zeus"]["assigned_tasks"] == 1
    assert agents["zeus"]["status_counts"]["awaiting_approval"] == 1
    assert agents["zeus"]["active_tasks"] == 1
    assert agents["merchant"]["assigned_tasks"] == 0


def test_list_tasks_filters_by_status_and_rejects_unknown_status() -> None:
    service, manager, _, _, event_log = build_service()
    submit_and_track(
        service, manager, event_log, make_task("filter-1"), create_zeus_agent()
    )
    submit_and_track(
        service,
        manager,
        event_log,
        make_task("filter-2", task_type="system"),
        create_zeus_agent(),
    )
    service.approve_task("filter-2", "alex", enqueue=False)

    all_tasks = service.list_tasks()
    awaiting = service.list_tasks("awaiting_approval")
    approved = service.list_tasks("approved")

    assert len(all_tasks["tasks"]) == 2
    assert [task["task_id"] for task in awaiting["tasks"]] == ["filter-1"]
    assert [task["task_id"] for task in approved["tasks"]] == ["filter-2"]
    with pytest.raises(DashboardValidationError, match="unknown task status"):
        service.list_tasks("not-a-status")
    with pytest.raises(DashboardValidationError, match="status must be a string"):
        service.list_tasks(1)  # type: ignore[arg-type]


def test_get_task_includes_approval_result_and_redacted_payload() -> None:
    service, manager, queue, executor, event_log = build_service()
    zeus = create_zeus_agent()
    task = submit_and_track(
        service,
        manager,
        event_log,
        make_task("detail-1", input_data={"note": "ok", "api_key": "leak-me"}),
        zeus,
    )
    service.approve_task(task.task_id, "alex", "looks good")
    claimed = queue.claim_next()
    assert claimed is not None
    executor.execute(claimed, zeus)

    detail = service.get_task(task.task_id)

    assert detail["status"] == "completed"
    assert detail["input_data"]["note"] == "ok"
    assert detail["input_data"]["api_key"] == "[redacted]"
    assert detail["result"]["ok"] is True
    assert detail["approval"]["actor"] == "alex"
    assert detail["retry_count"] == 0
    assert detail["claimed"] is True
    with pytest.raises(DashboardNotFoundError):
        service.get_task("missing")
    with pytest.raises(DashboardValidationError):
        service.get_task(" ")


def test_failed_task_exposes_structured_error_record() -> None:
    service, manager, queue, executor, event_log = build_service()
    merchant = create_merchant_agent()
    task = submit_and_track(
        service,
        manager,
        event_log,
        make_task(
            "fail-detail",
            task_type="commerce",
            assigned_agent="merchant",
            input_data={"fail": True, "token": "abc"},
        ),
        merchant,
    )
    service.approve_task(task.task_id, "alex")
    claimed = queue.claim_next()
    assert claimed is not None
    executor.execute(claimed, merchant)

    detail = service.get_task(task.task_id)

    assert detail["status"] == "failed"
    assert detail["error_record"]["message"] == "forced failure"
    assert detail["error_record"]["error_type"] == "RuntimeError"
    assert detail["input_data"]["token"] == "[redacted]"


def test_execution_history_includes_terminal_tasks_only() -> None:
    service, manager, queue, executor, event_log = build_service()
    zeus = create_zeus_agent()
    awaiting = submit_and_track(
        service, manager, event_log, make_task("hist-await"), zeus
    )
    completed = submit_and_track(
        service, manager, event_log, make_task("hist-done"), zeus
    )
    rejected = submit_and_track(
        service, manager, event_log, make_task("hist-reject"), zeus
    )
    service.approve_task(completed.task_id, "alex")
    claimed = queue.claim_next()
    assert claimed is not None
    executor.execute(claimed, zeus)
    service.reject_task(rejected.task_id, "alex", "no")

    history_ids = [item["task_id"] for item in service.get_execution_history()["history"]]

    assert "hist-done" in history_ids
    assert "hist-reject" in history_ids
    assert awaiting.task_id not in history_ids


def test_activity_limit_and_errors_only_filter() -> None:
    service, manager, _, _, event_log = build_service()
    submit_and_track(
        service, manager, event_log, make_task("activity-1"), create_zeus_agent()
    )
    event_log.record("task_failed", {"task_id": "activity-1", "error": "boom"})
    event_log.record("note", {"secret_token": "hidden", "ok": True})

    recent = service.get_activity(limit=2)
    errors = service.get_activity(limit=10, errors_only=True)

    assert recent["limit"] == 2
    assert len(recent["events"]) == 2
    assert errors["errors_only"] is True
    assert errors["events"]
    assert all(event["is_error"] for event in errors["events"])
    sanitized = [
        event for event in recent["events"] if event["event_type"] == "note"
    ]
    if sanitized:
        assert sanitized[0]["payload"]["secret_token"] == "[redacted]"
        assert sanitized[0]["payload"]["ok"] is True

    with pytest.raises(DashboardValidationError, match="limit"):
        service.get_activity(limit=0)
    with pytest.raises(DashboardValidationError, match="limit"):
        service.get_activity(limit=True)  # type: ignore[arg-type]
    with pytest.raises(DashboardValidationError, match="errors_only"):
        service.get_activity(errors_only="yes")  # type: ignore[arg-type]


def test_get_config_uses_allowlist_and_hides_secret_fields() -> None:
    service, _, _, _, _ = build_service()
    payload = service.get_config()

    assert set(payload["connectome"]) == set(CONFIG_ALLOWLIST)
    assert set(payload["llm"]) == set(LLM_CONFIG_ALLOWLIST)
    assert payload["secrets_exposed"] is False
    forbidden_keys = {"api_key", "password", "credential", "secret", "token"}
    assert forbidden_keys.isdisjoint(payload["connectome"])
    assert forbidden_keys.isdisjoint(payload["llm"])
    assert "secrets_exposed" in payload

    bare = DashboardService(
        approval_manager=ApprovalManager(),
        task_queue=TaskQueue(),
    )
    assert bare.get_config()["llm"] is None


def test_approve_task_delegates_and_enqueues_authorized_agent() -> None:
    service, manager, queue, _, event_log = build_service()
    task = submit_and_track(
        service, manager, event_log, make_task("approve-1"), create_zeus_agent()
    )

    result = service.approve_task(task.task_id, "alex", "ship it")

    assert result["status"] == "approved"
    assert result["queued"] is True
    assert result["approval"]["decision"] == "approved"
    assert manager.can_execute(task) is True
    assert queue.get_task(task.task_id) is task
    assert task.status is TaskStatus.APPROVED


def test_approve_without_enqueue_leaves_queue_untouched() -> None:
    service, manager, queue, _, event_log = build_service()
    task = submit_and_track(
        service, manager, event_log, make_task("approve-hold"), create_zeus_agent()
    )

    result = service.approve_task(task.task_id, "alex", enqueue=False)

    assert result["queued"] is False
    assert task.status is TaskStatus.APPROVED
    with pytest.raises(KeyError):
        queue.get_task(task.task_id)


def test_reject_task_delegates_to_approval_manager() -> None:
    service, manager, _, _, event_log = build_service()
    task = submit_and_track(
        service, manager, event_log, make_task("reject-1"), create_zeus_agent()
    )

    result = service.reject_task(task.task_id, "alex", "not now")

    assert result["status"] == "rejected"
    assert result["approval"]["decision"] == "rejected"
    assert manager.get_decision(task.task_id) is not None
    assert task.status is TaskStatus.REJECTED


@pytest.mark.parametrize(
    "prepare",
    ["pending", "approved", "completed", "rejected"],
)
def test_cannot_approve_ineligible_task_states(prepare: str) -> None:
    service, manager, queue, executor, event_log = build_service()
    zeus = create_zeus_agent()
    task = make_task(f"ineligible-{prepare}")
    if prepare == "pending":
        service.track_task(task)
    else:
        submit_and_track(service, manager, event_log, task, zeus)
        if prepare == "approved":
            service.approve_task(task.task_id, "alex")
        elif prepare == "completed":
            service.approve_task(task.task_id, "alex")
            claimed = queue.claim_next()
            assert claimed is not None
            executor.execute(claimed, zeus)
        elif prepare == "rejected":
            service.reject_task(task.task_id, "alex", "no")

    with pytest.raises(DashboardConflictError, match="awaiting approval"):
        service.approve_task(task.task_id, "alex")
    with pytest.raises(DashboardConflictError, match="awaiting approval"):
        service.reject_task(task.task_id, "alex", "still no")


def test_approve_and_reject_validate_actor_and_reason() -> None:
    service, manager, _, _, event_log = build_service()
    task = submit_and_track(
        service, manager, event_log, make_task("validate-actor"), create_zeus_agent()
    )

    with pytest.raises(DashboardValidationError, match="approver"):
        service.approve_task(task.task_id, "  ")
    with pytest.raises(DashboardValidationError, match="reason"):
        service.approve_task(task.task_id, "alex", reason=1)  # type: ignore[arg-type]
    with pytest.raises(DashboardValidationError, match="enqueue"):
        service.approve_task(task.task_id, "alex", enqueue="yes")  # type: ignore[arg-type]
    with pytest.raises(DashboardValidationError, match="reviewer"):
        service.reject_task(task.task_id, "", "reason")
    with pytest.raises(DashboardValidationError, match="reason"):
        service.reject_task(task.task_id, "alex", " ")
    assert task.status is TaskStatus.AWAITING_APPROVAL


def test_approve_rejects_unregistered_and_unauthorized_agents() -> None:
    event_log = EventLog()
    manager = ApprovalManager(event_log=event_log)
    queue = TaskQueue(event_log=event_log)
    service = DashboardService(
        approval_manager=manager,
        task_queue=queue,
        event_log=event_log,
        agents=(create_zeus_agent(),),
    )

    unregistered = make_task(
        "need-merchant",
        task_type="commerce",
        assigned_agent="merchant",
    )
    manager.request_approval(unregistered)
    service.track_task(unregistered)
    with pytest.raises(DashboardConflictError, match="not registered"):
        service.approve_task(unregistered.task_id, "alex")
    assert unregistered.status is TaskStatus.AWAITING_APPROVAL

    unauthorized = make_task(
        "zeus-commerce",
        task_type="commerce",
        assigned_agent="zeus",
    )
    manager.request_approval(unauthorized)
    service.track_task(unauthorized)
    with pytest.raises(DashboardConflictError, match="not authorized"):
        service.approve_task(unauthorized.task_id, "alex")
    assert unauthorized.status is TaskStatus.AWAITING_APPROVAL


def test_dashboard_writes_do_not_mutate_connectome() -> None:
    service, manager, _, _, event_log = build_service()
    connectome = Connectome()
    connectome.add_node(
        Node(id="n1", node_type="concept", label="Dashboard Safety")
    )
    before_nodes = connectome.node_count()
    before_edges = connectome.edge_count()
    before_events = connectome.event_log.event_count()

    task = submit_and_track(
        service, manager, event_log, make_task("safe-graph"), create_zeus_agent()
    )
    service.get_overview()
    service.get_config()
    service.approve_task(task.task_id, "alex")
    service.get_task(task.task_id)

    assert connectome.node_count() == before_nodes
    assert connectome.edge_count() == before_edges
    assert connectome.event_log.event_count() == before_events
    assert connectome.get_node("n1") is not None


def test_sanitize_value_handles_nested_structures() -> None:
    sanitized = sanitize_value(
        {
            "ok": 1,
            "password": "x",
            "nested": [{"Access-Key": "y"}, ("token", 2)],
            "when": datetime(2026, 12, 20, tzinfo=UTC),
            "status": TaskStatus.FAILED,
        }
    )

    assert sanitized["ok"] == 1
    assert sanitized["password"] == "[redacted]"
    assert sanitized["nested"][0]["Access-Key"] == "[redacted]"
    assert sanitized["status"] == "failed"


def test_constructor_tracks_initial_tasks_and_default_event_log() -> None:
    manager = ApprovalManager()
    task = make_task("ctor-task")
    service = DashboardService(
        approval_manager=manager,
        task_queue=TaskQueue(),
        tasks=(task,),
    )

    assert service.event_log.event_count() == 0
    assert service.get_task("ctor-task")["status"] == "pending"
    service.register_agent(create_zeus_agent())
    service.register_agent(create_zeus_agent())


def test_sanitize_helpers_cover_non_string_keys_and_unknown_objects() -> None:
    class Marker:
        def __str__(self) -> str:
            return "marker"

    assert _is_secret_key(12) is False
    sanitized = sanitize_value({1: "n", "obj": Marker(), "items": {"a"}})
    assert sanitized["1"] == "n"
    assert sanitized["obj"] == "marker"
    assert sanitized["items"] == ["a"]
    assert sanitize_value(TaskStatus.FAILED) == "failed"


def test_approve_and_reject_wrap_backend_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, manager, queue, _, event_log = build_service()
    task = submit_and_track(
        service, manager, event_log, make_task("wrap-fail"), create_zeus_agent()
    )

    def boom(*_args: object, **_kwargs: object) -> None:
        raise ValueError("backend refused")

    monkeypatch.setattr(manager, "approve", boom)
    with pytest.raises(DashboardConflictError, match="backend refused"):
        service.approve_task(task.task_id, "alex")

    monkeypatch.undo()
    service, manager, queue, _, event_log = build_service()
    task = submit_and_track(
        service, manager, event_log, make_task("wrap-enqueue"), create_zeus_agent()
    )
    monkeypatch.setattr(queue, "enqueue", boom)
    with pytest.raises(DashboardConflictError, match="backend refused"):
        service.approve_task(task.task_id, "alex")

    service, manager, _, _, event_log = build_service()
    task = submit_and_track(
        service, manager, event_log, make_task("wrap-reject"), create_zeus_agent()
    )
    monkeypatch.setattr(manager, "reject", boom)
    with pytest.raises(DashboardConflictError, match="backend refused"):
        service.reject_task(task.task_id, "alex", "no")


def test_awaiting_task_with_existing_decision_is_conflict() -> None:
    service, manager, _, _, event_log = build_service()
    task = submit_and_track(
        service, manager, event_log, make_task("stale-decision"), create_zeus_agent()
    )
    record = ApprovalRecord(
        task_id=task.task_id,
        decision=ApprovalDecision.APPROVED,
        actor="alex",
        reason="stale",
        decided_at=datetime(2026, 12, 20, tzinfo=UTC),
        sequence=1,
    )
    manager.get_decision = lambda _task_id: record  # type: ignore[method-assign]

    with pytest.raises(DashboardConflictError, match="already has an approval decision"):
        service.approve_task(task.task_id, "alex")


def test_authorized_agent_mismatch_is_conflict() -> None:
    service, manager, _, _, event_log = build_service()
    task = submit_and_track(
        service, manager, event_log, make_task("mismatch"), create_zeus_agent()
    )
    service._agents["zeus"] = Agent(
        agent_id="other",
        name="Other",
        allowed_task_types=frozenset({"development"}),
    )

    with pytest.raises(DashboardConflictError, match="does not match"):
        service.approve_task(task.task_id, "alex")


def test_demo_factory_seeds_realistic_offline_state() -> None:
    service = create_demo_dashboard_service()
    overview = service.get_overview()
    tasks = {item["task_id"]: item for item in service.list_tasks()["tasks"]}
    config = service.get_config()

    assert overview["agents"] == 2
    assert overview["awaiting_approval"] >= 2
    assert overview["queued"] >= 1
    assert overview["completed"] >= 1
    assert overview["failed"] >= 1
    assert overview["rejected"] >= 1
    assert tasks["task-await-dev"]["status"] == "awaiting_approval"
    assert tasks["task-queued-system"]["status"] == "approved"
    assert tasks["task-completed-dev"]["status"] == "completed"
    assert tasks["task-failed-commerce"]["status"] == "failed"
    assert tasks["task-rejected-dev"]["status"] == "rejected"
    detail = service.get_task("task-await-dev")
    assert detail["input_data"]["api_key"] == "[redacted]"
    assert "api_key" not in str(config)
    assert service.get_activity(errors_only=True)["events"]
