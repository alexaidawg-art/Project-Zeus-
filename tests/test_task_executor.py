"""Tests for registered-handler task execution and lifecycle events."""

import math

import pytest

from zeus.agent import Agent, create_merchant_agent, create_zeus_agent
from zeus.approval_manager import ApprovalManager
from zeus.event_log import EventLog
from zeus.task import Task, TaskStatus
from zeus.task_events import (
    TASK_APPROVAL_REQUESTED,
    TASK_APPROVED,
    TASK_COMPLETED,
    TASK_CREATED,
    TASK_FAILED,
    TASK_LIFECYCLE_EVENT_TYPES,
    TASK_REJECTED,
    TASK_REJECTED_BY_APPROVAL,
    TASK_STARTED,
    TASK_VALIDATED,
    submit_task,
)
from zeus.task_executor import TaskExecutor
from zeus.task_queue import TaskQueue


class FakeClock:
    """Deterministic monotonic clock for timeout tests."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def zeus_agent() -> Agent:
    return create_zeus_agent()


@pytest.fixture
def merchant_agent() -> Agent:
    return create_merchant_agent()


@pytest.fixture
def event_log() -> EventLog:
    return EventLog()


def make_task(
    task_id: str = "task-001",
    *,
    task_type: str = "development",
    assigned_agent: str = "zeus",
    priority: int = 1,
    input_data: dict[str, object] | None = None,
) -> Task:
    return Task(
        task_id=task_id,
        task_type=task_type,
        description="Run project tests",
        assigned_agent=assigned_agent,
        priority=priority,
        input_data={} if input_data is None else input_data,
    )


def approve_task(task: Task) -> Task:
    task.transition(TaskStatus.VALIDATING)
    task.transition(TaskStatus.APPROVED)
    return task


def succeed_handler(task: Task) -> dict[str, object]:
    return {"ok": True, "task_id": task.task_id, "input": dict(task.input_data)}


def fail_handler(task: Task) -> dict[str, object]:
    raise RuntimeError(f"handler failed: {task.task_id}")


def test_register_handler_and_detect_registration() -> None:
    executor = TaskExecutor()

    executor.register_handler("development", succeed_handler)

    assert executor.has_handler("development") is True
    assert executor.has_handler("system") is False


@pytest.mark.parametrize("task_type", ["", " "])
def test_register_handler_rejects_empty_task_type(task_type: str) -> None:
    executor = TaskExecutor()

    with pytest.raises(ValueError, match="task_type must be a non-empty string"):
        executor.register_handler(task_type, succeed_handler)


def test_register_handler_rejects_non_string_task_type() -> None:
    executor = TaskExecutor()

    with pytest.raises(ValueError, match="task_type must be a non-empty string"):
        executor.register_handler(1, succeed_handler)  # type: ignore[arg-type]


@pytest.mark.parametrize("handler", [None, "handler", 1, object()])
def test_register_handler_rejects_non_callable(handler: object) -> None:
    executor = TaskExecutor()

    with pytest.raises(TypeError, match="handler must be callable"):
        executor.register_handler("development", handler)  # type: ignore[arg-type]


def test_register_handler_rejects_duplicate_registration() -> None:
    executor = TaskExecutor()
    executor.register_handler("development", succeed_handler)

    with pytest.raises(
        ValueError,
        match="handler already registered for task type: development",
    ):
        executor.register_handler("development", fail_handler)


def test_has_handler_rejects_non_string_task_type() -> None:
    executor = TaskExecutor()

    with pytest.raises(TypeError, match="task_type must be a string"):
        executor.has_handler(1)  # type: ignore[arg-type]


def test_execute_captures_structured_success_result(
    zeus_agent: Agent,
) -> None:
    executor = TaskExecutor()
    executor.register_handler("development", succeed_handler)
    task = approve_task(
        make_task(input_data={"suite": "unit"}),
    )

    result = executor.execute(task, zeus_agent)

    assert result is task
    assert task.status is TaskStatus.COMPLETED
    assert task.error is None
    assert task.result == {
        "ok": True,
        "task_id": "task-001",
        "input": {"suite": "unit"},
    }


def test_execute_rejects_unregistered_task_type(zeus_agent: Agent) -> None:
    executor = TaskExecutor()
    task = approve_task(make_task())

    with pytest.raises(
        ValueError,
        match="no handler registered for task type: development",
    ):
        executor.execute(task, zeus_agent)

    assert task.status is TaskStatus.APPROVED


@pytest.mark.parametrize(
    "status_setup",
    [
        lambda task: None,
        lambda task: task.transition(TaskStatus.VALIDATING),
        lambda task: (
            task.transition(TaskStatus.VALIDATING),
            task.transition(TaskStatus.AWAITING_APPROVAL),
        ),
        lambda task: (
            task.transition(TaskStatus.VALIDATING),
            task.transition(TaskStatus.REJECTED),
        ),
    ],
)
def test_execute_rejects_unapproved_or_rejected_task(
    zeus_agent: Agent,
    status_setup: object,
) -> None:
    executor = TaskExecutor()
    executor.register_handler("development", succeed_handler)
    task = make_task()
    status_setup(task)  # type: ignore[operator]
    original_status = task.status

    with pytest.raises(ValueError):
        executor.execute(task, zeus_agent)

    assert task.status is original_status
    assert task.result is None


def test_execute_rejects_wrong_agent(
    zeus_agent: Agent,
    merchant_agent: Agent,
) -> None:
    executor = TaskExecutor()
    executor.register_handler("development", succeed_handler)
    task = approve_task(make_task(assigned_agent="zeus"))

    with pytest.raises(
        ValueError,
        match="task assigned_agent does not match agent",
    ):
        executor.execute(task, merchant_agent)

    assert task.status is TaskStatus.APPROVED


def test_execute_rejects_unauthorized_task_type(zeus_agent: Agent) -> None:
    executor = TaskExecutor()
    executor.register_handler("commerce", succeed_handler)
    task = approve_task(make_task(task_type="commerce"))

    with pytest.raises(
        ValueError,
        match="agent is not authorized for this task type",
    ):
        executor.execute(task, zeus_agent)

    assert task.status is TaskStatus.APPROVED


@pytest.mark.parametrize("invalid_task", [None, "task-001", object(), 1])
def test_execute_rejects_non_task(
    zeus_agent: Agent,
    invalid_task: object,
) -> None:
    executor = TaskExecutor()

    with pytest.raises(TypeError, match="task must be a Task"):
        executor.execute(invalid_task, zeus_agent)  # type: ignore[arg-type]


@pytest.mark.parametrize("invalid_agent", [None, "zeus", object(), 1])
def test_execute_rejects_non_agent(invalid_agent: object) -> None:
    executor = TaskExecutor()
    task = approve_task(make_task())

    with pytest.raises(TypeError, match="agent must be an Agent"):
        executor.execute(task, invalid_agent)  # type: ignore[arg-type]


def test_execute_requires_approval_manager_authorization(
    zeus_agent: Agent,
) -> None:
    manager = ApprovalManager()
    executor = TaskExecutor(approval_manager=manager)
    executor.register_handler("development", succeed_handler)
    task = approve_task(make_task())

    with pytest.raises(
        ValueError,
        match="task is not authorized for execution",
    ):
        executor.execute(task, zeus_agent)

    assert task.status is TaskStatus.APPROVED


def test_execute_accepts_task_authorized_by_approval_manager(
    zeus_agent: Agent,
) -> None:
    manager = ApprovalManager()
    executor = TaskExecutor(approval_manager=manager)
    executor.register_handler("development", succeed_handler)
    task = make_task()
    manager.request_approval(task)
    manager.approve(task, "operator", reason="ready")

    executor.execute(task, zeus_agent)

    assert task.status is TaskStatus.COMPLETED


def test_handler_exception_records_structured_failure(
    zeus_agent: Agent,
) -> None:
    executor = TaskExecutor(max_retries=0)
    executor.register_handler("development", fail_handler)
    task = approve_task(make_task())

    result = executor.execute(task, zeus_agent)

    assert result is task
    assert task.status is TaskStatus.FAILED
    assert task.error == "handler failed: task-001"
    assert task.result == {
        "status": "failed",
        "error": "handler failed: task-001",
        "error_type": "RuntimeError",
        "retry_count": 0,
        "timed_out": False,
    }
    assert task.retry_count == 0


def test_retry_exhaustion_stops_at_max_retries(zeus_agent: Agent) -> None:
    attempts = {"count": 0}

    def always_fail(task: Task) -> None:
        attempts["count"] += 1
        raise ValueError("still failing")

    executor = TaskExecutor(max_retries=2)
    executor.register_handler("development", always_fail)
    task = approve_task(make_task())

    executor.execute(task, zeus_agent)

    assert attempts["count"] == 3
    assert task.status is TaskStatus.FAILED
    assert task.retry_count == 2
    assert task.error == "still failing"
    assert task.result["timed_out"] is False
    assert task.result["retry_count"] == 2


def test_retry_then_succeed_completes_task(zeus_agent: Agent) -> None:
    attempts = {"count": 0}

    def flaky(task: Task) -> dict[str, int]:
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise RuntimeError("temporary failure")
        return {"attempts": attempts["count"]}

    executor = TaskExecutor(max_retries=2)
    executor.register_handler("development", flaky)
    task = approve_task(make_task())

    executor.execute(task, zeus_agent)

    assert attempts["count"] == 2
    assert task.status is TaskStatus.COMPLETED
    assert task.retry_count == 1
    assert task.error is None
    assert task.result == {"attempts": 2}


def test_timeout_enforcement_uses_injected_clock(zeus_agent: Agent) -> None:
    clock = FakeClock()

    def slow_handler(task: Task) -> dict[str, bool]:
        clock.advance(5.0)
        return {"ok": True}

    executor = TaskExecutor(timeout_seconds=1.0, clock=clock)
    executor.register_handler("development", slow_handler)
    task = approve_task(make_task())

    executor.execute(task, zeus_agent)

    assert task.status is TaskStatus.FAILED
    assert task.result["timed_out"] is True
    assert task.result["error_type"] == "TimeoutError"
    assert "execution time limit of 1.0 seconds" in task.error
    assert task.result["status"] == "failed"


def test_handler_within_time_limit_succeeds(zeus_agent: Agent) -> None:
    clock = FakeClock()

    def fast_handler(task: Task) -> str:
        clock.advance(0.5)
        return "done"

    executor = TaskExecutor(timeout_seconds=1.0, clock=clock)
    executor.register_handler("development", fast_handler)
    task = approve_task(make_task())

    executor.execute(task, zeus_agent)

    assert task.status is TaskStatus.COMPLETED
    assert task.result == "done"


def test_timeout_is_enforced_when_handler_raises(zeus_agent: Agent) -> None:
    clock = FakeClock()

    def slow_fail(task: Task) -> None:
        clock.advance(3.0)
        raise RuntimeError("late failure")

    executor = TaskExecutor(timeout_seconds=1.0, clock=clock, max_retries=0)
    executor.register_handler("development", slow_fail)
    task = approve_task(make_task())

    executor.execute(task, zeus_agent)

    assert task.status is TaskStatus.FAILED
    assert task.result["timed_out"] is True
    assert task.result["error_type"] == "TimeoutError"


def test_duplicate_execution_is_prevented(zeus_agent: Agent) -> None:
    executor = TaskExecutor()
    executor.register_handler("development", succeed_handler)
    task = approve_task(make_task())

    executor.execute(task, zeus_agent)

    with pytest.raises(ValueError, match="task already executed: task-001"):
        executor.execute(task, zeus_agent)

    assert task.status is TaskStatus.COMPLETED


def test_failed_task_cannot_be_executed_again(zeus_agent: Agent) -> None:
    executor = TaskExecutor(max_retries=0)
    executor.register_handler("development", fail_handler)
    task = approve_task(make_task())
    executor.execute(task, zeus_agent)

    with pytest.raises(ValueError, match="task already executed: task-001"):
        executor.execute(task, zeus_agent)


def test_completed_status_is_rejected_even_on_fresh_executor(
    zeus_agent: Agent,
) -> None:
    first = TaskExecutor()
    first.register_handler("development", succeed_handler)
    task = approve_task(make_task())
    first.execute(task, zeus_agent)

    second = TaskExecutor()
    second.register_handler("development", succeed_handler)

    with pytest.raises(ValueError, match="task already executed: task-001"):
        second.execute(task, zeus_agent)


@pytest.mark.parametrize(
    ("kwargs", "error_type", "match"),
    [
        ({"max_retries": True}, TypeError, "max_retries must be an integer"),
        ({"max_retries": 1.5}, TypeError, "max_retries must be an integer"),
        ({"max_retries": -1}, ValueError, "max_retries must be non-negative"),
        (
            {"timeout_seconds": True},
            TypeError,
            "timeout_seconds must be a number",
        ),
        (
            {"timeout_seconds": "1"},
            TypeError,
            "timeout_seconds must be a number",
        ),
        (
            {"timeout_seconds": 0},
            ValueError,
            "timeout_seconds must be a positive finite number",
        ),
        (
            {"timeout_seconds": math.inf},
            ValueError,
            "timeout_seconds must be a positive finite number",
        ),
        (
            {"approval_manager": object()},
            TypeError,
            "approval_manager must be an ApprovalManager or None",
        ),
        ({"event_log": object()}, TypeError, "event_log must be an EventLog"),
        ({"clock": "now"}, TypeError, "clock must be callable or None"),
    ],
)
def test_executor_rejects_invalid_constructor_arguments(
    kwargs: dict[str, object],
    error_type: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error_type, match=match):
        TaskExecutor(**kwargs)  # type: ignore[arg-type]


def test_clock_must_return_finite_number(zeus_agent: Agent) -> None:
    executor = TaskExecutor(clock=lambda: "now")  # type: ignore[arg-type, return-value]
    executor.register_handler("development", succeed_handler)
    task = approve_task(make_task())

    with pytest.raises(TypeError, match="clock must return a number"):
        executor.execute(task, zeus_agent)


def test_clock_rejects_non_finite_reading(zeus_agent: Agent) -> None:
    executor = TaskExecutor(clock=lambda: math.nan)
    executor.register_handler("development", succeed_handler)
    task = approve_task(make_task())

    with pytest.raises(ValueError, match="clock must return a finite number"):
        executor.execute(task, zeus_agent)


def test_empty_handler_exception_uses_type_name(zeus_agent: Agent) -> None:
    def boom(task: Task) -> None:
        raise RuntimeError()

    executor = TaskExecutor()
    executor.register_handler("development", boom)
    task = approve_task(make_task())

    executor.execute(task, zeus_agent)

    assert task.status is TaskStatus.FAILED
    assert task.error == "RuntimeError"
    assert task.result["error_type"] == "RuntimeError"


def test_lifecycle_events_logged_in_deterministic_order(
    zeus_agent: Agent,
    merchant_agent: Agent,
    event_log: EventLog,
) -> None:
    manager = ApprovalManager(event_log=event_log)
    queue = TaskQueue(event_log=event_log)
    executor = TaskExecutor(
        approval_manager=manager,
        event_log=event_log,
        max_retries=0,
    )
    executor.register_handler("development", succeed_handler)
    executor.register_handler("system", fail_handler)
    executor.register_handler("commerce", succeed_handler)

    unauthorized = make_task(
        "task-unauth",
        task_type="commerce",
        assigned_agent="zeus",
    )
    with pytest.raises(
        ValueError,
        match="agent is not authorized for this task type",
    ):
        submit_task(unauthorized, zeus_agent, manager, event_log)

    rejected = make_task("task-reject", task_type="development")
    submit_task(rejected, zeus_agent, manager, event_log)
    manager.reject(rejected, "operator", reason="denied")

    approved = make_task("task-ok", task_type="development")
    submit_task(approved, zeus_agent, manager, event_log)
    manager.approve(approved, "operator", reason="ready")
    queue.enqueue(approved, zeus_agent)
    claimed_ok = queue.claim_next()
    assert claimed_ok is approved
    executor.execute(approved, zeus_agent)

    failing = make_task("task-fail", task_type="system")
    submit_task(failing, zeus_agent, manager, event_log)
    manager.approve(failing, "operator", reason="ready")
    queue.enqueue(failing, zeus_agent)
    claimed_fail = queue.claim_next()
    assert claimed_fail is failing
    executor.execute(failing, zeus_agent)

    event_types = [event.event_type for event in event_log.get_events()]

    assert event_types == [
        TASK_CREATED,
        TASK_REJECTED,
        TASK_CREATED,
        TASK_VALIDATED,
        TASK_APPROVAL_REQUESTED,
        TASK_REJECTED_BY_APPROVAL,
        TASK_CREATED,
        TASK_VALIDATED,
        TASK_APPROVAL_REQUESTED,
        TASK_APPROVED,
        TASK_STARTED,
        TASK_COMPLETED,
        TASK_CREATED,
        TASK_VALIDATED,
        TASK_APPROVAL_REQUESTED,
        TASK_APPROVED,
        TASK_STARTED,
        TASK_FAILED,
    ]
    assert set(event_types) == set(TASK_LIFECYCLE_EVENT_TYPES)

    created = event_log.get_events_by_type(TASK_CREATED)[0]
    assert created.payload["task_id"] == "task-unauth"
    assert created.payload["assigned_agent"] == "zeus"
    assert created.payload["task_type"] == "commerce"

    completed = event_log.get_events_by_type(TASK_COMPLETED)[0]
    assert completed.payload["task_id"] == "task-ok"
    assert completed.payload["agent_id"] == "zeus"
    assert completed.payload["status"] == "completed"
    assert completed.payload["result"]["ok"] is True

    failed = event_log.get_events_by_type(TASK_FAILED)[0]
    assert failed.payload["task_id"] == "task-fail"
    assert failed.payload["error"] == "handler failed: task-fail"
    assert failed.payload["timed_out"] is False

    rejected_event = event_log.get_events_by_type(TASK_REJECTED)[0]
    assert rejected_event.payload["reason"] == (
        "agent is not authorized for this task type"
    )

    approval_rejected = event_log.get_events_by_type(
        TASK_REJECTED_BY_APPROVAL
    )[0]
    assert approval_rejected.payload["actor"] == "operator"
    assert approval_rejected.payload["reason"] == "denied"
    assert merchant_agent.agent_id == "merchant"


def test_gating_rejection_is_logged(
    zeus_agent: Agent,
    event_log: EventLog,
) -> None:
    executor = TaskExecutor(event_log=event_log)
    executor.register_handler("development", succeed_handler)
    task = make_task()

    with pytest.raises(
        ValueError,
        match="only approved tasks may be executed",
    ):
        executor.execute(task, zeus_agent)

    events = event_log.get_events()
    assert len(events) == 1
    assert events[0].event_type == TASK_REJECTED
    assert events[0].payload["task_id"] == "task-001"
    assert events[0].payload["reason"] == "only approved tasks may be executed"


def test_default_clock_executes_without_timeout(zeus_agent: Agent) -> None:
    executor = TaskExecutor()
    executor.register_handler("development", succeed_handler)
    task = approve_task(make_task())

    executor.execute(task, zeus_agent)

    assert task.status is TaskStatus.COMPLETED


def test_clock_rejects_boolean_reading(zeus_agent: Agent) -> None:
    executor = TaskExecutor(clock=lambda: True)  # type: ignore[arg-type, return-value]
    executor.register_handler("development", succeed_handler)
    task = approve_task(make_task())

    with pytest.raises(TypeError, match="clock must return a number"):
        executor.execute(task, zeus_agent)
