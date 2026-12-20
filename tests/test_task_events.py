"""Tests for M02 task lifecycle event helpers and submission."""

import pytest

from zeus.agent import create_merchant_agent, create_zeus_agent
from zeus.approval_manager import ApprovalManager
from zeus.event_log import EventLog
from zeus.task import Task, TaskStatus
from zeus.task_events import (
    TASK_CREATED,
    TASK_REJECTED,
    TASK_VALIDATED,
    record_task_event,
    require_event_log,
    submit_task,
    task_event_payload,
)
from zeus.task_queue import TaskQueue


def make_task(
    task_id: str = "task-001",
    *,
    task_type: str = "development",
    assigned_agent: str = "zeus",
) -> Task:
    return Task(
        task_id=task_id,
        task_type=task_type,
        description="Run project tests",
        assigned_agent=assigned_agent,
        priority=1,
    )


def test_require_event_log_accepts_none_and_event_log() -> None:
    log = EventLog()

    assert require_event_log(None) is None
    assert require_event_log(log) is log


def test_require_event_log_rejects_invalid_value() -> None:
    with pytest.raises(TypeError, match="event_log must be an EventLog or None"):
        require_event_log(object())  # type: ignore[arg-type]


def test_task_event_payload_includes_identifiers() -> None:
    task = make_task()

    payload = task_event_payload(task)

    assert payload == {
        "task_id": "task-001",
        "task_type": "development",
        "assigned_agent": "zeus",
        "status": "pending",
        "priority": 1,
        "retry_count": 0,
    }


def test_record_task_event_is_noop_without_log() -> None:
    record_task_event(None, TASK_CREATED, make_task())


def test_submit_task_requests_approval_and_logs_creation() -> None:
    log = EventLog()
    manager = ApprovalManager(event_log=log)
    zeus = create_zeus_agent()
    task = make_task()

    result = submit_task(task, zeus, manager)

    assert result is task
    assert task.status is TaskStatus.AWAITING_APPROVAL
    assert [event.event_type for event in log.get_events()] == [
        TASK_CREATED,
        TASK_VALIDATED,
        "task_approval_requested",
    ]


def test_submit_task_uses_explicit_event_log() -> None:
    manager_log = EventLog()
    submit_log = EventLog()
    manager = ApprovalManager(event_log=manager_log)
    zeus = create_zeus_agent()
    task = make_task()

    submit_task(task, zeus, manager, submit_log)

    assert submit_log.get_events()[0].event_type == TASK_CREATED
    assert manager_log.get_events()[0].event_type == TASK_VALIDATED


def test_submit_task_rejects_assignment_mismatch() -> None:
    log = EventLog()
    manager = ApprovalManager(event_log=log)
    merchant = create_merchant_agent()
    task = make_task(assigned_agent="zeus")

    with pytest.raises(
        ValueError,
        match="task assigned_agent does not match agent",
    ):
        submit_task(task, merchant, manager, log)

    assert task.status is TaskStatus.PENDING
    assert log.get_events()[-1].event_type == TASK_REJECTED
    assert log.get_events()[-1].payload["reason"] == (
        "task assigned_agent does not match agent"
    )


def test_submit_task_rejects_unauthorized_type() -> None:
    log = EventLog()
    manager = ApprovalManager(event_log=log)
    zeus = create_zeus_agent()
    task = make_task(task_type="commerce")

    with pytest.raises(
        ValueError,
        match="agent is not authorized for this task type",
    ):
        submit_task(task, zeus, manager, log)

    assert task.status is TaskStatus.PENDING


@pytest.mark.parametrize("invalid_task", [None, "task-001", 1])
def test_submit_task_rejects_non_task(invalid_task: object) -> None:
    with pytest.raises(TypeError, match="task must be a Task"):
        submit_task(
            invalid_task,  # type: ignore[arg-type]
            create_zeus_agent(),
            ApprovalManager(),
        )


@pytest.mark.parametrize("invalid_agent", [None, "zeus", 1])
def test_submit_task_rejects_non_agent(invalid_agent: object) -> None:
    with pytest.raises(TypeError, match="agent must be an Agent"):
        submit_task(
            make_task(),
            invalid_agent,  # type: ignore[arg-type]
            ApprovalManager(),
        )


def test_submit_task_rejects_non_approval_manager() -> None:
    with pytest.raises(
        TypeError,
        match="approval_manager must be an ApprovalManager",
    ):
        submit_task(
            make_task(),
            create_zeus_agent(),
            object(),  # type: ignore[arg-type]
        )


def test_approval_manager_rejects_invalid_event_log() -> None:
    with pytest.raises(TypeError, match="event_log must be an EventLog or None"):
        ApprovalManager(event_log=object())  # type: ignore[arg-type]


def test_task_queue_rejects_invalid_event_log() -> None:
    with pytest.raises(TypeError, match="event_log must be an EventLog or None"):
        TaskQueue(event_log=object())  # type: ignore[arg-type]


def test_task_queue_logs_permission_rejection() -> None:
    log = EventLog()
    queue = TaskQueue(event_log=log)
    zeus = create_zeus_agent()
    task = make_task(task_type="commerce")
    task.transition(TaskStatus.VALIDATING)
    task.transition(TaskStatus.APPROVED)

    with pytest.raises(
        ValueError,
        match="agent is not authorized for this task type",
    ):
        queue.enqueue(task, zeus)

    assert log.get_events()[0].event_type == TASK_REJECTED
    assert log.get_events()[0].payload["task_id"] == "task-001"


def test_task_queue_logs_assignment_rejection() -> None:
    log = EventLog()
    queue = TaskQueue(event_log=log)
    merchant = create_merchant_agent()
    task = make_task()
    task.transition(TaskStatus.VALIDATING)
    task.transition(TaskStatus.APPROVED)

    with pytest.raises(
        ValueError,
        match="task assigned_agent does not match agent",
    ):
        queue.enqueue(task, merchant)

    assert log.get_events()[0].event_type == TASK_REJECTED
    assert log.get_events()[0].payload["agent_id"] == "merchant"


def test_auto_approve_logs_system_actor() -> None:
    log = EventLog()
    manager = ApprovalManager(
        auto_approve_task_types=frozenset({"development"}),
        event_log=log,
    )
    task = make_task()

    manager.request_approval(task)

    approved = log.get_events_by_type("task_approved")[0]
    assert approved.payload["actor"] == "system"
    assert approved.payload["reason"] == "approval not required"
    assert approved.payload["status"] == "approved"
