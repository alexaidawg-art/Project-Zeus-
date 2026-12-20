"""End-to-end M02 flow with mock handlers and shared event logging."""

import pytest

from zeus.agent import create_merchant_agent, create_zeus_agent
from zeus.approval_manager import ApprovalDecision, ApprovalManager
from zeus.event_log import EventLog
from zeus.task import Task, TaskStatus
from zeus.task_events import (
    TASK_APPROVAL_REQUESTED,
    TASK_APPROVED,
    TASK_COMPLETED,
    TASK_CREATED,
    TASK_FAILED,
    TASK_REJECTED_BY_APPROVAL,
    TASK_STARTED,
    TASK_VALIDATED,
    submit_task,
)
from zeus.task_executor import TaskExecutor
from zeus.task_queue import TaskQueue


def echo_handler(task: Task) -> dict[str, object]:
    return {
        "task_id": task.task_id,
        "task_type": task.task_type,
        "agent": task.assigned_agent,
        "input": dict(task.input_data),
    }


def make_task(
    task_id: str,
    *,
    task_type: str,
    assigned_agent: str,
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
    )


def build_runtime(
    *,
    auto_approve_task_types: frozenset[str] = frozenset(),
    max_retries: int = 0,
) -> tuple[EventLog, ApprovalManager, TaskQueue, TaskExecutor]:
    event_log = EventLog()
    manager = ApprovalManager(
        auto_approve_task_types=auto_approve_task_types,
        event_log=event_log,
    )
    queue = TaskQueue(event_log=event_log)
    executor = TaskExecutor(
        max_retries=max_retries,
        approval_manager=manager,
        event_log=event_log,
    )
    executor.register_handler("development", echo_handler)
    executor.register_handler("system", echo_handler)
    executor.register_handler("commerce", echo_handler)
    return event_log, manager, queue, executor


def drain_queue(
    queue: TaskQueue,
    executor: TaskExecutor,
    agents: dict[str, object],
) -> list[Task]:
    executed: list[Task] = []
    while True:
        claimed = queue.claim_next()
        if claimed is None:
            return executed
        agent = agents[claimed.assigned_agent]
        executed.append(executor.execute(claimed, agent))  # type: ignore[arg-type]


def test_auto_approved_task_runs_end_to_end() -> None:
    zeus = create_zeus_agent()
    event_log, manager, queue, executor = build_runtime(
        auto_approve_task_types=frozenset({"development"}),
    )
    task = make_task(
        "task-auto",
        task_type="development",
        assigned_agent="zeus",
        input_data={"mode": "auto"},
    )

    submit_task(task, zeus, manager, event_log)
    assert task.status is TaskStatus.APPROVED
    assert manager.can_execute(task) is True
    queue.enqueue(task, zeus)

    executed = drain_queue(queue, executor, {"zeus": zeus})

    assert executed == [task]
    assert task.status is TaskStatus.COMPLETED
    assert task.result == {
        "task_id": "task-auto",
        "task_type": "development",
        "agent": "zeus",
        "input": {"mode": "auto"},
    }
    record = manager.get_decision("task-auto")
    assert record is not None
    assert record.decision is ApprovalDecision.APPROVED
    assert record.actor == ApprovalManager.SYSTEM_ACTOR
    assert [event.event_type for event in event_log.get_events()] == [
        TASK_CREATED,
        TASK_VALIDATED,
        TASK_APPROVED,
        TASK_STARTED,
        TASK_COMPLETED,
    ]


def test_explicitly_approved_task_runs_end_to_end() -> None:
    zeus = create_zeus_agent()
    event_log, manager, queue, executor = build_runtime()
    task = make_task(
        "task-explicit",
        task_type="system",
        assigned_agent="zeus",
        input_data={"mode": "explicit"},
    )

    submit_task(task, zeus, manager, event_log)
    assert task.status is TaskStatus.AWAITING_APPROVAL
    manager.approve(task, "operator", reason="reviewed")
    queue.enqueue(task, zeus)
    drain_queue(queue, executor, {"zeus": zeus})

    assert task.status is TaskStatus.COMPLETED
    assert task.result["input"] == {"mode": "explicit"}
    assert [event.event_type for event in event_log.get_events()] == [
        TASK_CREATED,
        TASK_VALIDATED,
        TASK_APPROVAL_REQUESTED,
        TASK_APPROVED,
        TASK_STARTED,
        TASK_COMPLETED,
    ]
    approved = event_log.get_events_by_type(TASK_APPROVED)[0]
    assert approved.payload["actor"] == "operator"
    assert approved.payload["reason"] == "reviewed"


def test_rejected_task_is_blocked_end_to_end() -> None:
    zeus = create_zeus_agent()
    event_log, manager, queue, executor = build_runtime()
    task = make_task(
        "task-denied",
        task_type="development",
        assigned_agent="zeus",
    )

    submit_task(task, zeus, manager, event_log)
    manager.reject(task, "operator", reason="unsafe")

    with pytest.raises(
        ValueError,
        match="only approved tasks may be enqueued",
    ):
        queue.enqueue(task, zeus)

    with pytest.raises(
        ValueError,
        match="task already executed: task-denied",
    ):
        executor.execute(task, zeus)

    assert task.status is TaskStatus.REJECTED
    assert task.result is None
    assert queue.pending_count == 0
    assert manager.can_execute(task) is False
    assert [event.event_type for event in event_log.get_events()] == [
        TASK_CREATED,
        TASK_VALIDATED,
        TASK_APPROVAL_REQUESTED,
        TASK_REJECTED_BY_APPROVAL,
        "task_rejected",
    ]


def test_retry_then_succeed_flow() -> None:
    zeus = create_zeus_agent()
    attempts = {"count": 0}

    def flaky(task: Task) -> dict[str, int]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient")
        return {"attempts": attempts["count"]}

    event_log = EventLog()
    manager = ApprovalManager(event_log=event_log)
    queue = TaskQueue(event_log=event_log)
    executor = TaskExecutor(
        max_retries=1,
        approval_manager=manager,
        event_log=event_log,
    )
    executor.register_handler("development", flaky)
    task = make_task(
        "task-retry",
        task_type="development",
        assigned_agent="zeus",
    )

    submit_task(task, zeus, manager, event_log)
    manager.approve(task, "operator")
    queue.enqueue(task, zeus)
    drain_queue(queue, executor, {"zeus": zeus})

    assert attempts["count"] == 2
    assert task.status is TaskStatus.COMPLETED
    assert task.retry_count == 1
    assert task.result == {"attempts": 2}
    assert [event.event_type for event in event_log.get_events()] == [
        TASK_CREATED,
        TASK_VALIDATED,
        TASK_APPROVAL_REQUESTED,
        TASK_APPROVED,
        TASK_STARTED,
        TASK_FAILED,
        TASK_STARTED,
        TASK_COMPLETED,
    ]


def test_priority_ordered_execution_across_zeus_and_merchant() -> None:
    zeus = create_zeus_agent()
    merchant = create_merchant_agent()
    event_log, manager, queue, executor = build_runtime(
        auto_approve_task_types=frozenset({"development", "commerce"}),
    )

    low = make_task(
        "task-low",
        task_type="development",
        assigned_agent="zeus",
        priority=1,
    )
    high = make_task(
        "task-high",
        task_type="commerce",
        assigned_agent="merchant",
        priority=9,
    )
    medium = make_task(
        "task-medium",
        task_type="system",
        assigned_agent="zeus",
        priority=5,
    )

    submit_task(low, zeus, manager, event_log)
    submit_task(high, merchant, manager, event_log)
    submit_task(medium, zeus, manager, event_log)
    manager.approve(medium, "operator", reason="system change")

    queue.enqueue(low, zeus)
    queue.enqueue(high, merchant)
    queue.enqueue(medium, zeus)

    executed = drain_queue(
        queue,
        executor,
        {"zeus": zeus, "merchant": merchant},
    )

    assert [task.task_id for task in executed] == [
        "task-high",
        "task-medium",
        "task-low",
    ]
    assert all(task.status is TaskStatus.COMPLETED for task in executed)
    assert high.result["agent"] == "merchant"
    assert medium.result["agent"] == "zeus"
    assert low.result["agent"] == "zeus"

    started_ids = [
        event.payload["task_id"]
        for event in event_log.get_events_by_type(TASK_STARTED)
    ]
    completed_ids = [
        event.payload["task_id"]
        for event in event_log.get_events_by_type(TASK_COMPLETED)
    ]
    assert started_ids == ["task-high", "task-medium", "task-low"]
    assert completed_ids == ["task-high", "task-medium", "task-low"]
