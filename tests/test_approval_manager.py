"""Tests for Zeus approval gating and decision records."""

from datetime import UTC, datetime

import pytest

from zeus.agent import Agent
from zeus.approval_manager import (
    ApprovalDecision,
    ApprovalManager,
    ApprovalRecord,
)
from zeus.task import Task, TaskStatus
from zeus.task_queue import TaskQueue


@pytest.fixture
def manager() -> ApprovalManager:
    return ApprovalManager()


@pytest.fixture
def auto_manager() -> ApprovalManager:
    return ApprovalManager(
        auto_approve_task_types=frozenset({"development"}),
    )


@pytest.fixture
def zeus_agent() -> Agent:
    return Agent(
        agent_id="zeus",
        name="Zeus",
        allowed_task_types=frozenset({"development", "system"}),
    )


def make_task(
    task_id: str = "task-001",
    *,
    task_type: str = "development",
    assigned_agent: str = "zeus",
    priority: int = 1,
) -> Task:
    return Task(
        task_id=task_id,
        task_type=task_type,
        description="Run project tests",
        assigned_agent=assigned_agent,
        priority=priority,
    )


def test_requires_approval_by_default(manager: ApprovalManager) -> None:
    task = make_task()

    assert manager.requires_approval(task) is True


def test_requires_approval_false_for_auto_approved_type(
    auto_manager: ApprovalManager,
) -> None:
    task = make_task(task_type="development")

    assert auto_manager.requires_approval(task) is False


def test_requires_approval_true_for_unlisted_type(
    auto_manager: ApprovalManager,
) -> None:
    task = make_task(task_type="system")

    assert auto_manager.requires_approval(task) is True


def test_request_approval_moves_pending_task_to_awaiting(
    manager: ApprovalManager,
) -> None:
    task = make_task()

    result = manager.request_approval(task)

    assert result is task
    assert task.status is TaskStatus.AWAITING_APPROVAL
    assert manager.get_decision(task.task_id) is None
    assert manager.is_approved(task) is False
    assert manager.can_execute(task) is False


def test_request_approval_accepts_validating_task(
    manager: ApprovalManager,
) -> None:
    task = make_task()
    task.transition(TaskStatus.VALIDATING)

    manager.request_approval(task)

    assert task.status is TaskStatus.AWAITING_APPROVAL


def test_request_approval_auto_approves_when_not_required(
    auto_manager: ApprovalManager,
) -> None:
    task = make_task()

    auto_manager.request_approval(task)
    record = auto_manager.get_decision(task.task_id)

    assert task.status is TaskStatus.APPROVED
    assert record is not None
    assert record.decision is ApprovalDecision.APPROVED
    assert record.actor == ApprovalManager.SYSTEM_ACTOR
    assert record.reason == "approval not required"
    assert auto_manager.is_approved(task) is True
    assert auto_manager.can_execute(task) is True


def test_approve_records_decision_and_unlocks_execution(
    manager: ApprovalManager,
) -> None:
    task = make_task()
    manager.request_approval(task)

    record = manager.approve(
        task,
        "operator",
        reason="safe to run",
    )

    assert task.status is TaskStatus.APPROVED
    assert record.task_id == "task-001"
    assert record.decision is ApprovalDecision.APPROVED
    assert record.actor == "operator"
    assert record.reason == "safe to run"
    assert record.sequence == 1
    assert record.decided_at.tzinfo is not None
    assert record.decided_at.utcoffset() == UTC.utcoffset(
        record.decided_at
    )
    assert manager.get_decision("task-001") is record
    assert manager.is_approved(task) is True
    assert manager.can_execute(task) is True


def test_reject_records_decision_and_blocks_execution(
    manager: ApprovalManager,
) -> None:
    task = make_task()
    manager.request_approval(task)

    record = manager.reject(
        task,
        "operator",
        reason="not authorized",
    )

    assert task.status is TaskStatus.REJECTED
    assert record.decision is ApprovalDecision.REJECTED
    assert record.actor == "operator"
    assert record.reason == "not authorized"
    assert manager.is_approved(task) is False
    assert manager.can_execute(task) is False


def test_approve_and_reject_accept_default_reason(
    manager: ApprovalManager,
) -> None:
    approved = make_task("task-approve")
    rejected = make_task("task-reject")
    manager.request_approval(approved)
    manager.request_approval(rejected)

    approve_record = manager.approve(approved, "operator")
    reject_record = manager.reject(rejected, "operator")

    assert approve_record.reason == ""
    assert reject_record.reason == ""
    assert [record.sequence for record in manager.get_records()] == [1, 2]


def test_approval_record_is_immutable(
    manager: ApprovalManager,
) -> None:
    task = make_task()
    manager.request_approval(task)
    record = manager.approve(task, "operator")

    with pytest.raises(AttributeError):
        record.actor = "other"


@pytest.mark.parametrize("invalid_task", [None, "task-001", object(), 1])
def test_manager_rejects_non_task(
    manager: ApprovalManager,
    invalid_task: object,
) -> None:
    with pytest.raises(TypeError, match="task must be a Task"):
        manager.requires_approval(invalid_task)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="task must be a Task"):
        manager.request_approval(invalid_task)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="task must be a Task"):
        manager.approve(invalid_task, "operator")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="task must be a Task"):
        manager.reject(invalid_task, "operator")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="task must be a Task"):
        manager.is_approved(invalid_task)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="task must be a Task"):
        manager.can_execute(invalid_task)  # type: ignore[arg-type]


@pytest.mark.parametrize("approver", ["", " "])
def test_decision_rejects_empty_approver(
    manager: ApprovalManager,
    approver: str,
) -> None:
    task = make_task()
    manager.request_approval(task)

    with pytest.raises(ValueError, match="approver must be a non-empty string"):
        manager.approve(task, approver)
    with pytest.raises(ValueError, match="approver must be a non-empty string"):
        manager.reject(task, approver)

    assert task.status is TaskStatus.AWAITING_APPROVAL


@pytest.mark.parametrize("approver", [None, 1, object()])
def test_decision_rejects_non_string_approver(
    manager: ApprovalManager,
    approver: object,
) -> None:
    task = make_task()
    manager.request_approval(task)

    with pytest.raises(TypeError, match="approver must be a string"):
        manager.approve(task, approver)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="approver must be a string"):
        manager.reject(task, approver)  # type: ignore[arg-type]


@pytest.mark.parametrize("reason", [None, 1, object()])
def test_decision_rejects_non_string_reason(
    manager: ApprovalManager,
    reason: object,
) -> None:
    task = make_task()
    manager.request_approval(task)

    with pytest.raises(TypeError, match="reason must be a string"):
        manager.approve(task, "operator", reason=reason)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="reason must be a string"):
        manager.reject(task, "operator", reason=reason)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "prepare",
    [
        lambda task: None,
        lambda task: task.transition(TaskStatus.VALIDATING),
        lambda task: (
            task.transition(TaskStatus.VALIDATING),
            task.transition(TaskStatus.APPROVED),
        ),
        lambda task: (
            task.transition(TaskStatus.VALIDATING),
            task.transition(TaskStatus.REJECTED),
        ),
        lambda task: (
            task.transition(TaskStatus.VALIDATING),
            task.transition(TaskStatus.APPROVED),
            task.transition(TaskStatus.RUNNING),
        ),
    ],
)
def test_decision_requires_awaiting_approval_status(
    manager: ApprovalManager,
    prepare: object,
) -> None:
    task = make_task()
    prepare(task)  # type: ignore[operator]

    with pytest.raises(
        ValueError,
        match="task must be awaiting approval for a decision",
    ):
        manager.approve(task, "operator")
    with pytest.raises(
        ValueError,
        match="task must be awaiting approval for a decision",
    ):
        manager.reject(task, "operator")


def test_cannot_approve_rejected_task(
    manager: ApprovalManager,
) -> None:
    task = make_task()
    manager.request_approval(task)
    manager.reject(task, "operator", reason="no")

    with pytest.raises(
        ValueError,
        match="task already has an approval decision: task-001",
    ):
        manager.approve(task, "operator")

    assert task.status is TaskStatus.REJECTED


def test_cannot_redecide_approved_task(
    manager: ApprovalManager,
) -> None:
    task = make_task()
    manager.request_approval(task)
    manager.approve(task, "operator")

    with pytest.raises(
        ValueError,
        match="task already has an approval decision: task-001",
    ):
        manager.approve(task, "reviewer")
    with pytest.raises(
        ValueError,
        match="task already has an approval decision: task-001",
    ):
        manager.reject(task, "reviewer")


def test_cannot_request_approval_twice(
    manager: ApprovalManager,
) -> None:
    task = make_task()
    manager.request_approval(task)

    with pytest.raises(
        ValueError,
        match="approval already requested: task-001",
    ):
        manager.request_approval(task)


def test_cannot_request_approval_after_decision(
    manager: ApprovalManager,
) -> None:
    task = make_task()
    manager.request_approval(task)
    manager.approve(task, "operator")

    with pytest.raises(
        ValueError,
        match="task already has an approval decision: task-001",
    ):
        manager.request_approval(task)


@pytest.mark.parametrize(
    "prepare",
    [
        lambda task: (
            task.transition(TaskStatus.VALIDATING),
            task.transition(TaskStatus.AWAITING_APPROVAL),
        ),
        lambda task: (
            task.transition(TaskStatus.VALIDATING),
            task.transition(TaskStatus.APPROVED),
        ),
        lambda task: (
            task.transition(TaskStatus.VALIDATING),
            task.transition(TaskStatus.REJECTED),
        ),
    ],
)
def test_request_approval_rejects_invalid_starting_status(
    manager: ApprovalManager,
    prepare: object,
) -> None:
    task = make_task()
    prepare(task)  # type: ignore[operator]

    with pytest.raises(
        ValueError,
        match="task must be pending or validating to request approval",
    ):
        manager.request_approval(task)


def test_get_decision_returns_none_when_missing(
    manager: ApprovalManager,
) -> None:
    assert manager.get_decision("missing") is None
    assert manager.get_records() == ()


@pytest.mark.parametrize("task_id", ["", " "])
def test_get_decision_rejects_empty_task_id(
    manager: ApprovalManager,
    task_id: str,
) -> None:
    with pytest.raises(ValueError, match="task_id must be a non-empty string"):
        manager.get_decision(task_id)


def test_get_decision_rejects_non_string_task_id(
    manager: ApprovalManager,
) -> None:
    with pytest.raises(ValueError, match="task_id must be a non-empty string"):
        manager.get_decision(1)  # type: ignore[arg-type]


def test_can_execute_false_after_task_leaves_approved(
    manager: ApprovalManager,
) -> None:
    task = make_task()
    manager.request_approval(task)
    manager.approve(task, "operator")
    task.transition(TaskStatus.RUNNING)

    assert manager.is_approved(task) is True
    assert manager.can_execute(task) is False


def test_status_approved_without_record_cannot_execute(
    manager: ApprovalManager,
) -> None:
    task = make_task()
    task.transition(TaskStatus.VALIDATING)
    task.transition(TaskStatus.APPROVED)

    assert manager.is_approved(task) is False
    assert manager.can_execute(task) is False


def test_manager_rejects_invalid_auto_approve_types() -> None:
    with pytest.raises(
        TypeError,
        match="auto_approve_task_types must be a frozenset",
    ):
        ApprovalManager(auto_approve_task_types={"development"})  # type: ignore[arg-type]


@pytest.mark.parametrize("task_type", ["", " "])
def test_manager_rejects_empty_auto_approve_type(task_type: str) -> None:
    with pytest.raises(
        ValueError,
        match="auto-approve task types must be non-empty strings",
    ):
        ApprovalManager(auto_approve_task_types=frozenset({task_type}))


def test_manager_rejects_non_string_auto_approve_type() -> None:
    with pytest.raises(
        ValueError,
        match="auto-approve task types must be non-empty strings",
    ):
        ApprovalManager(
            auto_approve_task_types=frozenset({1}),  # type: ignore[arg-type]
        )


def test_approved_task_enters_queue_and_claims_cleanly(
    manager: ApprovalManager,
    zeus_agent: Agent,
) -> None:
    queue = TaskQueue()
    task = make_task()
    manager.request_approval(task)
    manager.approve(task, "operator", reason="ready")

    assert manager.can_execute(task) is True
    queue.enqueue(task, zeus_agent)
    claimed = queue.claim_next()

    assert claimed is task
    assert queue.is_claimed("task-001") is True


def test_auto_approved_task_enters_queue_and_claims_cleanly(
    auto_manager: ApprovalManager,
    zeus_agent: Agent,
) -> None:
    queue = TaskQueue()
    task = make_task()
    auto_manager.request_approval(task)

    queue.enqueue(task, zeus_agent)

    assert queue.claim_next() is task


def test_rejected_task_is_blocked_by_queue(
    manager: ApprovalManager,
    zeus_agent: Agent,
) -> None:
    queue = TaskQueue()
    task = make_task()
    manager.request_approval(task)
    manager.reject(task, "operator", reason="denied")

    with pytest.raises(
        ValueError,
        match="only approved tasks may be enqueued",
    ):
        queue.enqueue(task, zeus_agent)

    assert queue.pending_count == 0
    assert manager.can_execute(task) is False


def test_awaiting_task_is_blocked_by_queue(
    manager: ApprovalManager,
    zeus_agent: Agent,
) -> None:
    queue = TaskQueue()
    task = make_task()
    manager.request_approval(task)

    with pytest.raises(
        ValueError,
        match="only approved tasks may be enqueued",
    ):
        queue.enqueue(task, zeus_agent)


def test_approval_record_fields_are_stable(
    manager: ApprovalManager,
) -> None:
    task = make_task()
    manager.request_approval(task)
    before = datetime.now(UTC)
    record = manager.approve(task, "operator", reason="ok")
    after = datetime.now(UTC)

    assert isinstance(record, ApprovalRecord)
    assert before <= record.decided_at <= after
    assert manager.get_records() == (record,)
