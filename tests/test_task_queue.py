"""Tests for the deterministic Zeus task queue."""

import heapq
from datetime import UTC, datetime

import pytest

from zeus.agent import Agent
from zeus.task import Task, TaskStatus
from zeus.task_queue import TaskQueue


@pytest.fixture
def zeus_agent() -> Agent:
    return Agent(
        agent_id="zeus",
        name="Zeus",
        allowed_task_types=frozenset({"development", "system"}),
    )


@pytest.fixture
def merchant_agent() -> Agent:
    return Agent(
        agent_id="merchant",
        name="Merchant",
        allowed_task_types=frozenset({"commerce"}),
    )


def make_task(
    task_id: str = "task-001",
    *,
    task_type: str = "development",
    assigned_agent: str = "zeus",
    priority: int = 1,
    created_at: datetime | None = None,
) -> Task:
    values: dict[str, object] = {
        "task_id": task_id,
        "task_type": task_type,
        "description": "Run project tests",
        "assigned_agent": assigned_agent,
        "priority": priority,
    }
    if created_at is not None:
        values["created_at"] = created_at
    return Task(**values)


def approve(task: Task) -> Task:
    task.transition(TaskStatus.VALIDATING)
    task.transition(TaskStatus.APPROVED)
    return task


def advance_to(task: Task, status: TaskStatus) -> Task:
    """Move a pending task to ``status`` through legal transitions."""
    if status is TaskStatus.PENDING:
        return task

    task.transition(TaskStatus.VALIDATING)
    if status is TaskStatus.VALIDATING:
        return task
    if status is TaskStatus.AWAITING_APPROVAL:
        task.transition(TaskStatus.AWAITING_APPROVAL)
        return task
    if status is TaskStatus.REJECTED:
        task.transition(TaskStatus.REJECTED)
        return task

    task.transition(TaskStatus.APPROVED)
    if status is TaskStatus.APPROVED:
        return task

    task.transition(TaskStatus.RUNNING)
    if status is TaskStatus.RUNNING:
        return task

    task.transition(status)
    return task


def make_approved_task(
    task_id: str = "task-001",
    *,
    task_type: str = "development",
    assigned_agent: str = "zeus",
    priority: int = 1,
    created_at: datetime | None = None,
) -> Task:
    return approve(
        make_task(
            task_id,
            task_type=task_type,
            assigned_agent=assigned_agent,
            priority=priority,
            created_at=created_at,
        )
    )


def test_enqueue_and_claim_approved_task(zeus_agent: Agent) -> None:
    queue = TaskQueue()
    task = make_approved_task()

    queue.enqueue(task, zeus_agent)

    assert queue.pending_count == 1
    assert len(queue) == 1
    assert queue.is_claimed("task-001") is False
    claimed = queue.claim_next()

    assert claimed is task
    assert queue.is_claimed("task-001") is True
    assert queue.pending_count == 0
    assert len(queue) == 0
    assert queue.claim_next() is None


def test_claim_orders_by_priority_then_enqueue_sequence(
    zeus_agent: Agent,
) -> None:
    queue = TaskQueue()
    timestamp = datetime(2026, 11, 24, tzinfo=UTC)
    low = make_approved_task("task-low", priority=1, created_at=timestamp)
    high_later = make_approved_task(
        "task-high-later",
        priority=5,
        created_at=timestamp,
    )
    high_first = make_approved_task(
        "task-high-first",
        priority=5,
        created_at=timestamp,
    )
    medium = make_approved_task("task-medium", priority=3, created_at=timestamp)

    queue.enqueue(low, zeus_agent)
    queue.enqueue(high_later, zeus_agent)
    queue.enqueue(high_first, zeus_agent)
    queue.enqueue(medium, zeus_agent)

    claimed_ids = [
        queue.claim_next().task_id,
        queue.claim_next().task_id,
        queue.claim_next().task_id,
        queue.claim_next().task_id,
    ]

    assert claimed_ids == [
        "task-high-later",
        "task-high-first",
        "task-medium",
        "task-low",
    ]
    assert queue.claim_next() is None


def test_equal_priority_and_sequence_breaks_ties_by_task_id(
    zeus_agent: Agent,
) -> None:
    queue = TaskQueue()
    later_id = make_approved_task("task-b", priority=2)
    earlier_id = make_approved_task("task-a", priority=2)

    queue.enqueue(later_id, zeus_agent)
    queue.enqueue(earlier_id, zeus_agent)

    # Sequence preserves enqueue order even when task_id would sort first.
    assert queue.claim_next() is later_id
    assert queue.claim_next() is earlier_id


def test_heap_tie_break_uses_task_id_when_priority_and_sequence_match(
    zeus_agent: Agent,
) -> None:
    queue = TaskQueue()
    first = make_approved_task("task-b", priority=4)
    second = make_approved_task("task-a", priority=4)

    queue.enqueue(first, zeus_agent)
    queue.enqueue(second, zeus_agent)
    # Force an identical sequence so task_id becomes the remaining key.
    queue._pending = [
        (-4, 1, "task-b"),
        (-4, 1, "task-a"),
    ]
    heapq.heapify(queue._pending)

    assert queue.claim_next() is second
    assert queue.claim_next() is first


def test_duplicate_task_id_is_rejected(zeus_agent: Agent) -> None:
    queue = TaskQueue()
    queue.enqueue(make_approved_task("task-001"), zeus_agent)

    with pytest.raises(ValueError, match="duplicate task ID: task-001"):
        queue.enqueue(make_approved_task("task-001"), zeus_agent)


def test_duplicate_task_id_is_rejected_after_claim(zeus_agent: Agent) -> None:
    queue = TaskQueue()
    queue.enqueue(make_approved_task("task-001"), zeus_agent)
    queue.claim_next()

    with pytest.raises(ValueError, match="duplicate task ID: task-001"):
        queue.enqueue(make_approved_task("task-001"), zeus_agent)


@pytest.mark.parametrize(
    "status",
    [
        TaskStatus.PENDING,
        TaskStatus.VALIDATING,
        TaskStatus.AWAITING_APPROVAL,
        TaskStatus.REJECTED,
        TaskStatus.RUNNING,
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
    ],
)
def test_enqueue_rejects_non_approved_status(
    zeus_agent: Agent,
    status: TaskStatus,
) -> None:
    queue = TaskQueue()
    task = advance_to(make_task(), status)

    with pytest.raises(ValueError, match="only approved tasks may be enqueued"):
        queue.enqueue(task, zeus_agent)

    assert queue.pending_count == 0


def test_enqueue_rejects_mismatched_assigned_agent(
    zeus_agent: Agent,
    merchant_agent: Agent,
) -> None:
    queue = TaskQueue()
    task = make_approved_task(assigned_agent="zeus")

    with pytest.raises(
        ValueError,
        match="task assigned_agent does not match agent",
    ):
        queue.enqueue(task, merchant_agent)


def test_enqueue_rejects_unauthorized_task_type(zeus_agent: Agent) -> None:
    queue = TaskQueue()
    task = make_approved_task(task_type="commerce")

    with pytest.raises(
        ValueError,
        match="agent is not authorized for this task type",
    ):
        queue.enqueue(task, zeus_agent)


@pytest.mark.parametrize("invalid_task", [None, "task-001", object(), 1])
def test_enqueue_rejects_non_task(
    zeus_agent: Agent,
    invalid_task: object,
) -> None:
    queue = TaskQueue()

    with pytest.raises(TypeError, match="task must be a Task"):
        queue.enqueue(invalid_task, zeus_agent)  # type: ignore[arg-type]


@pytest.mark.parametrize("invalid_agent", [None, "zeus", object(), 1])
def test_enqueue_rejects_non_agent(invalid_agent: object) -> None:
    queue = TaskQueue()
    task = make_approved_task()

    with pytest.raises(TypeError, match="agent must be an Agent"):
        queue.enqueue(task, invalid_agent)  # type: ignore[arg-type]


def test_claim_skips_task_whose_status_left_approved(
    zeus_agent: Agent,
) -> None:
    queue = TaskQueue()
    stale = make_approved_task("task-stale", priority=9)
    eligible = make_approved_task("task-ready", priority=1)

    queue.enqueue(stale, zeus_agent)
    queue.enqueue(eligible, zeus_agent)
    stale.transition(TaskStatus.RUNNING)

    claimed = queue.claim_next()

    assert claimed is eligible
    assert queue.is_claimed("task-stale") is False
    assert queue.claim_next() is None


def test_claim_skips_task_whose_assigned_agent_changed(
    zeus_agent: Agent,
) -> None:
    queue = TaskQueue()
    reassigned = make_approved_task("task-moved", priority=9)
    eligible = make_approved_task("task-ready", priority=1)

    queue.enqueue(reassigned, zeus_agent)
    queue.enqueue(eligible, zeus_agent)
    reassigned.assigned_agent = "merchant"

    claimed = queue.claim_next()

    assert claimed is eligible
    assert queue.is_claimed("task-moved") is False
    assert queue.claim_next() is None


def test_claim_skips_task_whose_type_is_no_longer_authorized(
    zeus_agent: Agent,
) -> None:
    queue = TaskQueue()
    unauthorized = make_approved_task("task-commerce", priority=9)
    eligible = make_approved_task("task-ready", priority=1)

    queue.enqueue(unauthorized, zeus_agent)
    queue.enqueue(eligible, zeus_agent)
    unauthorized.task_type = "commerce"

    claimed = queue.claim_next()

    assert claimed is eligible
    assert queue.is_claimed("task-commerce") is False
    assert queue.claim_next() is None


def test_claim_skips_already_claimed_heap_entries(
    zeus_agent: Agent,
) -> None:
    queue = TaskQueue()
    first = make_approved_task("task-001", priority=2)
    second = make_approved_task("task-002", priority=1)

    queue.enqueue(first, zeus_agent)
    queue.enqueue(second, zeus_agent)
    assert queue.claim_next() is first

    queue._pending.append((-2, 1, "task-001"))

    assert queue.claim_next() is second
    assert queue.claim_next() is None


def test_empty_queue_returns_none() -> None:
    queue = TaskQueue()

    assert queue.claim_next() is None
    assert queue.pending_count == 0
    assert len(queue) == 0


def test_get_task_returns_tracked_task(zeus_agent: Agent) -> None:
    queue = TaskQueue()
    task = make_approved_task()
    queue.enqueue(task, zeus_agent)

    assert queue.get_task("task-001") is task

    queue.claim_next()

    assert queue.get_task("task-001") is task


def test_get_task_raises_for_unknown_id() -> None:
    queue = TaskQueue()

    with pytest.raises(KeyError, match="unknown task ID: missing"):
        queue.get_task("missing")


def test_is_claimed_raises_for_unknown_id() -> None:
    queue = TaskQueue()

    with pytest.raises(KeyError, match="unknown task ID: missing"):
        queue.is_claimed("missing")
