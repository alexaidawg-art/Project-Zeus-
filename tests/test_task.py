from datetime import UTC, datetime

import pytest

from zeus.task import Task, TaskStatus


def make_task() -> Task:
    return Task(
        task_id="task-001",
        task_type="development",
        description="Run project tests",
        assigned_agent="Zeus",
        priority=1,
    )


def test_task_creation_defaults() -> None:
    task = make_task()

    assert task.task_id == "task-001"
    assert task.status is TaskStatus.PENDING
    assert task.priority == 1
    assert task.input_data == {}
    assert task.result is None
    assert task.error is None
    assert task.retry_count == 0
    assert task.created_at.tzinfo is not None


def test_task_accepts_explicit_timestamp() -> None:
    timestamp = datetime(2026, 11, 24, tzinfo=UTC)

    task = Task(
        task_id="task-002",
        task_type="research",
        description="Inspect documentation",
        assigned_agent="Zeus",
        priority=2,
        created_at=timestamp,
    )

    assert task.created_at == timestamp


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task_id", ""),
        ("task_type", " "),
        ("description", ""),
        ("assigned_agent", " "),
    ],
)
def test_task_rejects_empty_required_text(
    field: str,
    value: str,
) -> None:
    values = {
        "task_id": "task-001",
        "task_type": "development",
        "description": "Run tests",
        "assigned_agent": "Zeus",
        "priority": 1,
    }
    values[field] = value

    with pytest.raises(ValueError):
        Task(**values)


@pytest.mark.parametrize("priority", [-1, 1.5, True])
def test_task_rejects_invalid_priority(priority: int) -> None:
    with pytest.raises((TypeError, ValueError)):
        Task(
            task_id="task-001",
            task_type="development",
            description="Run tests",
            assigned_agent="Zeus",
            priority=priority,
        )


def test_task_rejects_negative_retry_count() -> None:
    with pytest.raises(ValueError):
        Task(
            task_id="task-001",
            task_type="development",
            description="Run tests",
            assigned_agent="Zeus",
            priority=1,
            retry_count=-1,
        )


def test_task_rejects_naive_timestamp() -> None:
    with pytest.raises(ValueError):
        Task(
            task_id="task-001",
            task_type="development",
            description="Run tests",
            assigned_agent="Zeus",
            priority=1,
            created_at=datetime(2026, 11, 24),
        )


def test_valid_task_transitions() -> None:
    task = make_task()

    task.transition(TaskStatus.VALIDATING)
    task.transition(TaskStatus.APPROVED)
    task.transition(TaskStatus.RUNNING)
    task.transition(TaskStatus.COMPLETED)

    assert task.status is TaskStatus.COMPLETED


def test_task_can_wait_for_approval() -> None:
    task = make_task()

    task.transition(TaskStatus.VALIDATING)
    task.transition(TaskStatus.AWAITING_APPROVAL)
    task.transition(TaskStatus.APPROVED)

    assert task.status is TaskStatus.APPROVED


def test_task_can_be_rejected() -> None:
    task = make_task()

    task.transition(TaskStatus.VALIDATING)
    task.transition(TaskStatus.REJECTED)

    assert task.status is TaskStatus.REJECTED


def test_invalid_transition_is_rejected() -> None:
    task = make_task()

    with pytest.raises(ValueError):
        task.transition(TaskStatus.RUNNING)


def test_completed_task_cannot_transition_again() -> None:
    task = make_task()

    task.transition(TaskStatus.VALIDATING)
    task.transition(TaskStatus.APPROVED)
    task.transition(TaskStatus.RUNNING)
    task.transition(TaskStatus.COMPLETED)

    with pytest.raises(ValueError):
        task.transition(TaskStatus.RUNNING)


def test_running_task_can_fail() -> None:
    task = make_task()

    task.transition(TaskStatus.VALIDATING)
    task.transition(TaskStatus.APPROVED)
    task.transition(TaskStatus.RUNNING)
    task.transition(TaskStatus.FAILED)

    assert task.status is TaskStatus.FAILED


def test_task_rejects_invalid_status() -> None:
    with pytest.raises(TypeError):
        Task(
            task_id="task-001",
            task_type="development",
            description="Run tests",
            assigned_agent="Zeus",
            priority=1,
            status="pending",
        )


def test_task_rejects_invalid_input_data() -> None:
    with pytest.raises(TypeError):
        Task(
            task_id="task-001",
            task_type="development",
            description="Run tests",
            assigned_agent="Zeus",
            priority=1,
            input_data=[],
        )


def test_task_rejects_non_datetime_timestamp() -> None:
    with pytest.raises(TypeError):
        Task(
            task_id="task-001",
            task_type="development",
            description="Run tests",
            assigned_agent="Zeus",
            priority=1,
            created_at="2026-11-24",
        )


def test_task_rejects_invalid_retry_count_type() -> None:
    with pytest.raises(TypeError):
        Task(
            task_id="task-001",
            task_type="development",
            description="Run tests",
            assigned_agent="Zeus",
            priority=1,
            retry_count=1.5,
        )


def test_task_rejects_invalid_error_type() -> None:
    with pytest.raises(TypeError):
        Task(
            task_id="task-001",
            task_type="development",
            description="Run tests",
            assigned_agent="Zeus",
            priority=1,
            error=123,
        )


def test_task_rejects_invalid_transition_type() -> None:
    task = make_task()

    with pytest.raises(TypeError):
        task.transition("running")


def test_task_accepts_explicit_pending_status() -> None:
    task = Task(
        task_id="task-001",
        task_type="development",
        description="Run tests",
        assigned_agent="Zeus",
        priority=1,
        status=TaskStatus.PENDING,
    )

    assert task.status is TaskStatus.PENDING


@pytest.mark.parametrize(
    "status",
    [
        TaskStatus.VALIDATING,
        TaskStatus.AWAITING_APPROVAL,
        TaskStatus.APPROVED,
        TaskStatus.RUNNING,
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.REJECTED,
    ],
)
def test_task_rejects_non_pending_initial_status(
    status: TaskStatus,
) -> None:
    with pytest.raises(ValueError, match="status must be TaskStatus.PENDING"):
        Task(
            task_id="task-001",
            task_type="development",
            description="Run tests",
            assigned_agent="Zeus",
            priority=1,
            status=status,
        )


def test_task_status_cannot_be_mutated_directly() -> None:
    task = make_task()

    with pytest.raises(AttributeError):
        task.status = TaskStatus.APPROVED

    assert task.status is TaskStatus.PENDING

    task.transition(TaskStatus.VALIDATING)
    assert task.status is TaskStatus.VALIDATING
