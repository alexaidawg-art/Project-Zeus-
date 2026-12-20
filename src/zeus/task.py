"""Task data model and enforced lifecycle for Project Zeus."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    """Supported states in the task execution lifecycle."""

    PENDING = "pending"
    VALIDATING = "validating"
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED = "approved"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"


# Each state explicitly defines its permitted next states.
_ALLOWED_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    TaskStatus.PENDING: frozenset({TaskStatus.VALIDATING}),
    TaskStatus.VALIDATING: frozenset(
        {
            TaskStatus.AWAITING_APPROVAL,
            TaskStatus.APPROVED,
            TaskStatus.REJECTED,
        }
    ),
    TaskStatus.AWAITING_APPROVAL: frozenset(
        {TaskStatus.APPROVED, TaskStatus.REJECTED}
    ),
    TaskStatus.APPROVED: frozenset({TaskStatus.RUNNING}),
    TaskStatus.RUNNING: frozenset(
        {TaskStatus.COMPLETED, TaskStatus.FAILED}
    ),
    TaskStatus.FAILED: frozenset({TaskStatus.PENDING}),
    TaskStatus.COMPLETED: frozenset(),
    TaskStatus.REJECTED: frozenset(),
}

_UNSET: Any = object()


def _validate_text(value: str, field_name: str) -> None:
    """Ensure a required text field contains non-whitespace text."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


@dataclass
class Task:
    """One independently tracked unit of work assigned to an agent."""

    task_id: str
    task_type: str
    description: str
    assigned_agent: str
    priority: int
    created_at: datetime = field(
        default_factory=lambda: datetime.now(UTC)
    )
    input_data: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str | None = None
    retry_count: int = 0
    _status: TaskStatus = field(
        init=False,
        default=TaskStatus.PENDING,
        repr=False,
    )

    def __init__(
        self,
        task_id: str,
        task_type: str,
        description: str,
        assigned_agent: str,
        priority: int,
        status: TaskStatus = TaskStatus.PENDING,
        created_at: datetime = _UNSET,
        input_data: dict[str, Any] = _UNSET,
        result: Any = None,
        error: str | None = None,
        retry_count: int = 0,
    ) -> None:
        """Create a pending task and validate its fields."""
        self.task_id = task_id
        self.task_type = task_type
        self.description = description
        self.assigned_agent = assigned_agent
        self.priority = priority
        self.created_at = (
            datetime.now(UTC) if created_at is _UNSET else created_at
        )
        self.input_data = {} if input_data is _UNSET else input_data
        self.result = result
        self.error = error
        self.retry_count = retry_count
        self._status = status
        self._validate()

    def _validate(self) -> None:
        """Validate task data and normalize its timestamp."""
        _validate_text(self.task_id, "task_id")
        _validate_text(self.task_type, "task_type")
        _validate_text(self.description, "description")
        _validate_text(self.assigned_agent, "assigned_agent")

        if isinstance(self.priority, bool) or not isinstance(
            self.priority, int
        ):
            raise TypeError("priority must be an integer")
        if self.priority < 0:
            raise ValueError("priority must be non-negative")

        if not isinstance(self._status, TaskStatus):
            raise TypeError("status must be a TaskStatus")
        if self._status is not TaskStatus.PENDING:
            raise ValueError("status must be TaskStatus.PENDING")

        if not isinstance(self.input_data, dict):
            raise TypeError("input_data must be a dictionary")

        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")

        if (
            self.created_at.tzinfo is None
            or self.created_at.utcoffset() is None
        ):
            raise ValueError("created_at must be timezone-aware")

        self.created_at = self.created_at.astimezone(UTC)

        if isinstance(self.retry_count, bool) or not isinstance(
            self.retry_count, int
        ):
            raise TypeError("retry_count must be an integer")
        if self.retry_count < 0:
            raise ValueError("retry_count must be non-negative")

        if self.error is not None and not isinstance(self.error, str):
            raise TypeError("error must be a string or None")

    @property
    def status(self) -> TaskStatus:
        """Return the current lifecycle state."""
        return self._status

    def transition(self, new_status: TaskStatus) -> None:
        """Move the task to an explicitly permitted lifecycle state."""
        if not isinstance(new_status, TaskStatus):
            raise TypeError("new_status must be a TaskStatus")

        allowed = _ALLOWED_TRANSITIONS[self._status]

        if new_status not in allowed:
            raise ValueError(
                f"Invalid task transition: "
                f"{self._status.value} -> {new_status.value}"
            )

        self._status = new_status
