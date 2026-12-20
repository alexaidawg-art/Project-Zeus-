"""Approval gating and immutable decision records for Zeus tasks."""

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum

from zeus.task import Task, TaskStatus


class ApprovalDecision(str, Enum):
    """Supported approval outcomes for a task."""

    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass(frozen=True)
class ApprovalRecord:
    """An immutable record of one approval or rejection decision."""

    task_id: str
    decision: ApprovalDecision
    actor: str
    reason: str
    decided_at: datetime
    sequence: int


def _validate_text(value: str, field_name: str) -> None:
    """Ensure a required text field contains non-whitespace text."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


class ApprovalManager:
    """Evaluate approval policy and record authorization decisions.

    Tasks require explicit approval unless their ``task_type`` is listed in
    ``auto_approve_task_types``. Pending tasks enter ``VALIDATING`` before the
    policy is applied, matching the enforced ``Task`` lifecycle. Tasks that
    need approval move to ``AWAITING_APPROVAL``. Tasks that do not are
    auto-approved by the system policy.
    """

    SYSTEM_ACTOR = "system"

    def __init__(
        self,
        auto_approve_task_types: frozenset[str] = frozenset(),
    ) -> None:
        if not isinstance(auto_approve_task_types, frozenset):
            raise TypeError(
                "auto_approve_task_types must be a frozenset"
            )

        for task_type in auto_approve_task_types:
            if not isinstance(task_type, str) or not task_type.strip():
                raise ValueError(
                    "auto-approve task types must be non-empty strings"
                )

        self._auto_approve_task_types = auto_approve_task_types
        self._records: dict[str, ApprovalRecord] = {}
        self._awaiting: set[str] = set()
        self._sequence = 0

    def requires_approval(self, task: Task) -> bool:
        """Return whether a task needs an explicit approval decision."""
        self._require_task(task)
        return task.task_type not in self._auto_approve_task_types

    def request_approval(self, task: Task) -> Task:
        """Evaluate approval requirements and advance the task lifecycle.

        ``PENDING`` tasks first move to ``VALIDATING``. Tasks that require
        approval then move to ``AWAITING_APPROVAL``. Tasks that do not
        require approval move to ``APPROVED`` and receive a system record.
        """
        self._require_task(task)
        self._reject_existing_decision(task.task_id)

        if task.task_id in self._awaiting:
            raise ValueError(
                f"approval already requested: {task.task_id}"
            )

        if task.status is TaskStatus.PENDING:
            task.transition(TaskStatus.VALIDATING)

        if task.status is not TaskStatus.VALIDATING:
            raise ValueError(
                "task must be pending or validating to request approval"
            )

        if self.requires_approval(task):
            task.transition(TaskStatus.AWAITING_APPROVAL)
            self._awaiting.add(task.task_id)
            return task

        task.transition(TaskStatus.APPROVED)
        self._store_record(
            task.task_id,
            ApprovalDecision.APPROVED,
            self.SYSTEM_ACTOR,
            "approval not required",
        )
        return task

    def approve(
        self,
        task: Task,
        approver: str,
        reason: str = "",
    ) -> ApprovalRecord:
        """Approve a task that is awaiting an explicit decision."""
        return self._decide(
            task,
            approver,
            reason,
            ApprovalDecision.APPROVED,
            TaskStatus.APPROVED,
        )

    def reject(
        self,
        task: Task,
        approver: str,
        reason: str = "",
    ) -> ApprovalRecord:
        """Reject a task that is awaiting an explicit decision."""
        return self._decide(
            task,
            approver,
            reason,
            ApprovalDecision.REJECTED,
            TaskStatus.REJECTED,
        )

    def get_decision(self, task_id: str) -> ApprovalRecord | None:
        """Return the recorded decision for a task ID, if one exists."""
        _validate_text(task_id, "task_id")
        return self._records.get(task_id)

    def get_records(self) -> tuple[ApprovalRecord, ...]:
        """Return all recorded decisions in sequence order."""
        return tuple(
            sorted(
                self._records.values(),
                key=lambda record: record.sequence,
            )
        )

    def is_approved(self, task: Task) -> bool:
        """Return whether the task has an approved decision record."""
        self._require_task(task)
        record = self._records.get(task.task_id)
        return (
            record is not None
            and record.decision is ApprovalDecision.APPROVED
        )

    def can_execute(self, task: Task) -> bool:
        """Return whether the task is approved and eligible to run."""
        self._require_task(task)
        return (
            task.status is TaskStatus.APPROVED
            and self.is_approved(task)
        )

    def _decide(
        self,
        task: Task,
        approver: str,
        reason: str,
        decision: ApprovalDecision,
        new_status: TaskStatus,
    ) -> ApprovalRecord:
        self._require_task(task)
        if not isinstance(approver, str):
            raise TypeError("approver must be a string")
        if not approver.strip():
            raise ValueError("approver must be a non-empty string")
        if not isinstance(reason, str):
            raise TypeError("reason must be a string")

        self._reject_existing_decision(task.task_id)

        if task.status is not TaskStatus.AWAITING_APPROVAL:
            raise ValueError(
                "task must be awaiting approval for a decision"
            )

        task.transition(new_status)
        self._awaiting.discard(task.task_id)
        return self._store_record(
            task.task_id,
            decision,
            approver,
            reason,
        )

    def _store_record(
        self,
        task_id: str,
        decision: ApprovalDecision,
        actor: str,
        reason: str,
    ) -> ApprovalRecord:
        self._sequence += 1
        record = ApprovalRecord(
            task_id=task_id,
            decision=decision,
            actor=actor,
            reason=reason,
            decided_at=datetime.now(UTC),
            sequence=self._sequence,
        )
        self._records[task_id] = record
        return record

    def _reject_existing_decision(self, task_id: str) -> None:
        if task_id in self._records:
            raise ValueError(
                f"task already has an approval decision: {task_id}"
            )

    @staticmethod
    def _require_task(task: Task) -> None:
        if not isinstance(task, Task):
            raise TypeError("task must be a Task")
