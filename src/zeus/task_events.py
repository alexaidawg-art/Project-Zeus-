"""M02 task lifecycle event types and deterministic submission helper."""

from typing import TYPE_CHECKING, Any

from zeus.agent import Agent
from zeus.event_log import EventLog
from zeus.task import Task

if TYPE_CHECKING:
    from zeus.approval_manager import ApprovalManager

TASK_CREATED = "task_created"
TASK_VALIDATED = "task_validated"
TASK_REJECTED = "task_rejected"
TASK_APPROVAL_REQUESTED = "task_approval_requested"
TASK_APPROVED = "task_approved"
TASK_REJECTED_BY_APPROVAL = "task_rejected_by_approval"
TASK_STARTED = "task_started"
TASK_COMPLETED = "task_completed"
TASK_FAILED = "task_failed"

TASK_LIFECYCLE_EVENT_TYPES: tuple[str, ...] = (
    TASK_CREATED,
    TASK_VALIDATED,
    TASK_REJECTED,
    TASK_APPROVAL_REQUESTED,
    TASK_APPROVED,
    TASK_REJECTED_BY_APPROVAL,
    TASK_STARTED,
    TASK_COMPLETED,
    TASK_FAILED,
)


def require_event_log(event_log: EventLog | None) -> EventLog | None:
    """Return ``event_log`` after rejecting values that are not EventLog."""
    if event_log is not None and not isinstance(event_log, EventLog):
        raise TypeError("event_log must be an EventLog or None")
    return event_log


def task_event_payload(
    task: Task,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic payload with task and agent identifiers."""
    payload: dict[str, Any] = {
        "task_id": task.task_id,
        "task_type": task.task_type,
        "assigned_agent": task.assigned_agent,
        "status": task.status.value,
        "priority": task.priority,
        "retry_count": task.retry_count,
    }
    if extra:
        payload.update(extra)
    return payload


def record_task_event(
    event_log: EventLog | None,
    event_type: str,
    task: Task,
    extra: dict[str, Any] | None = None,
) -> None:
    """Record a lifecycle event when an EventLog is attached."""
    if event_log is None:
        return
    event_log.record(event_type, task_event_payload(task, extra))


def submit_task(
    task: Task,
    agent: Agent,
    approval_manager: "ApprovalManager",
    event_log: EventLog | None = None,
) -> Task:
    """Submit a task, check agent permissions, and request approval.

    Logs ``task_created`` when an event log is available. Permission or
    assignment failures log ``task_rejected`` and raise ``ValueError``
    without advancing the task lifecycle. ``ApprovalManager`` records
    ``task_validated`` and the approval events.
    """
    from zeus.approval_manager import ApprovalManager

    if not isinstance(task, Task):
        raise TypeError("task must be a Task")
    if not isinstance(agent, Agent):
        raise TypeError("agent must be an Agent")
    if not isinstance(approval_manager, ApprovalManager):
        raise TypeError("approval_manager must be an ApprovalManager")

    log = require_event_log(
        event_log if event_log is not None else approval_manager.event_log
    )

    record_task_event(log, TASK_CREATED, task)

    if task.assigned_agent != agent.agent_id:
        record_task_event(
            log,
            TASK_REJECTED,
            task,
            {
                "agent_id": agent.agent_id,
                "reason": "task assigned_agent does not match agent",
            },
        )
        raise ValueError("task assigned_agent does not match agent")

    if not agent.can_handle(task.task_type):
        record_task_event(
            log,
            TASK_REJECTED,
            task,
            {
                "agent_id": agent.agent_id,
                "reason": "agent is not authorized for this task type",
            },
        )
        raise ValueError("agent is not authorized for this task type")

    return approval_manager.request_approval(task)
