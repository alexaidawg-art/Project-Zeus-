"""Deterministic execution of approved Zeus tasks through registered handlers."""

import math
import time
from collections.abc import Callable
from typing import Any, NoReturn

from zeus.agent import Agent
from zeus.approval_manager import ApprovalManager
from zeus.event_log import EventLog
from zeus.task import Task, TaskStatus
from zeus.task_events import (
    TASK_COMPLETED,
    TASK_FAILED,
    TASK_REJECTED,
    TASK_STARTED,
    record_task_event,
    require_event_log,
)

TaskHandler = Callable[[Task], Any]
Clock = Callable[[], float]

_TERMINAL_OR_ACTIVE_STATUSES = frozenset(
    {
        TaskStatus.RUNNING,
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.REJECTED,
    }
)


class TaskExecutor:
    """Run registered handlers for approved tasks within bounded limits.

    Only explicitly registered callables may execute. Unregistered task
    types, unapproved tasks, unauthorized agents, duplicate execution,
    retry exhaustion, and time-limit breaches are rejected or recorded
    as failures. Handler results never come from dynamic evaluation.
    """

    def __init__(
        self,
        max_retries: int = 0,
        timeout_seconds: float = 30.0,
        approval_manager: ApprovalManager | None = None,
        event_log: EventLog | None = None,
        clock: Clock | None = None,
    ) -> None:
        if isinstance(max_retries, bool) or not isinstance(max_retries, int):
            raise TypeError("max_retries must be an integer")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")

        if isinstance(timeout_seconds, bool) or not isinstance(
            timeout_seconds, (int, float)
        ):
            raise TypeError("timeout_seconds must be a number")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive finite number")

        if approval_manager is not None and not isinstance(
            approval_manager, ApprovalManager
        ):
            raise TypeError(
                "approval_manager must be an ApprovalManager or None"
            )

        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable or None")

        self._max_retries = max_retries
        self._timeout_seconds = float(timeout_seconds)
        self._approval_manager = approval_manager
        self.event_log = require_event_log(event_log)
        self._clock: Clock = time.monotonic if clock is None else clock
        self._handlers: dict[str, TaskHandler] = {}
        self._executed: set[str] = set()

    def register_handler(self, task_type: str, handler: TaskHandler) -> None:
        """Register the only callable allowed to execute ``task_type``."""
        if not isinstance(task_type, str) or not task_type.strip():
            raise ValueError("task_type must be a non-empty string")
        if not callable(handler):
            raise TypeError("handler must be callable")
        if task_type in self._handlers:
            raise ValueError(
                f"handler already registered for task type: {task_type}"
            )
        self._handlers[task_type] = handler

    def has_handler(self, task_type: str) -> bool:
        """Return whether a handler is registered for ``task_type``."""
        if not isinstance(task_type, str):
            raise TypeError("task_type must be a string")
        return task_type in self._handlers

    def execute(self, task: Task, agent: Agent) -> Task:
        """Execute an approved task and return it in a terminal state."""
        handler = self._gate(task, agent)

        while True:
            task.transition(TaskStatus.RUNNING)
            record_task_event(
                self.event_log,
                TASK_STARTED,
                task,
                {"agent_id": agent.agent_id},
            )

            started_at = self._read_clock()
            result: Any = None
            error_message: str | None = None
            error_type: str | None = None

            try:
                result = handler(task)
            except Exception as exc:  # noqa: BLE001
                # Handler failures must be recorded on the task, not escape.
                error_message = str(exc) or exc.__class__.__name__
                error_type = exc.__class__.__name__

            elapsed = self._read_clock() - started_at
            timed_out = elapsed > self._timeout_seconds
            if timed_out:
                error_message = (
                    "task exceeded execution time limit of "
                    f"{self._timeout_seconds} seconds"
                )
                error_type = "TimeoutError"
                result = None

            if error_message is None:
                task.result = result
                task.error = None
                task.transition(TaskStatus.COMPLETED)
                self._executed.add(task.task_id)
                record_task_event(
                    self.event_log,
                    TASK_COMPLETED,
                    task,
                    {
                        "agent_id": agent.agent_id,
                        "result": task.result,
                    },
                )
                return task

            task.result = {
                "status": "failed",
                "error": error_message,
                "error_type": error_type,
                "retry_count": task.retry_count,
                "timed_out": timed_out,
            }
            task.error = error_message
            task.transition(TaskStatus.FAILED)
            record_task_event(
                self.event_log,
                TASK_FAILED,
                task,
                {
                    "agent_id": agent.agent_id,
                    "error": error_message,
                    "error_type": error_type,
                    "timed_out": timed_out,
                    "retry_count": task.retry_count,
                },
            )

            if task.retry_count < self._max_retries:
                task.retry_count += 1
                task.error = None
                task.transition(TaskStatus.PENDING)
                task.transition(TaskStatus.VALIDATING)
                task.transition(TaskStatus.APPROVED)
                continue

            self._executed.add(task.task_id)
            return task

    def _gate(self, task: Task, agent: Agent) -> TaskHandler:
        """Reject tasks that are not eligible to execute."""
        if not isinstance(task, Task):
            raise TypeError("task must be a Task")
        if not isinstance(agent, Agent):
            raise TypeError("agent must be an Agent")

        if task.task_id in self._executed or (
            task.status in _TERMINAL_OR_ACTIVE_STATUSES
        ):
            self._reject(
                task,
                agent,
                f"task already executed: {task.task_id}",
            )

        if task.status is not TaskStatus.APPROVED:
            self._reject(task, agent, "only approved tasks may be executed")

        if (
            self._approval_manager is not None
            and not self._approval_manager.can_execute(task)
        ):
            self._reject(
                task,
                agent,
                "task is not authorized for execution",
            )

        if task.assigned_agent != agent.agent_id:
            self._reject(
                task,
                agent,
                "task assigned_agent does not match agent",
            )

        if not agent.can_handle(task.task_type):
            self._reject(
                task,
                agent,
                "agent is not authorized for this task type",
            )

        if task.task_type not in self._handlers:
            self._reject(
                task,
                agent,
                f"no handler registered for task type: {task.task_type}",
            )

        return self._handlers[task.task_type]

    def _reject(self, task: Task, agent: Agent, reason: str) -> NoReturn:
        """Record a gating rejection and raise ``ValueError``."""
        record_task_event(
            self.event_log,
            TASK_REJECTED,
            task,
            {"agent_id": agent.agent_id, "reason": reason},
        )
        raise ValueError(reason)

    def _read_clock(self) -> float:
        """Return a finite clock reading."""
        value = self._clock()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("clock must return a number")
        if not math.isfinite(value):
            raise ValueError("clock must return a finite number")
        return float(value)
