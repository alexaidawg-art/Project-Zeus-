"""Deterministic priority queue for approved Zeus tasks."""

import heapq

from zeus.agent import Agent
from zeus.event_log import EventLog
from zeus.task import Task, TaskStatus
from zeus.task_events import TASK_REJECTED, record_task_event, require_event_log


class TaskQueue:
    """Accept approved tasks and claim them in deterministic priority order.

    Higher numeric ``Task.priority`` values are claimed first. Tasks that share
    a priority keep enqueue order, then ``task_id`` as a final stable tie-break.
    Claimed tasks remain tracked so they cannot be executed twice.
    """

    def __init__(self, event_log: EventLog | None = None) -> None:
        self.event_log = require_event_log(event_log)
        self._pending: list[tuple[int, int, str]] = []
        self._tasks: dict[str, Task] = {}
        self._agents: dict[str, Agent] = {}
        self._claimed: set[str] = set()
        self._sequence = 0

    def enqueue(self, task: Task, agent: Agent) -> None:
        """Accept an approved task assigned to an authorized agent."""
        if not isinstance(task, Task):
            raise TypeError("task must be a Task")
        if not isinstance(agent, Agent):
            raise TypeError("agent must be an Agent")

        if task.task_id in self._tasks:
            raise ValueError(f"duplicate task ID: {task.task_id}")

        if task.status is not TaskStatus.APPROVED:
            raise ValueError("only approved tasks may be enqueued")

        if task.assigned_agent != agent.agent_id:
            record_task_event(
                self.event_log,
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
                self.event_log,
                TASK_REJECTED,
                task,
                {
                    "agent_id": agent.agent_id,
                    "reason": "agent is not authorized for this task type",
                },
            )
            raise ValueError("agent is not authorized for this task type")

        self._sequence += 1
        heapq.heappush(
            self._pending,
            (-task.priority, self._sequence, task.task_id),
        )
        self._tasks[task.task_id] = task
        self._agents[task.task_id] = agent

    def claim_next(self) -> Task | None:
        """Claim the next eligible approved task, or return None."""
        while self._pending:
            _, _, task_id = heapq.heappop(self._pending)
            if task_id in self._claimed:
                continue

            task = self._tasks[task_id]
            agent = self._agents[task_id]
            if task.status is not TaskStatus.APPROVED:
                continue
            if task.assigned_agent != agent.agent_id:
                continue
            if not agent.can_handle(task.task_type):
                continue

            self._claimed.add(task_id)
            return task

        return None

    def get_task(self, task_id: str) -> Task:
        """Return a tracked task by ID."""
        try:
            return self._tasks[task_id]
        except KeyError:
            raise KeyError(f"unknown task ID: {task_id}") from None

    def is_claimed(self, task_id: str) -> bool:
        """Return whether a tracked task has already been claimed."""
        if task_id not in self._tasks:
            raise KeyError(f"unknown task ID: {task_id}")
        return task_id in self._claimed

    @property
    def pending_count(self) -> int:
        """Return the number of tracked tasks that have not been claimed."""
        return len(self._tasks) - len(self._claimed)

    def __len__(self) -> int:
        """Return the number of tracked tasks that have not been claimed."""
        return self.pending_count
