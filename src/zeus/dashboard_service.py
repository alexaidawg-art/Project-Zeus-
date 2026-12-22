"""Deterministic dashboard state service for the Zeus control center."""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from dataclasses import fields
from datetime import datetime
from enum import Enum
from typing import Any

from zeus.agent import Agent, create_merchant_agent, create_zeus_agent
from zeus.approval_manager import ApprovalManager, ApprovalRecord
from zeus.chat_bridge import (
    ChatBridge,
    ChatBridgeAuthError,
    ChatBridgeConfig,
    ChatBridgeValidationError,
    TikTokLiveAdapter,
    bridge_token_required,
)
from zeus.config import Config
from zeus.event_log import Event, EventLog
from zeus.live_host import (
    HostPersona,
    HostTurn,
    LiveShowEngine,
    ViewerComment,
)
from zeus.live_program import LiveProgram
from zeus.live_runner import (
    LiveRunnerConfig,
    LiveRunnerValidationError,
    LiveShowRunner,
    normalize_tiktok_username,
)
from zeus.live_speech import LiveSpeech
from zeus.llm_interface import LLMClient, LLMConfig, LLMConfigurationError, LLMProvider
from zeus.mock_provider import MockProvider
from zeus.task import Task, TaskStatus
from zeus.task_events import submit_task
from zeus.task_executor import TaskExecutor
from zeus.task_queue import TaskQueue

CONFIG_ALLOWLIST: tuple[str, ...] = (
    "k",
    "activation_decay",
    "threshold",
    "horizon",
    "learning_rate",
    "reinforcement_factor",
    "initial_weight",
    "max_weight",
    "decay_factor",
    "decay_period_days",
    "prune_threshold",
    "consolidation_interval",
    "consolidation_weight",
    "consolidation_strength",
)

LLM_CONFIG_ALLOWLIST: tuple[str, ...] = (
    "provider_name",
    "model_name",
    "max_tokens",
    "temperature",
    "timeout_seconds",
    "max_prompt_chars",
    "max_response_chars",
)

SECRET_KEY_FRAGMENTS: tuple[str, ...] = (
    "secret",
    "token",
    "password",
    "credential",
    "api_key",
    "apikey",
    "authorization",
    "private_key",
    "access_key",
)

ERROR_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "task_failed",
        "task_rejected",
        "task_rejected_by_approval",
        "llm_request_failed",
        "llm_proposal_rejected",
    }
)

HISTORY_STATUSES: frozenset[TaskStatus] = frozenset(
    {
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.REJECTED,
    }
)

DEFAULT_ACTIVITY_LIMIT = 50
MAX_ACTIVITY_LIMIT = 500
REDACTED_VALUE = "[redacted]"
DEFAULT_LIVE_GIF_PATHS: dict[str, str] = {
    "idle": "/assets/idle.gif",
    "talking": "/assets/talking.gif",
    "thinking": "/assets/thinking.gif",
}
LIVE_ANIMATION_STATES = frozenset({"idle", "talking", "thinking"})
_UNSAFE_GIF_MARKERS = (":", "\\", "..", "//")


class DashboardError(Exception):
    """Base error for dashboard service failures."""


class DashboardValidationError(DashboardError):
    """Raised when dashboard input fails deterministic validation."""


class DashboardNotFoundError(DashboardError):
    """Raised when a requested task or resource does not exist."""


class DashboardConflictError(DashboardError):
    """Raised when a dashboard write conflicts with lifecycle or permissions."""


class DashboardAuthError(DashboardError):
    """Raised when a bridge request fails shared-secret authentication."""


def _validate_text(value: object, field_name: str) -> str:
    """Ensure a required text field contains non-whitespace text."""
    if not isinstance(value, str) or not value.strip():
        raise DashboardValidationError(f"{field_name} must be a non-empty string")
    return value.strip()


def _is_secret_key(key: object) -> bool:
    """Return whether a mapping key looks like a credential field."""
    if not isinstance(key, str):
        return False
    normalized = key.strip().lower().replace("-", "_")
    return any(fragment in normalized for fragment in SECRET_KEY_FRAGMENTS)


def sanitize_value(value: Any) -> Any:
    """Return a JSON-serializable copy with secret-like keys redacted."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            text_key = str(key)
            if _is_secret_key(text_key):
                sanitized[text_key] = REDACTED_VALUE
            else:
                sanitized[text_key] = sanitize_value(item)
        return sanitized
    if isinstance(value, (list, tuple, set, frozenset)):
        return [sanitize_value(item) for item in value]
    return str(value)


def _allowlisted_fields(source: object, allowlist: tuple[str, ...]) -> dict[str, Any]:
    """Copy only explicitly permitted attributes from a configuration object."""
    summary: dict[str, Any] = {}
    for name in allowlist:
        if hasattr(source, name):
            summary[name] = sanitize_value(getattr(source, name))
    return summary


def _error_record(task: Task) -> dict[str, Any] | None:
    """Build a structured error record from a task result or error string."""
    result = task.result if isinstance(task.result, dict) else None
    if task.status is TaskStatus.FAILED or task.error:
        record: dict[str, Any] = {
            "message": task.error,
            "error_type": None,
            "timed_out": False,
            "retry_count": task.retry_count,
        }
        if result is not None:
            record["message"] = result.get("error", task.error)
            record["error_type"] = result.get("error_type")
            record["timed_out"] = bool(result.get("timed_out", False))
            if "retry_count" in result:
                record["retry_count"] = result["retry_count"]
        return sanitize_value(record)
    return None


def _serialize_approval(record: ApprovalRecord | None) -> dict[str, Any] | None:
    """Serialize an approval record for dashboard inspection."""
    if record is None:
        return None
    return {
        "task_id": record.task_id,
        "decision": record.decision.value,
        "actor": record.actor,
        "reason": record.reason,
        "decided_at": record.decided_at.isoformat(),
        "sequence": record.sequence,
    }


def _serialize_event(event: Event) -> dict[str, Any]:
    """Serialize one EventLog record with sanitized payload data."""
    return {
        "sequence": event.sequence,
        "event_type": event.event_type,
        "timestamp": event.timestamp,
        "payload": sanitize_value(event.payload),
        "is_error": _event_is_error(event),
    }


def is_safe_overlay_gif_path(value: object) -> bool:
    """Return whether a GIF path is a safe relative or same-origin path."""
    if not isinstance(value, str) or not value.strip():
        return False
    path = value.strip()
    lowered = path.lower()
    if any(marker in path for marker in _UNSAFE_GIF_MARKERS):
        return False
    if lowered.startswith("javascript") or "javascript:" in lowered:
        return False
    return not path.startswith("//")


def _normalize_gif_paths(paths: dict[str, str] | None) -> dict[str, str]:
    """Return configurable overlay GIF paths with safe defaults."""
    normalized = dict(DEFAULT_LIVE_GIF_PATHS)
    if paths is None:
        return normalized
    for key, value in paths.items():
        if key not in DEFAULT_LIVE_GIF_PATHS:
            raise DashboardValidationError(f"unknown GIF path key: {key}")
        if not isinstance(value, str) or not value.strip():
            raise DashboardValidationError(f"{key} GIF path must be a non-empty string")
        cleaned = value.strip()
        if not is_safe_overlay_gif_path(cleaned):
            raise DashboardValidationError(f"{key} GIF path must be a safe relative path")
        normalized[key] = cleaned
    return normalized


def _serialize_host_turn(turn: HostTurn | None) -> dict[str, Any] | None:
    """Serialize a host turn for the live overlay without leaking secrets."""
    if turn is None:
        return None
    comment = turn.comment
    sanitized = turn.metadata.get("sanitized_comment", comment.text)
    if not isinstance(sanitized, str):
        sanitized = comment.text
    gift_coins = comment.gift_coins
    segment = {"segment_type": "topic"} if turn.metadata.get("segment_type") == "topic" else {}
    return {
        **segment,
        "turn_id": turn.turn_id,
        "display_name": comment.display_name,
        "viewer_id": comment.viewer_id,
        "question": sanitized,
        "reply_text": turn.reply_text,
        "gift_coins": gift_coins,
        "gift_badge": gift_coins > 0,
        "is_super_fan": comment.is_super_fan,
        "animation_state": turn.animation_state,
        "is_canned": turn.is_canned,
        "timestamp": turn.timestamp,
        "target_words": turn.target_words,
    }


def _slug_viewer_id(display_name: str) -> str:
    """Build a stable viewer identifier from a display name."""
    cleaned = "".join(
        char.lower() if char.isalnum() else "-" for char in display_name.strip()
    )
    collapsed = "-".join(part for part in cleaned.split("-") if part)
    return collapsed or "viewer"


def _event_is_error(event: Event) -> bool:
    """Return whether an event should appear in error-only activity views."""
    if event.event_type in ERROR_EVENT_TYPES:
        return True
    payload = event.payload
    return bool(payload.get("error") or payload.get("error_type"))


class DashboardService:
    """Inspect Zeus runtime state and forward guarded approval decisions.

    The service never executes handlers, never mutates the Connectome, and
    never writes task status except by delegating to ApprovalManager and
    TaskQueue.
    """

    def __init__(
        self,
        approval_manager: ApprovalManager,
        task_queue: TaskQueue,
        task_executor: TaskExecutor | None = None,
        event_log: EventLog | None = None,
        agents: Iterable[Agent] | None = None,
        tasks: Iterable[Task] | None = None,
        config: Config | None = None,
        llm_config: LLMConfig | None = None,
        live_engine: LiveShowEngine | None = None,
        live_gif_paths: dict[str, str] | None = None,
        chat_bridge: ChatBridge | None = None,
        tiktok_adapter: TikTokLiveAdapter | None = None,
        live_runner: LiveShowRunner | None = None,
        live_runner_config: LiveRunnerConfig | None = None,
        live_speech: LiveSpeech | None = None,
    ) -> None:
        if not isinstance(approval_manager, ApprovalManager):
            raise TypeError("approval_manager must be an ApprovalManager")
        if not isinstance(task_queue, TaskQueue):
            raise TypeError("task_queue must be a TaskQueue")
        if task_executor is not None and not isinstance(task_executor, TaskExecutor):
            raise TypeError("task_executor must be a TaskExecutor or None")
        if event_log is not None and not isinstance(event_log, EventLog):
            raise TypeError("event_log must be an EventLog or None")
        if config is not None and not isinstance(config, Config):
            raise TypeError("config must be a Config or None")
        if llm_config is not None and not isinstance(llm_config, LLMConfig):
            raise TypeError("llm_config must be an LLMConfig or None")
        if live_engine is not None and not isinstance(live_engine, LiveShowEngine):
            raise TypeError("live_engine must be a LiveShowEngine or None")
        if live_gif_paths is not None and not isinstance(live_gif_paths, dict):
            raise TypeError("live_gif_paths must be a dictionary or None")
        if chat_bridge is not None and not isinstance(chat_bridge, ChatBridge):
            raise TypeError("chat_bridge must be a ChatBridge or None")
        if tiktok_adapter is not None and not isinstance(tiktok_adapter, TikTokLiveAdapter):
            raise TypeError("tiktok_adapter must be a TikTokLiveAdapter or None")
        if live_runner is not None and not isinstance(live_runner, LiveShowRunner):
            raise TypeError("live_runner must be a LiveShowRunner or None")
        if live_runner_config is not None and not isinstance(
            live_runner_config, LiveRunnerConfig
        ):
            raise TypeError("live_runner_config must be a LiveRunnerConfig or None")

        self.approval_manager = approval_manager
        self.task_queue = task_queue
        self.task_executor = task_executor
        self.event_log = event_log if event_log is not None else EventLog()
        self.config = config if config is not None else Config()
        self.llm_config = llm_config
        if live_speech is not None and not isinstance(live_speech, LiveSpeech):
            raise TypeError("live_speech must be a LiveSpeech or None")
        if live_speech is not None and live_runner is not None:
            raise ValueError("live_speech requires the service-managed runner")
        self.live_speech = live_speech
        self.live_engine = live_engine
        self.live_gif_paths = _normalize_gif_paths(live_gif_paths)
        self.chat_bridge: ChatBridge | None
        self.tiktok_adapter = (
            tiktok_adapter if tiktok_adapter is not None else TikTokLiveAdapter()
        )
        if chat_bridge is not None:
            self.chat_bridge = chat_bridge
        elif live_engine is not None:
            self.chat_bridge = ChatBridge(
                live_engine,
                ChatBridgeConfig(platform="tiktok"),
                event_log=self.event_log,
            )
        else:
            self.chat_bridge = None
        self.live_runner: LiveShowRunner | None
        if live_runner is not None:
            self.live_runner = live_runner
        elif live_engine is not None:
            self.live_runner = LiveShowRunner(
                live_engine,
                live_runner_config,
                event_log=self.event_log,
                prepare_speech=self.live_speech.prepare if self.live_speech else None,
            )
        else:
            self.live_runner = None
        self._live_animation_state = "idle"
        self._live_comment_seq = 0
        self._agents: dict[str, Agent] = {}
        self._tasks: dict[str, Task] = {}

        if agents is not None:
            for agent in agents:
                self.register_agent(agent)
        if tasks is not None:
            for task in tasks:
                self.track_task(task)

    def register_agent(self, agent: Agent) -> None:
        """Register an agent identity that the dashboard may display or enqueue."""
        if not isinstance(agent, Agent):
            raise TypeError("agent must be an Agent")
        existing = self._agents.get(agent.agent_id)
        if existing is not None and existing != agent:
            raise DashboardConflictError(
                f"agent already registered: {agent.agent_id}"
            )
        self._agents[agent.agent_id] = agent

    def track_task(self, task: Task) -> None:
        """Track a task so it remains inspectable across lifecycle states."""
        if not isinstance(task, Task):
            raise TypeError("task must be a Task")
        existing = self._tasks.get(task.task_id)
        if existing is not None and existing is not task:
            raise DashboardConflictError(f"duplicate task ID: {task.task_id}")
        self._tasks[task.task_id] = task

    def get_overview(self) -> dict[str, Any]:
        """Return summary counts and recent error visibility."""
        counts = {status.value: 0 for status in TaskStatus}
        for task in self._tasks.values():
            counts[task.status.value] += 1

        recent_errors = self.get_activity(limit=5, errors_only=True)["events"]
        return {
            "agents": len(self._agents),
            "tasks": len(self._tasks),
            "awaiting_approval": counts[TaskStatus.AWAITING_APPROVAL.value],
            "queued": counts[TaskStatus.APPROVED.value],
            "running": counts[TaskStatus.RUNNING.value],
            "completed": counts[TaskStatus.COMPLETED.value],
            "failed": counts[TaskStatus.FAILED.value],
            "rejected": counts[TaskStatus.REJECTED.value],
            "pending": counts[TaskStatus.PENDING.value],
            "validating": counts[TaskStatus.VALIDATING.value],
            "queue_pending": self.task_queue.pending_count,
            "status_counts": counts,
            "recent_errors": recent_errors,
        }

    def list_agents(self) -> dict[str, Any]:
        """Return registered agents with permissions and task counts."""
        agents: list[dict[str, Any]] = []
        for agent_id in sorted(self._agents):
            agent = self._agents[agent_id]
            status_counts = {status.value: 0 for status in TaskStatus}
            assigned = 0
            for task in self._tasks.values():
                if task.assigned_agent != agent.agent_id:
                    continue
                assigned += 1
                status_counts[task.status.value] += 1
            agents.append(
                {
                    "agent_id": agent.agent_id,
                    "name": agent.name,
                    "allowed_task_types": sorted(agent.allowed_task_types),
                    "assigned_tasks": assigned,
                    "status_counts": status_counts,
                    "active_tasks": (
                        status_counts[TaskStatus.AWAITING_APPROVAL.value]
                        + status_counts[TaskStatus.APPROVED.value]
                        + status_counts[TaskStatus.RUNNING.value]
                    ),
                }
            )
        return {"agents": agents}

    def list_tasks(self, status: str | None = None) -> dict[str, Any]:
        """Return tracked tasks, optionally filtered by lifecycle status."""
        selected = self._filtered_tasks(status)
        return {
            "status": status,
            "tasks": [self._serialize_task(task, detail=False) for task in selected],
        }

    def get_task(self, task_id: str) -> dict[str, Any]:
        """Return full inspectable details for one tracked task."""
        task = self._require_task(task_id)
        return self._serialize_task(task, detail=True)

    def get_execution_history(self) -> dict[str, Any]:
        """Return completed, failed, and rejected tasks with results."""
        history = [
            self._serialize_task(task, detail=True)
            for task in self._sorted_tasks()
            if task.status in HISTORY_STATUSES
        ]
        return {"history": history}

    def get_activity(
        self,
        limit: int = DEFAULT_ACTIVITY_LIMIT,
        errors_only: bool = False,
    ) -> dict[str, Any]:
        """Return recent EventLog entries, optionally limited to errors."""
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise DashboardValidationError("limit must be an integer")
        if limit < 1 or limit > MAX_ACTIVITY_LIMIT:
            raise DashboardValidationError(
                f"limit must be between 1 and {MAX_ACTIVITY_LIMIT}"
            )
        if not isinstance(errors_only, bool):
            raise DashboardValidationError("errors_only must be a boolean")

        events = list(self.event_log.get_events())
        if errors_only:
            events = [event for event in events if _event_is_error(event)]
        recent = list(reversed(events[-limit:]))
        serialized = [_serialize_event(event) for event in recent]
        return {
            "limit": limit,
            "errors_only": errors_only,
            "event_count": self.event_log.event_count(),
            "events": serialized,
        }

    def get_config(self) -> dict[str, Any]:
        """Return allowlisted Connectome and LLM configuration summaries."""
        connectome = _allowlisted_fields(self.config, CONFIG_ALLOWLIST)
        # Drop any Config field that is not on the allowlist, including future additions.
        allowed_config_names = {field.name for field in fields(Config)}
        connectome = {
            key: value
            for key, value in connectome.items()
            if key in allowed_config_names
        }

        llm_summary: dict[str, Any] | None = None
        if self.llm_config is not None:
            llm_summary = _allowlisted_fields(self.llm_config, LLM_CONFIG_ALLOWLIST)

        return {
            "connectome": connectome,
            "llm": llm_summary,
            "secrets_exposed": False,
        }

    def approve_task(
        self,
        task_id: str,
        approver: str,
        reason: str | None = None,
        enqueue: bool = True,
    ) -> dict[str, Any]:
        """Approve an eligible task through ApprovalManager and optionally enqueue it."""
        task = self._require_task(task_id)
        actor = _validate_text(approver, "approver")
        if reason is None:
            decision_reason = ""
        elif not isinstance(reason, str):
            raise DashboardValidationError("reason must be a string")
        else:
            decision_reason = reason
        if not isinstance(enqueue, bool):
            raise DashboardValidationError("enqueue must be a boolean")

        self._require_awaiting_approval(task)

        agent: Agent | None = None
        if enqueue:
            agent = self._require_authorized_agent(task)

        try:
            record = self.approval_manager.approve(task, actor, decision_reason)
        except (TypeError, ValueError) as exc:
            raise DashboardConflictError(str(exc)) from exc

        queued = False
        if enqueue and agent is not None:
            try:
                self.task_queue.enqueue(task, agent)
            except (TypeError, ValueError, KeyError) as exc:
                raise DashboardConflictError(str(exc)) from exc
            queued = True

        payload = self._serialize_task(task, detail=True)
        payload["approval"] = _serialize_approval(record)
        payload["queued"] = queued
        return payload

    def reject_task(self, task_id: str, reviewer: str, reason: str) -> dict[str, Any]:
        """Reject an eligible task through ApprovalManager."""
        task = self._require_task(task_id)
        actor = _validate_text(reviewer, "reviewer")
        decision_reason = _validate_text(reason, "reason")
        self._require_awaiting_approval(task)

        try:
            record = self.approval_manager.reject(task, actor, decision_reason)
        except (TypeError, ValueError) as exc:
            raise DashboardConflictError(str(exc)) from exc

        payload = self._serialize_task(task, detail=True)
        payload["approval"] = _serialize_approval(record)
        payload["queued"] = False
        return payload

    def _filtered_tasks(self, status: str | None) -> list[Task]:
        tasks = self._sorted_tasks()
        if status is None or status == "":
            return tasks
        if not isinstance(status, str):
            raise DashboardValidationError("status must be a string")
        try:
            selected = TaskStatus(status)
        except ValueError as exc:
            raise DashboardValidationError(f"unknown task status: {status}") from exc
        return [task for task in tasks if task.status is selected]

    def _sorted_tasks(self) -> list[Task]:
        awaiting_rank = {
            TaskStatus.AWAITING_APPROVAL: 0,
            TaskStatus.APPROVED: 1,
            TaskStatus.RUNNING: 2,
            TaskStatus.PENDING: 3,
            TaskStatus.VALIDATING: 4,
            TaskStatus.FAILED: 5,
            TaskStatus.COMPLETED: 6,
            TaskStatus.REJECTED: 7,
        }
        return sorted(
            self._tasks.values(),
            key=lambda task: (
                awaiting_rank[task.status],
                -task.priority,
                task.created_at.isoformat(),
                task.task_id,
            ),
        )

    def _serialize_task(self, task: Task, *, detail: bool) -> dict[str, Any]:
        claimed = False
        try:
            claimed = self.task_queue.is_claimed(task.task_id)
        except KeyError:
            claimed = False

        payload: dict[str, Any] = {
            "task_id": task.task_id,
            "task_type": task.task_type,
            "description": task.description,
            "status": task.status.value,
            "priority": task.priority,
            "assigned_agent": task.assigned_agent,
            "created_at": task.created_at.isoformat(),
            "retry_count": task.retry_count,
            "awaiting_approval": task.status is TaskStatus.AWAITING_APPROVAL,
            "queued": self._is_queued(task),
            "claimed": claimed,
        }
        if not detail:
            payload["error"] = task.error
            return payload

        payload.update(
            {
                "input_data": sanitize_value(task.input_data),
                "result": sanitize_value(task.result),
                "error": task.error,
                "error_record": _error_record(task),
                "approval": _serialize_approval(
                    self.approval_manager.get_decision(task.task_id)
                ),
            }
        )
        return payload

    def _is_queued(self, task: Task) -> bool:
        if task.status is not TaskStatus.APPROVED:
            return False
        try:
            return not self.task_queue.is_claimed(task.task_id)
        except KeyError:
            return False

    def _require_task(self, task_id: str) -> Task:
        if not isinstance(task_id, str) or not task_id.strip():
            raise DashboardValidationError("task_id must be a non-empty string")
        task = self._tasks.get(task_id)
        if task is None:
            raise DashboardNotFoundError(f"unknown task ID: {task_id}")
        return task

    def _require_awaiting_approval(self, task: Task) -> None:
        if task.status is not TaskStatus.AWAITING_APPROVAL:
            raise DashboardConflictError(
                "task must be awaiting approval for a decision"
            )
        if self.approval_manager.get_decision(task.task_id) is not None:
            raise DashboardConflictError(
                f"task already has an approval decision: {task.task_id}"
            )

    def _require_authorized_agent(self, task: Task) -> Agent:
        agent = self._agents.get(task.assigned_agent)
        if agent is None:
            raise DashboardConflictError(
                f"assigned agent is not registered: {task.assigned_agent}"
            )
        if task.assigned_agent != agent.agent_id:
            raise DashboardConflictError(
                "task assigned_agent does not match agent"
            )
        if not agent.can_handle(task.task_type):
            raise DashboardConflictError(
                "agent is not authorized for this task type"
            )
        return agent

    def get_live_state(self) -> dict[str, Any]:
        """Return the current live-host overlay state."""
        runner_status = self._runner_status_or_idle()
        if self.live_engine is None:
            return {
                "enabled": False,
                "animation_state": "idle",
                "turn": None,
                "queue_length": 0,
                "total_answered": 0,
                "gif_paths": dict(self.live_gif_paths),
                "is_live": False,
                "sidecar_running": False,
            }
        last_turn = self.live_engine.last_turn
        animation = self._live_animation_state
        if runner_status["is_live"]:
            animation = str(runner_status["animation_state"])
        if animation not in LIVE_ANIMATION_STATES:
            animation = "idle"
        state = {
            "enabled": True,
            "animation_state": animation,
            "turn": _serialize_host_turn(last_turn),
            "queue_length": self.live_engine.queue_length(),
            "total_answered": self.live_engine.total_answered(),
            "gif_paths": dict(self.live_gif_paths),
            "is_live": bool(runner_status["is_live"]),
            "sidecar_running": bool(runner_status["sidecar_running"]),
        }
        if self.chat_bridge is not None and self.chat_bridge.config.platform == "tiktok":
            state["community_points"] = self.chat_bridge.community_points
        if self.live_speech is not None:
            state["speech"] = self.live_speech.state(
                last_turn.turn_id if last_turn is not None and animation == "talking" else None
            )
        return state

    def read_live_audio(self, filename: str) -> bytes:
        """Read the current speech clip by exact generated name, never a path."""
        data = self.live_speech.wav(filename) if self.live_speech else None
        if data is None:
            raise DashboardNotFoundError("speech clip not found")
        return data

    def ingest_live_comment(
        self,
        display_name: str,
        text: str,
        gift_coins: int = 0,
        is_super_fan: bool = False,
    ) -> dict[str, Any]:
        """Ingest a viewer comment through LiveShowEngine moderation and queueing."""
        engine = self._require_live_engine()
        name = _validate_text(display_name, "display_name")
        if not isinstance(text, str) or not text.strip():
            raise DashboardValidationError("text must be a non-empty string")
        if isinstance(gift_coins, bool) or not isinstance(gift_coins, int):
            raise DashboardValidationError("gift_coins must be an integer")
        if gift_coins < 0:
            raise DashboardValidationError("gift_coins must be non-negative")
        if not isinstance(is_super_fan, bool):
            raise DashboardValidationError("is_super_fan must be a boolean")

        self._live_comment_seq += 1
        comment = ViewerComment(
            comment_id=f"live-c-{self._live_comment_seq:04d}",
            viewer_id=_slug_viewer_id(name),
            display_name=name,
            text=text,
            timestamp=time.time(),
            gift_coins=gift_coins,
            is_super_fan=is_super_fan,
        )
        try:
            result = engine.ingest_comment(comment)
        except (TypeError, ValueError) as exc:
            raise DashboardValidationError(str(exc)) from exc

        if not self._runner_is_live():
            if result.moderation.action == "crisis_help" and result.turn is not None:
                self._live_animation_state = "talking"
                if self.live_speech is not None:
                    self.live_speech.prepare(result.turn)
            elif result.queued:
                self._live_animation_state = "thinking"
        payload = {
            "queued": result.queued,
            "moderation": {
                "allowed": result.moderation.allowed,
                "action": result.moderation.action,
                "reason": result.moderation.reason,
                "sanitized_text": result.moderation.sanitized_text,
            },
            "turn": _serialize_host_turn(result.turn),
            "state": self.get_live_state(),
        }
        return payload

    def advance_live_turn(self) -> dict[str, Any]:
        """Advance one live-show turn and return the resulting overlay state."""
        engine = self._require_live_engine()
        if engine.program_active:
            raise DashboardConflictError("let the program finish the current point")
        turn = engine.next_turn()
        if turn is None:
            if not self._runner_is_live():
                self._live_animation_state = "idle"
            return {
                "advanced": False,
                "turn": None,
                "state": self.get_live_state(),
            }
        if not self._runner_is_live():
            self._live_animation_state = turn.animation_state
            if self.live_speech is not None:
                self.live_speech.prepare(turn)
        return {
            "advanced": True,
            "turn": _serialize_host_turn(turn),
            "state": self.get_live_state(),
        }

    def ingest_tiktok_bridge(
        self,
        payload: dict[str, Any],
        *,
        token: str | None = None,
        client_host: str | None = None,
    ) -> dict[str, Any]:
        """Normalize TikTok LIVE sidecar events and ingest them through ChatBridge."""
        engine = self._require_live_engine()
        bridge = self._require_chat_bridge()
        if not isinstance(payload, dict):
            raise DashboardValidationError("request body must be a JSON object")
        try:
            self.tiktok_adapter.verify_request_token(token, client_host=client_host)
        except ChatBridgeAuthError as exc:
            raise DashboardAuthError(str(exc)) from exc

        comments = []
        errors = 0
        raw_events: list[Any]
        if "events" in payload:
            events = payload.get("events")
            if not isinstance(events, list):
                raise DashboardValidationError("events must be a list")
            raw_events = events
        else:
            raw_events = [payload]
        for item in raw_events:
            try:
                comments.append(self.tiktok_adapter.normalize_event(item))
            except ChatBridgeValidationError:
                errors += 1
        try:
            batch = bridge.ingest_comments(comments)
        except ChatBridgeValidationError as exc:
            raise DashboardValidationError(str(exc)) from exc

        if not self._runner_is_live():
            if batch.ingested:
                self._live_animation_state = "thinking"
            elif engine.last_turn is not None and batch.dropped:
                self._live_animation_state = "talking"
        result = batch.as_dict()
        result["errors"] = batch.errors + errors
        result["queue_length"] = engine.queue_length()
        result["state"] = self.get_live_state()
        return result

    def get_bridge_status(self) -> dict[str, Any]:
        """Return live chat-bridge counters without exposing secrets."""
        queue_length = 0 if self.live_engine is None else self.live_engine.queue_length()
        stats = {
            "ingested_count": 0,
            "moderated_dropped_count": 0,
            "duplicate_count": 0,
            "error_count": 0,
            "last_poll_iso": None,
            "platform": "tiktok",
        }
        if self.chat_bridge is not None:
            stats = self.chat_bridge.stats.snapshot()
        return {
            "ingested_count": stats["ingested_count"],
            "moderated_dropped_count": stats["moderated_dropped_count"],
            "duplicate_count": stats["duplicate_count"],
            "error_count": stats["error_count"],
            "queue_length": queue_length,
            "token_required": self.tiktok_adapter.token_required()
            or bridge_token_required(),
            "platform": stats["platform"],
            "last_poll_iso": stats["last_poll_iso"],
        }

    def go_live(self, tiktok_username: str | None = None) -> dict[str, Any]:
        """Start the automatic go-live loop and optional TikTok sidecar."""
        runner = self._require_live_runner()
        try:
            if tiktok_username is not None:
                normalize_tiktok_username(tiktok_username)
            return runner.go_live(tiktok_username)
        except LiveRunnerValidationError as exc:
            raise DashboardValidationError(str(exc)) from exc

    def stop_live(self) -> dict[str, Any]:
        """Stop the go-live loop and any supervised TikTok sidecar."""
        runner = self.live_runner
        if runner is None:
            return {
                "is_live": False,
                "animation_state": "idle",
                "turns_completed": 0,
                "sidecar_running": False,
                "tiktok_username": None,
                "last_error": None,
            }
        status = runner.stop_live()
        if self.live_speech is not None:
            self.live_speech.clear()
        self._live_animation_state = "idle"
        return status

    def get_runner_status(self) -> dict[str, Any]:
        """Return go-live runner status without exposing secrets."""
        runner = self.live_runner
        if runner is None:
            return {
                "is_live": False,
                "animation_state": "idle",
                "turns_completed": 0,
                "sidecar_running": False,
                "tiktok_username": None,
                "last_error": None,
            }
        return runner.status()

    def configure_live_runner(
        self,
        *,
        tiktok_username: str | None = None,
        auto_start_tiktok_sidecar: bool | None = None,
    ) -> None:
        """Replace runner config before go-live, preserving the current engine."""
        engine = self._require_live_engine()
        current = (
            self.live_runner.config
            if self.live_runner is not None
            else LiveRunnerConfig()
        )
        username = (
            current.tiktok_username
            if tiktok_username is None
            else tiktok_username
        )
        sidecar = (
            current.auto_start_tiktok_sidecar
            if auto_start_tiktok_sidecar is None
            else auto_start_tiktok_sidecar
        )
        try:
            config = LiveRunnerConfig(
                poll_interval_seconds=current.poll_interval_seconds,
                min_turn_gap_seconds=current.min_turn_gap_seconds,
                max_talking_seconds=current.max_talking_seconds,
                words_per_second=current.words_per_second,
                respond_only_when_queued=current.respond_only_when_queued,
                tiktok_username=username,
                bridge_url=current.bridge_url,
                auto_start_tiktok_sidecar=sidecar,
            )
        except LiveRunnerValidationError as exc:
            raise DashboardValidationError(str(exc)) from exc
        if self.live_runner is not None and self.live_runner.status()["is_live"]:
            raise DashboardConflictError("cannot reconfigure runner while live")
        self.live_runner = LiveShowRunner(
            engine,
            config,
            event_log=self.event_log,
            prepare_speech=self.live_speech.prepare if self.live_speech else None,
        )

    def _runner_is_live(self) -> bool:
        runner = self.live_runner
        return bool(runner is not None and runner.status()["is_live"])

    def _runner_status_or_idle(self) -> dict[str, Any]:
        runner = self.live_runner
        if runner is None:
            return {"is_live": False, "sidecar_running": False, "animation_state": "idle"}
        return runner.status()

    def _require_live_engine(self) -> LiveShowEngine:
        if self.live_engine is None:
            raise DashboardConflictError("live show engine is not configured")
        return self.live_engine

    def _require_live_runner(self) -> LiveShowRunner:
        if self.live_runner is None:
            raise DashboardConflictError("live show runner is not configured")
        return self.live_runner

    def _require_chat_bridge(self) -> ChatBridge:
        if self.chat_bridge is None:
            raise DashboardConflictError("chat bridge is not configured")
        return self.chat_bridge


def _demo_echo_handler(task: Task) -> dict[str, Any]:
    """Return a deterministic demo result for successful sample tasks."""
    if task.input_data.get("fail") is True:
        raise RuntimeError("demo handler failed")
    return {
        "ok": True,
        "task_id": task.task_id,
        "summary": task.description,
    }


def create_demo_dashboard_service(
    *,
    live_provider: LLMProvider | None = None,
    live_config: LLMConfig | None = None,
    live_speech: LiveSpeech | None = None,
    live_program: LiveProgram | None = None,
) -> DashboardService:
    """Build the sample dashboard, optionally using an explicit live provider."""
    if (live_provider is None) != (live_config is None):
        raise LLMConfigurationError("live_provider and live_config must be supplied together")
    event_log = EventLog()
    approval_manager = ApprovalManager(event_log=event_log)
    task_queue = TaskQueue(event_log=event_log)
    task_executor = TaskExecutor(
        approval_manager=approval_manager,
        event_log=event_log,
    )
    task_executor.register_handler("development", _demo_echo_handler)
    task_executor.register_handler("system", _demo_echo_handler)
    task_executor.register_handler("commerce", _demo_echo_handler)

    zeus = create_zeus_agent()
    merchant = create_merchant_agent()
    if live_provider is None:
        live_provider = MockProvider(
            "mock",
            model_name="mock-offline",
            responses=(
                "Welcome in. Ask me anything about the show.",
                "Glad you are here. Keep the questions coming.",
                "I hear you. Let us keep this live and kind.",
            ),
        )
    if live_config is None:
        live_config = LLMConfig(
            provider_name="mock",
            model_name="mock-offline",
            max_prompt_chars=8_000,
            max_response_chars=2_000,
        )
    live_client = LLMClient(
        live_config,
        provider=live_provider,
        event_log=event_log,
    )
    live_engine = LiveShowEngine(
        live_client,
        HostPersona(
            name="Zeus",
            system_prompt="Stay warm, brief, and safe.",
        ),
        event_log=event_log,
        program=live_program,
    )
    service = DashboardService(
        approval_manager=approval_manager,
        task_queue=task_queue,
        task_executor=task_executor,
        event_log=event_log,
        agents=(zeus, merchant),
        config=Config(),
        llm_config=live_config,
        live_engine=live_engine,
        live_speech=live_speech,
    )

    awaiting_dev = Task(
        task_id="task-await-dev",
        task_type="development",
        description="Review dashboard approval copy",
        assigned_agent=zeus.agent_id,
        priority=5,
        input_data={"area": "dashboard", "api_key": "should-never-leak"},
    )
    awaiting_commerce = Task(
        task_id="task-await-commerce",
        task_type="commerce",
        description="Inspect catalog snapshot",
        assigned_agent=merchant.agent_id,
        priority=4,
        input_data={"scope": "read-only"},
    )
    queued_system = Task(
        task_id="task-queued-system",
        task_type="system",
        description="Collect local health snapshot",
        assigned_agent=zeus.agent_id,
        priority=3,
        input_data={"check": "health"},
    )
    completed_dev = Task(
        task_id="task-completed-dev",
        task_type="development",
        description="Validate task lifecycle fixtures",
        assigned_agent=zeus.agent_id,
        priority=2,
        input_data={"suite": "lifecycle"},
    )
    failed_commerce = Task(
        task_id="task-failed-commerce",
        task_type="commerce",
        description="Refresh merchant catalog cache",
        assigned_agent=merchant.agent_id,
        priority=2,
        input_data={"fail": True, "token": "demo-secret-token"},
    )
    rejected_dev = Task(
        task_id="task-rejected-dev",
        task_type="development",
        description="Skip unsolicited refactor",
        assigned_agent=zeus.agent_id,
        priority=1,
        input_data={"reason": "out of scope"},
    )

    samples = (
        (awaiting_dev, zeus),
        (awaiting_commerce, merchant),
        (queued_system, zeus),
        (completed_dev, zeus),
        (failed_commerce, merchant),
        (rejected_dev, zeus),
    )
    for task, agent in samples:
        submit_task(task, agent, approval_manager, event_log)
        service.track_task(task)

    approval_manager.approve(completed_dev, "demo-operator", "seed completed work")
    task_queue.enqueue(completed_dev, zeus)
    claimed_completed = task_queue.claim_next()
    if claimed_completed is not None:
        task_executor.execute(claimed_completed, zeus)

    approval_manager.approve(failed_commerce, "demo-operator", "seed failed work")
    task_queue.enqueue(failed_commerce, merchant)
    claimed_failed = task_queue.claim_next()
    if claimed_failed is not None:
        task_executor.execute(claimed_failed, merchant)

    approval_manager.approve(queued_system, "demo-operator", "seed queued work")
    task_queue.enqueue(queued_system, zeus)

    approval_manager.reject(rejected_dev, "demo-operator", "not approved for this cycle")

    event_log.record(
        "dashboard_demo_seeded",
        {
            "agents": [zeus.agent_id, merchant.agent_id],
            "note": "offline sample control center",
        },
    )
    return service
