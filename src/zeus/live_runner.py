"""Automatic go-live show runner with paced host turns and sidecar supervision."""

from __future__ import annotations

import math
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from zeus.event_log import EventLog
from zeus.live_host import ANIMATION_STATES, HostTurn, LiveShowEngine
from zeus.llm_interface import require_event_log

Clock = Callable[[], float]
DecideShouldRespond = Callable[[int, LiveShowEngine], bool]
PrepareSpeech = Callable[[HostTurn], float | None]

LIVE_SHOW_STARTED = "live_show_started"
LIVE_SHOW_STOPPED = "live_show_stopped"

DEFAULT_POLL_INTERVAL_SECONDS = 1.0
DEFAULT_MIN_TURN_GAP_SECONDS = 3.0
DEFAULT_MAX_TALKING_SECONDS = 12.0
DEFAULT_WORDS_PER_SECOND = 2.6
DEFAULT_BRIDGE_URL = "http://127.0.0.1:8765/api/live/bridge/tiktok"
MIN_TALKING_SECONDS = 0.4
SIDECAR_STOP_TIMEOUT_SECONDS = 2.0
TIKTOK_USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9._]{1,32}$")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class LiveRunnerError(Exception):
    """Base error for go-live runner failures."""


class LiveRunnerValidationError(LiveRunnerError):
    """Raised when runner configuration or input is invalid."""


class SidecarProcess(Protocol):
    """Minimal process handle used to supervise the TikTok sidecar."""

    def poll(self) -> int | None:
        """Return the process exit code, or None while it is running."""

    def terminate(self) -> None:
        """Request a clean sidecar shutdown."""

    def wait(self, timeout: float | None = None) -> int:
        """Wait for the sidecar to exit."""

    def kill(self) -> None:
        """Forcefully stop a sidecar that ignored terminate."""


SidecarLauncher = Callable[[list[str]], SidecarProcess]


def _validate_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise LiveRunnerValidationError(f"{field_name} must be a boolean")
    return value


def _validate_positive_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LiveRunnerValidationError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise LiveRunnerValidationError(f"{field_name} must be greater than 0")
    return number


def _validate_non_negative_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LiveRunnerValidationError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise LiveRunnerValidationError(f"{field_name} must be a non-negative number")
    return number


def _read_clock(clock: Clock) -> float:
    value = clock()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LiveRunnerValidationError("clock must return a number")
    number = float(value)
    if not math.isfinite(number):
        raise LiveRunnerValidationError("clock must return a finite number")
    return number


def normalize_tiktok_username(value: object) -> str | None:
    """Strip a TikTok handle and validate ``^[A-Za-z0-9._]{1,32}$``."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise LiveRunnerValidationError("tiktok_username must be a string or None")
    cleaned = value.strip()
    if cleaned.startswith("@"):
        cleaned = cleaned[1:].strip()
    if not cleaned:
        return None
    if TIKTOK_USERNAME_PATTERN.fullmatch(cleaned) is None:
        raise LiveRunnerValidationError(
            "tiktok_username must match ^[A-Za-z0-9._]{1,32}$"
        )
    return cleaned


def validate_bridge_url(value: object) -> str:
    """Return a loopback HTTP bridge URL with no embedded credentials."""
    if not isinstance(value, str) or not value.strip():
        raise LiveRunnerValidationError("bridge_url must be a non-empty string")
    url = value.strip()
    if "://" not in url:
        raise LiveRunnerValidationError("bridge_url must be an http or https URL")
    scheme, remainder = url.split("://", 1)
    if scheme.lower() not in {"http", "https"}:
        raise LiveRunnerValidationError("bridge_url must be an http or https URL")
    if not remainder or remainder.startswith("/"):
        raise LiveRunnerValidationError("bridge_url must include a host")
    authority, separator, path = remainder.partition("/")
    if "@" in authority:
        raise LiveRunnerValidationError("bridge_url must not include credentials")
    host = authority
    if host.startswith("["):
        closing = host.find("]")
        if closing <= 1:
            raise LiveRunnerValidationError("bridge_url must target a loopback host")
        hostname = host[1:closing].strip().lower()
    else:
        hostname = host.split(":", 1)[0].strip().lower()
    if hostname not in LOOPBACK_HOSTS:
        raise LiveRunnerValidationError("bridge_url must target a loopback host")
    if not separator or not path:
        raise LiveRunnerValidationError("bridge_url must include a path")
    return url


def default_sidecar_script_path() -> Path:
    """Return the repository scripts/tiktok_sidecar.py path."""
    return Path(__file__).resolve().parents[2] / "scripts" / "tiktok_sidecar.py"


def default_decide_should_respond(queue_length: int, engine: LiveShowEngine) -> bool:
    """Respond whenever at least one moderated comment is waiting."""
    del engine
    return queue_length > 0


def talking_duration_seconds(
    reply_text: str,
    *,
    words_per_second: float = DEFAULT_WORDS_PER_SECOND,
    max_talking_seconds: float = DEFAULT_MAX_TALKING_SECONDS,
) -> float:
    """Compute a bounded talking window from reply word count."""
    rate = _validate_positive_number(words_per_second, "words_per_second")
    maximum = _validate_positive_number(max_talking_seconds, "max_talking_seconds")
    if not isinstance(reply_text, str):
        raise LiveRunnerValidationError("reply_text must be a string")
    words = max(1, len(reply_text.split()))
    duration = words / rate
    bounded = min(maximum, max(MIN_TALKING_SECONDS, duration))
    return round(bounded, 3)


def default_sidecar_launcher(argv: list[str]) -> SidecarProcess:
    """Spawn the TikTok sidecar with an explicit argv list and ``shell=False``."""
    if not isinstance(argv, list) or not argv:
        raise LiveRunnerValidationError("sidecar argv must be a non-empty list")
    if any(not isinstance(item, str) or not item for item in argv):
        raise LiveRunnerValidationError("sidecar argv items must be non-empty strings")
    return subprocess.Popen(
        argv,
        shell=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


@dataclass(frozen=True)
class LiveRunnerConfig:
    """Validated pacing, sidecar, and bridge settings for the go-live runner."""

    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS
    min_turn_gap_seconds: float = DEFAULT_MIN_TURN_GAP_SECONDS
    max_talking_seconds: float = DEFAULT_MAX_TALKING_SECONDS
    words_per_second: float = DEFAULT_WORDS_PER_SECOND
    respond_only_when_queued: bool = True
    tiktok_username: str | None = None
    bridge_url: str = DEFAULT_BRIDGE_URL
    auto_start_tiktok_sidecar: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "poll_interval_seconds",
            _validate_positive_number(
                self.poll_interval_seconds,
                "poll_interval_seconds",
            ),
        )
        object.__setattr__(
            self,
            "min_turn_gap_seconds",
            _validate_non_negative_number(
                self.min_turn_gap_seconds,
                "min_turn_gap_seconds",
            ),
        )
        object.__setattr__(
            self,
            "max_talking_seconds",
            _validate_positive_number(self.max_talking_seconds, "max_talking_seconds"),
        )
        object.__setattr__(
            self,
            "words_per_second",
            _validate_positive_number(self.words_per_second, "words_per_second"),
        )
        object.__setattr__(
            self,
            "respond_only_when_queued",
            _validate_bool(self.respond_only_when_queued, "respond_only_when_queued"),
        )
        object.__setattr__(
            self,
            "tiktok_username",
            normalize_tiktok_username(self.tiktok_username),
        )
        object.__setattr__(self, "bridge_url", validate_bridge_url(self.bridge_url))
        object.__setattr__(
            self,
            "auto_start_tiktok_sidecar",
            _validate_bool(
                self.auto_start_tiktok_sidecar,
                "auto_start_tiktok_sidecar",
            ),
        )


class LiveShowRunner:
    """Pace live-show turns, swap overlay GIFs, and supervise the TikTok sidecar."""

    def __init__(
        self,
        engine: LiveShowEngine,
        config: LiveRunnerConfig | None = None,
        *,
        event_log: EventLog | None = None,
        clock: Clock | None = None,
        decide_should_respond: DecideShouldRespond | None = None,
        sidecar_launcher: SidecarLauncher | None = None,
        sidecar_script: Path | str | None = None,
        prepare_speech: PrepareSpeech | None = None,
    ) -> None:
        if not isinstance(engine, LiveShowEngine):
            raise TypeError("engine must be a LiveShowEngine")
        resolved = config if config is not None else LiveRunnerConfig()
        if not isinstance(resolved, LiveRunnerConfig):
            raise TypeError("config must be a LiveRunnerConfig or None")
        if clock is not None and not callable(clock):
            raise LiveRunnerValidationError("clock must be callable or None")
        if decide_should_respond is not None and not callable(decide_should_respond):
            raise LiveRunnerValidationError(
                "decide_should_respond must be callable or None"
            )
        if sidecar_launcher is not None and not callable(sidecar_launcher):
            raise LiveRunnerValidationError("sidecar_launcher must be callable or None")
        if prepare_speech is not None and not callable(prepare_speech):
            raise LiveRunnerValidationError("prepare_speech must be callable or None")
        self._prepare_speech = prepare_speech
        self._engine = engine
        self._config = resolved
        self._event_log = require_event_log(event_log)
        self._clock: Clock = time.time if clock is None else clock
        self._decide_should_respond: DecideShouldRespond = (
            default_decide_should_respond
            if decide_should_respond is None
            else decide_should_respond
        )
        self._sidecar_launcher: SidecarLauncher = (
            default_sidecar_launcher if sidecar_launcher is None else sidecar_launcher
        )
        self._sidecar_script = (
            default_sidecar_script_path()
            if sidecar_script is None
            else Path(sidecar_script)
        )
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._sidecar: SidecarProcess | None = None
        self._is_live = False
        self._animation_state = "idle"
        self._phase = "idle"
        self._turns_completed = 0
        self._tiktok_username = resolved.tiktok_username
        self._last_error: str | None = None
        self._talking_until: float | None = None
        self._last_turn_finished_at: float | None = None
        self._pending_turn: HostTurn | None = None

    @property
    def config(self) -> LiveRunnerConfig:
        """Return the validated runner configuration."""
        return self._config

    @property
    def engine(self) -> LiveShowEngine:
        """Return the live-show engine driven by this runner."""
        return self._engine

    def go_live(
        self,
        tiktok_username: str | None = None,
        *,
        start_thread: bool = True,
    ) -> dict[str, Any]:
        """Start the automatic show loop and optional TikTok sidecar."""
        if not isinstance(start_thread, bool):
            raise LiveRunnerValidationError("start_thread must be a boolean")
        with self._lock:
            previous_username = self._tiktok_username
            username = (
                previous_username
                if tiktok_username is None
                else normalize_tiktok_username(tiktok_username)
            )
            already_live = self._is_live
            self._tiktok_username = username
            self._last_error = None
            if not already_live:
                self._is_live = True
                self._phase = "idle"
                self._animation_state = "idle"
                self._talking_until = None
                self._pending_turn = None
                self._stop_event.clear()
                self._engine.start_program()
                self._start_sidecar_locked()
                if start_thread:
                    self._start_thread_locked()
                self._record(
                    LIVE_SHOW_STARTED,
                    {
                        "tiktok_username": self._tiktok_username,
                        "sidecar_requested": bool(
                            self._config.auto_start_tiktok_sidecar
                            and self._tiktok_username
                        ),
                    },
                )
            elif username != previous_username:
                self._stop_sidecar_locked()
                self._start_sidecar_locked()
            return self._status_locked()

    def stop_live(self) -> dict[str, Any]:
        """Stop the show loop, join the worker thread, and terminate the sidecar."""
        thread: threading.Thread | None
        with self._lock:
            was_live = self._is_live
            self._is_live = False
            self._engine.stop_program()
            self._phase = "idle"
            self._animation_state = "idle"
            self._talking_until = None
            self._pending_turn = None
            self._stop_event.set()
            thread = self._thread
            self._thread = None
            self._stop_sidecar_locked()
            if was_live:
                self._record(
                    LIVE_SHOW_STOPPED,
                    {
                        "turns_completed": self._turns_completed,
                        "tiktok_username": self._tiktok_username,
                    },
                )
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(2.0, self._config.poll_interval_seconds + 1.0))
        with self._lock:
            return self._status_locked()

    def step_once(self, now: float | None = None) -> HostTurn | None:
        """Advance one deterministic show-state transition without sleeping."""
        with self._lock:
            if not self._is_live:
                return None
            timestamp = self._resolve_now(now)
            self._supervise_sidecar_locked()
            if self._phase == "talking":
                return self._step_talking_locked(timestamp)
            if self._phase == "thinking":
                return self._step_thinking_locked(timestamp, refresh_clock=now is None)
            return self._step_idle_locked(timestamp)

    def status(self) -> dict[str, Any]:
        """Return inspectable runner state without leaking secrets."""
        with self._lock:
            self._refresh_sidecar_flag_locked()
            return self._status_locked()

    def _status_locked(self) -> dict[str, Any]:
        animation = self._animation_state
        if animation not in ANIMATION_STATES:
            animation = "idle"
        return {
            "is_live": self._is_live,
            "animation_state": animation,
            "turns_completed": self._turns_completed,
            "sidecar_running": self._sidecar_is_running_locked(),
            "tiktok_username": self._tiktok_username,
            "last_error": self._last_error,
        }

    def _step_idle_locked(self, now: float) -> HostTurn | None:
        self._animation_state = "idle"
        if not self._cooldown_elapsed_locked(now):
            return None
        queue_length = self._engine.queue_length()
        topic_pending = self._engine.has_pending_topic()
        if self._config.respond_only_when_queued and queue_length <= 0 and not topic_pending:
            return None
        try:
            should_respond = topic_pending or bool(
                self._decide_should_respond(queue_length, self._engine)
            )
        except Exception as exc:  # noqa: BLE001
            self._last_error = exc.__class__.__name__
            return None
        if not should_respond:
            return None
        if queue_length <= 0 and not topic_pending:
            return None
        self._phase = "thinking"
        self._animation_state = "thinking"
        return None

    def _step_thinking_locked(self, now: float, *, refresh_clock: bool) -> HostTurn | None:
        self._animation_state = "thinking"
        try:
            turn = self._engine.next_show_turn()
        except Exception as exc:  # noqa: BLE001
            self._last_error = exc.__class__.__name__
            self._phase = "idle"
            self._animation_state = "idle"
            return None
        if turn is None:
            self._phase = "idle"
            self._animation_state = "idle"
            return None
        duration = talking_duration_seconds(
            turn.reply_text,
            words_per_second=self._config.words_per_second,
            max_talking_seconds=self._config.max_talking_seconds,
        )
        self._last_error = None
        if self._prepare_speech is not None:
            try:
                speech_duration = self._prepare_speech(turn)
                if speech_duration is not None:
                    # Allow one overlay poll before the measured clip ends.
                    duration = max(duration, min(46.0, speech_duration + 1.0))
            except Exception as exc:  # noqa: BLE001
                self._last_error = exc.__class__.__name__
        # Model inference and synthesis can take longer than the poll interval.
        # Start the speaking window after they finish, not before they start.
        if refresh_clock:
            now = max(now, self._resolve_now(None))
        self._pending_turn = turn
        self._turns_completed += 1
        self._phase = "talking"
        self._animation_state = "talking"
        self._talking_until = now + duration
        return turn

    def _step_talking_locked(self, now: float) -> HostTurn | None:
        until = self._talking_until
        if until is not None and now < until:
            self._animation_state = "talking"
            return None
        self._phase = "idle"
        self._animation_state = "idle"
        self._talking_until = None
        self._pending_turn = None
        self._last_turn_finished_at = now
        return None

    def _cooldown_elapsed_locked(self, now: float) -> bool:
        finished = self._last_turn_finished_at
        if finished is None:
            return True
        return (now - finished) >= self._config.min_turn_gap_seconds

    def _resolve_now(self, now: float | None) -> float:
        if now is None:
            return _read_clock(self._clock)
        if isinstance(now, bool) or not isinstance(now, (int, float)):
            raise LiveRunnerValidationError("now must be a number or None")
        number = float(now)
        if not math.isfinite(number):
            raise LiveRunnerValidationError("now must be a finite number")
        return number

    def _start_thread_locked(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        thread = threading.Thread(
            target=self._run_loop,
            name="zeus-live-show-runner",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.step_once()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._last_error = exc.__class__.__name__
            if self._stop_event.wait(self._config.poll_interval_seconds):
                break

    def _sidecar_argv_locked(self) -> list[str]:
        username = self._tiktok_username
        if username is None:
            raise LiveRunnerValidationError("tiktok_username is required to start sidecar")
        return [
            sys.executable,
            str(self._sidecar_script),
            "--username",
            username,
            "--bridge-url",
            self._config.bridge_url,
        ]

    def _start_sidecar_locked(self) -> None:
        if not self._config.auto_start_tiktok_sidecar:
            return
        if not self._tiktok_username:
            return
        if self._sidecar_is_running_locked():
            return
        argv = self._sidecar_argv_locked()
        try:
            process = self._sidecar_launcher(argv)
        except Exception as exc:  # noqa: BLE001
            self._sidecar = None
            self._last_error = exc.__class__.__name__
            return
        self._sidecar = process

    def _stop_sidecar_locked(self) -> None:
        process = self._sidecar
        self._sidecar = None
        if process is None:
            return
        try:
            running = process.poll() is None
        except (OSError, AttributeError, ValueError):
            running = True
        if not running:
            return
        try:
            process.terminate()
        except (OSError, AttributeError, ValueError) as exc:
            self._last_error = exc.__class__.__name__
        try:
            process.wait(timeout=SIDECAR_STOP_TIMEOUT_SECONDS)
            return
        except (OSError, TimeoutError, subprocess.TimeoutExpired, AttributeError):
            self._last_error = "TimeoutError"
        try:
            process.kill()
        except (OSError, AttributeError, ValueError) as exc:
            self._last_error = exc.__class__.__name__
            return
        try:
            process.wait(timeout=SIDECAR_STOP_TIMEOUT_SECONDS)
        except (OSError, TimeoutError, subprocess.TimeoutExpired, AttributeError) as exc:
            self._last_error = exc.__class__.__name__

    def _supervise_sidecar_locked(self) -> None:
        if not self._is_live:
            return
        if not self._config.auto_start_tiktok_sidecar or not self._tiktok_username:
            return
        if self._sidecar_is_running_locked():
            return
        self._sidecar = None
        self._start_sidecar_locked()

    def _refresh_sidecar_flag_locked(self) -> None:
        if self._sidecar is None:
            return
        try:
            if self._sidecar.poll() is not None:
                self._sidecar = None
        except (OSError, AttributeError, ValueError) as exc:
            self._last_error = exc.__class__.__name__

    def _sidecar_is_running_locked(self) -> bool:
        process = self._sidecar
        if process is None:
            return False
        try:
            return process.poll() is None
        except (OSError, AttributeError, ValueError) as exc:
            self._last_error = exc.__class__.__name__
            return False

    def _record(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._event_log is None:
            return
        self._event_log.record(event_type, payload)
