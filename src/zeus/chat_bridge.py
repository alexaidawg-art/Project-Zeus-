"""TikTok LIVE and YouTube Live chat listener bridge for LiveShowEngine."""

from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode

from zeus.event_log import EventLog
from zeus.live_host import HostPersona, LiveShowEngine, ViewerComment
from zeus.llm_interface import LLMClient, LLMConfig, require_event_log
from zeus.mock_provider import MockProvider

Transport = Callable[[urllib.request.Request, float], Any]
Clock = Callable[[], float]
Sleeper = Callable[[float], None]

LiveComment = ViewerComment

CHAT_BRIDGE_BATCH_INGESTED = "chat_bridge_batch_ingested"
CHAT_BRIDGE_ERROR = "chat_bridge_error"

DEFAULT_DEDUPE_WINDOW = 2000
DEFAULT_MAX_BATCH_SIZE = 50
DEFAULT_MIN_POLL_INTERVAL_MS = 1000
DEFAULT_MAX_POLL_INTERVAL_MS = 30_000
DEFAULT_YOUTUBE_TIMEOUT_SECONDS = 10.0
DEFAULT_YOUTUBE_API_KEY_ENV = "YOUTUBE_API_KEY"
DEFAULT_BRIDGE_TOKEN_ENV = "ZEUS_BRIDGE_TOKEN"
DEFAULT_BRIDGE_TOKEN_HEADER = "X-Zeus-Bridge-Token"
YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
SUPER_CHAT_COINS_PER_USD = 100
MICROS_PER_USD = 1_000_000
PLATFORMS = frozenset({"youtube", "tiktok"})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
YOUTUBE_CHAT_EVENT_TYPES = frozenset(
    {"textMessageEvent", "superChatEvent", "superStickerEvent"}
)

class ChatBridgeError(Exception):
    """Base error for chat-bridge failures."""


class ChatBridgeConfigError(ChatBridgeError):
    """Raised when bridge configuration is invalid."""


class ChatBridgeValidationError(ChatBridgeError):
    """Raised when a platform payload cannot be normalized."""


class ChatBridgeAuthError(ChatBridgeError):
    """Raised when a bridge token is missing or does not match."""


class ChatBridgeUnavailableError(ChatBridgeError):
    """Raised when a platform poll cannot complete."""


def _validate_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChatBridgeConfigError(f"{field_name} must be a non-empty string")
    return value.strip()


def _validate_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ChatBridgeConfigError(f"{field_name} must be a boolean")
    return value


def _validate_int(value: object, field_name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ChatBridgeConfigError(f"{field_name} must be an integer")
    if value < minimum:
        raise ChatBridgeConfigError(f"{field_name} must be at least {minimum}")
    return value


def _validate_timeout(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ChatBridgeConfigError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ChatBridgeConfigError(f"{field_name} must be greater than 0")
    return number


def _redact_text(text: str, secrets: tuple[str, ...]) -> str:
    redacted = text
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _read_clock(clock: Clock) -> float:
    value = clock()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ChatBridgeConfigError("clock must return a number")
    number = float(value)
    if not math.isfinite(number):
        raise ChatBridgeConfigError("clock must return a finite number")
    return number


def _iso_timestamp(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(epoch_seconds, tz=UTC).isoformat()


def _parse_published_at(value: object, fallback: float) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number):
            return number
    if isinstance(value, str) and value.strip():
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return fallback
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()
    return fallback


def _as_non_negative_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, int):
        return value if value >= 0 else default
    if isinstance(value, float) and math.isfinite(value):
        return max(0, int(value))
    if isinstance(value, str) and value.strip():
        try:
            parsed = int(value.strip())
        except ValueError:
            try:
                parsed = int(float(value.strip()))
            except ValueError:
                return default
        return parsed if parsed >= 0 else default
    return default


def _mapping(value: object) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _first_text(*values: object) -> str:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def urllib_transport(request: urllib.request.Request, timeout: float) -> Any:
    """Default transport that delegates to stdlib urllib.request.urlopen."""
    return urllib.request.urlopen(request, timeout=timeout)


def super_chat_coins_from_micros(amount_micros: object) -> int:
    """Map YouTube Super Chat micros to gift coins at 100 coins per USD."""
    micros = _as_non_negative_int(amount_micros, default=0)
    if micros <= 0:
        return 0
    return max(1, round(micros * SUPER_CHAT_COINS_PER_USD / MICROS_PER_USD))


def clamp_poll_interval_ms(
    value: object,
    *,
    minimum_ms: int = DEFAULT_MIN_POLL_INTERVAL_MS,
    maximum_ms: int = DEFAULT_MAX_POLL_INTERVAL_MS,
    default_ms: int = 5000,
) -> int:
    """Clamp a platform polling interval into configured safe bounds."""
    interval = _as_non_negative_int(value, default=default_ms)
    if interval <= 0:
        interval = default_ms
    return min(max(interval, minimum_ms), maximum_ms)


def read_env_secret(
    env_name: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Return a stripped environment secret without logging its value."""
    source = os.environ if environ is None else environ
    value = source.get(env_name, "")
    if not isinstance(value, str):
        return ""
    return value.strip()


def bridge_token_required(
    *,
    environ: Mapping[str, str] | None = None,
    token_env: str = DEFAULT_BRIDGE_TOKEN_ENV,
) -> bool:
    """Return whether a shared bridge token is configured."""
    return bool(read_env_secret(token_env, environ=environ))


def verify_bridge_token(
    provided: str | None,
    *,
    environ: Mapping[str, str] | None = None,
    token_env: str = DEFAULT_BRIDGE_TOKEN_ENV,
    client_host: str | None = None,
) -> None:
    """Enforce the optional shared-secret bridge token.

    The token is optional on loopback unless ``ZEUS_BRIDGE_TOKEN`` is set.
    When the environment variable is configured, the header is required and
    compared with ``hmac.compare_digest``.
    """
    expected = read_env_secret(token_env, environ=environ)
    host = (client_host or "").strip().lower()
    loopback = host in LOOPBACK_HOSTS or host == ""
    if not expected:
        if loopback:
            return
        raise ChatBridgeAuthError("bridge token is required for non-loopback clients")
    candidate = provided.strip() if isinstance(provided, str) else ""
    expected_bytes = expected.encode("utf-8")
    candidate_bytes = candidate.encode("utf-8")
    if len(candidate_bytes) != len(expected_bytes):
        hmac.compare_digest(expected_bytes, expected_bytes)
        raise ChatBridgeAuthError("bridge token is missing or invalid")
    if not hmac.compare_digest(candidate_bytes, expected_bytes):
        raise ChatBridgeAuthError("bridge token is missing or invalid")


@dataclass(frozen=True)
class ChatBridgeConfig:
    """Validated settings for comment deduplication and ingest."""

    platform: str
    dedupe_window: int = DEFAULT_DEDUPE_WINDOW
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    min_poll_interval_ms: int = DEFAULT_MIN_POLL_INTERVAL_MS
    max_poll_interval_ms: int = DEFAULT_MAX_POLL_INTERVAL_MS
    auto_next_turn: bool = False

    def __post_init__(self) -> None:
        platform = _validate_text(self.platform, "platform").lower()
        if platform not in PLATFORMS:
            raise ChatBridgeConfigError("platform must be youtube or tiktok")
        object.__setattr__(self, "platform", platform)
        object.__setattr__(
            self,
            "dedupe_window",
            _validate_int(self.dedupe_window, "dedupe_window", minimum=1),
        )
        object.__setattr__(
            self,
            "max_batch_size",
            _validate_int(self.max_batch_size, "max_batch_size", minimum=1),
        )
        minimum = _validate_int(
            self.min_poll_interval_ms,
            "min_poll_interval_ms",
            minimum=1,
        )
        maximum = _validate_int(
            self.max_poll_interval_ms,
            "max_poll_interval_ms",
            minimum=1,
        )
        if maximum < minimum:
            raise ChatBridgeConfigError(
                "max_poll_interval_ms must be at least min_poll_interval_ms"
            )
        object.__setattr__(self, "min_poll_interval_ms", minimum)
        object.__setattr__(self, "max_poll_interval_ms", maximum)
        object.__setattr__(
            self,
            "auto_next_turn",
            _validate_bool(self.auto_next_turn, "auto_next_turn"),
        )


@dataclass
class BridgeStats:
    """Mutable counters for a running chat bridge."""

    ingested_count: int = 0
    moderated_dropped_count: int = 0
    duplicate_count: int = 0
    error_count: int = 0
    last_poll_iso: str | None = None
    platform: str = "tiktok"

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable copy of the current counters."""
        return {
            "ingested_count": self.ingested_count,
            "moderated_dropped_count": self.moderated_dropped_count,
            "duplicate_count": self.duplicate_count,
            "error_count": self.error_count,
            "last_poll_iso": self.last_poll_iso,
            "platform": self.platform,
        }


@dataclass(frozen=True)
class BatchIngestResult:
    """Outcome of ingesting one normalized comment batch."""

    ingested: int
    dropped: int
    duplicates: int
    errors: int
    queue_length: int
    advanced: int = 0
    comment_ids: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        """Return the dashboard-facing batch summary."""
        return {
            "ingested": self.ingested,
            "dropped": self.dropped,
            "duplicates": self.duplicates,
            "errors": self.errors,
            "queue_length": self.queue_length,
            "advanced": self.advanced,
        }


class _SeenCommentIds:
    """Bounded LRU of comment IDs so 24/7 streams stay memory-fixed."""

    def __init__(self, maxlen: int) -> None:
        self._maxlen = maxlen
        self._items: OrderedDict[str, None] = OrderedDict()

    def __contains__(self, comment_id: str) -> bool:
        return comment_id in self._items

    def add(self, comment_id: str) -> None:
        if comment_id in self._items:
            self._items.move_to_end(comment_id)
            return
        self._items[comment_id] = None
        while len(self._items) > self._maxlen:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)


class ChatBridge:
    """Deduplicate normalized comments and route them into LiveShowEngine."""

    def __init__(
        self,
        engine: LiveShowEngine,
        config: ChatBridgeConfig,
        *,
        event_log: EventLog | None = None,
        clock: Clock | None = None,
    ) -> None:
        if not isinstance(engine, LiveShowEngine):
            raise TypeError("engine must be a LiveShowEngine")
        if not isinstance(config, ChatBridgeConfig):
            raise TypeError("config must be a ChatBridgeConfig")
        if clock is not None and not callable(clock):
            raise ChatBridgeConfigError("clock must be callable or None")
        self._engine = engine
        self._config = config
        self._event_log = require_event_log(event_log)
        self._clock: Clock = time.time if clock is None else clock
        self._seen = _SeenCommentIds(config.dedupe_window)
        self.stats = BridgeStats(platform=config.platform)
        self._gift_points = 0
        self._dedupe_lock = threading.Lock()

    @property
    def config(self) -> ChatBridgeConfig:
        """Return the validated bridge configuration."""
        return self._config

    @property
    def engine(self) -> LiveShowEngine:
        """Return the live-show engine that receives new comments."""
        return self._engine

    def seen_count(self) -> int:
        """Return how many comment IDs are currently remembered."""
        with self._dedupe_lock:
            return len(self._seen)

    @property
    def community_points(self) -> int:
        """Fictional points from accepted TikTok gifts since process start."""
        with self._dedupe_lock:
            return self._gift_points

    def ingest_comments(
        self,
        comments: Sequence[LiveComment],
    ) -> BatchIngestResult:
        """Deduplicate and ingest a batch of normalized live comments."""
        if not isinstance(comments, Sequence) or isinstance(comments, (str, bytes)):
            raise ChatBridgeValidationError("comments must be a sequence")
        now = _read_clock(self._clock)
        self.stats.last_poll_iso = _iso_timestamp(now)

        ingested = 0
        dropped = 0
        duplicates = 0
        errors = 0
        advanced = 0
        accepted_ids: list[str] = []
        limited = list(comments[: self._config.max_batch_size])
        overflow = max(0, len(comments) - self._config.max_batch_size)
        if overflow:
            errors += overflow
            self.stats.error_count += overflow

        for item in limited:
            if not isinstance(item, ViewerComment):
                errors += 1
                self.stats.error_count += 1
                self._record_error("comment must be a ViewerComment")
                continue
            with self._dedupe_lock:
                already_seen = item.comment_id in self._seen
                self._seen.add(item.comment_id)
                if already_seen:
                    duplicates += 1
                    self.stats.duplicate_count += 1
                    continue
            try:
                result = self._engine.ingest_comment(item)
            except (TypeError, ValueError) as exc:
                errors += 1
                self.stats.error_count += 1
                self._record_error(str(exc))
                continue
            accepted_ids.append(item.comment_id)
            if result.queued:
                ingested += 1
                self.stats.ingested_count += 1
                if self._config.platform == "tiktok" and item.gift_coins:
                    with self._dedupe_lock:
                        self._gift_points += item.gift_coins
                if self._config.auto_next_turn:
                    turn = self._engine.next_turn()
                    if turn is not None:
                        advanced += 1
            else:
                dropped += 1
                self.stats.moderated_dropped_count += 1

        batch = BatchIngestResult(
            ingested=ingested,
            dropped=dropped,
            duplicates=duplicates,
            errors=errors,
            queue_length=self._engine.queue_length(),
            advanced=advanced,
            comment_ids=tuple(accepted_ids),
        )
        self._record(
            CHAT_BRIDGE_BATCH_INGESTED,
            {
                "platform": self._config.platform,
                "ingested": ingested,
                "dropped": dropped,
                "duplicates": duplicates,
                "errors": errors,
                "queue_length": batch.queue_length,
            },
        )
        return batch

    def _record_error(self, message: str) -> None:
        self._record(
            CHAT_BRIDGE_ERROR,
            {
                "platform": self._config.platform,
                "error": message,
            },
        )

    def _record(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._event_log is None:
            return
        self._event_log.record(event_type, payload)


@dataclass(frozen=True)
class YouTubeLiveChatConfig:
    """Validated YouTube Live Chat API settings."""

    video_id: str | None = None
    live_chat_id: str | None = None
    api_key_env: str = DEFAULT_YOUTUBE_API_KEY_ENV
    timeout_seconds: float = DEFAULT_YOUTUBE_TIMEOUT_SECONDS
    min_poll_interval_ms: int = DEFAULT_MIN_POLL_INTERVAL_MS
    max_poll_interval_ms: int = DEFAULT_MAX_POLL_INTERVAL_MS

    def __post_init__(self) -> None:
        video_id = self.video_id.strip() if isinstance(self.video_id, str) else self.video_id
        live_chat_id = (
            self.live_chat_id.strip()
            if isinstance(self.live_chat_id, str)
            else self.live_chat_id
        )
        if video_id is not None and not isinstance(video_id, str):
            raise ChatBridgeConfigError("video_id must be a string or None")
        if live_chat_id is not None and not isinstance(live_chat_id, str):
            raise ChatBridgeConfigError("live_chat_id must be a string or None")
        if isinstance(video_id, str) and not video_id:
            video_id = None
        if isinstance(live_chat_id, str) and not live_chat_id:
            live_chat_id = None
        if video_id is None and live_chat_id is None:
            raise ChatBridgeConfigError("video_id or live_chat_id is required")
        object.__setattr__(self, "video_id", video_id)
        object.__setattr__(self, "live_chat_id", live_chat_id)
        object.__setattr__(
            self,
            "api_key_env",
            _validate_text(self.api_key_env, "api_key_env"),
        )
        object.__setattr__(
            self,
            "timeout_seconds",
            _validate_timeout(self.timeout_seconds, "timeout_seconds"),
        )
        minimum = _validate_int(
            self.min_poll_interval_ms,
            "min_poll_interval_ms",
            minimum=1,
        )
        maximum = _validate_int(
            self.max_poll_interval_ms,
            "max_poll_interval_ms",
            minimum=1,
        )
        if maximum < minimum:
            raise ChatBridgeConfigError(
                "max_poll_interval_ms must be at least min_poll_interval_ms"
            )
        object.__setattr__(self, "min_poll_interval_ms", minimum)
        object.__setattr__(self, "max_poll_interval_ms", maximum)


@dataclass(frozen=True)
class YouTubePollResult:
    """One YouTube Live Chat poll, including ingest outcome."""

    comments: tuple[LiveComment, ...]
    next_page_token: str | None
    polling_interval_ms: int
    live_chat_id: str
    batch: BatchIngestResult | None = None


class YouTubeLiveChatAdapter:
    """Poll YouTube Live Chat API v3 with an injectable stdlib transport."""

    def __init__(
        self,
        config: YouTubeLiveChatConfig,
        *,
        transport: Transport | None = None,
        clock: Clock | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        if not isinstance(config, YouTubeLiveChatConfig):
            raise ChatBridgeConfigError("config must be a YouTubeLiveChatConfig")
        if transport is not None and not callable(transport):
            raise ChatBridgeConfigError("transport must be callable or None")
        if clock is not None and not callable(clock):
            raise ChatBridgeConfigError("clock must be callable or None")
        if environ is not None and not isinstance(environ, Mapping):
            raise ChatBridgeConfigError("environ must be a mapping or None")
        self._config = config
        self._transport: Transport = urllib_transport if transport is None else transport
        self._clock: Clock = time.time if clock is None else clock
        self._environ = environ
        self._live_chat_id = config.live_chat_id
        self._next_page_token: str | None = None

    @property
    def config(self) -> YouTubeLiveChatConfig:
        """Return the validated YouTube adapter configuration."""
        return self._config

    @property
    def live_chat_id(self) -> str | None:
        """Return the resolved live chat ID, if known."""
        return self._live_chat_id

    @property
    def next_page_token(self) -> str | None:
        """Return the last observed YouTube nextPageToken."""
        return self._next_page_token

    def resolve_live_chat_id(self) -> str:
        """Resolve and cache liveChatId from config or the videos endpoint."""
        if self._live_chat_id:
            return self._live_chat_id
        video_id = self._config.video_id
        if not video_id:
            raise ChatBridgeConfigError("video_id is required to resolve live_chat_id")
        payload = self._get_json(
            "/videos",
            {"part": "liveStreamingDetails", "id": video_id},
        )
        items = payload.get("items")
        if not isinstance(items, list) or not items:
            raise ChatBridgeUnavailableError("YouTube video was not found")
        first = items[0]
        if not isinstance(first, dict):
            raise ChatBridgeUnavailableError("YouTube video payload is invalid")
        details = first.get("liveStreamingDetails")
        if not isinstance(details, dict):
            raise ChatBridgeUnavailableError("YouTube liveStreamingDetails are missing")
        live_chat_id = details.get("activeLiveChatId")
        if not isinstance(live_chat_id, str) or not live_chat_id.strip():
            raise ChatBridgeUnavailableError("YouTube liveChatId is missing")
        self._live_chat_id = live_chat_id.strip()
        return self._live_chat_id

    def poll(self, *, page_token: str | None = None) -> YouTubePollResult:
        """Fetch the next page of live chat messages and normalize comments."""
        live_chat_id = self.resolve_live_chat_id()
        params = {
            "liveChatId": live_chat_id,
            "part": "snippet,authorDetails",
        }
        token = page_token if page_token is not None else self._next_page_token
        if token:
            params["pageToken"] = token
        payload = self._get_json("/liveChat/messages", params)
        comments = tuple(self._parse_messages(payload.get("items")))
        next_page = payload.get("nextPageToken")
        next_page_token = None
        if isinstance(next_page, str) and next_page.strip():
            next_page_token = next_page.strip()
        interval = clamp_poll_interval_ms(
            payload.get("pollingIntervalMillis"),
            minimum_ms=self._config.min_poll_interval_ms,
            maximum_ms=self._config.max_poll_interval_ms,
        )
        self._next_page_token = next_page_token
        return YouTubePollResult(
            comments=comments,
            next_page_token=next_page_token,
            polling_interval_ms=interval,
            live_chat_id=live_chat_id,
        )

    def _parse_messages(self, items: object) -> list[LiveComment]:
        if items is None:
            return []
        if not isinstance(items, list):
            raise ChatBridgeValidationError("YouTube live chat items must be a list")
        comments: list[LiveComment] = []
        now = _read_clock(self._clock)
        for item in items:
            comment = self._parse_message(item, now)
            if comment is not None:
                comments.append(comment)
        return comments

    def _parse_message(self, item: object, now: float) -> LiveComment | None:
        if not isinstance(item, dict):
            return None
        snippet = item.get("snippet")
        author = item.get("authorDetails")
        if not isinstance(snippet, dict) or not isinstance(author, dict):
            return None
        event_type = snippet.get("type")
        if event_type not in YOUTUBE_CHAT_EVENT_TYPES:
            return None
        comment_id = _first_text(item.get("id"), snippet.get("id"))
        viewer_id = _first_text(author.get("channelId"), author.get("displayName"))
        display_name = _first_text(author.get("displayName"), viewer_id)
        if not comment_id or not viewer_id or not display_name:
            return None
        text = ""
        gift_coins = 0
        if event_type == "textMessageEvent":
            details = _mapping(snippet.get("textMessageDetails"))
            text = _first_text(
                details.get("messageText"),
                snippet.get("displayMessage"),
            )
        elif event_type == "superChatEvent":
            details = _mapping(snippet.get("superChatDetails"))
            text = _first_text(
                details.get("userComment"),
                snippet.get("displayMessage"),
                "Sent a Super Chat",
            )
            gift_coins = super_chat_coins_from_micros(details.get("amountMicros"))
        else:
            details = _mapping(snippet.get("superStickerDetails"))
            sticker = _mapping(details.get("superStickerMetadata"))
            alt_text = _first_text(sticker.get("altText"), details.get("altText"))
            text = _first_text(
                snippet.get("displayMessage"),
                alt_text,
                "Sent a Super Sticker",
            )
            gift_coins = super_chat_coins_from_micros(details.get("amountMicros"))
        if not text:
            return None
        is_super_fan = bool(author.get("isChatSponsor") is True)
        timestamp = _parse_published_at(snippet.get("publishedAt"), now)
        try:
            return ViewerComment(
                comment_id=comment_id,
                viewer_id=viewer_id,
                display_name=display_name,
                text=text,
                timestamp=timestamp,
                gift_coins=gift_coins,
                is_super_fan=is_super_fan,
            )
        except (TypeError, ValueError):
            return None

    def _api_key(self) -> str:
        key = read_env_secret(self._config.api_key_env, environ=self._environ)
        if not key:
            raise ChatBridgeConfigError(
                "YouTube API key environment variable is missing or empty"
            )
        return key

    def _get_json(self, path: str, params: Mapping[str, str]) -> dict[str, Any]:
        api_key = self._api_key()
        secrets = (api_key,)
        query = urlencode(dict(params))
        url = f"{YOUTUBE_API_BASE}{path}?{query}"
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "X-Goog-Api-Key": api_key,
            },
            method="GET",
        )
        try:
            raw = self._transport(request, self._config.timeout_seconds)
            payload_bytes = self._read_payload(raw)
        except ChatBridgeError:
            raise
        except TimeoutError as exc:
            raise ChatBridgeUnavailableError(
                self._safe_message("YouTube request timed out", secrets)
            ) from exc
        except urllib.error.HTTPError as exc:
            raise ChatBridgeUnavailableError(
                self._safe_message(
                    f"YouTube returned HTTP {getattr(exc, 'code', 'error')}",
                    secrets,
                )
            ) from exc
        except urllib.error.URLError as exc:
            reason = exc.reason
            reason_text = str(reason) if reason is not None else "unavailable"
            raise ChatBridgeUnavailableError(
                self._safe_message(
                    f"YouTube connection failed: {reason_text}",
                    secrets,
                )
            ) from exc
        except OSError as exc:
            raise ChatBridgeUnavailableError(
                self._safe_message(
                    f"YouTube connection failed: {exc.__class__.__name__}",
                    secrets,
                )
            ) from exc
        except Exception as exc:
            raise ChatBridgeUnavailableError(
                self._safe_message(
                    f"YouTube request failed: {exc.__class__.__name__}",
                    secrets,
                )
            ) from exc
        try:
            decoded = payload_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ChatBridgeValidationError("YouTube response is not valid UTF-8") from exc
        try:
            payload = json.loads(decoded)
        except json.JSONDecodeError as exc:
            raise ChatBridgeValidationError(
                self._safe_message("YouTube response is not valid JSON", secrets)
            ) from exc
        if not isinstance(payload, dict):
            raise ChatBridgeValidationError("YouTube response must be a JSON object")
        return payload

    def _read_payload(self, raw: object) -> bytes:
        if isinstance(raw, (bytes, bytearray)):
            payload = bytes(raw)
        elif hasattr(raw, "read"):
            payload = raw.read()
            closer = getattr(raw, "close", None)
            if callable(closer):
                closer()
        else:
            raise ChatBridgeValidationError(
                "transport must return bytes or a readable response"
            )
        if not isinstance(payload, (bytes, bytearray)):
            raise ChatBridgeValidationError("YouTube response body must be bytes")
        status = getattr(raw, "status", None)
        if isinstance(status, int) and status >= 400:
            raise ChatBridgeUnavailableError(f"YouTube returned HTTP {status}")
        return bytes(payload)

    def _safe_message(self, message: str, secrets: tuple[str, ...]) -> str:
        return _redact_text(message, secrets)


@dataclass(frozen=True)
class TikTokLiveBridgeConfig:
    """Validated TikTok LIVE sidecar adapter settings."""

    token_env: str = DEFAULT_BRIDGE_TOKEN_ENV
    token_header: str = DEFAULT_BRIDGE_TOKEN_HEADER

    def __post_init__(self) -> None:
        object.__setattr__(self, "token_env", _validate_text(self.token_env, "token_env"))
        object.__setattr__(
            self,
            "token_header",
            _validate_text(self.token_header, "token_header"),
        )


class TikTokLiveAdapter:
    """Normalize TikTok LIVE sidecar events into ViewerComment values."""

    def __init__(
        self,
        config: TikTokLiveBridgeConfig | None = None,
        *,
        clock: Clock | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        resolved = config if config is not None else TikTokLiveBridgeConfig()
        if not isinstance(resolved, TikTokLiveBridgeConfig):
            raise ChatBridgeConfigError("config must be a TikTokLiveBridgeConfig")
        if clock is not None and not callable(clock):
            raise ChatBridgeConfigError("clock must be callable or None")
        if environ is not None and not isinstance(environ, Mapping):
            raise ChatBridgeConfigError("environ must be a mapping or None")
        self._config = resolved
        self._clock: Clock = time.time if clock is None else clock
        self._environ = environ

    @property
    def config(self) -> TikTokLiveBridgeConfig:
        """Return the validated TikTok adapter configuration."""
        return self._config

    def token_required(self) -> bool:
        """Return whether a shared bridge token is configured."""
        return bridge_token_required(
            environ=self._environ,
            token_env=self._config.token_env,
        )

    def verify_request_token(
        self,
        provided: str | None,
        *,
        client_host: str | None = None,
    ) -> None:
        """Validate the optional sidecar shared-secret header."""
        verify_bridge_token(
            provided,
            environ=self._environ,
            token_env=self._config.token_env,
            client_host=client_host,
        )

    def normalize_event(self, payload: object) -> LiveComment:
        """Normalize one TikTok LIVE event payload."""
        return normalize_tiktok_event(payload, clock=self._clock)

    def normalize_events(self, payload: object) -> list[LiveComment]:
        """Normalize a single event or an ``{"events": [...]}`` batch."""
        if isinstance(payload, Mapping) and "events" in payload:
            events = payload.get("events")
            if not isinstance(events, list):
                raise ChatBridgeValidationError("events must be a list")
            comments: list[LiveComment] = []
            for item in events:
                comments.append(self.normalize_event(item))
            return comments
        return [self.normalize_event(payload)]


def normalize_tiktok_event(
    payload: object,
    *,
    clock: Clock | None = None,
) -> LiveComment:
    """Normalize a standard TikTok LIVE comment or gift event."""
    if not isinstance(payload, Mapping):
        raise ChatBridgeValidationError("TikTok event must be a JSON object")
    data = dict(payload)
    nested = data.get("data")
    if isinstance(nested, Mapping) and not _first_text(
        data.get("event"),
        data.get("type"),
        data.get("event_type"),
    ):
        merged = dict(nested)
        merged.update({key: value for key, value in data.items() if key != "data"})
        data = merged
    event_name = _first_text(
        data.get("event"),
        data.get("type"),
        data.get("event_type"),
        data.get("method"),
    ).lower()
    if event_name.startswith("webcast"):
        event_name = event_name.replace("webcast", "").replace("message", "")
    user = _mapping(data.get("user") or data.get("userInfo") or data.get("author"))
    viewer_id = _first_text(
        user.get("uniqueId"),
        user.get("unique_id"),
        user.get("userId"),
        user.get("user_id"),
        data.get("uniqueId"),
        data.get("userId"),
    )
    display_name = _first_text(
        user.get("nickname"),
        user.get("nickName"),
        user.get("displayName"),
        user.get("display_name"),
        viewer_id,
    )
    comment_id = _first_text(
        data.get("msgId"),
        data.get("msg_id"),
        data.get("messageId"),
        data.get("id"),
        data.get("comment_id"),
    )
    now = _read_clock(time.time if clock is None else clock)
    timestamp = _parse_published_at(
        data.get("timestamp") or data.get("createTime") or data.get("create_time"),
        now,
    )
    is_super_fan = bool(
        data.get("isSubscriber") is True
        or data.get("is_subscriber") is True
        or user.get("isSubscriber") is True
        or data.get("isModerator") is True
        or data.get("is_moderator") is True
    )
    gift_coins = 0
    text = ""
    is_gift = "gift" in event_name or bool(
        data.get("giftName") or data.get("gift_name") or data.get("diamondCount")
    )
    if is_gift:
        gift = _mapping(data.get("gift") or data.get("giftDetails"))
        gift_name = _first_text(
            data.get("giftName"),
            data.get("gift_name"),
            gift.get("name"),
            gift.get("giftName"),
            "gift",
        )
        diamonds = _as_non_negative_int(
            data.get("diamondCount", data.get("diamond_count", gift.get("diamondCount"))),
            default=0,
        )
        repeat = _as_non_negative_int(
            data.get("repeatCount", data.get("repeat_count", gift.get("repeatCount"))),
            default=1,
        )
        if repeat <= 0:
            repeat = 1
        gift_coins = diamonds * repeat
        text = _first_text(
            data.get("comment"),
            data.get("text"),
            data.get("describe"),
        )
        if not text:
            text = f"Sent {gift_name} x{repeat}"
        if not comment_id:
            comment_id = f"tiktok-gift-{viewer_id}-{int(timestamp * 1000)}-{gift_name}"
    else:
        if event_name and "comment" not in event_name and "chat" not in event_name:
            raise ChatBridgeValidationError("unsupported TikTok event type")
        text = _first_text(
            data.get("comment"),
            data.get("text"),
            data.get("content"),
            data.get("msg"),
        )
        if not comment_id:
            comment_id = f"tiktok-comment-{viewer_id}-{int(timestamp * 1000)}"
    if not viewer_id or not display_name:
        raise ChatBridgeValidationError("TikTok event is missing viewer identity")
    if not text:
        raise ChatBridgeValidationError("TikTok event is missing comment text")
    try:
        return ViewerComment(
            comment_id=comment_id,
            viewer_id=viewer_id,
            display_name=display_name,
            text=text,
            timestamp=timestamp,
            gift_coins=gift_coins,
            is_super_fan=is_super_fan,
        )
    except (TypeError, ValueError) as exc:
        raise ChatBridgeValidationError(str(exc)) from exc


def poll_youtube_once(
    adapter: YouTubeLiveChatAdapter,
    bridge: ChatBridge,
    *,
    page_token: str | None = None,
) -> YouTubePollResult:
    """Poll YouTube once and ingest the normalized comment batch."""
    if not isinstance(adapter, YouTubeLiveChatAdapter):
        raise TypeError("adapter must be a YouTubeLiveChatAdapter")
    if not isinstance(bridge, ChatBridge):
        raise TypeError("bridge must be a ChatBridge")
    poll = adapter.poll(page_token=page_token)
    batch = bridge.ingest_comments(poll.comments)
    return YouTubePollResult(
        comments=poll.comments,
        next_page_token=poll.next_page_token,
        polling_interval_ms=poll.polling_interval_ms,
        live_chat_id=poll.live_chat_id,
        batch=batch,
    )


def run_youtube_poll_loop(
    adapter: YouTubeLiveChatAdapter,
    bridge: ChatBridge,
    *,
    max_iterations: int | None = None,
    sleeper: Sleeper | None = None,
) -> list[YouTubePollResult]:
    """Poll YouTube Live Chat until ``max_iterations`` is reached."""
    if not isinstance(adapter, YouTubeLiveChatAdapter):
        raise TypeError("adapter must be a YouTubeLiveChatAdapter")
    if not isinstance(bridge, ChatBridge):
        raise TypeError("bridge must be a ChatBridge")
    if max_iterations is not None:
        _validate_int(max_iterations, "max_iterations", minimum=1)
    sleep = time.sleep if sleeper is None else sleeper
    if not callable(sleep):
        raise ChatBridgeConfigError("sleeper must be callable or None")
    results: list[YouTubePollResult] = []
    iteration = 0
    while max_iterations is None or iteration < max_iterations:
        result = poll_youtube_once(adapter, bridge)
        results.append(result)
        iteration += 1
        if max_iterations is not None and iteration >= max_iterations:
            break
        sleep(result.polling_interval_ms / 1000.0)
    return results


def _demo_live_engine() -> LiveShowEngine:
    provider = MockProvider(
        "mock",
        model_name="mock-offline",
        responses=("Thanks for hanging out in chat.",),
    )
    client = LLMClient(
        LLMConfig(provider_name="mock", model_name="mock-offline"),
        provider=provider,
    )
    return LiveShowEngine(
        client,
        HostPersona(name="Zeus", system_prompt="Stay warm, brief, and safe."),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run a scriptable YouTube Live Chat bridge from the command line."""
    parser = argparse.ArgumentParser(
        description="Poll YouTube Live Chat into a local Zeus LiveShowEngine.",
    )
    parser.add_argument("--video-id", dest="video_id", default=None)
    parser.add_argument("--live-chat-id", dest="live_chat_id", default=None)
    parser.add_argument("--max-iterations", dest="max_iterations", type=int, default=1)
    parser.add_argument(
        "--api-key-env",
        dest="api_key_env",
        default=DEFAULT_YOUTUBE_API_KEY_ENV,
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    adapter = YouTubeLiveChatAdapter(
        YouTubeLiveChatConfig(
            video_id=args.video_id,
            live_chat_id=args.live_chat_id,
            api_key_env=args.api_key_env,
        )
    )
    engine = _demo_live_engine()
    bridge = ChatBridge(engine, ChatBridgeConfig(platform="youtube"))
    results = run_youtube_poll_loop(
        adapter,
        bridge,
        max_iterations=args.max_iterations,
    )
    summary = {
        "iterations": len(results),
        "ingested_count": bridge.stats.ingested_count,
        "duplicate_count": bridge.stats.duplicate_count,
        "queue_length": engine.queue_length(),
    }
    print(json.dumps(summary, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
