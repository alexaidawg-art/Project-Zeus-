"""Standalone TikTok LIVE sidecar that forwards comments and gifts to Zeus."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any

MISSING_TIKTOK_MESSAGE = "Install optional TikTok listener with: pip install TikTokLive"
DEFAULT_BRIDGE_URL = "http://127.0.0.1:8765/api/live/bridge/tiktok"
DEFAULT_RECONNECT_SECONDS = 5.0
DEFAULT_TIMEOUT_SECONDS = 5.0
BRIDGE_TOKEN_ENV = "ZEUS_BRIDGE_TOKEN"
TIKTOK_USERNAME_ENV = "ZEUS_TIKTOK_USERNAME"
BRIDGE_TOKEN_HEADER = "X-Zeus-Bridge-Token"
USERNAME_PATTERN_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._"
)

Transport = Callable[[urllib.request.Request, float], Any]
Sleeper = Callable[[float], None]
Clock = Callable[[], float]


class TikTokSidecarError(Exception):
    """Base error for sidecar configuration or forwarding failures."""


class TikTokLiveMissingError(TikTokSidecarError):
    """Raised when the optional TikTokLive package is not installed."""


def normalize_username(value: object) -> str:
    """Return a stripped TikTok handle without a leading ``@``."""
    if not isinstance(value, str) or not value.strip():
        raise TikTokSidecarError("username must be a non-empty string")
    cleaned = value.strip()
    if cleaned.startswith("@"):
        cleaned = cleaned[1:].strip()
    if not cleaned or len(cleaned) > 32:
        raise TikTokSidecarError("username must match ^[A-Za-z0-9._]{1,32}$")
    if any(char not in USERNAME_PATTERN_CHARS for char in cleaned):
        raise TikTokSidecarError("username must match ^[A-Za-z0-9._]{1,32}$")
    return cleaned


def _first_text(*values: object) -> str:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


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


def _attr(source: object, *names: str) -> object:
    for name in names:
        if isinstance(source, Mapping) and name in source:
            return source[name]
        if hasattr(source, name):
            return getattr(source, name)
    return None


def _event_id(event: object) -> str:
    """Prefer stable platform IDs, including TikTokLive 7 common.msg_id integers."""
    common = _attr(event, "common", "common_message_data")
    for value in (
        _attr(event, "msg_id", "msgId", "message_id", "id"),
        _attr(common, "msg_id", "msgId", "message_id"),
    ):
        if isinstance(value, str) and value.strip() and value.strip() != "0":
            return value.strip()
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return str(value)
    return ""


def _event_timestamp(event: object) -> float | None:
    """Normalize current and legacy event timestamps to epoch seconds."""
    common = _attr(event, "common", "common_message_data")
    for value in (
        _attr(event, "timestamp", "create_time", "createTime"),
        _attr(common, "create_time", "createTime", "timestamp"),
    ):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if math.isfinite(number) and number > 0:
                return number / 1000.0 if number >= 100_000_000_000 else number
    return None


def _event_subscriber(event: object, user: object) -> bool:
    return bool(
        _attr(event, "is_subscriber", "isSubscriber") is True
        or _attr(event, "user_is_super_fan") is True
        or _attr(user, "is_subscriber", "isSubscriber") is True
    )


def build_comment_payload(
    *,
    comment: str,
    unique_id: str,
    nickname: str,
    msg_id: str,
    timestamp: float | None = None,
    is_subscriber: bool = False,
) -> dict[str, Any]:
    """Build a normalized TikTok comment event for the Zeus bridge."""
    if not isinstance(comment, str) or not comment.strip():
        raise TikTokSidecarError("comment must be a non-empty string")
    if not isinstance(unique_id, str) or not unique_id.strip():
        raise TikTokSidecarError("unique_id must be a non-empty string")
    if not isinstance(nickname, str) or not nickname.strip():
        raise TikTokSidecarError("nickname must be a non-empty string")
    if not isinstance(msg_id, str) or not msg_id.strip():
        raise TikTokSidecarError("msg_id must be a non-empty string")
    if not isinstance(is_subscriber, bool):
        raise TikTokSidecarError("is_subscriber must be a boolean")
    payload: dict[str, Any] = {
        "event": "comment",
        "msgId": msg_id.strip(),
        "comment": comment.strip(),
        "user": {
            "uniqueId": unique_id.strip(),
            "nickname": nickname.strip(),
        },
        "isSubscriber": is_subscriber,
    }
    if timestamp is not None:
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
            raise TikTokSidecarError("timestamp must be a number or None")
        number = float(timestamp)
        if not math.isfinite(number):
            raise TikTokSidecarError("timestamp must be a finite number")
        payload["timestamp"] = number
    return payload


def build_gift_payload(
    *,
    unique_id: str,
    nickname: str,
    msg_id: str,
    gift_name: str,
    diamond_count: int = 1,
    repeat_count: int = 1,
    comment: str | None = None,
    timestamp: float | None = None,
    is_subscriber: bool = False,
) -> dict[str, Any]:
    """Build a normalized TikTok gift event for the Zeus bridge."""
    if not isinstance(unique_id, str) or not unique_id.strip():
        raise TikTokSidecarError("unique_id must be a non-empty string")
    if not isinstance(nickname, str) or not nickname.strip():
        raise TikTokSidecarError("nickname must be a non-empty string")
    if not isinstance(msg_id, str) or not msg_id.strip():
        raise TikTokSidecarError("msg_id must be a non-empty string")
    if not isinstance(gift_name, str) or not gift_name.strip():
        raise TikTokSidecarError("gift_name must be a non-empty string")
    diamonds = _as_non_negative_int(diamond_count, default=0)
    repeats = _as_non_negative_int(repeat_count, default=1)
    if repeats <= 0:
        repeats = 1
    if not isinstance(is_subscriber, bool):
        raise TikTokSidecarError("is_subscriber must be a boolean")
    payload: dict[str, Any] = {
        "event": "gift",
        "msgId": msg_id.strip(),
        "giftName": gift_name.strip(),
        "diamondCount": diamonds,
        "repeatCount": repeats,
        "user": {
            "uniqueId": unique_id.strip(),
            "nickname": nickname.strip(),
        },
        "isSubscriber": is_subscriber,
    }
    if isinstance(comment, str) and comment.strip():
        payload["comment"] = comment.strip()
    if timestamp is not None:
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
            raise TikTokSidecarError("timestamp must be a number or None")
        number = float(timestamp)
        if not math.isfinite(number):
            raise TikTokSidecarError("timestamp must be a finite number")
        payload["timestamp"] = number
    return payload


def read_bridge_token(
    *,
    environ: Mapping[str, str] | None = None,
    token_env: str = BRIDGE_TOKEN_ENV,
) -> str:
    """Return the optional bridge token without logging its value."""
    source = os.environ if environ is None else environ
    value = source.get(token_env, "")
    if not isinstance(value, str):
        return ""
    return value.strip()


def urllib_transport(request: urllib.request.Request, timeout: float) -> Any:
    """Default transport that delegates to stdlib urllib.request.urlopen."""
    return urllib.request.urlopen(request, timeout=timeout)


def post_bridge_event(
    bridge_url: str,
    payload: Mapping[str, Any],
    *,
    token: str | None = None,
    transport: Transport | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """POST one normalized TikTok event to the local Zeus bridge."""
    if not isinstance(bridge_url, str) or not bridge_url.strip():
        raise TikTokSidecarError("bridge_url must be a non-empty string")
    if not isinstance(payload, Mapping):
        raise TikTokSidecarError("payload must be a mapping")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TikTokSidecarError("timeout must be a number")
    timeout_value = float(timeout)
    if not math.isfinite(timeout_value) or timeout_value <= 0:
        raise TikTokSidecarError("timeout must be greater than 0")
    body = json.dumps(dict(payload), separators=(",", ":"), sort_keys=True).encode("utf-8")
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    secret = token.strip() if isinstance(token, str) else ""
    if secret:
        headers[BRIDGE_TOKEN_HEADER] = secret
    request = urllib.request.Request(
        bridge_url.strip(),
        data=body,
        headers=headers,
        method="POST",
    )
    send = urllib_transport if transport is None else transport
    try:
        raw = send(request, timeout_value)
        payload_bytes = _read_payload(raw)
    except TikTokSidecarError:
        raise
    except TimeoutError as exc:
        raise TikTokSidecarError("bridge request timed out") from exc
    except urllib.error.HTTPError as exc:
        raise TikTokSidecarError(
            f"bridge returned HTTP {getattr(exc, 'code', 'error')}"
        ) from exc
    except urllib.error.URLError as exc:
        raise TikTokSidecarError("bridge connection failed") from exc
    except OSError as exc:
        raise TikTokSidecarError(
            f"bridge connection failed: {exc.__class__.__name__}"
        ) from exc
    except Exception as exc:
        raise TikTokSidecarError(
            f"bridge request failed: {exc.__class__.__name__}"
        ) from exc
    if not payload_bytes:
        return {"ok": True}
    try:
        decoded = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TikTokSidecarError("bridge response is not valid JSON") from exc
    if isinstance(decoded, dict):
        return decoded
    return {"ok": True, "result": decoded}


def _read_payload(raw: object) -> bytes:
    if isinstance(raw, (bytes, bytearray)):
        payload = bytes(raw)
    elif hasattr(raw, "read"):
        payload = raw.read()
        closer = getattr(raw, "close", None)
        if callable(closer):
            closer()
    else:
        raise TikTokSidecarError("transport must return bytes or a readable response")
    if not isinstance(payload, (bytes, bytearray)):
        raise TikTokSidecarError("bridge response body must be bytes")
    status = getattr(raw, "status", None)
    if isinstance(status, int) and status >= 400:
        raise TikTokSidecarError(f"bridge returned HTTP {status}")
    return bytes(payload)


def comment_payload_from_event(event: object, *, clock: Clock | None = None) -> dict[str, Any]:
    """Normalize a TikTokLive comment event or mapping into a bridge payload."""
    user = _attr(event, "user", "user_info", "author")
    unique_id = _first_text(
        _attr(event, "unique_id", "uniqueId"),
        _attr(user, "unique_id", "uniqueId", "username") if user is not None else None,
        _attr(user, "display_id", "displayId"),
    )
    nickname = _first_text(
        _attr(event, "nickname", "nick_name"),
        _attr(user, "nickname", "nick_name", "display_name") if user is not None else None,
        unique_id,
    )
    comment = _first_text(
        _attr(event, "comment", "content", "text", "message"),
    )
    msg_id = _first_text(
        _event_id(event),
        f"tiktok-comment-{unique_id}-{int((clock or time.time)() * 1000)}",
    )
    timestamp = _event_timestamp(event)
    is_subscriber = _event_subscriber(event, user)
    return build_comment_payload(
        comment=comment,
        unique_id=unique_id,
        nickname=nickname,
        msg_id=msg_id,
        timestamp=timestamp,
        is_subscriber=is_subscriber,
    )


def gift_payload_from_event(event: object, *, clock: Clock | None = None) -> dict[str, Any] | None:
    """Normalize a TikTokLive gift event, skipping in-progress streak repeats."""
    streakable = bool(_attr(event, "streakable", "gift_streakable") is True)
    repeat_end = _attr(event, "repeat_end", "repeatEnd")
    gift = _attr(event, "gift", "gift_details")
    if gift is not None and _attr(gift, "streakable") is True:
        streakable = True
    if _attr(event, "streaking") is True:
        return None
    if streakable and repeat_end in (False, 0):
        return None
    user = _attr(event, "user", "user_info", "author")
    unique_id = _first_text(
        _attr(event, "unique_id", "uniqueId"),
        _attr(user, "unique_id", "uniqueId", "username") if user is not None else None,
        _attr(user, "display_id", "displayId"),
    )
    nickname = _first_text(
        _attr(event, "nickname", "nick_name"),
        _attr(user, "nickname", "nick_name", "display_name") if user is not None else None,
        unique_id,
    )
    gift_name = _first_text(
        _attr(event, "gift_name", "giftName", "name"),
        _attr(gift, "name", "gift_name", "giftName") if gift is not None else None,
        "gift",
    )
    diamonds = _as_non_negative_int(
        _attr(event, "diamond_count", "diamondCount")
        if _attr(event, "diamond_count", "diamondCount") is not None
        else (_attr(gift, "diamond_count", "diamondCount") if gift is not None else 0),
        default=0,
    )
    repeats = _as_non_negative_int(
        _attr(event, "repeat_count", "repeatCount"),
        default=1,
    )
    msg_id = _first_text(
        _event_id(event),
        f"tiktok-gift-{unique_id}-{int((clock or time.time)() * 1000)}-{gift_name}",
    )
    timestamp = _event_timestamp(event)
    is_subscriber = _event_subscriber(event, user)
    comment = _first_text(_attr(event, "comment", "describe", "text"))
    return build_gift_payload(
        unique_id=unique_id,
        nickname=nickname,
        msg_id=msg_id,
        gift_name=gift_name,
        diamond_count=diamonds,
        repeat_count=repeats,
        comment=comment or None,
        timestamp=timestamp,
        is_subscriber=is_subscriber,
    )


def load_tiktok_live() -> tuple[Any, Any, Any]:
    """Lazily import TikTokLive client and event types."""
    try:
        from TikTokLive import TikTokLiveClient
        from TikTokLive.events import CommentEvent, GiftEvent
    except ImportError as exc:
        raise TikTokLiveMissingError(MISSING_TIKTOK_MESSAGE) from exc
    return TikTokLiveClient, CommentEvent, GiftEvent


def connect_and_forward(
    username: str,
    bridge_url: str,
    *,
    token: str = "",
    transport: Transport | None = None,
    client_factory: Callable[[str], Any] | None = None,
    comment_event_type: Any = None,
    gift_event_type: Any = None,
) -> None:
    """Connect to a TikTok LIVE room and forward comments and gifts until disconnect."""
    handle = normalize_username(username)
    if client_factory is None or comment_event_type is None or gift_event_type is None:
        client_cls, comment_event_type, gift_event_type = load_tiktok_live()
        factory = client_factory or client_cls
    else:
        factory = client_factory
    client = factory(handle)

    def _forward(payload: dict[str, Any]) -> None:
        post_bridge_event(
            bridge_url,
            payload,
            token=token,
            transport=transport,
        )

    def on_comment(event: object) -> None:
        try:
            _forward(comment_payload_from_event(event))
        except TikTokSidecarError:
            return

    def on_gift(event: object) -> None:
        try:
            payload = gift_payload_from_event(event)
        except TikTokSidecarError:
            return
        if payload is None:
            return
        try:
            _forward(payload)
        except TikTokSidecarError:
            return

    adder = getattr(client, "add_listener", None)
    if callable(adder):
        adder(comment_event_type, on_comment)
        adder(gift_event_type, on_gift)
    else:
        decorator = getattr(client, "on", None)
        if not callable(decorator):
            raise TikTokSidecarError("TikTokLive client cannot register listeners")
        decorator(comment_event_type)(on_comment)
        decorator(gift_event_type)(on_gift)

    runner = getattr(client, "run", None)
    if not callable(runner):
        raise TikTokSidecarError("TikTokLive client cannot start")
    runner()


def run_sidecar(
    username: str,
    *,
    bridge_url: str = DEFAULT_BRIDGE_URL,
    reconnect_seconds: float = DEFAULT_RECONNECT_SECONDS,
    token: str | None = None,
    environ: Mapping[str, str] | None = None,
    transport: Transport | None = None,
    sleeper: Sleeper | None = None,
    max_attempts: int | None = None,
    connect: Callable[..., None] | None = None,
) -> int:
    """Keep forwarding TikTok LIVE events, reconnecting until interrupted."""
    handle = normalize_username(username)
    if not isinstance(bridge_url, str) or not bridge_url.strip():
        raise TikTokSidecarError("bridge_url must be a non-empty string")
    if isinstance(reconnect_seconds, bool) or not isinstance(
        reconnect_seconds, (int, float)
    ):
        raise TikTokSidecarError("reconnect_seconds must be a number")
    wait_seconds = float(reconnect_seconds)
    if not math.isfinite(wait_seconds) or wait_seconds <= 0:
        raise TikTokSidecarError("reconnect_seconds must be greater than 0")
    if max_attempts is not None:
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int):
            raise TikTokSidecarError("max_attempts must be an integer or None")
        if max_attempts < 1:
            raise TikTokSidecarError("max_attempts must be at least 1")
    secret = token if isinstance(token, str) else read_bridge_token(environ=environ)
    sleep = time.sleep if sleeper is None else sleeper
    connector = connect_and_forward if connect is None else connect
    attempts = 0
    while max_attempts is None or attempts < max_attempts:
        attempts += 1
        try:
            connector(
                handle,
                bridge_url.strip(),
                token=secret,
                transport=transport,
            )
        except TikTokLiveMissingError:
            raise
        except KeyboardInterrupt:
            return 0
        except Exception:  # noqa: BLE001
            if max_attempts is not None and attempts >= max_attempts:
                return 1
            sleep(wait_seconds)
            continue
        if max_attempts is not None and attempts >= max_attempts:
            return 0
        sleep(wait_seconds)
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse sidecar CLI flags, falling back to environment variables."""
    parser = argparse.ArgumentParser(
        description="Forward TikTok LIVE comments and gifts to the local Zeus bridge.",
    )
    parser.add_argument("--username", dest="username", default=None)
    parser.add_argument("--bridge-url", dest="bridge_url", default=DEFAULT_BRIDGE_URL)
    parser.add_argument(
        "--reconnect-seconds",
        dest="reconnect_seconds",
        type=float,
        default=DEFAULT_RECONNECT_SECONDS,
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def resolve_username(
    cli_username: str | None,
    *,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Resolve the TikTok handle from CLI or ``ZEUS_TIKTOK_USERNAME``."""
    if isinstance(cli_username, str) and cli_username.strip():
        return normalize_username(cli_username)
    source = os.environ if environ is None else environ
    env_username = source.get(TIKTOK_USERNAME_ENV, "")
    if isinstance(env_username, str) and env_username.strip():
        return normalize_username(env_username)
    raise TikTokSidecarError(
        "username is required via --username or ZEUS_TIKTOK_USERNAME"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the TikTok LIVE sidecar until interrupted."""
    args = parse_args(argv)
    try:
        username = resolve_username(args.username)
        return run_sidecar(
            username,
            bridge_url=args.bridge_url,
            reconnect_seconds=args.reconnect_seconds,
        )
    except TikTokLiveMissingError:
        print(MISSING_TIKTOK_MESSAGE, file=sys.stderr)
        return 1
    except TikTokSidecarError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
