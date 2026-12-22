"""Opt-in wall-clock scheduling for a private Zeus show runner."""

from __future__ import annotations

import argparse
import http.client
import json
import re
import signal
import sys
from collections.abc import Callable
from datetime import UTC, date, datetime
from itertools import pairwise
from threading import Event
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

Window = tuple[int, int]
Slot = tuple[date, Window]
Transport = Callable[[str], dict[str, Any]]
WINDOW_PATTERN = re.compile(r"([0-9]{2}):([0-9]{2})-([0-9]{2}):([0-9]{2})")
START_GRACE_SECONDS = 10
POLL_SECONDS = 2
STATUS = "/api/live/runner/status"
START = "/api/live/go-live"
STOP = "/api/live/stop"


def parse_windows(values: list[str]) -> tuple[Window, ...]:
    """Parse disjoint daily wall-clock windows; 24:00 is allowed as an end."""
    windows: list[Window] = []
    for value in values:
        match = WINDOW_PATTERN.fullmatch(value)
        if match is None:
            raise ValueError("expected a daily window in HH:MM-HH:MM format")
        sh, sm, eh, em = map(int, match.groups())
        if sh > 23 or sm > 59 or eh > 24 or em > 59 or (eh == 24 and em != 0):
            raise ValueError("invalid time in daily window")
        start, end = 60 * sh + sm, 60 * eh + em
        if start >= end:
            raise ValueError("daily windows must end after they start")
        windows.append((start, end))
    windows.sort()
    if any(a[1] >= b[0] for a, b in pairwise(windows)):
        raise ValueError("daily windows need a gap between them")
    return tuple(windows)


def loopback_transport(port: int, path: str) -> dict[str, Any]:
    """Contact only IPv4 loopback; never use a proxy or follow redirects."""
    if path not in (STATUS, START, STOP):
        raise ValueError("unknown runner route")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        method = "GET" if path == STATUS else "POST"
        # Blank explicitly disables comment-sidecar startup, unlike omission.
        body = '{"tiktok_username":""}' if path == START else None
        conn.request(method, path, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"runner returned HTTP {response.status}")
        data = json.loads(response.read(65536))
        if not isinstance(data, dict) or not isinstance(data.get("is_live"), bool):
            raise TypeError("unexpected runner response")
        return data
    finally:
        conn.close()


class LiveSchedule:
    """Start at an observed window opening, never retry starts or claim manual shows."""

    def __init__(self, windows: tuple[Window, ...], send: Transport) -> None:
        self.windows = windows
        self.send = send
        self.previous: datetime | None = None
        self.owned: Slot | None = None
        self.attempts: set[Slot] = set()

    def tick(self, now: datetime) -> None:
        """Advance with an aware datetime already converted to the show timezone."""
        if now.utcoffset() is None:
            raise ValueError("schedule clock must include a timezone")
        prior, self.previous = self.previous, now
        minute = now.hour * 60 + now.minute
        self.attempts = {slot for slot in self.attempts if slot[0] == now.date()}
        if self.owned is not None:
            day, (start, end) = self.owned
            if day != now.date() or not start <= minute < end:
                self.shutdown()
            elif not self.send(STATUS)["is_live"]:
                self.owned = None
            return
        if prior is None or now.fold:
            return
        elapsed = now.astimezone(UTC) - prior.astimezone(UTC)
        if not 0 < elapsed.total_seconds() <= START_GRACE_SECONDS:
            return
        for window in self.windows:
            start, _ = window
            slot = now.date(), window
            boundary = now.replace(hour=start // 60, minute=start % 60, second=0, microsecond=0)
            if (
                minute == start and now.second < START_GRACE_SECONDS
                and prior < boundary and slot not in self.attempts
            ):
                self.attempts.add(slot)
                status = self.send(STATUS)
                if status["is_live"] or status.get("tiktok_username") or status.get(
                    "sidecar_running"
                ):
                    return
                # Own an ambiguous result so exit/close still attempts a stop.
                self.owned = slot
                result = self.send(START)
                if not result["is_live"]:
                    self.owned = None
                return

    def shutdown(self) -> None:
        """Stop only a session this process started; retry failed stops on later ticks."""
        if self.owned is not None:
            if self.send(STOP)["is_live"]:
                raise RuntimeError("scheduled runner did not stop")
            self.owned = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", action="append", default=[], metavar="HH:MM-HH:MM")
    parser.add_argument("--timezone", default="UTC", metavar="AREA/CITY")
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args(argv)
    try:
        windows = parse_windows(args.window)
        zone = ZoneInfo(args.timezone)
        if not 1 <= args.port <= 65535:
            raise ValueError("port must be between 1 and 65535")
    except (ValueError, ZoneInfoNotFoundError) as exc:
        parser.error(str(exc))
    if not windows:
        print("Zeus schedule disabled: no windows configured.")
        return 0

    scheduler = LiveSchedule(windows, lambda path: loopback_transport(args.port, path))
    stop = Event()

    def on_signal(_sig: int, _frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    while not stop.is_set():
        try:
            scheduler.tick(datetime.now(zone))
        except (OSError, RuntimeError, TypeError, ValueError, http.client.HTTPException) as exc:
            print(f"Zeus schedule: {type(exc).__name__}: {exc}", file=sys.stderr)
        stop.wait(POLL_SECONDS)
    try:
        scheduler.shutdown()
    except (OSError, RuntimeError, TypeError, ValueError, http.client.HTTPException) as exc:
        print(f"Zeus schedule could not stop runner: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
