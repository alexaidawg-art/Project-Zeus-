import json
from datetime import datetime
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from zeus.live_schedule import (
    START,
    STATUS,
    STOP,
    LiveSchedule,
    loopback_transport,
    main,
    parse_windows,
)


class Runner:
    def __init__(self) -> None:
        self.live = False
        self.calls: list[str] = []
        self.username: str | None = None
        self.fail_stop = False

    def __call__(self, path: str) -> dict[str, Any]:
        self.calls.append(path)
        if path == START:
            self.live = True
        if path == STOP:
            self.live = self.fail_stop
        return {"is_live": self.live, "tiktok_username": self.username}


def chicago(value: str, *, fold: int = 0) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=ZoneInfo("America/Chicago"), fold=fold)


def test_windows_validation() -> None:
    assert parse_windows(["18:45-24:00", "09:00-09:30"]) == ((540, 570), (1125, 1440))
    for bad in ("9:00-10:00", "09:60-10:00", "23:00-24:01", "25:00-26:00", "22:00-03:00"):
        with pytest.raises(ValueError):
            parse_windows([bad])
    with pytest.raises(ValueError, match="gap"):
        parse_windows(["09:00-09:30", "09:30-10:00"])


def test_controller_starts_and_stops_only_owned_show() -> None:
    runner = Runner()
    scheduler = LiveSchedule(parse_windows(["09:00-09:30"]), runner)
    scheduler.tick(chicago("2026-12-23T08:59:58"))
    scheduler.tick(chicago("2026-12-23T09:00:00"))
    scheduler.tick(chicago("2026-12-23T09:00:05"))
    scheduler.tick(chicago("2026-12-23T09:30:00"))
    assert runner.calls == [STATUS, START, STATUS, STOP]
    assert not runner.live
    scheduler.shutdown()
    assert runner.calls.count(STOP) == 1


def test_manual_stop_is_not_reopened_and_manual_restart_is_not_stopped() -> None:
    runner = Runner()
    scheduler = LiveSchedule(parse_windows(["09:00-09:30"]), runner)
    scheduler.tick(chicago("2026-12-23T08:59:58"))
    scheduler.tick(chicago("2026-12-23T09:00:00"))
    runner.live = False
    scheduler.tick(chicago("2026-12-23T09:00:02"))
    runner.live = True
    scheduler.tick(chicago("2026-12-23T09:30:00"))
    assert runner.calls == [STATUS, START, STATUS]
    assert runner.live


@pytest.mark.parametrize("initial", ["08:57:00", "09:00:00", "09:20:00"])
def test_no_catchup(initial: str) -> None:
    runner = Runner()
    scheduler = LiveSchedule(parse_windows(["09:00-09:30"]), runner)
    scheduler.tick(chicago(f"2026-12-23T{initial}"))
    scheduler.tick(chicago("2026-12-23T09:20:02"))
    assert runner.calls == []


@pytest.mark.parametrize("live,username", [(True, None), (False, "someone")])
def test_never_takes_over_manual_or_platform_runner(live: bool, username: str | None) -> None:
    runner = Runner()
    runner.live = live
    runner.username = username
    scheduler = LiveSchedule(parse_windows(["09:00-09:30"]), runner)
    scheduler.tick(chicago("2026-12-23T08:59:58"))
    scheduler.tick(chicago("2026-12-23T09:00:00"))
    scheduler.tick(chicago("2026-12-23T09:30:00"))
    assert runner.calls == [STATUS]


def test_dst_repeat_does_not_start_twice() -> None:
    runner = Runner()
    scheduler = LiveSchedule(parse_windows(["01:15-01:30"]), runner)
    for fold in (0, 1):
        for time in ("01:14:58", "01:15:00", "01:30:00"):
            scheduler.tick(chicago(f"2026-11-01T{time}", fold=fold))
    assert runner.calls == [STATUS, START, STOP]


def test_failed_stop_retries() -> None:
    runner = Runner()
    scheduler = LiveSchedule(parse_windows(["09:00-09:30"]), runner)
    scheduler.tick(chicago("2026-12-23T08:59:58"))
    scheduler.tick(chicago("2026-12-23T09:00:00"))
    runner.fail_stop = True
    with pytest.raises(RuntimeError, match="did not stop"):
        scheduler.tick(chicago("2026-12-23T09:30:00"))
    runner.fail_stop = False
    scheduler.tick(chicago("2026-12-23T09:30:02"))
    assert runner.calls == [STATUS, START, STOP, STOP]


def test_real_loopback_http_transport() -> None:
    runner = Runner()
    bodies: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def respond(self) -> None:
            content_length = int(self.headers.get("Content-Length", "0"))
            bodies.append(self.rfile.read(content_length))
            body = json.dumps(runner(self.path)).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = respond
        do_POST = respond

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            scheduler = LiveSchedule(
                parse_windows(["09:00-09:30"]), partial(loopback_transport, server.server_port)
            )
            scheduler.tick(chicago("2026-12-23T08:59:58"))
            scheduler.tick(chicago("2026-12-23T09:00:00"))
            scheduler.tick(chicago("2026-12-23T09:30:00"))
        finally:
            server.shutdown()
            thread.join()
    assert runner.calls == [STATUS, START, STOP]
    assert json.loads(bodies[1]) == {"tiktok_username": ""}
    assert not runner.live


def test_cli_is_disabled_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "disabled" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--port", "65536"])
