"""Loopback HTTP tests for the Zeus dashboard server."""

from __future__ import annotations

import http.client
import json
import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from zeus.agent import create_zeus_agent
from zeus.approval_manager import ApprovalManager
from zeus.dashboard import DashboardServer as ExportedServer
from zeus.dashboard import create_demo_dashboard_service as exported_demo
from zeus.dashboard_server import (
    DashboardServer,
    _parse_task_path,
    default_index_path,
    main,
)
from zeus.dashboard_service import DashboardError, DashboardService, create_demo_dashboard_service
from zeus.event_log import EventLog
from zeus.task import Task
from zeus.task_queue import TaskQueue

INDEX_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "index.html"


@pytest.fixture
def live_server() -> Iterator[DashboardServer]:
    server = DashboardServer(create_demo_dashboard_service(), port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)


def request_json(
    server: DashboardServer,
    path: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    url = f"http://127.0.0.1:{server.port}{path}"
    data = raw_body
    request_headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        request_headers["Content-Type"] = "application/json"
    if headers:
        request_headers.update(headers)
    request = Request(url, data=data, headers=request_headers, method=method)
    try:
        with urlopen(request, timeout=2) as response:
            body = json.loads(response.read().decode("utf-8"))
            return response.status, body, dict(response.headers)
    except HTTPError as exc:
        body = json.loads(exc.read().decode("utf-8"))
        return exc.code, body, dict(exc.headers)


def request_text(server: DashboardServer, path: str) -> tuple[int, str, dict[str, str]]:
    url = f"http://127.0.0.1:{server.port}{path}"
    with urlopen(url, timeout=2) as response:
        return response.status, response.read().decode("utf-8"), dict(response.headers)


def test_default_index_path_points_at_dashboard_html() -> None:
    assert default_index_path() == INDEX_PATH
    assert INDEX_PATH.is_file()
    assert ExportedServer is DashboardServer
    assert exported_demo is create_demo_dashboard_service


def test_server_rejects_non_loopback_and_invalid_bind_values() -> None:
    service = create_demo_dashboard_service()
    with pytest.raises(TypeError, match="DashboardService"):
        DashboardServer(object(), port=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="loopback"):
        DashboardServer(service, host="0.0.0.0", port=0)
    with pytest.raises(ValueError, match="host"):
        DashboardServer(service, host=" ", port=0)
    with pytest.raises(TypeError, match="port"):
        DashboardServer(service, port=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="port"):
        DashboardServer(service, port=70000)


def test_get_index_serves_mobile_viewport_html(live_server: DashboardServer) -> None:
    for path in ("/", "/index.html"):
        status, body, headers = request_text(live_server, path)
        assert status == 200
        assert "text/html" in headers.get("Content-Type", "")
        assert headers.get("Cache-Control") == "no-store"
        assert 'name="viewport"' in body
        assert "width=device-width" in body
        assert "Zeus Control Center" in body
        assert "innerHTML" not in body
        assert "https://" not in body
        assert "cdn." not in body.lower()


def test_get_api_endpoints_return_expected_json(live_server: DashboardServer) -> None:
    endpoints = (
        "/api/overview",
        "/api/agents",
        "/api/tasks",
        "/api/tasks?status=awaiting_approval",
        "/api/history",
        "/api/activity",
        "/api/activity?errors_only=true&limit=5",
        "/api/config",
        "/api/tasks/task-await-dev",
    )
    for path in endpoints:
        status, body, headers = request_json(live_server, path)
        assert status == 200, path
        assert headers.get("Cache-Control") == "no-store"
        assert isinstance(body, dict)

    _, overview, _ = request_json(live_server, "/api/overview")
    assert overview["awaiting_approval"] >= 1
    _, tasks, _ = request_json(live_server, "/api/tasks?status=failed")
    assert tasks["tasks"]
    assert all(task["status"] == "failed" for task in tasks["tasks"])
    _, detail, _ = request_json(live_server, "/api/tasks/task-failed-commerce")
    assert detail["error_record"]["error_type"] == "RuntimeError"
    _, config, _ = request_json(live_server, "/api/config")
    assert config["secrets_exposed"] is False
    assert "api_key" not in json.dumps(config)
    _, activity, _ = request_json(
        live_server, "/api/activity?errors_only=1&limit=3"
    )
    assert activity["errors_only"] is True
    assert len(activity["events"]) <= 3


def test_approve_and_reject_enforce_approval_manager_rules(
    live_server: DashboardServer,
) -> None:
    status, approved, _ = request_json(
        live_server,
        "/api/tasks/task-await-dev/approve",
        method="POST",
        payload={"approver": "alex", "reason": "ok"},
    )
    assert status == 200
    assert approved["status"] == "approved"
    assert approved["queued"] is True

    status, conflict, _ = request_json(
        live_server,
        "/api/tasks/task-await-dev/approve",
        method="POST",
        payload={"approver": "alex"},
    )
    assert status == 409
    assert "error" in conflict

    status, rejected, _ = request_json(
        live_server,
        "/api/tasks/task-await-commerce/reject",
        method="POST",
        payload={"reviewer": "alex", "reason": "hold"},
    )
    assert status == 200
    assert rejected["status"] == "rejected"

    status, missing, _ = request_json(
        live_server,
        "/api/tasks/does-not-exist/approve",
        method="POST",
        payload={"approver": "alex"},
    )
    assert status == 404
    assert "unknown task" in missing["error"]

    status, invalid, _ = request_json(
        live_server,
        "/api/tasks/task-queued-system/approve",
        method="POST",
        payload={"approver": "alex"},
    )
    assert status == 409
    assert invalid["status"] == 409


def test_post_validation_and_method_errors(live_server: DashboardServer) -> None:
    status, body, _ = request_json(
        live_server,
        "/api/tasks/task-await-dev/approve",
        method="POST",
        payload={"approver": ""},
    )
    assert status == 400
    assert "approver" in body["error"]

    status, body, _ = request_json(
        live_server,
        "/api/tasks/task-await-dev/reject",
        method="POST",
        payload={"reviewer": "alex"},
    )
    assert status == 400

    status, body, _ = request_json(
        live_server,
        "/api/tasks/task-await-dev/approve",
        method="POST",
        raw_body=b"{not-json",
        headers={"Content-Type": "application/json"},
    )
    assert status == 400
    assert "JSON" in body["error"]

    status, body, _ = request_json(
        live_server,
        "/api/tasks/task-await-dev/approve",
        method="POST",
        raw_body=b'["nope"]',
        headers={"Content-Type": "application/json"},
    )
    assert status == 400

    status, _, _ = request_json(live_server, "/api/overview", method="POST", payload={})
    assert status == 405

    status, _, _ = request_json(
        live_server,
        "/api/tasks/task-await-dev/approve",
        method="GET",
    )
    assert status == 405

    status, body, _ = request_json(live_server, "/api/tasks?status=bogus")
    assert status == 400

    status, body, _ = request_json(live_server, "/api/activity?limit=nope")
    assert status == 400

    status, body, _ = request_json(live_server, "/api/activity?errors_only=maybe")
    assert status == 400

    status, body, _ = request_json(live_server, "/missing")
    assert status == 404


def test_missing_content_length_and_oversized_body(
    live_server: DashboardServer,
) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", live_server.port, timeout=2)
    connection.putrequest("POST", "/api/tasks/task-await-dev/approve")
    connection.endheaders()
    response = connection.getresponse()
    payload = json.loads(response.read().decode("utf-8"))
    connection.close()
    assert response.status == 400
    assert "Content-Length" in payload["error"]

    oversized = b"{" + (b"a" * 70_000) + b"}"
    status, body, _ = request_json(
        live_server,
        "/api/tasks/task-await-dev/approve",
        method="POST",
        raw_body=oversized,
        headers={"Content-Type": "application/json"},
    )
    assert status == 400
    assert "size limit" in body["error"]


def test_unauthorized_enqueue_returns_conflict() -> None:
    event_log = EventLog()
    manager = ApprovalManager(event_log=event_log)
    service = DashboardService(
        approval_manager=manager,
        task_queue=TaskQueue(event_log=event_log),
        event_log=event_log,
        agents=(create_zeus_agent(),),
    )
    task = Task(
        task_id="blocked-commerce",
        task_type="commerce",
        description="Should not enqueue",
        assigned_agent="zeus",
        priority=1,
    )
    manager.request_approval(task)
    service.track_task(task)
    server = DashboardServer(service, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, body, _ = request_json(
            server,
            "/api/tasks/blocked-commerce/approve",
            method="POST",
            payload={"approver": "alex"},
        )
        assert status == 409
        assert "not authorized" in body["error"]
        assert task.status.value == "awaiting_approval"
    finally:
        server.shutdown()
        thread.join(timeout=2)


def test_missing_index_returns_not_found(tmp_path: Path) -> None:
    server = DashboardServer(
        create_demo_dashboard_service(),
        port=0,
        index_path=tmp_path / "missing.html",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=2)
        connection.request("GET", "/")
        response = connection.getresponse()
        payload = json.loads(response.read().decode("utf-8"))
        connection.close()
        assert response.status == 404
        assert "not found" in payload["error"]
    finally:
        server.shutdown()
        thread.join(timeout=2)


def test_main_runs_demo_server_until_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: dict[str, int] = {}

    def fake_serve(self: DashboardServer) -> None:
        started["port"] = self.port
        raise KeyboardInterrupt

    monkeypatch.setattr(DashboardServer, "serve_forever", fake_serve)
    main(port=0)
    assert started["port"] > 0


def test_unsupported_methods_are_rejected(live_server: DashboardServer) -> None:
    for method in ("PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"):
        connection = http.client.HTTPConnection(
            "127.0.0.1", live_server.port, timeout=2
        )
        connection.request(method, "/api/overview")
        response = connection.getresponse()
        body = response.read()
        connection.close()
        assert response.status == 405
        if method != "HEAD":
            payload = json.loads(body.decode("utf-8"))
            assert payload["error"] == "method not allowed"

    live_server.shutdown()
    live_server.shutdown()


def test_additional_request_validation_paths(live_server: DashboardServer) -> None:
    status, _, _ = request_json(
        live_server,
        "/api/tasks/task-await-dev/approve",
        method="POST",
        payload={"approver": 12},
    )
    assert status == 400

    status, _, _ = request_json(
        live_server,
        "/api/tasks/task-await-dev/approve",
        method="POST",
        payload={"approver": "alex", "reason": 12},
    )
    assert status == 400

    status, _, _ = request_json(
        live_server,
        "/api/tasks/task-await-dev/approve",
        method="POST",
        payload={"approver": "alex", "enqueue": "yes"},
    )
    assert status == 400

    status, _, _ = request_json(
        live_server,
        "/api/tasks/task-await-dev/reject",
        method="POST",
        payload={"reviewer": 5, "reason": "no"},
    )
    assert status == 400

    status, body, _ = request_json(live_server, "/api/activity?errors_only=false")
    assert status == 200
    assert body["errors_only"] is False

    status, _, _ = request_json(live_server, "/api/tasks?status=pending&status=failed")
    assert status == 400

    status, _, _ = request_json(live_server, "/api/tasks/")
    assert status == 404

    status, _, _ = request_json(live_server, "/api/unknown")
    assert status == 404

    status, _, _ = request_json(live_server, "/api/tasks/task-await-dev/explode")
    assert status == 404

    connection = http.client.HTTPConnection("127.0.0.1", live_server.port, timeout=2)
    connection.putrequest("POST", "/api/tasks/task-await-dev/approve")
    connection.putheader("Content-Length", "abc")
    connection.endheaders()
    response = connection.getresponse()
    payload = json.loads(response.read().decode("utf-8"))
    connection.close()
    assert response.status == 400
    assert "integer" in payload["error"]

    connection = http.client.HTTPConnection("127.0.0.1", live_server.port, timeout=2)
    connection.putrequest("POST", "/api/tasks/task-await-dev/approve")
    connection.putheader("Content-Length", "-1")
    connection.endheaders()
    response = connection.getresponse()
    payload = json.loads(response.read().decode("utf-8"))
    connection.close()
    assert response.status == 400
    assert "non-negative" in payload["error"]

    sock = socket.create_connection(("127.0.0.1", live_server.port), timeout=2)
    sock.sendall(
        b"POST /api/tasks/task-await-dev/approve HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Length: 20\r\n"
        b"\r\n"
        b"{}"
    )
    sock.shutdown(socket.SHUT_WR)
    raw = b""
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            break
        raw += chunk
    sock.close()
    assert b"400" in raw.split(b"\r\n", 1)[0]
    assert b"incomplete" in raw


def test_parse_task_path_edge_cases() -> None:
    assert _parse_task_path("/api/overview") == (None, None)
    assert _parse_task_path("/api/tasks/") == (None, None)
    assert _parse_task_path("/api/tasks/abc") == ("abc", None)
    assert _parse_task_path("/api/tasks/abc/approve") == ("abc", "approve")
    assert _parse_task_path("/api/tasks/abc/nope") == ("abc", "nope")
    assert _parse_task_path("/api/tasks/abc/approve/extra") == (None, None)


def test_dashboard_error_from_service_maps_to_bad_request(
    live_server: DashboardServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom() -> dict[str, object]:
        raise DashboardError("broken read")

    monkeypatch.setattr(live_server.service, "get_overview", boom)
    status, body, _ = request_json(live_server, "/api/overview")
    assert status == 400
    assert body["error"] == "broken read"


def test_non_object_service_response_maps_to_bad_request(
    live_server: DashboardServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(live_server.service, "get_overview", lambda: ["nope"])
    status, body, _ = request_json(live_server, "/api/overview")
    assert status == 400
    assert "object" in body["error"]
