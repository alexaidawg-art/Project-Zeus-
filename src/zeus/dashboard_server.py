"""Localhost HTTP adapter for the Zeus mobile dashboard."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from zeus.dashboard_service import (
    DashboardAuthError,
    DashboardConflictError,
    DashboardError,
    DashboardNotFoundError,
    DashboardService,
    DashboardValidationError,
    create_demo_dashboard_service,
)
from zeus.live_program import LiveProgram
from zeus.live_speech import LiveSpeechConfigError, live_speech_from_env
from zeus.llm_interface import LLMConfig, LLMConfigurationError
from zeus.openai_compatible_provider import (
    OpenAICompatibleProvider,
    create_github_models_config,
    create_groq_config,
    create_ollama_config,
    create_openrouter_config,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_BODY_BYTES = 65_536
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
INDEX_CONTENT_TYPE = "text/html; charset=utf-8"
JSON_CONTENT_TYPE = "application/json; charset=utf-8"
ASSET_CONTENT_TYPES = {
    ".gif": "image/gif",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
}
SAFE_ASSET_NAME = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)


def default_index_path() -> Path:
    """Return the repository dashboard/index.html path."""
    return Path(__file__).resolve().parents[2] / "dashboard" / "index.html"


def default_overlay_path() -> Path:
    """Return the repository dashboard/live_overlay.html path."""
    return Path(__file__).resolve().parents[2] / "dashboard" / "live_overlay.html"


def default_assets_dir() -> Path:
    """Return the repository dashboard/assets directory."""
    return Path(__file__).resolve().parents[2] / "dashboard" / "assets"


def resolve_asset_file(assets_dir: Path, filename: str) -> Path:
    """Resolve a basename under assets_dir or raise FileNotFoundError."""
    if not isinstance(filename, str) or not filename:
        raise FileNotFoundError("asset not found")
    if filename != Path(filename).name:
        raise FileNotFoundError("asset not found")
    if any(char not in SAFE_ASSET_NAME for char in filename):
        raise FileNotFoundError("asset not found")
    if filename in {".", ".."} or filename.startswith("."):
        raise FileNotFoundError("asset not found")
    candidate = (assets_dir / filename).resolve()
    assets_root = assets_dir.resolve()
    try:
        candidate.relative_to(assets_root)
    except ValueError as exc:
        raise FileNotFoundError("asset not found") from exc
    if not candidate.is_file():
        raise FileNotFoundError("asset not found")
    if candidate.suffix.lower() not in ASSET_CONTENT_TYPES:
        raise FileNotFoundError("asset not found")
    return candidate


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


class DashboardServer:
    """Serve the mobile dashboard and JSON API on a loopback interface."""

    def __init__(
        self,
        service: DashboardService,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        index_path: Path | str | None = None,
        overlay_path: Path | str | None = None,
        assets_dir: Path | str | None = None,
    ) -> None:
        if not isinstance(service, DashboardService):
            raise TypeError("service must be a DashboardService")
        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must be a non-empty string")
        if host not in LOOPBACK_HOSTS:
            raise ValueError("dashboard server must bind to a loopback host")
        if isinstance(port, bool) or not isinstance(port, int):
            raise TypeError("port must be an integer")
        if port < 0 or port > 65535:
            raise ValueError("port must be between 0 and 65535")

        resolved_index = (
            default_index_path() if index_path is None else Path(index_path)
        )
        resolved_overlay = (
            default_overlay_path() if overlay_path is None else Path(overlay_path)
        )
        resolved_assets = (
            default_assets_dir() if assets_dir is None else Path(assets_dir)
        )
        self.service = service
        self.host = host
        self.index_path = resolved_index
        self.overlay_path = resolved_overlay
        self.assets_dir = resolved_assets
        self._lock = threading.Lock()
        handler = _make_handler(self)
        self._httpd = ThreadingHTTPServer((host, port), handler)
        self._httpd.daemon_threads = True
        self._serving = False
        self._closed = False

    @property
    def port(self) -> int:
        """Return the bound TCP port, including ephemeral port 0."""
        return int(self._httpd.server_address[1])

    @property
    def server_address(self) -> tuple[str, int]:
        """Return the bound host and port."""
        address = self._httpd.server_address
        return str(address[0]), int(address[1])

    def serve_forever(self) -> None:
        """Serve requests until shutdown() is called."""
        self._serving = True
        try:
            self._httpd.serve_forever()
        finally:
            self._serving = False

    def shutdown(self) -> None:
        """Stop the HTTP server, live runner, and release the listening socket."""
        if self._closed:
            return
        self.service.stop_live()
        if self._serving:
            self._httpd.shutdown()
        self._httpd.server_close()
        self._closed = True

    def read_index_html(self) -> bytes:
        """Load the dashboard HTML document from disk."""
        if not self.index_path.is_file():
            raise FileNotFoundError(f"dashboard index not found: {self.index_path}")
        return self.index_path.read_bytes()

    def read_overlay_html(self) -> bytes:
        """Load the live overlay HTML document from disk."""
        if not self.overlay_path.is_file():
            raise FileNotFoundError(
                f"dashboard live overlay not found: {self.overlay_path}"
            )
        return self.overlay_path.read_bytes()

    def read_asset(self, filename: str) -> tuple[bytes, str]:
        """Load a host GIF or image from the dedicated assets directory."""
        path = resolve_asset_file(self.assets_dir, filename)
        suffix = path.suffix.lower()
        content_type = ASSET_CONTENT_TYPES.get(suffix)
        if content_type is None:
            raise FileNotFoundError("asset not found")
        return path.read_bytes(), content_type


def _make_handler(dashboard: DashboardServer) -> type[BaseHTTPRequestHandler]:
    class DashboardRequestHandler(BaseHTTPRequestHandler):
        """Route dashboard page and API requests."""

        server_version = "ZeusDashboard/0.2"
        sys_version = ""

        def log_message(self, format: str, *args: object) -> None:
            """Keep test and demo output quiet unless the process wants logs."""
            return

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def do_PUT(self) -> None:
            self._method_not_allowed()

        def do_PATCH(self) -> None:
            self._method_not_allowed()

        def do_DELETE(self) -> None:
            self._method_not_allowed()

        def do_HEAD(self) -> None:
            self._method_not_allowed()

        def do_OPTIONS(self) -> None:
            self._method_not_allowed()

        def _dispatch(self, method: str) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            query = parse_qs(parsed.query, keep_blank_values=True)

            try:
                if method == "GET" and path in {"/", "/index.html"}:
                    self._send_index()
                    return
                if method == "GET" and path in {"/live", "/live_overlay.html"}:
                    self._send_overlay()
                    return
                if method == "GET" and path.startswith("/assets/"):
                    self._send_asset(path[len("/assets/") :])
                    return
                if path.startswith("/api/"):
                    self._dispatch_api(method, path, query)
                    return
                self._send_error(404, "not found")
            except _HandledResponse:
                return
            except DashboardValidationError as exc:
                self._send_error(400, str(exc))
            except DashboardNotFoundError as exc:
                self._send_error(404, str(exc))
            except DashboardAuthError as exc:
                self._send_error(401, str(exc))
            except DashboardConflictError as exc:
                self._send_error(409, str(exc))
            except DashboardError as exc:
                self._send_error(400, str(exc))
            except FileNotFoundError as exc:
                self._send_error(404, str(exc))

        def _dispatch_api(
            self,
            method: str,
            path: str,
            query: dict[str, list[str]],
        ) -> None:
            if path == "/api/overview":
                self._require_method(method, "GET")
                self._send_json(200, self._read(dashboard.service.get_overview))
                return
            if path == "/api/agents":
                self._require_method(method, "GET")
                self._send_json(200, self._read(dashboard.service.list_agents))
                return
            if path == "/api/tasks":
                self._require_method(method, "GET")
                status = _single_query(query, "status")
                self._send_json(
                    200,
                    self._read(lambda: dashboard.service.list_tasks(status)),
                )
                return
            if path == "/api/history":
                self._require_method(method, "GET")
                self._send_json(
                    200,
                    self._read(dashboard.service.get_execution_history),
                )
                return
            if path == "/api/activity":
                self._require_method(method, "GET")
                limit = _parse_limit(query)
                errors_only = _parse_errors_only(query)
                self._send_json(
                    200,
                    self._read(
                        lambda: dashboard.service.get_activity(
                            limit=limit,
                            errors_only=errors_only,
                        )
                    ),
                )
                return
            if path == "/api/config":
                self._require_method(method, "GET")
                self._send_json(200, self._read(dashboard.service.get_config))
                return
            if path == "/api/live/state":
                self._require_method(method, "GET")
                self._send_json(200, self._read(dashboard.service.get_live_state))
                return
            if path.startswith("/api/live/audio/"):
                self._require_method(method, "GET")
                filename = path.removeprefix("/api/live/audio/")
                audio_body = dashboard.service.read_live_audio(filename)
                self._send_audio(audio_body)
                return
            if path == "/api/live/comment":
                self._require_method(method, "POST")
                body = self._read_json_body()
                display_name = body.get("display_name")
                text = body.get("text")
                gift_coins = body.get("gift_coins", 0)
                is_super_fan = body.get("is_super_fan", False)
                if not isinstance(display_name, str):
                    raise DashboardValidationError(
                        "display_name must be a non-empty string"
                    )
                if not isinstance(text, str):
                    raise DashboardValidationError("text must be a non-empty string")
                result = self._write(
                    lambda: dashboard.service.ingest_live_comment(
                        display_name,
                        text,
                        gift_coins,
                        is_super_fan,
                    )
                )
                self._send_json(200, result)
                return
            if path == "/api/live/next":
                self._require_method(method, "POST")
                if self.headers.get("Content-Length") not in {None, "0"}:
                    self._read_json_body()
                result = self._write(dashboard.service.advance_live_turn)
                self._send_json(200, result)
                return
            if path == "/api/live/bridge/status":
                self._require_method(method, "GET")
                self._send_json(200, self._read(dashboard.service.get_bridge_status))
                return
            if path == "/api/live/bridge/tiktok":
                self._require_method(method, "POST")
                body = self._read_json_body()
                token = self.headers.get("X-Zeus-Bridge-Token")
                client_host = self.client_address[0] if self.client_address else "127.0.0.1"
                result = self._write(
                    lambda: dashboard.service.ingest_tiktok_bridge(
                        body,
                        token=token,
                        client_host=str(client_host),
                    )
                )
                self._send_json(200, result)
                return
            if path == "/api/live/go-live":
                self._require_method(method, "POST")
                body = self._read_optional_json_body()
                username = body.get("tiktok_username")
                if username is not None and not isinstance(username, str):
                    raise DashboardValidationError(
                        "tiktok_username must be a string or omitted"
                    )
                result = self._write(
                    lambda: dashboard.service.go_live(username),
                )
                self._send_json(200, result)
                return
            if path == "/api/live/stop":
                self._require_method(method, "POST")
                if self.headers.get("Content-Length") not in {None, "0"}:
                    self._read_json_body()
                result = self._write(dashboard.service.stop_live)
                self._send_json(200, result)
                return
            if path == "/api/live/runner/status":
                self._require_method(method, "GET")
                self._send_json(
                    200,
                    self._read(dashboard.service.get_runner_status),
                )
                return

            task_id, action = _parse_task_path(path)
            if task_id is None:
                self._send_error(404, "not found")
                return
            if action is None:
                self._require_method(method, "GET")
                self._send_json(
                    200,
                    self._read(lambda: dashboard.service.get_task(task_id)),
                )
                return
            if action == "approve":
                self._require_method(method, "POST")
                body = self._read_json_body()
                approver = body.get("approver")
                reason = body.get("reason")
                enqueue = body.get("enqueue", True)
                if not isinstance(approver, str):
                    raise DashboardValidationError(
                        "approver must be a non-empty string"
                    )
                if reason is not None and not isinstance(reason, str):
                    raise DashboardValidationError("reason must be a string")
                if not isinstance(enqueue, bool):
                    raise DashboardValidationError("enqueue must be a boolean")
                result = self._write(
                    lambda: dashboard.service.approve_task(
                        task_id,
                        approver,
                        reason,
                        enqueue,
                    )
                )
                self._send_json(200, result)
                return
            if action == "reject":
                self._require_method(method, "POST")
                body = self._read_json_body()
                reviewer = body.get("reviewer")
                reason = body.get("reason")
                if not isinstance(reviewer, str):
                    raise DashboardValidationError(
                        "reviewer must be a non-empty string"
                    )
                if not isinstance(reason, str):
                    raise DashboardValidationError(
                        "reason must be a non-empty string"
                    )
                result = self._write(
                    lambda: dashboard.service.reject_task(
                        task_id,
                        reviewer,
                        reason,
                    )
                )
                self._send_json(200, result)
                return

            self._send_error(404, "not found")

        def _read(self, callback: Any) -> dict[str, Any]:
            with dashboard._lock:
                result = callback()
            if not isinstance(result, dict):
                raise DashboardError("dashboard response must be an object")
            return result

        def _write(self, callback: Any) -> dict[str, Any]:
            return self._read(callback)

        def _require_method(self, actual: str, expected: str) -> None:
            if actual != expected:
                self._method_not_allowed()
                raise _HandledResponse

        def _method_not_allowed(self) -> None:
            self._send_error(405, "method not allowed")

        def _send_index(self) -> None:
            self._send_html(dashboard.read_index_html())

        def _send_overlay(self) -> None:
            self._send_html(dashboard.read_overlay_html())

        def _send_asset(self, filename: str) -> None:
            body, content_type = dashboard.read_asset(filename)
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _send_audio(self, body: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, body: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", INDEX_CONTENT_TYPE)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = _json_bytes(payload)
            self.send_response(status)
            self.send_header("Content-Type", JSON_CONTENT_TYPE)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _send_error(self, status: int, message: str) -> None:
            self._send_json(status, {"error": message, "status": status})

        def _read_optional_json_body(self) -> dict[str, Any]:
            length_header = self.headers.get("Content-Length")
            if length_header in {None, "0"}:
                return {}
            return self._read_json_body()

        def _read_json_body(self) -> dict[str, Any]:
            length_header = self.headers.get("Content-Length")
            if length_header is None:
                raise DashboardValidationError("Content-Length is required")
            try:
                length = int(length_header)
            except ValueError as exc:
                raise DashboardValidationError(
                    "Content-Length must be an integer"
                ) from exc
            if length < 0:
                raise DashboardValidationError("Content-Length must be non-negative")
            if length > MAX_BODY_BYTES:
                self.rfile.read(min(length, MAX_BODY_BYTES + 1024))
                raise DashboardValidationError("request body exceeds size limit")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise DashboardValidationError("request body is incomplete")
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise DashboardValidationError("request body must be valid JSON") from exc
            if not isinstance(payload, dict):
                raise DashboardValidationError("request body must be a JSON object")
            return payload

    return DashboardRequestHandler


class _HandledResponse(Exception):
    """Internal signal that a response has already been written."""


def _single_query(query: dict[str, list[str]], name: str) -> str | None:
    values = query.get(name)
    if not values:
        return None
    if len(values) != 1:
        raise DashboardValidationError(f"{name} must be provided once")
    value = values[0]
    return value if value != "" else None


def _parse_limit(query: dict[str, list[str]]) -> int:
    raw = _single_query(query, "limit")
    if raw is None:
        return 50
    try:
        return int(raw)
    except ValueError as exc:
        raise DashboardValidationError("limit must be an integer") from exc


def _parse_errors_only(query: dict[str, list[str]]) -> bool:
    raw = _single_query(query, "errors_only")
    if raw is None:
        return False
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    raise DashboardValidationError("errors_only must be a boolean")


def _parse_task_path(path: str) -> tuple[str | None, str | None]:
    prefix = "/api/tasks/"
    if not path.startswith(prefix):
        return None, None
    remainder = path[len(prefix) :]
    if not remainder:
        return None, None
    parts = remainder.split("/")
    if len(parts) == 1 and parts[0]:
        return parts[0], None
    if len(parts) == 2 and parts[0] and parts[1]:
        return parts[0], parts[1]
    return None, None


def parse_dashboard_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse dashboard CLI flags for host, port, and optional go-live."""
    parser = argparse.ArgumentParser(
        description="Run the local Zeus dashboard and optional automatic live show.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--go-live", dest="go_live", action="store_true")
    parser.add_argument("--tiktok-user", dest="tiktok_user", default=None)
    return parser.parse_args(list(argv) if argv is not None else None)


def _env_tiktok_username() -> str | None:
    value = os.environ.get("ZEUS_TIKTOK_USERNAME", "")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def create_dashboard_service_from_env(
    environ: Mapping[str, str] | None = None,
) -> DashboardService:
    """Select a configured live model; never silently fall back after explicit selection."""
    source = os.environ if environ is None else environ
    speech = live_speech_from_env(source)
    program_setting = source.get("ZEUS_LIVE_PROGRAM", "0").strip()
    if program_setting not in {"0", "1"}:
        raise LLMConfigurationError("ZEUS_LIVE_PROGRAM must be 0 or 1")
    try:
        program = (
            LiveProgram(
                source.get("ZEUS_SHOW_TIMEZONE", "UTC"),
                topic_override=source.get("ZEUS_SHOW_TOPIC") or None,
            )
            if program_setting == "1"
            else None
        )
    except ValueError as exc:
        raise LLMConfigurationError(str(exc)) from exc
    selection = source.get("ZEUS_LLM_PROVIDER", "mock").strip().lower()
    model = source.get("ZEUS_LLM_MODEL")
    if selection == "mock":
        if model is not None:
            raise LLMConfigurationError("ZEUS_LLM_MODEL requires a real ZEUS_LLM_PROVIDER")
        return create_demo_dashboard_service(live_speech=speech, live_program=program)

    presets = {
        "github-models": create_github_models_config,
        "groq": create_groq_config,
        "ollama": create_ollama_config,
        "openrouter": create_openrouter_config,
    }
    if selection not in presets:
        raise LLMConfigurationError(
            "ZEUS_LLM_PROVIDER must be mock, github-models, groq, ollama, or openrouter"
        )
    adapter_config = presets[selection]()
    if model is not None:
        adapter_config = replace(adapter_config, default_model=model)
    provider = OpenAICompatibleProvider(adapter_config, environ=source)
    if not provider.is_available():
        raise LLMConfigurationError(
            f"{selection} requires a non-empty {adapter_config.api_key_env_var}"
        )
    config = LLMConfig(
        provider_name=adapter_config.provider_name,
        model_name=adapter_config.default_model,
        max_response_chars=2_000,
    )
    return create_demo_dashboard_service(
        live_provider=provider, live_config=config, live_speech=speech, live_program=program
    )


def main(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    argv: Sequence[str] | None = None,
    *,
    go_live: bool = False,
    tiktok_user: str | None = None,
) -> None:
    """Run the dashboard with the configured live provider until interrupted."""
    resolved_host = host
    resolved_port = port
    resolved_go_live = go_live
    resolved_user = tiktok_user if tiktok_user is not None else _env_tiktok_username()
    if argv is not None:
        args = parse_dashboard_args(argv)
        resolved_host = args.host
        resolved_port = args.port
        resolved_go_live = bool(args.go_live)
        if args.tiktok_user:
            resolved_user = args.tiktok_user
    service = create_dashboard_service_from_env()
    if resolved_user:
        service.configure_live_runner(tiktok_username=resolved_user)
    server = DashboardServer(service, host=resolved_host, port=resolved_port)
    bound_host, bound_port = server.server_address
    print(f"Zeus dashboard: http://{bound_host}:{bound_port}/")
    print(f"Zeus live overlay: http://{bound_host}:{bound_port}/live")
    if resolved_go_live:
        service.go_live(resolved_user)
        print("Zeus live show runner is active.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Zeus dashboard.")
    finally:
        service.stop_live()
        server.shutdown()


if __name__ == "__main__":
    try:
        main(argv=sys.argv[1:])
    except LLMConfigurationError as exc:
        raise SystemExit(f"Zeus LLM configuration: {exc}") from None
    except LiveSpeechConfigError as exc:
        raise SystemExit(f"Zeus voice configuration: {exc}") from None
