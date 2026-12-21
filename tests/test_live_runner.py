"""Offline tests for the automatic go-live runner and TikTok sidecar."""

from __future__ import annotations

import importlib.util
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from zeus.approval_manager import ApprovalManager
from zeus.dashboard_server import DashboardServer, parse_dashboard_args
from zeus.dashboard_server import main as dashboard_main
from zeus.dashboard_service import (
    DashboardConflictError,
    DashboardService,
    DashboardValidationError,
    create_demo_dashboard_service,
)
from zeus.event_log import EventLog
from zeus.live_host import HostPersona, LiveShowEngine, ViewerComment
from zeus.live_runner import (
    LIVE_SHOW_STARTED,
    LIVE_SHOW_STOPPED,
    LiveRunnerConfig,
    LiveRunnerValidationError,
    LiveShowRunner,
    default_decide_should_respond,
    default_sidecar_launcher,
    default_sidecar_script_path,
    normalize_tiktok_username,
    talking_duration_seconds,
    validate_bridge_url,
)
from zeus.llm_interface import LLMClient, LLMConfig
from zeus.mock_provider import MockProvider
from zeus.task_queue import TaskQueue

SIDECAR_PATH = Path(__file__).resolve().parents[1] / "scripts" / "tiktok_sidecar.py"
SECRET_TOKEN = "super-secret-bridge-token"


def load_sidecar() -> Any:
    spec = importlib.util.spec_from_file_location("tiktok_sidecar", SIDECAR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EpochClock:
    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeProcess:
    def __init__(self, *, hang_on_wait: bool = False) -> None:
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False
        self.wait_calls = 0
        self.hang_on_wait = hang_on_wait

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if not self.hang_on_wait:
            self.returncode = 0

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        if self.hang_on_wait and not self.killed:
            raise TimeoutError("sidecar did not exit")
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9
        self.hang_on_wait = False


class RecordingLauncher:
    def __init__(self, process: FakeProcess | None = None) -> None:
        self.calls: list[list[str]] = []
        self.process = process or FakeProcess()
        self.error: Exception | None = None

    def __call__(self, argv: list[str]) -> FakeProcess:
        self.calls.append(list(argv))
        if self.error is not None:
            raise self.error
        if self.process.poll() is not None:
            self.process = FakeProcess()
        return self.process


def make_engine(
    *,
    responses: object = "Hello Ada, glad you are here today.",
    clock: EpochClock | None = None,
    event_log: EventLog | None = None,
) -> tuple[LiveShowEngine, EpochClock, EventLog]:
    used_clock = clock or EpochClock()
    log = event_log or EventLog()
    engine = LiveShowEngine(
        LLMClient(
            LLMConfig(
                provider_name="mock",
                model_name="mock-model",
                max_prompt_chars=8_000,
                max_response_chars=2_000,
            ),
            provider=MockProvider(
                "mock",
                model_name="mock-model",
                responses=responses,  # type: ignore[arg-type]
            ),
        ),
        HostPersona(name="Zeus", system_prompt="Stay warm, brief, and safe."),
        clock=used_clock,
        event_log=log,
    )
    return engine, used_clock, log


def enqueue(engine: LiveShowEngine, text: str = "Hello Zeus", comment_id: str = "c-1") -> None:
    engine.ingest_comment(
        ViewerComment(
            comment_id=comment_id,
            viewer_id="ada",
            display_name="Ada",
            text=text,
            timestamp=1_000.0,
        )
    )


def make_runner(
    *,
    engine: LiveShowEngine | None = None,
    config: LiveRunnerConfig | None = None,
    launcher: RecordingLauncher | None = None,
    decide: Any = None,
    event_log: EventLog | None = None,
    clock: EpochClock | None = None,
) -> tuple[LiveShowRunner, LiveShowEngine, EpochClock, EventLog, RecordingLauncher]:
    used_engine, used_clock, log = make_engine(clock=clock, event_log=event_log)
    if engine is not None:
        used_engine = engine
    used_launcher = launcher or RecordingLauncher()
    runner = LiveShowRunner(
        used_engine,
        config or LiveRunnerConfig(min_turn_gap_seconds=3.0),
        event_log=log,
        clock=used_clock,
        decide_should_respond=decide,
        sidecar_launcher=used_launcher,
        sidecar_script=SIDECAR_PATH,
    )
    return runner, used_engine, used_clock, log, used_launcher


def request_json(
    server: DashboardServer,
    path: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    url = f"http://127.0.0.1:{server.port}{path}"
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif method == "POST":
        data = b""
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=2) as response:
            body = json.loads(response.read().decode("utf-8"))
            return response.status, body
    except HTTPError as exc:
        body = json.loads(exc.read().decode("utf-8"))
        return exc.code, body


@pytest.fixture
def live_server() -> Iterator[DashboardServer]:
    launcher = RecordingLauncher()
    service = create_demo_dashboard_service()
    engine = service.live_engine
    assert engine is not None
    service.live_runner = LiveShowRunner(
        engine,
        LiveRunnerConfig(poll_interval_seconds=30.0),
        event_log=service.event_log,
        sidecar_launcher=launcher,
        sidecar_script=SIDECAR_PATH,
    )
    server = DashboardServer(service, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)


def test_config_defaults_and_username_normalization() -> None:
    config = LiveRunnerConfig(tiktok_username=" @Ada.Live ")
    assert config.tiktok_username == "Ada.Live"
    assert config.bridge_url.endswith("/api/live/bridge/tiktok")
    assert normalize_tiktok_username(None) is None
    assert normalize_tiktok_username("  ") is None
    with pytest.raises(LiveRunnerValidationError, match="tiktok_username"):
        normalize_tiktok_username("bad handle")
    with pytest.raises(LiveRunnerValidationError, match="tiktok_username"):
        normalize_tiktok_username(12)  # type: ignore[arg-type]
    with pytest.raises(LiveRunnerValidationError, match="poll_interval"):
        LiveRunnerConfig(poll_interval_seconds=0)
    with pytest.raises(LiveRunnerValidationError, match="min_turn_gap"):
        LiveRunnerConfig(min_turn_gap_seconds=-1)
    with pytest.raises(LiveRunnerValidationError, match="boolean"):
        LiveRunnerConfig(respond_only_when_queued=1)  # type: ignore[arg-type]
    with pytest.raises(LiveRunnerValidationError, match="loopback"):
        LiveRunnerConfig(bridge_url="http://example.com/api/live/bridge/tiktok")
    with pytest.raises(LiveRunnerValidationError, match="credentials"):
        validate_bridge_url("http://user:pass@127.0.0.1:8765/api/live/bridge/tiktok")
    with pytest.raises(LiveRunnerValidationError, match="http"):
        validate_bridge_url("ftp://127.0.0.1/bridge")
    with pytest.raises(LiveRunnerValidationError, match="path"):
        validate_bridge_url("http://127.0.0.1:8765")
    assert validate_bridge_url("http://localhost:8765/api/live/bridge/tiktok")
    assert validate_bridge_url("http://[::1]:8765/api/live/bridge/tiktok")


def test_talking_duration_uses_word_count_and_cap() -> None:
    short = talking_duration_seconds("Hi", words_per_second=2.6, max_talking_seconds=12.0)
    assert short == 0.4
    longer = talking_duration_seconds(
        "one two three four five six seven eight nine ten eleven twelve thirteen",
        words_per_second=2.6,
        max_talking_seconds=12.0,
    )
    assert longer == round(13 / 2.6, 3)
    capped = talking_duration_seconds(
        " ".join(["word"] * 80),
        words_per_second=2.6,
        max_talking_seconds=12.0,
    )
    assert capped == 12.0
    with pytest.raises(LiveRunnerValidationError, match="reply_text"):
        talking_duration_seconds(12)  # type: ignore[arg-type]


def test_step_once_idle_thinking_talking_idle_transitions() -> None:
    runner, engine, clock, _, _ = make_runner()
    enqueue(engine)
    runner.go_live(start_thread=False)
    assert runner.status()["animation_state"] == "idle"
    assert runner.step_once(now=clock.now) is None
    assert runner.status()["animation_state"] == "thinking"
    turn = runner.step_once(now=clock.now)
    assert turn is not None
    assert turn.reply_text
    assert runner.status()["animation_state"] == "talking"
    duration = talking_duration_seconds(turn.reply_text)
    assert runner.step_once(now=clock.now + duration - 0.01) is None
    assert runner.status()["animation_state"] == "talking"
    assert runner.step_once(now=clock.now + duration) is None
    assert runner.status()["animation_state"] == "idle"
    assert runner.status()["turns_completed"] == 1
    runner.stop_live()


def test_cooldown_pacing_blocks_immediate_second_turn() -> None:
    runner, engine, _clock, _, _ = make_runner(
        config=LiveRunnerConfig(min_turn_gap_seconds=3.0, max_talking_seconds=1.0)
    )
    enqueue(engine, comment_id="c-1")
    enqueue(engine, text="Second hello", comment_id="c-2")
    runner.go_live(start_thread=False)
    runner.step_once(now=1_000.0)
    turn = runner.step_once(now=1_000.0)
    assert turn is not None
    runner.step_once(now=1_001.0)
    assert runner.status()["animation_state"] == "idle"
    runner.step_once(now=1_002.0)
    assert runner.status()["animation_state"] == "idle"
    runner.step_once(now=1_004.0)
    assert runner.status()["animation_state"] == "thinking"
    runner.stop_live()


def test_decide_should_respond_can_skip_queued_comments() -> None:
    runner, engine, clock, _, _ = make_runner(decide=lambda queue_length, _engine: False)
    enqueue(engine)
    runner.go_live(start_thread=False)
    assert runner.step_once(now=clock.now) is None
    assert runner.status()["animation_state"] == "idle"
    assert engine.queue_length() == 1
    runner.stop_live()


def test_respond_only_when_queued_stays_idle_on_empty_queue() -> None:
    runner, _, clock, _, _ = make_runner()
    runner.go_live(start_thread=False)
    assert runner.step_once(now=clock.now) is None
    assert runner.status()["animation_state"] == "idle"
    runner.stop_live()


def test_ambient_mode_still_idles_when_queue_is_empty() -> None:
    runner, engine, clock, _, _ = make_runner(
        config=LiveRunnerConfig(respond_only_when_queued=False),
        decide=lambda queue_length, _engine: True,
    )
    runner.go_live(start_thread=False)
    assert runner.step_once(now=clock.now) is None
    assert engine.queue_length() == 0
    runner.stop_live()


def test_go_live_and_stop_live_thread_lifecycle() -> None:
    runner, engine, _, log, _ = make_runner(
        config=LiveRunnerConfig(poll_interval_seconds=0.05, min_turn_gap_seconds=0.0)
    )
    enqueue(engine)
    status = runner.go_live()
    assert status["is_live"] is True
    runner.go_live()
    stopped = runner.stop_live()
    assert stopped["is_live"] is False
    assert stopped["animation_state"] == "idle"
    assert log.get_events_by_type(LIVE_SHOW_STARTED)
    assert log.get_events_by_type(LIVE_SHOW_STOPPED)
    runner.stop_live()


def test_sidecar_autostart_stop_and_username_validation() -> None:
    launcher = RecordingLauncher()
    runner, _, _, _, _ = make_runner(
        config=LiveRunnerConfig(tiktok_username="zeus_host"),
        launcher=launcher,
    )
    status = runner.go_live(start_thread=False)
    assert status["sidecar_running"] is True
    assert launcher.calls
    argv = launcher.calls[0]
    assert argv[0]
    assert argv[2:] == [
        "--username",
        "zeus_host",
        "--bridge-url",
        "http://127.0.0.1:8765/api/live/bridge/tiktok",
    ]
    assert SECRET_TOKEN not in json.dumps(status)
    stopped = runner.stop_live()
    assert stopped["sidecar_running"] is False
    assert launcher.process.terminated is True
    with pytest.raises(LiveRunnerValidationError, match="tiktok_username"):
        runner.go_live("bad username!", start_thread=False)


def test_sidecar_restart_when_username_changes_and_process_dies() -> None:
    launcher = RecordingLauncher()
    runner, engine, clock, _, _ = make_runner(launcher=launcher)
    runner.go_live("first_host", start_thread=False)
    assert runner.status()["tiktok_username"] == "first_host"
    runner.go_live("second_host", start_thread=False)
    assert launcher.calls[-1][3] == "second_host"
    launcher.process.returncode = 1
    runner.step_once(now=clock.now)
    assert runner.status()["sidecar_running"] is True
    runner.stop_live()
    del engine


def test_sidecar_launch_failure_records_error_type_only() -> None:
    launcher = RecordingLauncher()
    launcher.error = RuntimeError(f"failed with {SECRET_TOKEN}")
    runner, _, _, _, _ = make_runner(
        config=LiveRunnerConfig(tiktok_username="zeus_host"),
        launcher=launcher,
    )
    status = runner.go_live(start_thread=False)
    assert status["sidecar_running"] is False
    assert status["last_error"] == "RuntimeError"
    assert SECRET_TOKEN not in json.dumps(status)
    runner.stop_live()


def test_stubborn_sidecar_is_killed() -> None:
    process = FakeProcess(hang_on_wait=True)
    launcher = RecordingLauncher(process)
    runner, _, _, _, _ = make_runner(
        config=LiveRunnerConfig(tiktok_username="zeus_host"),
        launcher=launcher,
    )
    runner.go_live(start_thread=False)
    runner.stop_live()
    assert process.terminated is True
    assert process.killed is True


def test_runner_constructor_and_step_validation() -> None:
    engine, clock, log = make_engine()
    with pytest.raises(TypeError, match="LiveShowEngine"):
        LiveShowRunner(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="LiveRunnerConfig"):
        LiveShowRunner(engine, object())  # type: ignore[arg-type]
    with pytest.raises(LiveRunnerValidationError, match="clock"):
        LiveShowRunner(engine, clock=object())  # type: ignore[arg-type]
    runner = LiveShowRunner(engine, event_log=log, clock=clock)
    assert runner.step_once() is None
    runner.go_live(start_thread=False)
    with pytest.raises(LiveRunnerValidationError, match="now"):
        runner.step_once(now=True)  # type: ignore[arg-type]
    with pytest.raises(LiveRunnerValidationError, match="finite"):
        runner.step_once(now=float("nan"))
    with pytest.raises(LiveRunnerValidationError, match="start_thread"):
        runner.go_live(start_thread=1)  # type: ignore[arg-type]
    runner.stop_live()
    assert default_decide_should_respond(2, engine) is True
    assert default_sidecar_script_path().name == "tiktok_sidecar.py"


def test_default_sidecar_launcher_rejects_invalid_argv() -> None:
    with pytest.raises(LiveRunnerValidationError, match="argv"):
        default_sidecar_launcher([])
    with pytest.raises(LiveRunnerValidationError, match="argv"):
        default_sidecar_launcher(["python", ""])


def test_thinking_step_handles_empty_queue_and_engine_errors() -> None:
    runner, engine, clock, _, _ = make_runner()
    runner.go_live(start_thread=False)
    runner._phase = "thinking"
    runner._animation_state = "thinking"
    assert runner.step_once(now=clock.now) is None
    assert runner.status()["animation_state"] == "idle"

    def boom() -> None:
        raise RuntimeError("engine down")

    engine.next_turn = boom  # type: ignore[method-assign]
    runner._phase = "thinking"
    assert runner.step_once(now=clock.now) is None
    assert runner.status()["last_error"] == "RuntimeError"
    runner.stop_live()


def test_decide_hook_errors_are_recorded_without_responding() -> None:
    def boom(queue_length: int, engine: LiveShowEngine) -> bool:
        raise ValueError("nope")

    runner, engine, clock, _, _ = make_runner(decide=boom)
    enqueue(engine)
    runner.go_live(start_thread=False)
    assert runner.step_once(now=clock.now) is None
    assert runner.status()["last_error"] == "ValueError"
    runner.stop_live()


def test_sidecar_payload_builders_and_forwarding() -> None:
    sidecar = load_sidecar()
    comment = sidecar.build_comment_payload(
        comment="Hello Zeus",
        unique_id="ada",
        nickname="Ada",
        msg_id="1",
        timestamp=1_700_000_000.0,
        is_subscriber=True,
    )
    assert comment["event"] == "comment"
    assert comment["user"]["uniqueId"] == "ada"
    gift = sidecar.build_gift_payload(
        unique_id="bo",
        nickname="Bo",
        msg_id="g-1",
        gift_name="Rose",
        diamond_count=5,
        repeat_count=2,
        comment="For Zeus",
    )
    assert gift["event"] == "gift"
    assert gift["diamondCount"] == 5
    captured: dict[str, Any] = {}

    def transport(request: Any, timeout: float) -> bytes:
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["token"] = request.headers.get("X-zeus-bridge-token") or request.get_header(
            "X-zeus-bridge-token"
        )
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return b'{"ingested":1}'

    result = sidecar.post_bridge_event(
        "http://127.0.0.1:8765/api/live/bridge/tiktok",
        comment,
        token=SECRET_TOKEN,
        transport=transport,
    )
    assert result["ingested"] == 1
    assert captured["body"]["event"] == "comment"
    assert captured["token"] == SECRET_TOKEN
    with pytest.raises(sidecar.TikTokSidecarError, match="comment"):
        sidecar.build_comment_payload(
            comment=" ",
            unique_id="ada",
            nickname="Ada",
            msg_id="1",
        )


def test_sidecar_event_normalization_and_reconnect_loop() -> None:
    sidecar = load_sidecar()
    comment_event = {
        "comment": "Hi there",
        "msg_id": "c-9",
        "user": {"unique_id": "cy", "nickname": "Cy"},
        "timestamp": 12.5,
    }
    payload = sidecar.comment_payload_from_event(comment_event, clock=lambda: 1.0)
    assert payload["comment"] == "Hi there"
    gift_event = {
        "gift": {"name": "GG", "diamond_count": 1, "streakable": True},
        "repeat_end": False,
        "user": {"uniqueId": "cy", "nickname": "Cy"},
    }
    assert sidecar.gift_payload_from_event(gift_event) is None
    finished = dict(gift_event)
    finished["repeat_end"] = True
    finished["repeat_count"] = 3
    gift_payload = sidecar.gift_payload_from_event(finished, clock=lambda: 2.0)
    assert gift_payload is not None
    assert gift_payload["repeatCount"] == 3

    attempts = {"count": 0}

    def connect(*_args: object, **_kwargs: object) -> None:
        attempts["count"] += 1
        raise RuntimeError("room offline")

    sleeps: list[float] = []
    code = sidecar.run_sidecar(
        "@zeus_host",
        reconnect_seconds=0.25,
        token=SECRET_TOKEN,
        sleeper=sleeps.append,
        max_attempts=2,
        connect=connect,
    )
    assert code == 1
    assert attempts["count"] == 2
    assert sleeps == [0.25]


def test_sidecar_missing_tiktoklive_exits_with_install_message(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sidecar = load_sidecar()

    def missing() -> tuple[Any, Any, Any]:
        raise sidecar.TikTokLiveMissingError(sidecar.MISSING_TIKTOK_MESSAGE)

    monkeypatch.setattr(sidecar, "load_tiktok_live", missing)
    monkeypatch.setattr(
        sidecar,
        "run_sidecar",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            sidecar.TikTokLiveMissingError(sidecar.MISSING_TIKTOK_MESSAGE)
        ),
    )
    assert sidecar.main(["--username", "zeus_host"]) == 1
    captured = capsys.readouterr()
    assert sidecar.MISSING_TIKTOK_MESSAGE in captured.err
    assert SECRET_TOKEN not in captured.err
    with pytest.raises(sidecar.TikTokSidecarError, match="username"):
        sidecar.resolve_username(None, environ={})
    assert sidecar.resolve_username(None, environ={"ZEUS_TIKTOK_USERNAME": "@Ada"}) == "Ada"
    assert sidecar.normalize_username("@Zeus.Host") == "Zeus.Host"


def test_sidecar_connect_and_forward_with_fake_client() -> None:
    sidecar = load_sidecar()
    posted: list[dict[str, Any]] = []

    class FakeClient:
        def __init__(self, unique_id: str) -> None:
            self.unique_id = unique_id
            self.listeners: dict[Any, Any] = {}

        def add_listener(self, event_type: Any, callback: Any) -> None:
            self.listeners[event_type] = callback

        def run(self) -> None:
            self.listeners["comment"](
                {
                    "comment": "Hello from live",
                    "msg_id": "live-1",
                    "user": {"unique_id": "ada", "nickname": "Ada"},
                }
            )
            self.listeners["gift"](
                {
                    "gift_name": "Rose",
                    "diamond_count": 1,
                    "repeat_count": 1,
                    "msg_id": "gift-1",
                    "user": {"unique_id": "ada", "nickname": "Ada"},
                }
            )

    def transport(request: Any, timeout: float) -> bytes:
        posted.append(json.loads(request.data.decode("utf-8")))
        return b'{"ok":true}'

    sidecar.connect_and_forward(
        "zeus_host",
        "http://127.0.0.1:8765/api/live/bridge/tiktok",
        token=SECRET_TOKEN,
        transport=transport,
        client_factory=FakeClient,
        comment_event_type="comment",
        gift_event_type="gift",
    )
    assert [item["event"] for item in posted] == ["comment", "gift"]


def test_http_go_live_status_and_stop(live_server: DashboardServer) -> None:
    status, idle = request_json(live_server, "/api/live/runner/status")
    assert status == 200
    assert idle["is_live"] is False
    assert "token" not in json.dumps(idle).lower()

    status, started = request_json(
        live_server,
        "/api/live/go-live",
        method="POST",
        payload={"tiktok_username": "zeus_host"},
    )
    assert status == 200
    assert started["is_live"] is True
    assert started["tiktok_username"] == "zeus_host"
    assert started["sidecar_running"] is True

    status, live_state = request_json(live_server, "/api/live/state")
    assert status == 200
    assert live_state["is_live"] is True
    assert live_state["sidecar_running"] is True
    assert live_state["animation_state"] in {"idle", "thinking", "talking"}

    status, current = request_json(live_server, "/api/live/runner/status")
    assert status == 200
    assert current["is_live"] is True

    status, stopped = request_json(live_server, "/api/live/stop", method="POST")
    assert status == 200
    assert stopped["is_live"] is False
    assert stopped["sidecar_running"] is False

    status, invalid = request_json(
        live_server,
        "/api/live/go-live",
        method="POST",
        payload={"tiktok_username": "bad username"},
    )
    assert status == 400
    assert "tiktok_username" in invalid["error"]

    status, _wrong_type = request_json(
        live_server,
        "/api/live/go-live",
        method="POST",
        payload={"tiktok_username": 12},
    )
    assert status == 400


def test_dashboard_service_runner_wiring_and_cli_flags() -> None:
    service = create_demo_dashboard_service()
    assert service.live_runner is not None
    idle = service.get_live_state()
    assert idle["is_live"] is False
    assert idle["sidecar_running"] is False
    started = service.go_live()
    assert started["is_live"] is True
    service.stop_live()
    bare = DashboardService(
        approval_manager=ApprovalManager(),
        task_queue=TaskQueue(),
    )
    assert bare.get_runner_status()["is_live"] is False
    assert bare.stop_live()["is_live"] is False
    with pytest.raises(DashboardConflictError, match="runner"):
        bare.go_live()
    with pytest.raises(TypeError, match="LiveShowRunner"):
        DashboardService(
            approval_manager=ApprovalManager(),
            task_queue=TaskQueue(),
            live_runner=object(),  # type: ignore[arg-type]
        )
    engine, _, log = make_engine()
    configured = DashboardService(
        approval_manager=ApprovalManager(event_log=log),
        task_queue=TaskQueue(event_log=log),
        event_log=log,
        live_engine=engine,
        live_runner_config=LiveRunnerConfig(tiktok_username="from_config"),
    )
    assert configured.live_runner is not None
    assert configured.live_runner.config.tiktok_username == "from_config"
    configured.configure_live_runner(tiktok_username="@Other.Host")
    assert configured.live_runner.config.tiktok_username == "Other.Host"
    with pytest.raises(DashboardValidationError, match="tiktok_username"):
        configured.go_live("bad username")
    args = parse_dashboard_args(["--go-live", "--tiktok-user", "cli_host", "--port", "0"])
    assert args.go_live is True
    assert args.tiktok_user == "cli_host"


def test_live_ingest_does_not_override_runner_animation() -> None:
    engine, clock, log = make_engine()
    runner = LiveShowRunner(
        engine,
        LiveRunnerConfig(),
        event_log=log,
        clock=clock,
        sidecar_launcher=RecordingLauncher(),
    )
    service = DashboardService(
        approval_manager=ApprovalManager(event_log=log),
        task_queue=TaskQueue(event_log=log),
        event_log=log,
        live_engine=engine,
        live_runner=runner,
    )
    runner.go_live(start_thread=False)
    ingested = service.ingest_live_comment("Ada", "Hello from chat")
    assert ingested["queued"] is True
    assert service.get_live_state()["animation_state"] == "idle"
    runner.step_once(now=clock.now)
    assert service.get_live_state()["animation_state"] == "thinking"
    runner.stop_live()


class BrokenProcess:
    def __init__(self, *, fail: str) -> None:
        self.fail = fail
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self.fail == "poll":
            raise OSError("poll failed")
        return self.returncode

    def terminate(self) -> None:
        if self.fail == "terminate":
            raise OSError("terminate failed")
        self.returncode = 0

    def wait(self, timeout: float | None = None) -> int:
        if self.fail in {"wait", "wait_after_kill"}:
            raise TimeoutError("wait failed")
        return 0 if self.returncode is None else self.returncode

    def kill(self) -> None:
        if self.fail == "kill":
            raise OSError("kill failed")
        self.returncode = -9
        if self.fail == "wait_after_kill":
            self.fail = "wait_done"


def test_remaining_runner_validation_and_error_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(LiveRunnerValidationError, match="number"):
        LiveRunnerConfig(poll_interval_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(LiveRunnerValidationError, match="number"):
        LiveRunnerConfig(min_turn_gap_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(LiveRunnerValidationError, match="greater than 0"):
        talking_duration_seconds("hi", words_per_second=float("nan"))
    with pytest.raises(LiveRunnerValidationError, match="bridge_url"):
        validate_bridge_url(" ")
    with pytest.raises(LiveRunnerValidationError, match="http"):
        validate_bridge_url("127.0.0.1/bridge")
    with pytest.raises(LiveRunnerValidationError, match="host"):
        validate_bridge_url("http:///api/live/bridge/tiktok")
    with pytest.raises(LiveRunnerValidationError, match="loopback"):
        validate_bridge_url("http://[]:8765/api/live/bridge/tiktok")

    engine, clock, log = make_engine()
    with pytest.raises(LiveRunnerValidationError, match="decide_should_respond"):
        LiveShowRunner(engine, decide_should_respond=object())  # type: ignore[arg-type]
    with pytest.raises(LiveRunnerValidationError, match="sidecar_launcher"):
        LiveShowRunner(engine, sidecar_launcher=object())  # type: ignore[arg-type]

    runner = LiveShowRunner(engine, event_log=None, clock=lambda: True)  # type: ignore[arg-type, return-value]
    runner.go_live(start_thread=False)
    with pytest.raises(LiveRunnerValidationError, match="clock"):
        runner.step_once()
    runner.stop_live()

    nan_runner = LiveShowRunner(engine, clock=lambda: float("inf"))
    nan_runner.go_live(start_thread=False)
    with pytest.raises(LiveRunnerValidationError, match="finite"):
        nan_runner.step_once()
    nan_runner.stop_live()

    quiet = LiveShowRunner(
        engine,
        LiveRunnerConfig(auto_start_tiktok_sidecar=False, tiktok_username="zeus_host"),
        sidecar_launcher=RecordingLauncher(),
        clock=clock,
        event_log=log,
    )
    quiet.go_live(start_thread=False)
    assert quiet.status()["sidecar_running"] is False
    quiet._animation_state = "dancing"
    assert quiet.status()["animation_state"] == "idle"
    quiet.stop_live()

    launcher = RecordingLauncher()
    live = LiveShowRunner(
        engine,
        LiveRunnerConfig(tiktok_username="zeus_host"),
        sidecar_launcher=launcher,
        sidecar_script=SIDECAR_PATH,
        clock=clock,
        event_log=log,
    )
    live.go_live(start_thread=False)
    live._start_sidecar_locked()
    assert len(launcher.calls) == 1
    live.stop_live()

    dead = FakeProcess()
    dead.returncode = 0
    dead_launcher = RecordingLauncher(dead)
    dead_runner = LiveShowRunner(
        engine,
        LiveRunnerConfig(tiktok_username="zeus_host"),
        sidecar_launcher=dead_launcher,
        clock=clock,
    )
    dead_runner.go_live(start_thread=False)
    dead_runner.stop_live()
    assert dead.terminated is False

    poll_fail = BrokenProcess(fail="poll")
    poll_runner = LiveShowRunner(
        engine,
        LiveRunnerConfig(tiktok_username="zeus_host"),
        sidecar_launcher=lambda _argv: poll_fail,
        clock=clock,
    )
    poll_runner.go_live(start_thread=False)
    poll_runner.stop_live()

    terminate_fail = BrokenProcess(fail="terminate")
    terminate_runner = LiveShowRunner(
        engine,
        LiveRunnerConfig(tiktok_username="zeus_host"),
        sidecar_launcher=lambda _argv: terminate_fail,
        clock=clock,
    )
    terminate_runner.go_live(start_thread=False)
    terminate_runner.stop_live()
    assert terminate_runner.status()["last_error"] == "OSError"

    kill_fail = BrokenProcess(fail="kill")
    kill_fail_runner = LiveShowRunner(
        engine,
        LiveRunnerConfig(tiktok_username="zeus_host"),
        sidecar_launcher=lambda _argv: kill_fail,
        clock=clock,
    )
    kill_fail_runner.go_live(start_thread=False)
    kill_fail.fail = "wait"
    original_wait = kill_fail.wait

    def wait_then_kill(timeout: float | None = None) -> int:
        if kill_fail.fail == "wait":
            kill_fail.fail = "kill"
            raise TimeoutError("wait failed")
        return original_wait(timeout)

    kill_fail.wait = wait_then_kill  # type: ignore[method-assign]
    kill_fail.terminate = lambda: None  # type: ignore[method-assign]
    kill_fail_runner.stop_live()
    assert kill_fail_runner.status()["last_error"] == "OSError"

    wait_after = BrokenProcess(fail="wait_after_kill")
    wait_after.terminate = lambda: None  # type: ignore[method-assign]
    wait_runner = LiveShowRunner(
        engine,
        LiveRunnerConfig(tiktok_username="zeus_host"),
        sidecar_launcher=lambda _argv: wait_after,
        clock=clock,
    )
    wait_runner.go_live(start_thread=False)
    wait_runner.stop_live()
    assert wait_runner.status()["last_error"] == "TimeoutError"

    refresh = BrokenProcess(fail="poll")
    refresh_runner = LiveShowRunner(
        engine,
        LiveRunnerConfig(tiktok_username="zeus_host"),
        sidecar_launcher=lambda _argv: refresh,
        clock=clock,
    )
    refresh_runner.go_live(start_thread=False)
    status = refresh_runner.status()
    assert status["last_error"] == "OSError"
    refresh_runner.stop_live()

    exploding = LiveShowRunner(
        engine,
        LiveRunnerConfig(poll_interval_seconds=0.05),
        clock=clock,
        sidecar_launcher=RecordingLauncher(),
    )

    def boom(now: float | None = None) -> None:
        raise RuntimeError("loop boom")

    exploding.step_once = boom  # type: ignore[method-assign]
    exploding.go_live()
    exploding.stop_live()
    assert exploding.status()["last_error"] == "RuntimeError"

    captured: dict[str, object] = {}

    def fake_popen(argv: list[str], **kwargs: object) -> FakeProcess:
        captured["argv"] = argv
        captured["shell"] = kwargs.get("shell")
        return FakeProcess()

    monkeypatch.setattr("zeus.live_runner.subprocess.Popen", fake_popen)
    process = default_sidecar_launcher(["python", "scripts/tiktok_sidecar.py"])
    assert captured["shell"] is False
    assert process.poll() is None

    argv_runner = LiveShowRunner(engine, clock=clock)
    assert argv_runner.engine is engine
    with pytest.raises(LiveRunnerValidationError, match="tiktok_username"):
        argv_runner._sidecar_argv_locked()
    argv_runner._is_live = False
    argv_runner._supervise_sidecar_locked()

    threaded = LiveShowRunner(
        engine,
        LiveRunnerConfig(poll_interval_seconds=30.0),
        clock=clock,
        sidecar_launcher=RecordingLauncher(),
    )
    threaded.go_live()
    threaded._start_thread_locked()
    threaded.stop_live()

    finished = FakeProcess()
    finished.returncode = 1
    finished_runner = LiveShowRunner(
        engine,
        LiveRunnerConfig(tiktok_username="zeus_host"),
        sidecar_launcher=lambda _argv: finished,
        clock=clock,
    )
    finished_runner.go_live(start_thread=False)
    finished_runner.status()
    finished_runner._sidecar = finished
    finished_runner._stop_sidecar_locked()
    finished_runner.stop_live()

    class KillWaitFail(FakeProcess):
        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int:
            self.wait_calls += 1
            raise TimeoutError("still running")

        def kill(self) -> None:
            self.killed = True

    stubborn = KillWaitFail()
    stubborn_runner = LiveShowRunner(
        engine,
        LiveRunnerConfig(tiktok_username="zeus_host"),
        sidecar_launcher=lambda _argv: stubborn,
        clock=clock,
    )
    stubborn_runner.go_live(start_thread=False)
    stubborn_runner.stop_live()
    assert stubborn.killed is True
    assert stubborn_runner.status()["last_error"] == "TimeoutError"


def test_dashboard_cli_go_live_and_reconfigure_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: dict[str, object] = {}

    def fake_serve(self: DashboardServer) -> None:
        started["live"] = self.service.get_runner_status()["is_live"]
        started["user"] = self.service.get_runner_status()["tiktok_username"]
        raise KeyboardInterrupt

    monkeypatch.setattr(DashboardServer, "serve_forever", fake_serve)
    monkeypatch.setattr(
        "zeus.live_runner.default_sidecar_launcher",
        lambda argv: FakeProcess(),
    )
    monkeypatch.setenv("ZEUS_TIKTOK_USERNAME", "env_host")
    dashboard_main(argv=["--go-live", "--port", "0"])
    assert started["live"] is True
    assert started["user"] == "env_host"

    engine, _, log = make_engine()
    service = DashboardService(
        approval_manager=ApprovalManager(event_log=log),
        task_queue=TaskQueue(event_log=log),
        event_log=log,
        live_engine=engine,
    )
    with pytest.raises(TypeError, match="LiveRunnerConfig"):
        DashboardService(
            approval_manager=ApprovalManager(),
            task_queue=TaskQueue(),
            live_runner_config=object(),  # type: ignore[arg-type]
        )
    with pytest.raises(DashboardValidationError, match="tiktok_username"):
        service.configure_live_runner(tiktok_username="bad username")
    service.go_live()
    with pytest.raises(DashboardConflictError, match="while live"):
        service.configure_live_runner(tiktok_username="later_host")
    service.stop_live()
    disabled = DashboardService(
        approval_manager=ApprovalManager(),
        task_queue=TaskQueue(),
    )
    state = disabled.get_live_state()
    assert state["is_live"] is False
    assert state["sidecar_running"] is False


def test_http_go_live_empty_body_and_stop_with_payload(
    live_server: DashboardServer,
) -> None:
    status, started = request_json(live_server, "/api/live/go-live", method="POST")
    assert status == 200
    assert started["is_live"] is True
    status, stopped = request_json(
        live_server,
        "/api/live/stop",
        method="POST",
        payload={},
    )
    assert status == 200
    assert stopped["is_live"] is False
    status, method = request_json(live_server, "/api/live/go-live", method="GET")
    assert status == 405
    assert method["error"] == "method not allowed"


def test_current_tiktok_event_common_id_timestamp_and_integer_repeat_end() -> None:
    sidecar = load_sidecar()
    event = {
        "common": {"msg_id": 123456789012345, "create_time": 1797822602000},
        "content": "Hello Zeus",
        "user": {"display_id": "rehearsal", "nickname": "Rehearsal"},
        "user_is_super_fan": True,
    }
    payload = sidecar.comment_payload_from_event(event, clock=lambda: 100.0)
    assert payload["msgId"] == "123456789012345"
    assert payload["timestamp"] == 1797822602.0
    assert payload["user"]["uniqueId"] == "rehearsal"
    assert payload["isSubscriber"] is True
    assert sidecar.comment_payload_from_event(event, clock=lambda: 200.0) == payload

    gift = {
        "common": {"msg_id": 123456789012346, "create_time": 1797822602},
        "gift": {"name": "Rose", "diamond_count": 1, "streakable": True},
        "repeat_end": 0,
        "repeat_count": 3,
        "user": event["user"],
    }
    assert sidecar.gift_payload_from_event(gift) is None
    gift["repeat_end"] = 1
    finished = sidecar.gift_payload_from_event(gift)
    assert finished is not None
    assert finished["msgId"] == "123456789012346"
    assert finished["repeatCount"] == 3
    assert finished["timestamp"] == 1797822602.0
    gift["streaking"] = True
    assert sidecar.gift_payload_from_event(gift) is None
