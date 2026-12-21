"""Offline tests for opt-in voice synthesis, transport, and paced speech."""

from __future__ import annotations

import io
import shutil
import threading
import wave
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from zeus.dashboard_server import DashboardServer, create_dashboard_service_from_env
from zeus.dashboard_service import create_demo_dashboard_service
from zeus.live_runner import LiveShowRunner
from zeus.live_speech import (
    LiveSpeech,
    LiveSpeechConfigError,
    live_speech_from_env,
)
from zeus.video_studio import FliteTTSProvider, MockTTSProvider, VideoRenderError


def test_offline_default_has_no_audio() -> None:
    assert live_speech_from_env({}) is None
    assert "speech" not in create_dashboard_service_from_env({}).get_live_state()


def test_explicit_configuration_requires_supported_executable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(LiveSpeechConfigError, match="ZEUS_LIVE_TTS must"):
        live_speech_from_env({"ZEUS_LIVE_TTS": "typo"})
    monkeypatch.setattr("zeus.live_speech.shutil.which", lambda _name: None)
    with pytest.raises(LiveSpeechConfigError, match="requires its local executable"):
        live_speech_from_env({"ZEUS_LIVE_TTS": "flite"})


@pytest.mark.parametrize("engine", ["flite", "espeak", "espeak-ng"])
def test_voice_enabled_with_explicit_available_engine(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    monkeypatch.setattr(
        "zeus.live_speech.shutil.which", lambda name: f"/usr/bin/{name}"
    )
    service = create_dashboard_service_from_env({"ZEUS_LIVE_TTS": engine})
    assert service.get_live_state()["speech"]["enabled"]
    assert service.get_live_state()["speech"]["audio_url"] is None


def test_audio_api_only_serves_current_wav_and_never_paths() -> None:
    speech = LiveSpeech(MockTTSProvider())
    service = create_demo_dashboard_service(live_speech=speech)
    server = DashboardServer(service, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.port}"
    try:
        service.ingest_live_comment("Ada", "What should we build?")
        state = service.advance_live_turn()["state"]
        audio_path = state["speech"]["audio_url"]
        assert audio_path == "/api/live/audio/turn-0001.wav"
        with urlopen(base + audio_path, timeout=2) as response:
            assert response.headers["Content-Type"] == "audio/wav"
            assert response.headers["Cache-Control"] == "no-store"
            with wave.open(io.BytesIO(response.read())) as wav:
                assert wav.getnframes() > 0
                assert wav.getframerate() >= 8000
        # Idling hides the clip URL; replacement drops the old buffer entirely.
        assert service.advance_live_turn()["state"]["speech"]["audio_url"] is None
        service.ingest_live_comment("Ben", "Another question?")
        assert service.advance_live_turn()["state"]["speech"]["audio_url"].endswith(
            "/turn-0002.wav"
        )
        with pytest.raises(HTTPError) as missing:
            urlopen(base + audio_path, timeout=2)
        assert missing.value.code == 404
        with pytest.raises(HTTPError) as traversal:
            urlopen(base + "/api/live/audio/%2e%2e%2fREADME.md", timeout=2)
        assert traversal.value.code == 404
        service.stop_live()
        assert speech.wav("turn-0002.wav") is None
    finally:
        server.shutdown()
        thread.join(timeout=2)


class BrokenTTS(MockTTSProvider):
    def synthesize(self, text: str, output_path: Path):
        raise VideoRenderError("private raw failure output")


def test_speech_failure_preserves_caption_and_redacts_error() -> None:
    speech = LiveSpeech(BrokenTTS())
    service = create_demo_dashboard_service(live_speech=speech)
    service.ingest_live_comment("Ada", "Hello Zeus")
    result = service.advance_live_turn()
    assert result["turn"]["reply_text"]
    assert result["state"]["animation_state"] == "talking"
    assert result["state"]["speech"]["audio_url"] is None
    assert result["state"]["speech"]["error"] == "VideoRenderError"
    assert "private" not in str(result["state"]["speech"])


def test_runner_uses_measured_speech_and_post_generation_clock() -> None:
    service = create_demo_dashboard_service()
    assert service.live_engine is not None
    time = [1000.0]
    speech = LiveSpeech(MockTTSProvider(words_per_second=1))
    prepared = []

    def prepare(turn):
        time[0] += 15.0  # Slow inference/synthesis must not eat the talking window.
        prepared.append(turn.turn_id)
        return speech.prepare(turn)

    runner = LiveShowRunner(service.live_engine, clock=lambda: time[0], prepare_speech=prepare)
    runner.go_live(start_thread=False)
    service.ingest_live_comment("Ada", "Hello Zeus")
    runner.step_once()
    assert runner.status()["animation_state"] == "thinking"
    turn = runner.step_once()
    assert turn is not None
    assert prepared == [turn.turn_id]
    assert runner.status()["animation_state"] == "talking"
    length = speech.state(turn.turn_id)["duration_seconds"]
    assert length > 1.0
    time[0] += length
    runner.step_once()
    assert runner.status()["animation_state"] == "talking"
    time[0] += 2.0
    runner.step_once()
    assert runner.status()["animation_state"] == "idle"
    runner.stop_live()


def test_reconfigure_keeps_the_speech_preparer() -> None:
    speech = LiveSpeech(MockTTSProvider())
    service = create_demo_dashboard_service(live_speech=speech)
    service.configure_live_runner(auto_start_tiktok_sidecar=False)
    runner = service.live_runner
    assert runner is not None
    runner.go_live(start_thread=False)
    service.ingest_live_comment("Ada", "Hello Zeus")
    runner.step_once()
    turn = runner.step_once()
    assert turn is not None
    assert service.get_live_state()["speech"]["audio_url"].endswith(f"{turn.turn_id}.wav")
    service.stop_live()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="optional local FFmpeg")
def test_real_flite_wav_if_available(tmp_path: Path) -> None:
    import subprocess

    filters = subprocess.run(["ffmpeg", "-filters"], check=False, capture_output=True, text=True, timeout=10)
    if "flite " not in filters.stdout:
        pytest.skip("FFmpeg lacks libflite")
    path = tmp_path / "voice.wav"
    result = FliteTTSProvider().synthesize("Welcome to Zeus. Let us build a game.", path)
    assert result.duration_seconds > 0.5
    with wave.open(str(path)) as wav:
        assert any(wav.readframes(wav.getnframes()))  # Actual non-silent PCM.
