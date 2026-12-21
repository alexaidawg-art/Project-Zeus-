"""Optional, local text-to-speech for the live host, with one bounded WAV buffer."""

from __future__ import annotations

import re
import shutil
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from zeus.live_host import HostTurn
from zeus.video_studio import (
    FliteTTSProvider,
    LocalCommandTTSProvider,
    TTSProvider,
    VideoRenderError,
    read_wav_duration,
)

MAX_AUDIO_BYTES = 8_000_000
MAX_AUDIO_SECONDS = 45.0
TURN_ID = re.compile(r"turn-[0-9]+\Z")


class LiveSpeechConfigError(ValueError):
    """Invalid explicit voice configuration."""


@dataclass(frozen=True)
class SpeechClip:
    turn_id: str
    wav: bytes
    duration_seconds: float


class LiveSpeech:
    """Keep only the most recent synthesized turn; never expose local files."""

    def __init__(self, provider: TTSProvider) -> None:
        self._provider = provider
        self._clip: SpeechClip | None = None
        self._error: str | None = None
        self._lock = threading.RLock()

    def prepare(self, turn: HostTurn) -> float | None:
        """Generate speech once for this turn; return measured WAV duration."""
        with self._lock:
            if self._clip is not None and self._clip.turn_id == turn.turn_id:
                return self._clip.duration_seconds
            self._clip = None
            self._error = None
            if TURN_ID.fullmatch(turn.turn_id) is None:
                self._error = "invalid_turn_id"
                return None
            try:
                with tempfile.TemporaryDirectory(prefix="zeus-live-speech-") as directory:
                    path = Path(directory) / "voice.wav"
                    self._provider.synthesize(turn.reply_text, path)
                    if not 0 < path.stat().st_size <= MAX_AUDIO_BYTES:
                        raise VideoRenderError("speech file outside size limit")
                    duration, _ = read_wav_duration(path)
                    if not 0 < duration <= MAX_AUDIO_SECONDS:
                        raise VideoRenderError("speech file outside duration limit")
                    self._clip = SpeechClip(turn.turn_id, path.read_bytes(), duration)
            except (OSError, ValueError, TypeError, VideoRenderError, EOFError) as exc:
                # Do not expose raw subprocess output, paths, or model-generated text.
                self._error = type(exc).__name__
                return None
            return self._clip.duration_seconds

    def state(self, turn_id: str | None) -> dict[str, Any]:
        with self._lock:
            clip = self._clip
            active = clip is not None and clip.turn_id == turn_id
            return {
                "enabled": True,
                "provider": self._provider.provider_name,
                "audio_url": f"/api/live/audio/{clip.turn_id}.wav" if active and clip else None,
                "duration_seconds": clip.duration_seconds if active and clip else None,
                "error": self._error,
            }

    def wav(self, filename: str) -> bytes | None:
        with self._lock:
            if self._clip is None or filename != f"{self._clip.turn_id}.wav":
                return None
            return self._clip.wav

    def clear(self) -> None:
        with self._lock:
            self._clip = None
            self._error = None


def live_speech_from_env(environ: Mapping[str, str]) -> LiveSpeech | None:
    """Voice remains off unless the operator explicitly selects a local engine."""
    engine = environ.get("ZEUS_LIVE_TTS", "off").strip().lower()
    if engine == "off":
        return None
    if engine not in {"flite", "espeak", "espeak-ng"}:
        raise LiveSpeechConfigError("ZEUS_LIVE_TTS must be off, flite, espeak, or espeak-ng")
    binary = shutil.which("ffmpeg" if engine == "flite" else engine)
    if binary is None:
        raise LiveSpeechConfigError(f"ZEUS_LIVE_TTS={engine} requires its local executable")
    if engine == "flite":
        return LiveSpeech(FliteTTSProvider(binary))
    return LiveSpeech(LocalCommandTTSProvider(engine, binary=binary, timeout_seconds=20))
