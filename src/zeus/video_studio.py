"""GIF-swapping vertical video renderer with pluggable local TTS."""

from __future__ import annotations

import math
import re
import shutil
import struct
import subprocess
import tempfile
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from zeus.content_models import ContentDraft, ContentRevision
from zeus.content_studio import ContentStudio
from zeus.event_log import EventLog
from zeus.live_host import HostTurn
from zeus.llm_interface import require_event_log

VIDEO_CLIP_RENDERED = "video_clip_rendered"
VIDEO_CLIP_FAILED = "video_clip_failed"

DEFAULT_SAMPLE_RATE_HZ = 22050
DEFAULT_WORDS_PER_SECOND = 2.6
MIN_TTS_DURATION_SECONDS = 0.40
INTRO_IDLE_SECONDS = 0.35
OUTRO_IDLE_SECONDS = 0.40
PAUSE_IDLE_SECONDS = 0.16
MAX_CAPTION_WORDS = 8
ANIMATION_IDLE = "idle"
ANIMATION_TALKING = "talking"
CLIP_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
UNSAFE_PATH_CHARS = frozenset("\x00\n\r'\"`;|&$<>")
COLOR_PATTERN = re.compile(r"^#?[0-9A-Fa-f]{6}$")

CommandRunner = Callable[[list[str], float], "CommandResult"]
BinaryResolver = Callable[[str], str | None]


class VideoRenderError(Exception):
    """Raised when TTS, timeline, or video rendering fails safely."""


@dataclass(frozen=True)
class CommandResult:
    """Structured result from an injectable media command runner."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


@dataclass(frozen=True)
class TTSResult:
    """Audio produced by a TTS provider."""

    audio_path: Path
    duration_seconds: float
    provider_name: str
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ

    def __post_init__(self) -> None:
        object.__setattr__(self, "audio_path", Path(self.audio_path))
        if not isinstance(self.duration_seconds, (int, float)) or isinstance(
            self.duration_seconds, bool
        ):
            raise TypeError("duration_seconds must be a number")
        duration = float(self.duration_seconds)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("duration_seconds must be a positive finite number")
        object.__setattr__(self, "duration_seconds", duration)
        if not isinstance(self.provider_name, str) or not self.provider_name.strip():
            raise ValueError("provider_name must be a non-empty string")
        if isinstance(self.sample_rate_hz, bool) or not isinstance(
            self.sample_rate_hz, int
        ):
            raise TypeError("sample_rate_hz must be an integer")
        if self.sample_rate_hz < 8000:
            raise ValueError("sample_rate_hz must be at least 8000")


@dataclass(frozen=True)
class AnimationSegment:
    """One timed idle or talking interval on the host timeline."""

    start_seconds: float
    end_seconds: float
    animation_state: str
    caption: str = ""

    def __post_init__(self) -> None:
        start = _finite_number(self.start_seconds, "start_seconds")
        end = _finite_number(self.end_seconds, "end_seconds")
        if start < 0:
            raise ValueError("start_seconds must be non-negative")
        if end <= start:
            raise ValueError("end_seconds must be greater than start_seconds")
        if self.animation_state not in {ANIMATION_IDLE, ANIMATION_TALKING}:
            raise ValueError("animation_state must be idle or talking")
        if not isinstance(self.caption, str):
            raise TypeError("caption must be a string")
        object.__setattr__(self, "start_seconds", start)
        object.__setattr__(self, "end_seconds", end)

    @property
    def duration_seconds(self) -> float:
        """Return the segment length in seconds."""
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True)
class ClipTimeline:
    """Speech-synced caption chunks and idle/talking animation segments."""

    script: str
    duration_seconds: float
    segments: tuple[AnimationSegment, ...]
    captions: tuple[AnimationSegment, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.script, str) or not self.script.strip():
            raise ValueError("script must be a non-empty string")
        duration = _finite_number(self.duration_seconds, "duration_seconds")
        if duration <= 0:
            raise ValueError("duration_seconds must be greater than 0")
        if not self.segments:
            raise ValueError("segments must be a non-empty tuple")
        object.__setattr__(self, "duration_seconds", duration)
        object.__setattr__(self, "segments", tuple(self.segments))
        object.__setattr__(self, "captions", tuple(self.captions))


@dataclass(frozen=True)
class VideoRenderConfig:
    """Deterministic 9:16 ffmpeg composition settings."""

    width: int = 1080
    height: int = 1920
    fps: int = 30
    idle_gif_path: Path | str = Path("idle.gif")
    talking_gif_path: Path | str = Path("talking.gif")
    crt_scanlines: bool = True
    gentle_bob_px: int = 12
    background_color: str = "#0b1020"
    ffmpeg_bin: str = "ffmpeg"
    timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "idle_gif_path", Path(self.idle_gif_path))
        object.__setattr__(self, "talking_gif_path", Path(self.talking_gif_path))
        _positive_int(self.width, "width")
        _positive_int(self.height, "height")
        _positive_int(self.fps, "fps")
        if self.width % 2 or self.height % 2:
            raise ValueError("width and height must be even for yuv420p")
        if not isinstance(self.crt_scanlines, bool):
            raise TypeError("crt_scanlines must be a boolean")
        if isinstance(self.gentle_bob_px, bool) or not isinstance(
            self.gentle_bob_px, int
        ):
            raise TypeError("gentle_bob_px must be an integer")
        if self.gentle_bob_px < 0:
            raise ValueError("gentle_bob_px must be non-negative")
        if not isinstance(self.background_color, str) or not COLOR_PATTERN.match(
            self.background_color
        ):
            raise ValueError("background_color must be a 6-digit hex color")
        _validate_binary_name(self.ffmpeg_bin, "ffmpeg_bin")
        timeout = _finite_number(self.timeout_seconds, "timeout_seconds")
        if timeout <= 0:
            raise ValueError("timeout_seconds must be greater than 0")
        object.__setattr__(self, "timeout_seconds", timeout)


@dataclass(frozen=True)
class VideoRenderResult:
    """Structured output from one VideoStudio render."""

    video_path: Path
    srt_path: Path
    audio_path: Path
    duration_seconds: float
    segments: tuple[AnimationSegment, ...]
    command: tuple[str, ...]
    asset_id: str | None = None


@runtime_checkable
class TTSProvider(Protocol):
    """Replaceable text-to-speech contract."""

    @property
    def provider_name(self) -> str:
        """Return the stable provider identity."""

    def synthesize(self, text: str, output_path: Path) -> TTSResult:
        """Write speech audio for ``text`` to ``output_path``."""


def default_command_runner(command: list[str], timeout: float) -> CommandResult:
    """Run an argv list with ``shell=False`` and a hard timeout."""
    _validate_command(command)
    try:
        completed = subprocess.run(
            command,
            shell=False,
            check=False,
            timeout=timeout,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise VideoRenderError(f"command binary not found: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise VideoRenderError(
            f"command timed out after {timeout} seconds: {command[0]}"
        ) from exc
    return CommandResult(
        returncode=int(completed.returncode),
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
    )


class MockTTSProvider:
    """Offline deterministic TTS that writes a silent WAV file."""

    def __init__(
        self,
        *,
        sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
        words_per_second: float = DEFAULT_WORDS_PER_SECOND,
        provider_name: str = "mock-tts",
    ) -> None:
        if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
            raise TypeError("sample_rate_hz must be an integer")
        if sample_rate_hz < 8000:
            raise ValueError("sample_rate_hz must be at least 8000")
        rate = _finite_number(words_per_second, "words_per_second")
        if rate <= 0:
            raise ValueError("words_per_second must be greater than 0")
        if not isinstance(provider_name, str) or not provider_name.strip():
            raise ValueError("provider_name must be a non-empty string")
        self._sample_rate_hz = sample_rate_hz
        self._words_per_second = rate
        self._provider_name = provider_name.strip()

    @property
    def provider_name(self) -> str:
        """Return the mock provider identity."""
        return self._provider_name

    def synthesize(self, text: str, output_path: Path) -> TTSResult:
        """Write a silent WAV whose duration scales with word count."""
        script = _require_script(text)
        path = _validate_output_file(output_path, suffix=".wav")
        duration = estimate_speech_duration(
            script,
            words_per_second=self._words_per_second,
        )
        write_silent_wav(path, duration, sample_rate_hz=self._sample_rate_hz)
        return TTSResult(
            audio_path=path,
            duration_seconds=duration,
            provider_name=self.provider_name,
            sample_rate_hz=self._sample_rate_hz,
        )


class LocalCommandTTSProvider:
    """Opt-in adapter for local ``espeak-ng`` or ``piper`` CLI engines."""

    def __init__(
        self,
        engine: str = "espeak-ng",
        *,
        binary: str | None = None,
        piper_model: Path | str | None = None,
        command_runner: CommandRunner | None = None,
        binary_resolver: BinaryResolver | None = None,
        timeout_seconds: float = 30.0,
        sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    ) -> None:
        if engine not in {"espeak-ng", "espeak", "piper"}:
            raise ValueError("engine must be espeak-ng, espeak, or piper")
        resolved_binary = binary if binary is not None else engine
        _validate_binary_name(resolved_binary, "binary")
        timeout = _finite_number(timeout_seconds, "timeout_seconds")
        if timeout <= 0:
            raise ValueError("timeout_seconds must be greater than 0")
        if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
            raise TypeError("sample_rate_hz must be an integer")
        if sample_rate_hz < 8000:
            raise ValueError("sample_rate_hz must be at least 8000")
        if command_runner is not None and not callable(command_runner):
            raise TypeError("command_runner must be callable or None")
        if binary_resolver is not None and not callable(binary_resolver):
            raise TypeError("binary_resolver must be callable or None")
        model_path = None if piper_model is None else Path(piper_model)
        if engine == "piper" and model_path is None:
            raise ValueError("piper_model is required when engine is piper")
        self.engine = engine
        self.binary = resolved_binary
        self.piper_model = model_path
        self._command_runner = command_runner or default_command_runner
        self._binary_resolver = binary_resolver or shutil.which
        self.timeout_seconds = timeout
        self._sample_rate_hz = sample_rate_hz

    @property
    def provider_name(self) -> str:
        """Return the local engine identity."""
        return f"local-{self.engine}"

    def synthesize(self, text: str, output_path: Path) -> TTSResult:
        """Invoke the local TTS binary and read the resulting WAV duration."""
        script = _require_script(text)
        path = _validate_output_file(output_path, suffix=".wav")
        resolved = self._binary_resolver(self.binary)
        if not resolved:
            raise VideoRenderError(f"TTS binary is missing: {self.binary}")
        _validate_binary_name(resolved, "resolved binary")
        command = self._build_command(resolved, path, script)
        result = self._command_runner(command, self.timeout_seconds)
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "unknown error"
            raise VideoRenderError(f"local TTS failed: {detail}")
        if not path.is_file():
            raise VideoRenderError("local TTS did not write an audio file")
        duration, sample_rate = read_wav_duration(path)
        return TTSResult(
            audio_path=path,
            duration_seconds=duration,
            provider_name=self.provider_name,
            sample_rate_hz=sample_rate or self._sample_rate_hz,
        )

    def _build_command(self, binary: str, output_path: Path, text: str) -> list[str]:
        output = str(output_path)
        if self.engine == "piper":
            if self.piper_model is None:
                raise VideoRenderError("piper_model is required when engine is piper")
            model = str(_validate_existing_file(self.piper_model, "piper_model"))
            return [binary, "--model", model, "--output_file", output, "--", text]
        return [binary, "-w", output, "--", text]


class FliteTTSProvider:
    """Use FFmpeg's local Flite synthesizer, with text in a private input file."""

    provider_name = "local-flite"

    def __init__(self, binary: str = "ffmpeg") -> None:
        self.binary = binary

    def synthesize(self, text: str, output_path: Path) -> TTSResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("speech text must be non-empty")
        # Never interpolate viewer/model text into a shell or filter expression.
        with tempfile.TemporaryDirectory(prefix="zeus-flite-") as directory:
            work = Path(directory)
            (work / "script.txt").write_text(text, encoding="utf-8")
            try:
                subprocess.run(
                    [
                        self.binary, "-nostdin", "-hide_banner", "-loglevel", "error",
                        "-f", "lavfi", "-i", "flite=textfile=script.txt:voice=rms",
                        "-t", "45", "-c:a", "pcm_s16le", "voice.wav",
                    ],
                    cwd=work,
                    check=True,
                    shell=False,
                    timeout=20,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise VideoRenderError("local Flite synthesis failed") from exc
            shutil.copyfile(work / "voice.wav", output_path)
        duration, rate = read_wav_duration(output_path)
        return TTSResult(output_path, duration, self.provider_name, rate)


def estimate_speech_duration(
    text: str,
    *,
    words_per_second: float = DEFAULT_WORDS_PER_SECOND,
) -> float:
    """Return a deterministic speech duration from word count."""
    script = _require_script(text)
    rate = _finite_number(words_per_second, "words_per_second")
    if rate <= 0:
        raise ValueError("words_per_second must be greater than 0")
    words = max(1, len(script.split()))
    return max(MIN_TTS_DURATION_SECONDS, round(words / rate, 3))


def write_silent_wav(
    path: Path,
    duration_seconds: float,
    *,
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
) -> Path:
    """Write a valid silent 16-bit mono WAV using only the standard library."""
    output = _validate_output_file(path, suffix=".wav")
    duration = _finite_number(duration_seconds, "duration_seconds")
    if duration <= 0:
        raise ValueError("duration_seconds must be greater than 0")
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
        raise TypeError("sample_rate_hz must be an integer")
    if sample_rate_hz < 8000:
        raise ValueError("sample_rate_hz must be at least 8000")
    frame_count = max(1, round(duration * sample_rate_hz))
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate_hz)
        silence = struct.pack("<h", 0) * frame_count
        handle.writeframes(silence)
    return output


def read_wav_duration(path: Path) -> tuple[float, int]:
    """Return duration and sample rate for a readable WAV file."""
    wav_path = _validate_existing_file(path, "audio_path")
    try:
        with wave.open(str(wav_path), "rb") as handle:
            frames = handle.getnframes()
            rate = handle.getframerate()
    except wave.Error as exc:
        raise VideoRenderError(f"audio file is not a valid WAV: {wav_path}") from exc
    if rate <= 0 or frames <= 0:
        raise VideoRenderError("WAV file has an empty or invalid duration")
    return frames / float(rate), int(rate)


def script_from_source(source: str | HostTurn | ContentDraft | ContentRevision) -> str:
    """Extract spoken script text from a string, host turn, or content draft."""
    if isinstance(source, str):
        return _require_script(source)
    if isinstance(source, HostTurn):
        return _require_script(source.reply_text)
    if isinstance(source, ContentRevision):
        return _require_script(source.body)
    if isinstance(source, ContentDraft):
        return _require_script(source.latest_revision().body)
    raise TypeError("source must be a script, HostTurn, ContentDraft, or ContentRevision")


def split_caption_chunks(script: str, *, max_words: int = MAX_CAPTION_WORDS) -> tuple[str, ...]:
    """Break a script into deterministic caption chunks."""
    text = _require_script(script)
    if isinstance(max_words, bool) or not isinstance(max_words, int) or max_words < 1:
        raise ValueError("max_words must be a positive integer")
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    chunks: list[str] = []
    for sentence in sentences or [text]:
        words = sentence.split()
        for index in range(0, len(words), max_words):
            chunks.append(" ".join(words[index : index + max_words]))
    return tuple(chunks)


def build_clip_timeline(
    script: str | HostTurn | ContentDraft | ContentRevision,
    tts_result: TTSResult,
) -> ClipTimeline:
    """Build idle/talking segments synced to a TTS duration."""
    if not isinstance(tts_result, TTSResult):
        raise TypeError("tts_result must be a TTSResult")
    text = script_from_source(script)
    chunks = split_caption_chunks(text)
    duration = tts_result.duration_seconds
    intro = INTRO_IDLE_SECONDS if duration >= 1.2 else 0.0
    outro = OUTRO_IDLE_SECONDS if duration >= 1.6 else 0.0
    pause_budget = PAUSE_IDLE_SECONDS * max(0, len(chunks) - 1)
    reserved = intro + outro + pause_budget
    if reserved >= duration:
        intro = 0.0
        outro = 0.0
        pause_budget = 0.0
        reserved = 0.0
    talking_budget = max(0.05, duration - reserved)
    weights = [max(1, len(chunk.split())) for chunk in chunks]
    total_weight = sum(weights)
    segments: list[AnimationSegment] = []
    captions: list[AnimationSegment] = []
    cursor = 0.0
    if intro > 0:
        segments.append(
            AnimationSegment(0.0, intro, ANIMATION_IDLE, caption="")
        )
        cursor = intro
    for index, chunk in enumerate(chunks):
        share = talking_budget * (weights[index] / total_weight)
        end = duration - outro if index == len(chunks) - 1 else cursor + share
        talking = AnimationSegment(cursor, end, ANIMATION_TALKING, caption=chunk)
        segments.append(talking)
        captions.append(talking)
        cursor = end
        if index < len(chunks) - 1 and pause_budget > 0:
            pause_end = min(duration - outro, cursor + PAUSE_IDLE_SECONDS)
            if pause_end > cursor:
                segments.append(
                    AnimationSegment(cursor, pause_end, ANIMATION_IDLE, caption="")
                )
                cursor = pause_end
    if outro > 0 and duration > cursor:
        segments.append(
            AnimationSegment(cursor, duration, ANIMATION_IDLE, caption="")
        )
    return ClipTimeline(
        script=text,
        duration_seconds=duration,
        segments=tuple(segments),
        captions=tuple(captions),
    )


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp ``HH:MM:SS,mmm``."""
    value = _finite_number(seconds, "seconds")
    if value < 0:
        raise ValueError("seconds must be non-negative")
    total_ms = round(value * 1000)
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_srt(timeline: ClipTimeline | Sequence[AnimationSegment]) -> str:
    """Return a deterministic SubRip caption document."""
    if isinstance(timeline, ClipTimeline):
        captions = timeline.captions
    else:
        captions = tuple(timeline)
    if not captions:
        raise ValueError("captions must be a non-empty sequence")
    blocks: list[str] = []
    for index, segment in enumerate(captions, start=1):
        if not isinstance(segment, AnimationSegment):
            raise TypeError("captions must contain AnimationSegment values")
        text = segment.caption.strip() or "..."
        blocks.append(
            f"{index}\n"
            f"{format_srt_timestamp(segment.start_seconds)} --> "
            f"{format_srt_timestamp(segment.end_seconds)}\n"
            f"{text}\n"
        )
    return "\n".join(blocks).rstrip() + "\n"


def talking_enable_expression(segments: Sequence[AnimationSegment]) -> str:
    """Return an ffmpeg overlay enable expression for talking intervals."""
    parts: list[str] = []
    for segment in segments:
        if segment.animation_state != ANIMATION_TALKING:
            continue
        start = f"{segment.start_seconds:.3f}"
        end = f"{segment.end_seconds:.3f}"
        parts.append(f"between(t,{start},{end})")
    if not parts:
        return "0"
    return "+".join(parts)


def build_ffmpeg_command(
    config: VideoRenderConfig,
    timeline: ClipTimeline,
    *,
    audio_path: Path | str,
    output_path: Path | str,
    srt_path: Path | str | None = None,
) -> list[str]:
    """Build an injection-safe ffmpeg argv list for a 9:16 host clip."""
    if not isinstance(config, VideoRenderConfig):
        raise TypeError("config must be a VideoRenderConfig")
    if not isinstance(timeline, ClipTimeline):
        raise TypeError("timeline must be a ClipTimeline")
    idle = _validate_existing_file(config.idle_gif_path, "idle_gif_path")
    talking = _validate_existing_file(config.talking_gif_path, "talking_gif_path")
    audio = _validate_existing_file(audio_path, "audio_path")
    output = _validate_output_file(output_path, suffix=".mp4")
    duration = f"{timeline.duration_seconds:.3f}"
    enable = talking_enable_expression(timeline.segments)
    color = _ffmpeg_color(config.background_color)
    bob = config.gentle_bob_px
    host_width = max(2, (config.width * 2) // 3)
    if host_width % 2:
        host_width -= 1
    filters = [
        f"[0:v]fps={config.fps},scale={host_width}:-2:flags=neighbor,format=rgba[idle]",
        f"[1:v]fps={config.fps},scale={host_width}:-2:flags=neighbor,format=rgba[talk]",
        f"[idle][talk]overlay=0:0:enable='{enable}'[host]",
        (
            f"color=c={color}:s={config.width}x{config.height}:"
            f"r={config.fps}:d={duration}[bg]"
        ),
        (
            "[bg][host]overlay=x=(W-w)/2:"
            f"y='(H-h)/2+{bob}*sin(t)':shortest=1[bob]"
        ),
    ]
    last_label = "bob"
    if config.crt_scanlines:
        filters.append(
            f"[{last_label}]drawgrid=w=iw:h=4:t=1:c=black@0.28[scan]"
        )
        last_label = "scan"
    if srt_path is not None:
        srt = _validate_existing_file(srt_path, "srt_path")
        escaped = _escape_subtitles_path(srt)
        filters.append(
            f"[{last_label}]subtitles='{escaped}':force_style="
            "'Fontsize=18,PrimaryColour=&H00FFFFFF,Outline=2'[cap]"
        )
        last_label = "cap"
    filters.append(f"[{last_label}]format=yuv420p[vout]")
    command = [
        config.ffmpeg_bin,
        "-y",
        "-stream_loop",
        "-1",
        "-i",
        str(idle),
        "-stream_loop",
        "-1",
        "-i",
        str(talking),
        "-i",
        str(audio),
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[vout]",
        "-map",
        "2:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(config.fps),
        "-c:a",
        "aac",
        "-shortest",
        "-t",
        duration,
        "-movflags",
        "+faststart",
        str(output),
    ]
    _validate_command(command)
    return command


def create_sample_host_gifs(output_dir: Path | str) -> dict[str, Path]:
    """Write valid minimal animated ``idle.gif`` and ``talking.gif`` files."""
    directory = Path(output_dir)
    if directory.exists() and not directory.is_dir():
        raise VideoRenderError(f"output_dir is not a directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    idle_path = directory / "idle.gif"
    talking_path = directory / "talking.gif"
    _write_animated_gif(idle_path, _idle_frames(), delay_cs=18)
    _write_animated_gif(talking_path, _talking_frames(), delay_cs=8)
    return {"idle": idle_path, "talking": talking_path}


class VideoStudio:
    """Render speech-synced vertical host clips without auto-publishing."""

    def __init__(
        self,
        config: VideoRenderConfig | None = None,
        *,
        tts_provider: TTSProvider | None = None,
        command_runner: CommandRunner | None = None,
        event_log: EventLog | None = None,
        content_studio: ContentStudio | None = None,
    ) -> None:
        self.config = config if config is not None else VideoRenderConfig()
        if not isinstance(self.config, VideoRenderConfig):
            raise TypeError("config must be a VideoRenderConfig or None")
        self.tts_provider = tts_provider if tts_provider is not None else MockTTSProvider()
        if not isinstance(self.tts_provider, TTSProvider):
            raise TypeError("tts_provider must implement TTSProvider")
        if command_runner is not None and not callable(command_runner):
            raise TypeError("command_runner must be callable or None")
        if content_studio is not None and not isinstance(content_studio, ContentStudio):
            raise TypeError("content_studio must be a ContentStudio or None")
        self.command_runner = command_runner or default_command_runner
        self.event_log = require_event_log(event_log)
        self.content_studio = content_studio

    def render_clip(
        self,
        source: str | HostTurn | ContentDraft | ContentRevision,
        output_dir: Path | str,
        *,
        clip_id: str = "clip",
        draft_id: str | None = None,
        attach_asset: bool = True,
        burn_in_captions: bool = False,
    ) -> VideoRenderResult:
        """Synthesize speech, build captions, and render an H.264/AAC MP4."""
        if not isinstance(clip_id, str) or not CLIP_ID_PATTERN.match(clip_id):
            raise VideoRenderError("clip_id must be a safe identifier")
        if not isinstance(attach_asset, bool):
            raise TypeError("attach_asset must be a boolean")
        if not isinstance(burn_in_captions, bool):
            raise TypeError("burn_in_captions must be a boolean")
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        script = script_from_source(source)
        audio_path = directory / f"{clip_id}.wav"
        srt_path = directory / f"{clip_id}.srt"
        video_path = directory / f"{clip_id}.mp4"
        try:
            tts_result = self.tts_provider.synthesize(script, audio_path)
            timeline = build_clip_timeline(script, tts_result)
            srt_path.write_text(build_srt(timeline), encoding="utf-8")
            command = build_ffmpeg_command(
                self.config,
                timeline,
                audio_path=tts_result.audio_path,
                output_path=video_path,
                srt_path=srt_path if burn_in_captions else None,
            )
            result = self.command_runner(command, self.config.timeout_seconds)
            if result.returncode != 0:
                detail = result.stderr.strip() or result.stdout.strip() or "ffmpeg failed"
                raise VideoRenderError(detail)
            if not video_path.is_file():
                raise VideoRenderError("ffmpeg did not write a video file")
            asset_id = None
            if attach_asset and self.content_studio is not None and draft_id is not None:
                asset_id = self._register_draft_asset(
                    draft_id,
                    clip_id,
                    video_path,
                    timeline.duration_seconds,
                    srt_path,
                )
            payload = {
                "clip_id": clip_id,
                "video_path": str(video_path),
                "srt_path": str(srt_path),
                "duration_seconds": timeline.duration_seconds,
                "provider_name": tts_result.provider_name,
                "draft_id": draft_id,
                "asset_id": asset_id,
            }
            self._record(VIDEO_CLIP_RENDERED, payload)
            return VideoRenderResult(
                video_path=video_path,
                srt_path=srt_path,
                audio_path=tts_result.audio_path,
                duration_seconds=timeline.duration_seconds,
                segments=timeline.segments,
                command=tuple(command),
                asset_id=asset_id,
            )
        except Exception as exc:
            self._record(
                VIDEO_CLIP_FAILED,
                {
                    "clip_id": clip_id,
                    "error_type": exc.__class__.__name__,
                    "reason": str(exc),
                    "draft_id": draft_id,
                },
            )
            if isinstance(exc, VideoRenderError):
                raise
            raise VideoRenderError(str(exc)) from exc

    def _register_draft_asset(
        self,
        draft_id: str,
        clip_id: str,
        video_path: Path,
        duration_seconds: float,
        srt_path: Path,
    ) -> str:
        if self.content_studio is None:
            raise VideoRenderError("content_studio is required to register a clip")
        if not isinstance(draft_id, str) or not draft_id.strip():
            raise VideoRenderError("draft_id must be a non-empty string")
        asset = self.content_studio.register_asset(
            name=f"{clip_id}.mp4",
            asset_type="video",
            uri_or_path=str(video_path),
            tags=("short-form", "video-studio"),
            metadata={
                "duration_seconds": duration_seconds,
                "srt_path": str(srt_path),
                "width": self.config.width,
                "height": self.config.height,
            },
        )
        self.content_studio.attach_asset(draft_id, asset.asset_id)
        return asset.asset_id

    def _record(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_log is None:
            return
        self.event_log.record(event_type, payload)


def _idle_frames() -> tuple[bytes, ...]:
    frames = []
    for blink in (False, False, True, False):
        frames.append(_draw_host_frame(mouth_open=False, blink=blink))
    return tuple(frames)


def _talking_frames() -> tuple[bytes, ...]:
    frames = []
    for mouth_open in (False, True, True, False):
        frames.append(_draw_host_frame(mouth_open=mouth_open, blink=False))
    return tuple(frames)


def _draw_host_frame(*, mouth_open: bool, blink: bool) -> bytes:
    width = 48
    height = 48
    pixels = bytearray(width * height)
    for y in range(height):
        for x in range(width):
            dx = x - 24
            dy = y - 24
            color = 0
            if dx * dx + dy * dy <= 18 * 18:
                color = 1
            if not blink and ((x - 18) ** 2 + (y - 20) ** 2 <= 4 or (x - 30) ** 2 + (y - 20) ** 2 <= 4):
                color = 2
            if blink and 16 <= x <= 20 and y == 20:
                color = 2
            if blink and 28 <= x <= 32 and y == 20:
                color = 2
            mouth_pixel = 20 <= x <= 28 and (
                (mouth_open and 30 <= y <= 34) or ((not mouth_open) and y == 32)
            )
            if mouth_pixel:
                color = 3
            pixels[y * width + x] = color
    return bytes(pixels)


def _write_animated_gif(path: Path, frames: Sequence[bytes], *, delay_cs: int) -> None:
    width = 48
    height = 48
    palette = bytearray()
    colors = (
        (11, 16, 32),
        (226, 182, 87),
        (20, 24, 36),
        (180, 72, 72),
    )
    for red, green, blue in colors:
        palette.extend((red, green, blue))
    palette.extend(b"\x00" * (3 * (256 - len(colors))))
    buffer = bytearray()
    buffer.extend(b"GIF89a")
    buffer.extend(struct.pack("<HH", width, height))
    buffer.extend(bytes((0xF7, 0x00, 0x00)))
    buffer.extend(palette)
    buffer.extend(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00")
    for frame in frames:
        if len(frame) != width * height:
            raise VideoRenderError("GIF frame size mismatch")
        buffer.extend(b"\x21\xF9\x04\x04")
        buffer.extend(struct.pack("<H", delay_cs))
        buffer.extend(b"\x00\x00")
        buffer.append(0x2C)
        buffer.extend(struct.pack("<HHHH", 0, 0, width, height))
        buffer.append(0x00)
        min_code_size = 8
        buffer.append(min_code_size)
        encoded = _gif_lzw_encode(frame, min_code_size)
        buffer.extend(_gif_subblocks(encoded))
    buffer.append(0x3B)
    path.write_bytes(bytes(buffer))


def _gif_lzw_encode(indexes: bytes, min_code_size: int) -> bytes:
    clear_code = 1 << min_code_size
    end_code = clear_code + 1
    code_size = min_code_size + 1
    next_code = end_code + 1
    table: dict[bytes, int] = {bytes([index]): index for index in range(clear_code)}
    codes: list[tuple[int, int]] = []

    def emit(code: int) -> None:
        codes.append((code, code_size))

    emit(clear_code)
    if not indexes:
        emit(end_code)
        return _pack_gif_codes(codes)
    prefix = bytes([indexes[0]])
    for index in indexes[1:]:
        suffix = bytes([index])
        combined = prefix + suffix
        if combined in table:
            prefix = combined
            continue
        emit(table[prefix])
        if next_code < 4096:
            table[combined] = next_code
            next_code += 1
            if next_code == (1 << code_size) and code_size < 12:
                code_size += 1
        else:
            emit(clear_code)
            table = {bytes([item]): item for item in range(clear_code)}
            code_size = min_code_size + 1
            next_code = end_code + 1
        prefix = suffix
    emit(table[prefix])
    emit(end_code)
    return _pack_gif_codes(codes)


def _pack_gif_codes(codes: Sequence[tuple[int, int]]) -> bytes:
    buffer = 0
    bits = 0
    packed = bytearray()
    for code, size in codes:
        buffer |= code << bits
        bits += size
        while bits >= 8:
            packed.append(buffer & 0xFF)
            buffer >>= 8
            bits -= 8
    if bits:
        packed.append(buffer & 0xFF)
    return bytes(packed)


def _gif_subblocks(data: bytes) -> bytes:
    blocks = bytearray()
    for offset in range(0, len(data), 255):
        chunk = data[offset : offset + 255]
        blocks.append(len(chunk))
        blocks.extend(chunk)
    blocks.append(0)
    return bytes(blocks)


def _require_script(text: object) -> str:
    if not isinstance(text, str) or not text.strip():
        raise VideoRenderError("script must be a non-empty string")
    return " ".join(text.split())


def _finite_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be a finite number")
    return number


def _positive_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    if value <= 0:
        raise ValueError(f"{field_name} must be greater than 0")
    return value


def _validate_binary_name(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    text = value.strip()
    if any(char in text for char in UNSAFE_PATH_CHARS) or " " in text:
        raise ValueError(f"{field_name} contains unsafe characters")
    return text


def _validate_path_text(path: Path, field_name: str) -> Path:
    text = str(path)
    if not text or any(char in text for char in UNSAFE_PATH_CHARS):
        raise VideoRenderError(f"{field_name} contains unsafe characters")
    return path


def _validate_existing_file(path: Path | str, field_name: str) -> Path:
    resolved = _validate_path_text(Path(path), field_name)
    if not resolved.is_file():
        raise VideoRenderError(f"{field_name} does not exist: {resolved}")
    return resolved


def _validate_output_file(path: Path | str, *, suffix: str) -> Path:
    resolved = _validate_path_text(Path(path), "output_path")
    if resolved.suffix.lower() != suffix:
        raise VideoRenderError(f"output_path must end with {suffix}")
    return resolved


def _validate_command(command: object) -> list[str]:
    if not isinstance(command, list) or not command:
        raise VideoRenderError("command must be a non-empty list of strings")
    cleaned: list[str] = []
    for item in command:
        if not isinstance(item, str) or item == "":
            raise VideoRenderError("command arguments must be non-empty strings")
        if any(char in item for char in ("\x00", "\n", "\r")):
            raise VideoRenderError("command arguments contain unsafe characters")
        cleaned.append(item)
    return cleaned


def _ffmpeg_color(value: str) -> str:
    hex_color = value.removeprefix("#")
    return f"0x{hex_color.lower()}"


def _escape_subtitles_path(path: Path) -> str:
    text = str(path.resolve())
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace(",", "\\,")
    )
