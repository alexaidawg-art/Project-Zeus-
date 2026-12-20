"""Offline tests for the GIF-swapping vertical video studio."""

from __future__ import annotations

import shutil
import wave
from pathlib import Path

import pytest

from zeus.content_models import ContentRevision
from zeus.content_studio import ContentStudio
from zeus.event_log import EventLog
from zeus.live_host import HostTurn, ViewerComment
from zeus.video_studio import (
    VIDEO_CLIP_FAILED,
    VIDEO_CLIP_RENDERED,
    AnimationSegment,
    ClipTimeline,
    CommandResult,
    LocalCommandTTSProvider,
    MockTTSProvider,
    TTSResult,
    VideoRenderConfig,
    VideoRenderError,
    VideoStudio,
    _gif_lzw_encode,
    _write_animated_gif,
    build_clip_timeline,
    build_ffmpeg_command,
    build_srt,
    create_sample_host_gifs,
    default_command_runner,
    estimate_speech_duration,
    format_srt_timestamp,
    read_wav_duration,
    script_from_source,
    split_caption_chunks,
    talking_enable_expression,
    write_silent_wav,
)


def _write_runner(tmp_path: Path) -> tuple[list[list[str]], object]:
    calls: list[list[str]] = []

    def runner(command: list[str], timeout: float) -> CommandResult:
        calls.append(list(command))
        output = Path(command[-1])
        output.write_bytes(b"fake-mp4")
        assert timeout > 0
        return CommandResult(returncode=0, stdout="", stderr="")

    return calls, runner


def test_mock_tts_writes_silent_wav_with_word_scaled_duration(tmp_path: Path) -> None:
    provider = MockTTSProvider()
    short = provider.synthesize("Hello host", tmp_path / "short.wav")
    long = provider.synthesize(
        "Hello host welcome to the live show tonight",
        tmp_path / "long.wav",
    )

    assert short.provider_name == "mock-tts"
    assert short.sample_rate_hz == 22050
    assert short.duration_seconds == estimate_speech_duration("Hello host")
    assert long.duration_seconds > short.duration_seconds
    with wave.open(str(short.audio_path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 22050
        assert handle.getnframes() > 0
    duration, rate = read_wav_duration(short.audio_path)
    assert rate == 22050
    assert duration == pytest.approx(short.duration_seconds, rel=0.05)


def test_mock_tts_rejects_invalid_configuration_and_empty_script(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="sample_rate_hz"):
        MockTTSProvider(sample_rate_hz=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sample_rate_hz"):
        MockTTSProvider(sample_rate_hz=100)
    with pytest.raises(ValueError, match="words_per_second"):
        MockTTSProvider(words_per_second=0)
    with pytest.raises(ValueError, match="provider_name"):
        MockTTSProvider(provider_name=" ")
    provider = MockTTSProvider()
    with pytest.raises(VideoRenderError, match="script"):
        provider.synthesize("  ", tmp_path / "empty.wav")
    with pytest.raises(VideoRenderError, match=".wav"):
        provider.synthesize("Hello", tmp_path / "empty.mp3")


def test_local_tts_missing_binary_and_success_paths(tmp_path: Path) -> None:
    missing = LocalCommandTTSProvider(
        "espeak-ng",
        binary_resolver=lambda _name: None,
        command_runner=lambda command, timeout: CommandResult(0),
    )
    with pytest.raises(VideoRenderError, match="missing"):
        missing.synthesize("Hello there", tmp_path / "missing.wav")

    def writer(command: list[str], timeout: float) -> CommandResult:
        assert command[0] == "/usr/bin/espeak-ng"
        assert command[1] == "-w"
        assert command[-2] == "--"
        write_silent_wav(Path(command[2]), 0.8)
        return CommandResult(returncode=0)

    provider = LocalCommandTTSProvider(
        "espeak-ng",
        binary_resolver=lambda _name: "/usr/bin/espeak-ng",
        command_runner=writer,
    )
    result = provider.synthesize("Hello there", tmp_path / "local.wav")
    assert result.provider_name == "local-espeak-ng"
    assert result.duration_seconds == pytest.approx(0.8, rel=0.05)

    def failing(command: list[str], timeout: float) -> CommandResult:
        return CommandResult(returncode=2, stderr="engine exploded")

    broken = LocalCommandTTSProvider(
        "espeak",
        binary_resolver=lambda _name: "/usr/bin/espeak",
        command_runner=failing,
    )
    with pytest.raises(VideoRenderError, match="engine exploded"):
        broken.synthesize("Hello", tmp_path / "fail.wav")


def test_local_tts_piper_requires_model_and_builds_argv(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="engine"):
        LocalCommandTTSProvider("festival")
    with pytest.raises(ValueError, match="piper_model"):
        LocalCommandTTSProvider("piper")
    model = tmp_path / "voice.onnx"
    model.write_bytes(b"onnx")

    def writer(command: list[str], timeout: float) -> CommandResult:
        assert command[1] == "--model"
        assert command[3] == "--output_file"
        write_silent_wav(Path(command[4]), 0.5)
        return CommandResult(returncode=0)

    provider = LocalCommandTTSProvider(
        "piper",
        piper_model=model,
        binary_resolver=lambda _name: "/usr/bin/piper",
        command_runner=writer,
    )
    result = provider.synthesize("Piper line", tmp_path / "piper.wav")
    assert result.provider_name == "local-piper"


def test_create_sample_host_gifs_writes_valid_gif89a(tmp_path: Path) -> None:
    paths = create_sample_host_gifs(tmp_path)
    for key in ("idle", "talking"):
        data = paths[key].read_bytes()
        assert data.startswith(b"GIF89a")
        assert data.endswith(b"\x3b")
        assert b"NETSCAPE2.0" in data
        assert paths[key].stat().st_size > 100
    with pytest.raises(VideoRenderError, match="not a directory"):
        blocker = tmp_path / "file"
        blocker.write_text("nope", encoding="utf-8")
        create_sample_host_gifs(blocker)


def test_timeline_and_srt_are_deterministic() -> None:
    tts = TTSResult(
        audio_path=Path("voice.wav"),
        duration_seconds=4.0,
        provider_name="mock-tts",
    )
    script = "Welcome to the show. Ask me anything about Zeus tonight!"
    timeline = build_clip_timeline(script, tts)
    again = build_clip_timeline(script, tts)

    assert timeline.segments == again.segments
    assert timeline.segments[0].animation_state == "idle"
    assert any(segment.animation_state == "talking" for segment in timeline.segments)
    assert timeline.segments[-1].animation_state == "idle"
    assert timeline.captions
    srt = build_srt(timeline)
    assert "-->" in srt
    assert "Welcome to the show." in srt
    assert format_srt_timestamp(0) == "00:00:00,000"
    assert format_srt_timestamp(65.5) == "00:01:05,500"
    chunks = split_caption_chunks(script)
    assert chunks[0].startswith("Welcome")
    enable = talking_enable_expression(timeline.segments)
    assert "between(t," in enable


def test_script_from_host_turn_and_content_revision() -> None:
    comment = ViewerComment(
        comment_id="c1",
        viewer_id="ada",
        display_name="Ada",
        text="Hello",
        timestamp=1.0,
    )
    turn = HostTurn(
        turn_id="turn-0001",
        comment=comment,
        reply_text="Glad you are here.",
        target_words=35,
        animation_state="talking",
        is_canned=False,
        timestamp=1.0,
    )
    assert script_from_source(turn) == "Glad you are here."
    with pytest.raises(TypeError):
        script_from_source(123)  # type: ignore[arg-type]


def test_build_ffmpeg_command_is_injection_safe(tmp_path: Path) -> None:
    gifs = create_sample_host_gifs(tmp_path)
    audio = write_silent_wav(tmp_path / "voice.wav", 2.0)
    tts = TTSResult(audio_path=audio, duration_seconds=2.0, provider_name="mock-tts")
    timeline = build_clip_timeline("Hello chat, welcome in.", tts)
    config = VideoRenderConfig(
        idle_gif_path=gifs["idle"],
        talking_gif_path=gifs["talking"],
    )
    command = build_ffmpeg_command(
        config,
        timeline,
        audio_path=audio,
        output_path=tmp_path / "clip.mp4",
    )

    assert command[0] == "ffmpeg"
    assert command.count("-i") == 3
    joined = " ".join(command)
    assert "overlay" in joined
    assert "sin(t)" in joined
    assert "between(t," in joined
    assert "yuv420p" in command
    assert "libx264" in command
    assert "aac" in command
    assert all(isinstance(item, str) for item in command)
    assert ";" not in config.ffmpeg_bin

    evil = tmp_path / "bad;name.wav"
    evil.write_bytes(audio.read_bytes())
    with pytest.raises(VideoRenderError, match="unsafe"):
        build_ffmpeg_command(
            config,
            timeline,
            audio_path=evil,
            output_path=tmp_path / "clip.mp4",
        )


def test_video_studio_render_clip_registers_asset_and_logs(tmp_path: Path) -> None:
    gifs = create_sample_host_gifs(tmp_path / "gifs")
    event_log = EventLog()
    studio_content = ContentStudio(event_log=event_log)
    draft = studio_content.request_content(
        "Short form host clip",
        "short_video",
        "tiktok",
    )
    studio_content.generate_draft(draft.draft_id)
    calls, runner = _write_runner(tmp_path)
    studio = VideoStudio(
        VideoRenderConfig(
            idle_gif_path=gifs["idle"],
            talking_gif_path=gifs["talking"],
        ),
        tts_provider=MockTTSProvider(),
        command_runner=runner,  # type: ignore[arg-type]
        event_log=event_log,
        content_studio=studio_content,
    )

    result = studio.render_clip(
        "Welcome to the Zeus short.",
        tmp_path / "out",
        clip_id="zeus-short",
        draft_id=draft.draft_id,
    )

    assert result.video_path.is_file()
    assert result.srt_path.is_file()
    assert result.audio_path.is_file()
    assert result.asset_id is not None
    attached = studio_content.get_draft(draft.draft_id)
    assert result.asset_id in attached.asset_ids
    assert attached.status.value != "published"
    assert event_log.get_events_by_type(VIDEO_CLIP_RENDERED)
    assert calls
    assert calls[0][0] == "ffmpeg"
    assert "sin(t)" in " ".join(calls[0])


def test_video_studio_logs_failures(tmp_path: Path) -> None:
    gifs = create_sample_host_gifs(tmp_path)
    event_log = EventLog()

    def failing(command: list[str], timeout: float) -> CommandResult:
        return CommandResult(returncode=1, stderr="no encoder")

    studio = VideoStudio(
        VideoRenderConfig(
            idle_gif_path=gifs["idle"],
            talking_gif_path=gifs["talking"],
        ),
        command_runner=failing,
        event_log=event_log,
    )
    with pytest.raises(VideoRenderError, match="no encoder"):
        studio.render_clip("Hello", tmp_path / "fail", clip_id="bad")
    assert event_log.get_events_by_type(VIDEO_CLIP_FAILED)


def test_config_and_timeline_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="even"):
        VideoRenderConfig(width=1081)
    with pytest.raises(ValueError, match="hex"):
        VideoRenderConfig(background_color="blue")
    with pytest.raises(ValueError, match="unsafe"):
        VideoRenderConfig(ffmpeg_bin="ffmpeg; rm")
    with pytest.raises(ValueError, match="animation_state"):
        AnimationSegment(0.0, 1.0, "thinking")
    with pytest.raises(ValueError, match="greater"):
        AnimationSegment(1.0, 1.0, "idle")
    with pytest.raises(TypeError, match="tts_result"):
        build_clip_timeline("Hello", object())  # type: ignore[arg-type]
    timeline = ClipTimeline(
        script="Hi",
        duration_seconds=1.0,
        segments=(AnimationSegment(0.0, 1.0, "talking", caption="Hi"),),
        captions=(AnimationSegment(0.0, 1.0, "talking", caption="Hi"),),
    )
    assert talking_enable_expression(timeline.segments).startswith("between")
    assert talking_enable_expression(()) == "0"


def test_default_command_runner_rejects_unsafe_argv() -> None:
    with pytest.raises(VideoRenderError, match="non-empty list"):
        default_command_runner([], 1.0)
    with pytest.raises(VideoRenderError, match="unsafe"):
        default_command_runner(["ffmpeg", "bad\narg"], 1.0)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_real_ffmpeg_smoke_renders_mp4(tmp_path: Path) -> None:
    gifs = create_sample_host_gifs(tmp_path / "gifs")
    studio = VideoStudio(
        VideoRenderConfig(
            idle_gif_path=gifs["idle"],
            talking_gif_path=gifs["talking"],
            timeout_seconds=60.0,
        ),
        tts_provider=MockTTSProvider(),
    )
    result = studio.render_clip(
        "Hello from the Zeus video studio.",
        tmp_path / "smoke",
        clip_id="smoke",
        burn_in_captions=True,
    )
    data = result.video_path.read_bytes()
    assert data[4:8] == b"ftyp"
    assert result.video_path.stat().st_size > 1000


def test_tts_result_and_config_reject_invalid_values() -> None:
    with pytest.raises(TypeError, match="duration_seconds"):
        TTSResult(Path("a.wav"), True, "mock")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duration_seconds"):
        TTSResult(Path("a.wav"), 0, "mock")
    with pytest.raises(ValueError, match="provider_name"):
        TTSResult(Path("a.wav"), 1.0, " ")
    with pytest.raises(TypeError, match="sample_rate_hz"):
        TTSResult(Path("a.wav"), 1.0, "mock", sample_rate_hz=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sample_rate_hz"):
        TTSResult(Path("a.wav"), 1.0, "mock", sample_rate_hz=100)
    with pytest.raises(TypeError, match="caption"):
        AnimationSegment(0.0, 1.0, "idle", caption=3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="start_seconds"):
        AnimationSegment(-0.1, 1.0, "idle")
    assert AnimationSegment(0.0, 1.5, "talking").duration_seconds == 1.5
    with pytest.raises(ValueError, match="script"):
        ClipTimeline("", 1.0, (AnimationSegment(0.0, 1.0, "idle"),), ())
    with pytest.raises(ValueError, match="duration_seconds"):
        ClipTimeline("Hi", 0.0, (AnimationSegment(0.0, 1.0, "idle"),), ())
    with pytest.raises(ValueError, match="segments"):
        ClipTimeline("Hi", 1.0, (), ())
    with pytest.raises(TypeError, match="crt_scanlines"):
        VideoRenderConfig(crt_scanlines=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="gentle_bob_px"):
        VideoRenderConfig(gentle_bob_px=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gentle_bob_px"):
        VideoRenderConfig(gentle_bob_px=-1)
    with pytest.raises(ValueError, match="timeout_seconds"):
        VideoRenderConfig(timeout_seconds=0)
    with pytest.raises(TypeError, match="width"):
        VideoRenderConfig(width=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="width"):
        VideoRenderConfig(width=0)
    with pytest.raises(ValueError, match="ffmpeg_bin"):
        VideoRenderConfig(ffmpeg_bin=" ")


def test_helper_validation_and_short_timeline(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="words_per_second"):
        estimate_speech_duration("Hello", words_per_second=0)
    with pytest.raises(TypeError, match="words_per_second"):
        MockTTSProvider(words_per_second=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duration_seconds"):
        write_silent_wav(tmp_path / "bad.wav", 0)
    with pytest.raises(TypeError, match="sample_rate_hz"):
        write_silent_wav(tmp_path / "bad.wav", 1.0, sample_rate_hz=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sample_rate_hz"):
        write_silent_wav(tmp_path / "bad.wav", 1.0, sample_rate_hz=100)
    bogus = tmp_path / "bogus.wav"
    bogus.write_bytes(b"not-a-wav")
    with pytest.raises(VideoRenderError, match="valid WAV"):
        read_wav_duration(bogus)
    empty = tmp_path / "empty.wav"
    with wave.open(str(empty), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(22050)
        handle.writeframes(b"")
    with pytest.raises(VideoRenderError, match="empty"):
        read_wav_duration(empty)
    with pytest.raises(VideoRenderError, match="does not exist"):
        read_wav_duration(tmp_path / "missing.wav")
    revision = ContentRevision(1, "Title", "Draft body text", "alex")
    assert script_from_source(revision) == "Draft body text"
    studio = ContentStudio()
    draft_id = studio.request_content("Brief", "short_video", "tiktok").draft_id
    studio.generate_draft(draft_id)
    assert "Brief" in script_from_source(studio.get_draft(draft_id))
    with pytest.raises(ValueError, match="max_words"):
        split_caption_chunks("Hello", max_words=0)
    long_script = " ".join(f"word{index}" for index in range(20))
    chunks = split_caption_chunks(long_script, max_words=8)
    assert len(chunks) == 3
    short = TTSResult(tmp_path / "a.wav", 0.5, "mock")
    timeline = build_clip_timeline("Hi there", short)
    assert timeline.segments[0].animation_state == "talking"
    crowded = TTSResult(tmp_path / "b.wav", 2.0, "mock")
    crowded_script = ". ".join(f"Chunk {index} words here" for index in range(12))
    crowded_timeline = build_clip_timeline(crowded_script, crowded)
    assert crowded_timeline.segments[0].animation_state == "talking"
    mid = TTSResult(tmp_path / "c.wav", 1.5, "mock")
    mid_timeline = build_clip_timeline("Hello there. Second line.", mid)
    assert mid_timeline.segments[-1].end_seconds == pytest.approx(1.5)
    with pytest.raises(ValueError, match="seconds"):
        format_srt_timestamp(-1)
    with pytest.raises(ValueError, match="non-empty"):
        build_srt(())
    with pytest.raises(TypeError, match="AnimationSegment"):
        build_srt(("nope",))  # type: ignore[arg-type]
    silent_caption = build_srt((AnimationSegment(0.0, 0.4, "talking", caption="  "),))
    assert "..." in silent_caption
    with pytest.raises(TypeError, match="finite|number"):
        format_srt_timestamp(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        format_srt_timestamp(float("nan"))


def test_local_tts_and_studio_error_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="timeout_seconds"):
        LocalCommandTTSProvider(timeout_seconds=0)
    with pytest.raises(TypeError, match="sample_rate_hz"):
        LocalCommandTTSProvider(sample_rate_hz=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sample_rate_hz"):
        LocalCommandTTSProvider(sample_rate_hz=10)
    with pytest.raises(TypeError, match="command_runner"):
        LocalCommandTTSProvider(command_runner=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="binary_resolver"):
        LocalCommandTTSProvider(binary_resolver=object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="binary"):
        LocalCommandTTSProvider(binary="espeak ng")

    def no_write(command: list[str], timeout: float) -> CommandResult:
        return CommandResult(returncode=0)

    missing_file = LocalCommandTTSProvider(
        binary_resolver=lambda _name: "/usr/bin/espeak-ng",
        command_runner=no_write,
    )
    with pytest.raises(VideoRenderError, match="did not write"):
        missing_file.synthesize("Hello", tmp_path / "absent.wav")

    def stdout_fail(command: list[str], timeout: float) -> CommandResult:
        return CommandResult(returncode=1, stdout="stdout boom")

    stdout_provider = LocalCommandTTSProvider(
        binary_resolver=lambda _name: "/usr/bin/espeak-ng",
        command_runner=stdout_fail,
    )
    with pytest.raises(VideoRenderError, match="stdout boom"):
        stdout_provider.synthesize("Hello", tmp_path / "stdout.wav")

    gifs = create_sample_host_gifs(tmp_path / "gifs")
    with pytest.raises(TypeError, match="VideoRenderConfig"):
        VideoStudio(config=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TTSProvider"):
        VideoStudio(tts_provider=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="command_runner"):
        VideoStudio(command_runner=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ContentStudio"):
        VideoStudio(content_studio=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="EventLog"):
        VideoStudio(event_log=object())  # type: ignore[arg-type]

    def silent_ok(command: list[str], timeout: float) -> CommandResult:
        return CommandResult(returncode=0)

    studio = VideoStudio(
        VideoRenderConfig(idle_gif_path=gifs["idle"], talking_gif_path=gifs["talking"]),
        command_runner=silent_ok,
    )
    with pytest.raises(VideoRenderError, match="clip_id"):
        studio.render_clip("Hello", tmp_path / "bad-id", clip_id="../x")
    with pytest.raises(TypeError, match="attach_asset"):
        studio.render_clip("Hello", tmp_path / "bad-flag", attach_asset=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="burn_in_captions"):
        studio.render_clip(
            "Hello",
            tmp_path / "bad-burn",
            burn_in_captions=1,  # type: ignore[arg-type]
        )
    with pytest.raises(VideoRenderError, match="did not write a video"):
        studio.render_clip("Hello there", tmp_path / "no-video", clip_id="novid")

    class BoomTTS:
        provider_name = "boom"

        def synthesize(self, text: str, output_path: Path) -> TTSResult:
            raise RuntimeError("tts exploded")

    exploding = VideoStudio(
        VideoRenderConfig(idle_gif_path=gifs["idle"], talking_gif_path=gifs["talking"]),
        tts_provider=BoomTTS(),
        command_runner=silent_ok,
        event_log=EventLog(),
    )
    with pytest.raises(VideoRenderError, match="tts exploded"):
        exploding.render_clip("Hello", tmp_path / "boom")

    piper = LocalCommandTTSProvider(
        "piper",
        piper_model=tmp_path / "voice.onnx",
        binary_resolver=lambda _name: "/usr/bin/piper",
        command_runner=lambda command, timeout: CommandResult(0),
    )
    piper.piper_model = None
    with pytest.raises(VideoRenderError, match="piper_model"):
        piper._build_command("/usr/bin/piper", tmp_path / "x.wav", "Hi")

    registrar = VideoStudio(
        VideoRenderConfig(idle_gif_path=gifs["idle"], talking_gif_path=gifs["talking"]),
        command_runner=silent_ok,
    )
    with pytest.raises(VideoRenderError, match="content_studio"):
        registrar._register_draft_asset("draft-001", "clip", tmp_path / "a.mp4", 1.0, tmp_path / "a.srt")
    registrar.content_studio = ContentStudio()
    with pytest.raises(VideoRenderError, match="draft_id"):
        registrar._register_draft_asset(" ", "clip", tmp_path / "a.mp4", 1.0, tmp_path / "a.srt")


def test_ffmpeg_command_optional_filters_and_missing_inputs(tmp_path: Path) -> None:
    gifs = create_sample_host_gifs(tmp_path)
    audio = write_silent_wav(tmp_path / "voice.wav", 2.0)
    tts = TTSResult(audio, 2.0, "mock")
    timeline = build_clip_timeline("Hello chat.", tts)
    srt = tmp_path / "clip.srt"
    srt.write_text(build_srt(timeline), encoding="utf-8")
    config = VideoRenderConfig(
        idle_gif_path=gifs["idle"],
        talking_gif_path=gifs["talking"],
        crt_scanlines=False,
        background_color="0b1020",
    )
    odd_config = VideoRenderConfig(
        width=1082,
        idle_gif_path=gifs["idle"],
        talking_gif_path=gifs["talking"],
        crt_scanlines=False,
        background_color="0b1020",
    )
    command = build_ffmpeg_command(
        odd_config,
        timeline,
        audio_path=audio,
        output_path=tmp_path / "plain.mp4",
        srt_path=srt,
    )
    joined = ";".join(command)
    assert "drawgrid" not in joined
    assert "subtitles=" in joined
    with pytest.raises(TypeError, match="VideoRenderConfig"):
        build_ffmpeg_command(object(), timeline, audio_path=audio, output_path=tmp_path / "x.mp4")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ClipTimeline"):
        build_ffmpeg_command(config, object(), audio_path=audio, output_path=tmp_path / "x.mp4")  # type: ignore[arg-type]
    with pytest.raises(VideoRenderError, match="does not exist"):
        build_ffmpeg_command(
            VideoRenderConfig(
                idle_gif_path=tmp_path / "missing.gif",
                talking_gif_path=gifs["talking"],
            ),
            timeline,
            audio_path=audio,
            output_path=tmp_path / "x.mp4",
        )


def test_default_runner_missing_binary_and_timeout() -> None:
    with pytest.raises(VideoRenderError, match="not found"):
        default_command_runner(["zeus-missing-ffmpeg-bin"], 1.0)
    with pytest.raises(VideoRenderError, match="timed out"):
        default_command_runner(["sleep", "2"], 0.1)
    result = default_command_runner(["true"], 2.0)
    assert result.returncode == 0
    with pytest.raises(VideoRenderError, match="non-empty strings"):
        default_command_runner(["ffmpeg", ""], 1.0)


def test_gif_encoder_edge_paths(tmp_path: Path) -> None:
    encoded = _gif_lzw_encode(b"", 8)
    assert encoded
    long_indexes = bytes(((index * 73) + (index * index * 19)) % 256 for index in range(60000))
    packed = _gif_lzw_encode(long_indexes, 8)
    assert packed
    with pytest.raises(VideoRenderError, match="frame size"):
        _write_animated_gif(tmp_path / "bad.gif", (b"short",), delay_cs=4)
    create_sample_host_gifs(tmp_path / "nested" / "gifs")
