"""Verify paired delivery without media processing or provider calls."""
from dataclasses import replace
from pathlib import Path
import re
from unittest.mock import Mock

import pytest

from hermecho import cli, pipeline


@pytest.fixture
def job(tmp_path, monkeypatch):
    (tmp_path / "clip.mp4").write_bytes(b"video")
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(pipeline, "extract_audio", Mock(return_value=str(audio)))
    monkeypatch.setattr(pipeline, "transcribe_audio", Mock(return_value=[{
        "start": 0.123, "end": 1.456, "text": "Hello.",
        "words": [{"word": "Hello.", "start": 0.123, "end": 1.456}],
    }]))
    monkeypatch.setattr(pipeline, "load_reference_material", lambda _: "")
    monkeypatch.setattr(pipeline, "load_locked_terms", lambda _: {})
    monkeypatch.setattr(pipeline, "translate_segments", Mock(return_value=[
        {"start": 0.123, "end": 1.456, "text": "你好。"},
    ]))
    monkeypatch.setattr(pipeline, "_burn_translation", Mock(side_effect=AssertionError))
    monkeypatch.setattr(pipeline, "is_portrait_video", Mock(return_value=False))
    monkeypatch.setattr(pipeline, "_video_duration_seconds", Mock(return_value=3))
    return cli.config_from_args(cli.parse_args([
        "clip.mp4", "--paired-srt-only", "--input_dir", str(tmp_path),
        "--output_dir", str(tmp_path / "out"), "--stage-cooldown", "0",
        "--transcription-backend", "whisper",
    ]))


@pytest.mark.parametrize("imported", [False, True])
def test_only_pair_matches_legacy_export(job, tmp_path, imported):
    if imported:
        source = tmp_path / "source.srt"
        source.write_text("1\n00:00:02,123 --> 00:00:02,123\nHello.\n")
        job.source_srt = str(source)
    assert pipeline.process_video(job)
    output = tmp_path / "out"
    transcript, = output.rglob("*_transcript_source.srt")
    assert re.fullmatch(r"clip_\d{8}_\d{6}_[a-f0-9]{12}_transcript_source.srt", transcript.name)
    translated = transcript.with_name(transcript.name.replace("_transcript_source", "_subtitles"))
    assert transcript.parent == output
    assert set(output.rglob("*")) == {transcript, translated}
    pipeline.is_portrait_video.assert_not_called()
    pipeline._video_duration_seconds.assert_not_called()
    if imported:
        pipeline.extract_audio.assert_not_called()

    legacy = tmp_path / "legacy"
    assert pipeline.process_video(replace(job, output_dir=str(legacy), paired_srt_only=False,
                                          srt_only=True, save_source_transcript=True))
    assert next(legacy.rglob("*_subtitle_bundle.json")).is_file()
    for path, suffix in [(transcript, "_transcript_source.srt"), (translated, "_subtitles.srt")]:
        assert path.read_bytes() == next(legacy.rglob("*" + suffix)).read_bytes()


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("imported", [False, True])
def test_input_paths_never_redirect_delivery(job, tmp_path, absolute, imported):
    inputs = tmp_path / "media"
    inputs.mkdir()
    video = (tmp_path / "clip.mp4").rename(inputs / "clip.mp4")
    job.video_filename = str(video if absolute else video.relative_to(tmp_path))
    if imported:
        source = tmp_path / "external.srt"
        source.write_text("1\n00:00:00,123 --> 00:00:01,456\nHello.\n")
        job.source_srt = str(source)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert pipeline.process_video(job)
    output = Path(job.output_dir)
    transcript, = output.glob("clip_*_transcript_source.srt")
    translation, = output.glob("clip_*_subtitles.srt")
    assert set(tmp_path.rglob("*")) == {*before, inputs, output, transcript, translation}
    assert all(path.read_bytes() == data for path, data in before.items())


def test_fresh_runs_keep_existing_files_and_isolate_backend_state(job, tmp_path, monkeypatch):
    job.transcription_backend = "openrouter"
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    out = tmp_path / "out"
    out.mkdir(parents=True)
    existing = out / ".hermecho-checkpoint.json"
    existing.write_bytes(b"old checkpoint")
    for _ in range(2):
        assert pipeline.process_video(job)
        work = Path(pipeline.transcribe_audio.call_args.kwargs["checkpoint_path"]).parent
        assert not work.is_relative_to(tmp_path / "out") and not work.exists()
    assert pipeline.transcribe_audio.call_count == 2
    assert existing.read_bytes() == b"old checkpoint"
    assert len(list(out.glob("*.srt"))) == 4
    assert len(list(out.rglob("*"))) == 5


def test_failed_translation_or_second_write_leaves_no_srt(job, tmp_path, monkeypatch):
    job.save_source_transcript = True
    translated = pipeline.translate_segments.return_value
    pipeline.translate_segments.return_value = None
    assert not pipeline.process_video(job)
    assert not list(tmp_path.rglob("*.srt"))

    pipeline.translate_segments.return_value = translated

    def fail_second(segments, output):
        output.write("partial")
        if output.name.endswith("_subtitles.srt"):
            raise OSError("disk full")

    monkeypatch.setattr(pipeline, "write_srt_contents", fail_second)
    with pytest.raises(OSError, match="disk full"):
        pipeline.process_video(job)
    assert not list(tmp_path.rglob("*.srt"))


def test_auto_uses_existing_evidence_and_isolates_mlx_audit(job, monkeypatch):
    job.transcription_backend = "auto"
    monkeypatch.setattr(pipeline, "resolve_transcription_backend", Mock(return_value="mlx"))
    monkeypatch.setattr(pipeline, "validate_mlx_backend", lambda _: None)
    repair = Mock(return_value=pipeline.transcribe_audio.return_value)
    monkeypatch.setattr(pipeline, "repair_mlx_word_timing", repair)
    assert pipeline.process_video(job)
    pipeline.resolve_transcription_backend.assert_called_once_with(
        "auto", job.model, str(Path(job.output_dir) / "asr-comparison")
    )
    work = Path(repair.call_args.kwargs["audit_path"]).parent
    assert not work.is_relative_to(job.output_dir) and not work.exists()


def test_imported_source_keeps_validation_and_blocks_incomplete_pairs(job, tmp_path, monkeypatch):
    source = tmp_path / "captions.srt"
    source.write_text("1\n00:00:00,123 --> 00:00:01,456\nHello.\n")
    job.source_srt = str(source)
    monkeypatch.setattr(pipeline, "load_locked_terms", lambda _: None)
    with pytest.raises(ValueError, match="Locked Terms"):
        pipeline.process_video(job)
    pipeline.translate_segments.assert_not_called()
    monkeypatch.setattr(pipeline, "load_locked_terms", lambda _: {})
    pipeline.translate_segments.return_value = []
    with pytest.raises(ValueError, match="Translation is incomplete"):
        pipeline.process_video(job)
    assert list(tmp_path.rglob("*.srt")) == [source]


def test_second_path_collision_preserves_existing_file(job, tmp_path, monkeypatch):
    base = tmp_path / "clip"
    existing = tmp_path / "clip_subtitles.srt"
    existing.write_bytes(b"old translation")
    monkeypatch.setattr(pipeline, "_output_base", lambda *_: str(base))
    with pytest.raises(FileExistsError):
        pipeline.process_video(job)
    assert existing.read_bytes() == b"old translation"
    assert not (tmp_path / "clip_transcript_source.srt").exists()


def test_conflicting_modes_stop_before_work(job):
    with pytest.raises(SystemExit) as error:
        cli.parse_args(["clip.mp4", "--paired-srt-only", "--transcribe-only"])
    assert error.value.code == 2
    with pytest.raises(ValueError, match="transcribe-only"):
        pipeline.process_video(replace(job, transcribe_only=True))
    pipeline.extract_audio.assert_not_called()
