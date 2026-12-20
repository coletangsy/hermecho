"""Exercise audio ownership with simulated FFmpeg and transcription."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from threading import Barrier
from unittest.mock import patch

import pytest

from hermecho.pipeline import PipelineConfig, process_video


@pytest.mark.parametrize("failure", [None, "extraction", "transcription"])
def test_private_audio_cleanup_and_resume(tmp_path, failure):
    (tmp_path / "clip.mp4").touch()
    sibling = tmp_path / "clip.mp3"
    sibling.write_bytes(b"original")
    paths = []

    def ffmpeg(command, **kwargs):
        destination = Path(command[-1])
        paths.append(destination)
        destination.write_bytes(b"audio")
        if failure == "extraction":
            raise subprocess.CalledProcessError(1, command, stderr=b"extraction failed")

    config = PipelineConfig("clip.mp4", input_dir=str(tmp_path), output_dir=str(tmp_path / "out"),
                            transcription_backend="whisper", transcribe_only=True, stage_cooldown=0)
    segments = [{"start": 0.0, "end": 1.0, "text": "hello"}]
    with patch("hermecho.video_processing.subprocess.run", side_effect=ffmpeg), \
         patch("hermecho.pipeline.transcribe_audio",
               return_value=None if failure == "transcription" else segments) as transcribe:
        assert process_video(config) is (failure is None)
        if failure is None:
            assert process_video(config)
    assert transcribe.call_count == (0 if failure == "extraction" else 1)
    assert sibling.read_bytes() == b"original"
    assert len(paths) == (2 if failure is None else 1)
    assert all(not path.parent.exists() for path in paths)
    transcripts = list(tmp_path.rglob("*_transcript.srt"))
    if failure:
        assert not transcripts
    else:
        assert len(transcripts) == 2
        assert transcripts[0].read_bytes() == transcripts[1].read_bytes()


def test_overlapping_jobs_use_distinct_audio(tmp_path):
    (tmp_path / "clip.mp4").touch()
    sibling = tmp_path / "clip.mp3"
    sibling.write_bytes(b"original")
    ready = Barrier(2)
    paths = []

    def ffmpeg(command, **kwargs):
        path = Path(command[-1])
        paths.append(path)
        path.write_bytes(b"audio")
        ready.wait(timeout=5)

    def run(index):
        process_video(PipelineConfig("clip.mp4", input_dir=str(tmp_path), output_dir=str(tmp_path / str(index)),
                                     transcription_backend="whisper", transcribe_only=True, stage_cooldown=0))

    with patch("hermecho.video_processing.subprocess.run", side_effect=ffmpeg), \
         patch("hermecho.pipeline.transcribe_audio", return_value=[{"start": 0.0, "end": 1.0, "text": "hello"}]), \
         ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, range(2)))
    assert len(set(paths)) == 2
    assert all(not path.parent.exists() for path in paths)
    assert sibling.read_bytes() == b"original"
    assert len(list(tmp_path.rglob("*_transcript.srt"))) == 2
