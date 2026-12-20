"""Check process status and progress events at the supported CLI boundaries."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hermecho import cli
from hermecho.progress import PROGRESS_PREFIX

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.mark.parametrize("entry", [["-m", "hermecho.cli"], [str(SRC / "main.py")]])
@pytest.mark.parametrize("backend,stage", [("whisper", "audio_extraction"), ("openrouter", "transcription")])
def test_blocked_cli_exits_nonzero_without_completion(tmp_path, entry, backend, stage):
    # Only the executable lookup should run before these failures.
    tool = tmp_path / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    tool.touch(mode=0o755)
    env = dict(os.environ, PATH=str(tmp_path), PYTHONPATH=str(SRC),
               PYTHON_DOTENV_DISABLED="1", OPENROUTER_API_KEY="")
    result = subprocess.run(
        [sys.executable, *entry, "missing.mp4", "--transcribe-only", "--transcription-backend", backend],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15,
    )
    events = [json.loads(line.removeprefix(PROGRESS_PREFIX))
              for line in result.stdout.splitlines() if line.startswith(PROGRESS_PREFIX)]
    assert result.returncode == 1, result.stderr
    assert events and (events[-1]["stage"], events[-1]["status"]) == (stage, "error")
    assert not any(event["stage"] == "completion" for event in events)
    assert not (tmp_path / "output").exists()


def test_missing_ffmpeg_stops_before_pipeline(monkeypatch):
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "is_ffmpeg_installed", lambda: False)
    monkeypatch.setattr(cli, "process_video", lambda config: pytest.fail("unexpected job"))
    with pytest.raises(SystemExit) as error:
        cli.main(["clip.mp4"])
    assert error.value.code == 1


def test_successful_cli_returns_normally(monkeypatch):
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "is_ffmpeg_installed", lambda: True)
    monkeypatch.setattr(cli, "process_video", lambda config: True)
    assert cli.main(["clip.mp4"]) is None
