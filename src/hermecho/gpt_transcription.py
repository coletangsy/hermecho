"""Direct OpenAI transcription with a 25 MB project cap and local FFmpeg silence detection."""

from __future__ import annotations

import os
import re
import subprocess
from contextlib import closing
from pathlib import Path
from typing import Any


OPENAI_BASE_URL = "https://api.openai.com/v1"
GPT_TRANSCRIPTION_MODEL = "gpt-transcribe"
REQUEST_TIMEOUT_SECONDS = 240
MAX_AUDIO_BYTES = 25_000_000
SILENCE_FILTER = "silencedetect=noise=-38dB:d=0.40"

_SILENCE_EVENT_RE = re.compile(
    r"silence_(?P<event>start|end):\s*(?P<time>-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def _safe_exception_message(error: BaseException) -> str:
    """Return a stable provider error without echoing request details or secrets."""
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return f"OpenAI transcription request failed (HTTP {status})."
    return f"OpenAI transcription request failed ({type(error).__name__})."


def _clean_hint(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must contain only strings.")
    return value.strip()


def _openai_client() -> Any:
    """Create the direct OpenAI SDK client only when transcription is requested."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    try:
        from openai import OpenAI
    except ImportError as error:
        raise RuntimeError(
            "The openai package is required for GPT transcription."
        ) from error
    return OpenAI(
        api_key=api_key,
        base_url=OPENAI_BASE_URL,
        max_retries=0,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


def transcribe_gpt(
    audio_path: str,
    language: str | None,
    keywords: tuple[str, ...],
    prompt: str | None,
) -> str:
    """Transcribe one local audio file with ``gpt-transcribe``.

    ``language`` is sent through the model's plural ``languages`` hint.  The
    API treats keywords as hints, so they are kept separate from ``prompt``.
    A direct OpenAI API key is required and the SDK retry budget is explicitly
    zero.  Errors are raised without provider response bodies, file paths, or
    credentials.
    """
    path = Path(audio_path)
    try:
        if not path.is_file():
            raise RuntimeError("GPT transcription audio file was not found.")
        if path.stat().st_size > MAX_AUDIO_BYTES:
            raise RuntimeError(
                "GPT transcription audio exceeds the local 25 MB upload cap."
            )
    except OSError as error:
        raise RuntimeError("Unable to inspect GPT transcription audio.") from error

    cleaned_language = _clean_hint(language, "language") if language is not None else ""
    cleaned_keywords = tuple(
        cleaned
        for keyword in keywords
        for cleaned in (_clean_hint(keyword, "keywords"),)
        if cleaned
    )
    cleaned_prompt = _clean_hint(prompt, "prompt") if prompt is not None else ""

    extra_body: dict[str, Any] = {}
    if cleaned_language:
        extra_body["languages"] = [cleaned_language]
    if cleaned_keywords:
        extra_body["keywords"] = list(cleaned_keywords)

    client = _openai_client()

    try:
        with closing(client), path.open("rb") as audio_file:
            result = client.audio.transcriptions.create(
                model=GPT_TRANSCRIPTION_MODEL,
                file=audio_file,
                **({"prompt": cleaned_prompt} if cleaned_prompt else {}),
                **({"extra_body": extra_body} if extra_body else {}),
            )
    except OSError as error:
        raise RuntimeError("Unable to read GPT transcription audio.") from error
    except Exception as error:
        raise RuntimeError(_safe_exception_message(error)) from None

    text = result.get("text") if isinstance(result, dict) else getattr(result, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(
            "OpenAI transcription response did not include non-empty text."
        )
    return text


def detect_silences(audio_path: str) -> list[tuple[float, float]]:
    """Return complete silence intervals reported by FFmpeg's ``silencedetect``."""
    path = Path(audio_path)
    if not path.is_file():
        raise RuntimeError("Silence detection audio file was not found.")

    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-vn",
        "-i",
        str(path),
        "-af",
        SILENCE_FILTER,
        "-f",
        "null",
        "-",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise RuntimeError("FFmpeg is required for silence detection.") from error
    if completed.returncode != 0:
        raise RuntimeError("FFmpeg silence detection failed.")

    intervals: list[tuple[float, float]] = []
    silence_start: float | None = None
    output = f"{completed.stdout}\n{completed.stderr}"
    for match in _SILENCE_EVENT_RE.finditer(output):
        timestamp = float(match.group("time"))
        if timestamp < 0:
            continue
        if match.group("event").lower() == "start":
            silence_start = timestamp
            continue
        if silence_start is not None and timestamp >= silence_start:
            intervals.append((silence_start, timestamp))
            silence_start = None
    return intervals
