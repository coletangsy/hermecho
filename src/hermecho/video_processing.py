"""
This module contains functions for video and audio processing.
"""
import json
import math
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Iterable, Optional

from tqdm import tqdm

from .progress import emit_progress


def _escape_filter_value(value: str) -> str:
    """
    Escapes a string for use inside single-quoted ffmpeg filter values.
    """
    return value.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _ffmpeg_supports_subtitles_filter() -> bool:
    """
    Returns True if the local ffmpeg binary exposes the `subtitles` filter.
    """
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False

    combined = f"{result.stdout}\n{result.stderr}"
    return any(" subtitles " in f" {line} " for line in combined.splitlines())


def _build_subtitle_style_options(
    font_name: str,
    font_size: int,
    outline_width: int,
    use_box_background: bool,
    margin_v: int,
    margin_h: int,
    alignment: int,
) -> str:
    # BorderStyle=3 uses Outline as padding for the semi-transparent black box.
    border = (
        "Outline=3,Shadow=0,BorderStyle=3,BackColour=&H80000000"
        if use_box_background else f"Outline={outline_width},Shadow=0,BorderStyle=1"
    )
    return (
        f"FontName={_escape_filter_value(font_name)},FontSize={font_size},{border},"
        f"MarginV={margin_v},MarginL={margin_h},MarginR={margin_h},Alignment={alignment}"
    )


def _build_subtitles_filter(
    srt_path: str,
    style_options: str,
    fonts_dir: Optional[str] = None,
) -> str:
    escaped_srt_path = _escape_filter_value(srt_path)
    escaped_style_options = _escape_filter_value(style_options)
    fonts_dir_option = ""
    if fonts_dir:
        fonts_dir_option = f":fontsdir='{_escape_filter_value(fonts_dir)}'"
    return f"subtitles=filename='{escaped_srt_path}'{fonts_dir_option}:force_style='{escaped_style_options}'"


def _probe_duration(path: str | Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(result.stdout.strip())


def _ffprobe_duration(path: Path) -> float:
    """Require positive, finite timing for transcription ranges."""
    duration = _probe_duration(path)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid media duration: {path}")
    return duration


def extract_audio_window(
    source: Path, destination: Path, start: float = 0, duration: float | None = None
) -> None:
    """Produce mono 16 kHz MP3 for a transcription request or review clip."""
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if start:
        command.extend(["-ss", str(start)])
    command.extend(["-i", str(source), "-map", "0:a:0", "-vn"])
    if duration is not None:
        command.extend(["-t", str(duration)])
    command.extend(["-ac", "1", "-ar", "16000", "-codec:a", "libmp3lame",
                    "-b:a", "64k", str(destination)])
    subprocess.run(command, check=True, capture_output=True, text=True)
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(f"Audio extraction produced no data: {destination}")


def _video_duration_seconds(video_path: str) -> Optional[float]:
    try:
        return _probe_duration(video_path)
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        return None


def is_portrait_video(video_path: str) -> bool:
    """Return whether a video's displayed dimensions are portrait."""
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height:stream_tags=rotate:stream_side_data=rotation",
        "-of",
        "json",
        video_path,
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        raise RuntimeError("Could not determine video orientation") from error
    if result.returncode != 0:
        raise RuntimeError("Could not determine video orientation")

    try:
        stream = json.loads(result.stdout)["streams"][0]
        width = int(stream["width"])
        height = int(stream["height"])
        rotation = 0
        tags = stream.get("tags")
        if isinstance(tags, dict):
            rotation = int(float(tags.get("rotate", 0))) % 360
        side_data_list = stream.get("side_data_list")
        for side_data in side_data_list if isinstance(side_data_list, list) else []:
            if isinstance(side_data, dict) and "rotation" in side_data:
                rotation = int(float(side_data["rotation"])) % 360
                break
    except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError("Could not determine video orientation") from error

    if rotation in {90, 270}:
        width, height = height, width
    return height > width


def extract_audio(video_path: str) -> Optional[str]:
    """Extract the audio to a sibling MP3, returning None on failure."""
    print("Extracting audio from video...")
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return None

    audio_path = os.path.splitext(video_path)[0] + ".mp3"
    command = ["ffmpeg", "-i", video_path, "-q:a", "0", "-map", "a", "-y", audio_path]
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except FileNotFoundError:
        print("Error: ffmpeg is not installed. Please install it to proceed.")
        print("On macOS, you can use Homebrew: brew install ffmpeg")
        return None
    except subprocess.CalledProcessError as error:
        print(f"An error occurred while running ffmpeg: {error.stderr.decode()}")
        return None
    print(f"Audio extracted successfully to {audio_path}")
    return audio_path


def _report_burn_progress(lines: Iterable[str], duration: Optional[float]) -> None:
    """Report only advancing whole seconds from FFmpeg's progress stream."""
    total = int(duration) if duration else None
    last = 0
    with tqdm(total=total, desc="Burning subtitles", unit="s", dynamic_ncols=True) as bar:
        for line in lines:
            if not line.startswith("out_time_us="):
                continue
            try:
                current = int(line.removeprefix("out_time_us=")) // 1_000_000
            except ValueError:
                continue
            if current <= last:
                continue
            bar.update(current - last)
            last = current
            elapsed = f"{current}/{total}" if total else str(current)
            emit_progress(
                "burn_in", "running", f"Burning subtitles {elapsed}s",
                current=current,
                total=total,
                pct=min(100, int((current / total) * 100)) if total else None,
            )


def burn_subtitles_into_video(
    video_path: str,
    srt_path: str,
    output_video_path: str,
    font_name: str = "Helvetica",
    fonts_dir: Optional[str] = None,
    font_size: int = 24,
    outline_width: int = 0,
    use_box_background: bool = False,
    margin_v: int = 20,
    margin_h: int = 10,
    alignment: int = 2,
) -> None:
    """
    Burns subtitles from an SRT file into a video.

    Args:
        video_path: Path to the original video.
        srt_path: Path to the SRT subtitle file.
        output_video_path: Path for the new video with subtitles.
        font_name: The font to use for subtitles.
        fonts_dir: Directory containing fonts for FFmpeg subtitle rendering.
        font_size: The font size for subtitles.
        outline_width: The width of the text outline (0 for no outline).
        use_box_background: Whether to use a black box background for subtitles.
        margin_v: Vertical margin in pixels (distance from the frame edge).
        margin_h: Horizontal margin in pixels applied to both left and right.
        alignment: ASS numpad alignment (1–9); 2 = bottom-center (default).
    """
    print(f"Burning subtitles into video: {output_video_path}")
    emit_progress(
        "burn_in",
        "running",
        "Starting subtitle burn-in",
        pct=0,
    )

    if not _ffmpeg_supports_subtitles_filter():
        print(
            "Error: Your ffmpeg build does not include the `subtitles` filter "
            "(libass support is required for hard-burned subtitles)."
        )
        emit_progress(
            "burn_in",
            "error",
            "ffmpeg subtitles filter is unavailable",
        )
        print(
            "Verify with: ffmpeg -hide_banner -filters | rg subtitles"
        )
        print(
            "On macOS (Homebrew), reinstall ffmpeg with subtitle support and retry."
        )
        raise RuntimeError("ffmpeg subtitles filter is unavailable")

    command = ["ffmpeg", "-i", video_path, "-map", "0:v:0", "-map", "0:a?"]
    # A valid delivery may contain only omitted cues. FFmpeg cannot parse an empty SRT.
    if not (os.path.isfile(srt_path) and os.path.getsize(srt_path) == 0):
        style = _build_subtitle_style_options(
            font_name, font_size, outline_width, use_box_background, margin_v, margin_h, alignment
        )
        command.extend(["-vf", _build_subtitles_filter(srt_path, style, fonts_dir)])
    command.extend([
        "-c:v", "libx264",  # H.264 codec for wide compatibility
        "-pix_fmt", "yuv420p",  # Pixel format for compatibility
        "-c:a", "aac",      # AAC audio codec for wide compatibility
        "-strict", "experimental",
        "-progress", "pipe:1",
        "-nostats",
        output_video_path,
        "-y",
    ])

    duration = _video_duration_seconds(video_path)
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        # Drain stderr concurrently so a full pipe cannot stall FFmpeg.
        stderr_lines: list[str] = []
        stderr_thread = threading.Thread(
            target=stderr_lines.extend, args=(process.stderr or (),), daemon=True
        )
        stderr_thread.start()
        _report_burn_progress(process.stdout or (), duration)
        process.wait()
        stderr_thread.join(timeout=5.0)

        if process.returncode != 0:
            stderr_output = "".join(stderr_lines)
            print("An error occurred while running ffmpeg to burn subtitles:")
            print(f"Command: {' '.join(command)}")
            print(f"FFmpeg stderr: {stderr_output}")
            emit_progress(
                "burn_in",
                "error",
                "An error occurred while running ffmpeg to burn subtitles",
                detail=stderr_output,
            )
            raise RuntimeError("ffmpeg subtitle rendering failed: " + stderr_output[-2000:])

        print("Successfully burned subtitles into the video.")
        emit_progress("burn_in", "complete", "Successfully burned subtitles into the video", pct=100)
    except FileNotFoundError:
        print("Error: ffmpeg is not installed. Please install it to proceed.")
        print("On macOS, you can use Homebrew: brew install ffmpeg")
        emit_progress(
            "burn_in",
            "error",
            "ffmpeg is not installed",
        )
        raise
    except Exception as e:
        print(f"An unexpected error occurred during subtitle burning: {e}")
        emit_progress(
            "burn_in",
            "error",
            "An unexpected error occurred during subtitle burning",
            detail=str(e),
        )
        raise


def is_ffmpeg_installed() -> bool:
    """Check whether FFmpeg is on PATH."""
    return shutil.which("ffmpeg") is not None
