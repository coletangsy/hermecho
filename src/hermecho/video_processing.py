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
from typing import List, Optional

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
    for line in combined.splitlines():
        # Example line:
        # " ... subtitles        V->V       Render text subtitles onto input video..."
        if " subtitles " in f" {line} ":
            return True
    return False


def _build_subtitle_style_options(
    font_name: str,
    font_size: int,
    outline_width: int,
    use_box_background: bool,
    margin_v: int,
    margin_h: int,
    alignment: int,
) -> str:
    escaped_font_name = _escape_filter_value(font_name)
    if use_box_background:
        return (
            f"FontName={escaped_font_name},FontSize={font_size},"
            f"Outline=3,Shadow=0,BorderStyle=3,BackColour=&H80000000,"
            f"MarginV={margin_v},MarginL={margin_h},MarginR={margin_h},"
            f"Alignment={alignment}"
        )
    return (
        f"FontName={escaped_font_name},FontSize={font_size},"
        f"Outline={outline_width},Shadow=0,BorderStyle=1,"
        f"MarginV={margin_v},MarginL={margin_h},MarginR={margin_h},"
        f"Alignment={alignment}"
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
    """
    Extracts audio from a video file and saves it as an MP3 file.

    Args:
        video_path: The path to the video file.

    Returns:
        The path to the extracted audio file, or None if an error occurs.
    """
    print("Extracting audio from video...")
    try:
        if not os.path.exists(video_path):
            print(f"Error: Video file not found at {video_path}")
            return None

        # Generate audio path based on video filename to allow concurrent processing
        base_name = os.path.splitext(video_path)[0]
        audio_path = f"{base_name}.mp3"

        # Construct the ffmpeg command. -y overwrites the output file if it exists.
        command = [
            "ffmpeg",
            "-i", video_path,
            "-q:a", "0",
            "-map", "a",
            "-y",
            audio_path
        ]

        try:
            # Execute the command
            subprocess.run(command, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        except FileNotFoundError:
            print("Error: ffmpeg is not installed. Please install it to proceed.")
            print("On macOS, you can use Homebrew: brew install ffmpeg")
            return None
        except subprocess.CalledProcessError as e:
            # This prints the error from ffmpeg if it fails
            print(
                f"An error occurred while running ffmpeg: {e.stderr.decode()}")
            return None
        print(f"Audio extracted successfully to {audio_path}")
        return audio_path
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"An error occurred during audio extraction: {e}")
        return None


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
):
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

    # Construct the subtitles filter with style options
    # BorderStyle=3 is an opaque box. BorderStyle=1 is outline.
    # BackColour=&H80000000 sets the background to semi-transparent black.
    # In BorderStyle=3, 'Outline' controls the padding of the box.
    style_options = _build_subtitle_style_options(
        font_name=font_name,
        font_size=font_size,
        outline_width=outline_width,
        use_box_background=use_box_background,
        margin_v=margin_v,
        margin_h=margin_h,
        alignment=alignment,
    )
    subtitles_filter = _build_subtitles_filter(
        srt_path=srt_path,
        style_options=style_options,
        fonts_dir=fonts_dir,
    )

    duration = _video_duration_seconds(video_path)

    command = [
        "ffmpeg",
        "-i", video_path,
        "-map", "0:v:0",
        "-map", "0:a?",
        "-vf", subtitles_filter,
        "-c:v", "libx264",  # H.264 codec for wide compatibility
        "-pix_fmt", "yuv420p",  # Pixel format for compatibility
        "-c:a", "aac",      # AAC audio codec for wide compatibility
        "-strict", "experimental",
        "-progress", "pipe:1",
        "-nostats",
        output_video_path,
        "-y",  # Overwrite output file if it exists
    ]

    if os.path.isfile(srt_path) and os.path.getsize(srt_path) == 0:
        filter_index = command.index("-vf")
        del command[filter_index:filter_index + 2]

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        stderr_lines: List[str] = []

        def _drain_stderr() -> None:
            if process.stderr:
                for line in process.stderr:
                    stderr_lines.append(line)

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        total_sec = int(duration) if duration else None
        with tqdm(total=total_sec, desc="Burning subtitles", unit="s", dynamic_ncols=True) as pbar:
            last_sec = 0
            if process.stdout:
                for line in process.stdout:
                    if line.startswith("out_time_us="):
                        try:
                            us = int(line.split("=", 1)[1].strip())
                            if us >= 0:
                                current_sec = us // 1_000_000
                                delta = current_sec - last_sec
                                if delta > 0:
                                    pbar.update(delta)
                                    last_sec = current_sec
                                    pct = None
                                    if total_sec:
                                        pct = min(100, int((current_sec / total_sec) * 100))
                                    emit_progress(
                                        "burn_in",
                                        "running",
                                        (
                                            f"Burning subtitles {current_sec}/{total_sec}s"
                                            if total_sec
                                            else f"Burning subtitles {current_sec}s"
                                        ),
                                        current=current_sec,
                                        total=total_sec,
                                        pct=pct,
                                    )
                        except (ValueError, IndexError):
                            pass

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
        else:
            print("Successfully burned subtitles into the video.")
            emit_progress(
                "burn_in",
                "complete",
                "Successfully burned subtitles into the video",
                pct=100,
            )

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
    """
    Checks if ffmpeg is installed and available in the system's PATH.

    Returns:
        True if ffmpeg is installed, False otherwise.
    """
    return shutil.which("ffmpeg") is not None
