"""Command-line interface for Hermecho."""
from __future__ import annotations

import argparse
from dataclasses import MISSING, fields
from typing import Optional, Sequence

from dotenv import load_dotenv

from .pipeline import PipelineConfig, process_video
from .video_processing import is_ffmpeg_installed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse Hermecho command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Transcribe a video with local Whisper, OpenRouter ASR or GPT-Transcribe, translate through OpenRouter or OpenAI, "
            "then burn subtitles by default."
        ),
    )
    # Keep the CLI and Python API in sync. The CLI overrides fonts_dir below.
    parser.set_defaults(**{
        field.name: field.default for field in fields(PipelineConfig) if field.default is not MISSING
    })
    parser.add_argument("video_filename", help="The filename of the video in the input directory.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--transcribe-only",
        action="store_true",
        help="Stop after source-language subtitles: write SRT only, skip translation and burn-in.",
    )
    modes.add_argument(
        "--paired-srt-only",
        action="store_true",
        help="Write only source and translated SRTs. Each run starts fresh and may incur new API charges.",
    )
    parser.add_argument(
        "--srt-only",
        action="store_true",
        help="Run transcription and translation, then stop after writing the SRT file; skip burning subtitles into the video.",
    )
    parser.add_argument(
        "--save-source-transcript",
        action="store_true",
        help="With the full pipeline, also write a source-language SRT before translation.",
    )
    parser.add_argument("--source-srt", help="Translate existing source SRT without transcription; preserves every cue and its timing.")
    parser.add_argument("--model", help="The Whisper model for transcription.")
    parser.add_argument(
        "--transcription-backend",
        choices=("auto", "whisper", "mlx", "openrouter", "gpt-transcribe"),
        help="Transcription runtime; auto stays local. MLX requires Apple Silicon and .[mlx]. Explicit openrouter uploads audio using OPENROUTER_API_KEY. "
             "gpt-transcribe uploads audio to OpenAI with OPENAI_API_KEY and estimates timing locally with MLX.",
    )
    parser.add_argument(
        "--transcription-model",
        help="OpenRouter transcription model slug; used only with --transcription-backend openrouter.",
    )
    parser.add_argument(
        "--transcription-keyword", action="append", dest="transcription_keywords",
        help="Optional term sent to GPT-Transcribe. Repeat for additional terms.",
    )
    parser.add_argument("--transcription-prompt", help="Optional context sent to GPT-Transcribe.")
    parser.add_argument(
        "--language",
        help="The language of the audio for transcription (default: auto-detect, Korean only for gpt-transcribe).",
    )
    parser.add_argument(
        "--target_language",
        help="The target language for translation.",
    )
    parser.add_argument(
        "--translation_model",
        help="OpenRouter model slug (default) or openai:<model> for direct OpenAI with OPENAI_API_KEY.",
    )
    parser.add_argument("--input_dir", help="The directory where the input video is located.")
    parser.add_argument("--output_dir", help="The directory where the output files will be saved.")
    parser.add_argument("--reference_file", help="Optional path to a reference file.")
    parser.add_argument(
        "--locked-terms-file",
        help=(
            "Required JSON source-to-target Locked Terms mapping for translated runs "
            "(default: references/locked_terms.json)."
        ),
    )
    parser.add_argument("--temperature", type=float, help="Transcription sampling temperature.")
    parser.add_argument("--font_name", help="Font name for subtitles.")
    parser.add_argument(
        "--fonts-dir",
        default="/System/Library/AssetsV2/com_apple_MobileAsset_Font8/86ba2c91f017a3749571a82f2c6d890ac7ffb2fb.asset/AssetData",
        help="Directory containing fonts for FFmpeg subtitle rendering.",
    )
    parser.add_argument("--font_size", type=int, help="Font size for subtitles.")
    parser.add_argument("--outline_width", type=int, help="Subtitle outline width.")
    parser.add_argument(
        "--box_background",
        action="store_true",
        help="Use a black box background for subtitles instead of an outline.",
    )
    parser.add_argument("--margin_v", type=int, help="Vertical margin for subtitles in pixels.")
    parser.add_argument("--margin_h", type=int, help="Horizontal margin for subtitles in pixels.")
    parser.add_argument(
        "--alignment",
        type=int,
        choices=list(range(1, 10)),
        help="Subtitle alignment using ASS numpad layout.",
    )
    parser.add_argument(
        "--stage-cooldown",
        type=int,
        help="Seconds to wait between pipeline stages to avoid API 503 errors.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute all stages instead of reusing completed checkpoints.",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    """Convert parsed CLI arguments into a pipeline config."""
    return PipelineConfig(**vars(args))


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entrypoint."""
    config = config_from_args(parse_args(argv))
    load_dotenv()
    if not is_ffmpeg_installed():
        print("Error: ffmpeg is not installed. Please install it to proceed.")
        print("On macOS, you can use Homebrew: brew install ffmpeg")
        raise SystemExit(1)

    if not process_video(config):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
