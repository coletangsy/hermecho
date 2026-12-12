"""End-to-end video translation pipeline orchestration."""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime
from uuid import uuid4
from typing import Any, Optional

from tqdm import trange

from .checkpoints import CheckpointStore, fingerprint_data, fingerprint_file
from .openrouter_transcription import (
    DEFAULT_OPENROUTER_TRANSCRIPTION_MODEL,
    TRANSCRIPTION_ASSEMBLY_RULES,
    OpenRouterRequestError,
)
from .progress import emit_progress
from .subtitles import (
    delivery_profile_for_orientation,
    generate_srt,
    split_long_segments,
)
from .sentence_first import (
    SentenceFirstError,
    build_source_sentences,
    diagnose_source_word_timing,
)
from .transcription import (
    repair_mlx_word_timing,
    resolve_transcription_backend,
    transcribe_audio,
    validate_mlx_backend,
)
from .translation import (
    _translation_id,
    translate_segments,
    track_translation_requests,
    translation_prompt_fingerprint,
)
from .utils import _print_segments, load_locked_terms, load_reference_material
from .video_processing import burn_subtitles_into_video, extract_audio, is_portrait_video, _video_duration_seconds
from .subtitle_bundle import GROUPING_POLICY, preserve_source_translation, read_source_srt, render_plan, write_bundle


@dataclass
class PipelineConfig:
    video_filename: str
    transcribe_only: bool = False
    srt_only: bool = False
    save_source_transcript: bool = False
    model: str = "large"
    transcription_backend: str = "auto"
    transcription_model: str = DEFAULT_OPENROUTER_TRANSCRIPTION_MODEL
    language: Optional[str] = None
    target_language: str = "Traditional Chinese (Taiwan)"
    translation_model: str = "deepseek/deepseek-v4.1-flash"
    input_dir: str = "input"
    output_dir: str = "output"
    reference_file: str = "references/tripleS.md"
    locked_terms_file: str = "references/locked_terms.json"
    temperature: float = 0.0
    font_name: str = "Heiti TC"
    fonts_dir: Optional[str] = None
    font_size: int = 12
    outline_width: int = 0
    box_background: bool = True
    margin_v: int = 20
    margin_h: int = 10
    alignment: int = 2
    stage_cooldown: int = 60
    force: bool = False
    source_srt: Optional[str] = None


def _stage_banner(current: int, total: int, label: str) -> None:
    width = 60
    header = f"  Stage {current}/{total} ▸ {label}  "
    pad = max(0, width - len(header))
    print(f"\n{'━' * width}")
    print(f"{header}{' ' * pad}")
    print(f"{'━' * width}")


def _stage_cooldown(seconds: int) -> None:
    if seconds <= 0:
        return
    for _ in trange(seconds, desc="  API cooldown", unit="s", leave=False, ncols=60):
        time.sleep(1)


def process_video(config: PipelineConfig) -> None:
    """Run one generation with isolated application request accounting."""
    with track_translation_requests():
        _process_video(config)


def _process_video(config: PipelineConfig) -> None:
    """Run the configured Hermecho video translation pipeline."""
    if config.source_srt:
        _process_source_srt(config)
        return
    comparison_evidence_dir = os.path.join(config.output_dir, "asr-comparison")
    transcription_backend = resolve_transcription_backend(
        config.transcription_backend,
        config.model,
        comparison_evidence_dir,
    )
    if transcription_backend == "mlx":
        error = validate_mlx_backend(config.model)
        if error:
            print(f"Error: {error}")
            emit_progress("transcription", "error", error)
            return
    if transcription_backend == "openrouter":
        if not os.getenv("OPENROUTER_API_KEY", "").strip():
            error = "OPENROUTER_API_KEY is required for OpenRouter transcription."
            print(f"Error: {error}")
            emit_progress("transcription", "error", error)
            return
        if not config.transcription_model.strip():
            error = "--transcription-model must be a nonempty OpenRouter model slug."
            print(f"Error: {error}")
            emit_progress("transcription", "error", error)
            return
        if not math.isfinite(config.temperature) or not 0 <= config.temperature <= 1:
            error = "OpenRouter transcription temperature must be a finite number between 0 and 1."
            print(f"Error: {error}")
            emit_progress("transcription", "error", error)
            return

    total_stages = 3 if config.transcribe_only else 4
    if not config.transcribe_only and not config.srt_only:
        total_stages += 1

    stage = 0

    def next_stage(label: str) -> None:
        nonlocal stage
        if stage > 0:
            _stage_cooldown(config.stage_cooldown)
        stage += 1
        _stage_banner(stage, total_stages, label)

    next_stage("Extracting Audio")
    video_path = os.path.abspath(os.path.join(config.input_dir, config.video_filename))
    video_name = os.path.splitext(config.video_filename)[0]
    output_dir = os.path.join(config.output_dir, video_name)
    checkpoint_store = CheckpointStore(
        os.path.join(output_dir, ".hermecho-checkpoint.json")
    )
    emit_progress("audio_extraction", "running", "Extracting audio")
    audio_path = extract_audio(video_path)
    if not audio_path:
        emit_progress("audio_extraction", "error", "Audio extraction failed")
        return
    emit_progress("audio_extraction", "complete", "Audio extracted", detail=audio_path)

    try:
        next_stage("Transcribing Audio")
        emit_progress("transcription", "running", "Transcribing audio")
        transcription_inputs = {
            "audio": fingerprint_file(audio_path),
            "backend": transcription_backend,
            "language": config.language,
            "model": config.transcription_model if transcription_backend == "openrouter" else config.model,
            "temperature": config.temperature,
        }
        if transcription_backend == "openrouter":
            transcription_inputs["rules"] = TRANSCRIPTION_ASSEMBLY_RULES
        transcription_fingerprint = fingerprint_data(transcription_inputs)
        transcription_segments = (
            None
            if config.force
            else checkpoint_store.load_transcription(
                transcription_fingerprint,
                require_words=transcription_backend == "openrouter",
            )
        )
        if transcription_segments is None:
            remote_options = {}
            if transcription_backend == "openrouter":
                os.makedirs(output_dir, exist_ok=True)
                remote_options = {
                    "transcription_model": config.transcription_model,
                    "checkpoint_path": os.path.join(output_dir, ".openrouter-transcription.json"),
                    "force": config.force,
                }
            try:
                transcription_segments = transcribe_audio(
                    audio_path,
                    model=config.model,
                    language=config.language,
                    temperature=config.temperature,
                    backend=transcription_backend,
                    **remote_options,
                )
            except OpenRouterRequestError as error:
                print(f"OpenRouter request failed: {error}")
                print("Re-transcribing the entire audio with local Whisper; remote chunks are not mixed into the Source Transcript.")
                emit_progress("transcription", "running", "Falling back to local Whisper for the entire audio")
                transcription_inputs.update(backend="whisper", model=config.model)
                transcription_backend = "whisper"
                transcription_inputs.pop("rules", None)
                transcription_fingerprint = fingerprint_data(transcription_inputs)
                transcription_segments = (
                    None if config.force else checkpoint_store.load_transcription(transcription_fingerprint)
                )
                if transcription_segments is None:
                    transcription_segments = transcribe_audio(
                        audio_path, model=config.model, language=config.language,
                        temperature=config.temperature, backend="whisper",
                    )
            except RuntimeError as error:
                print(f"Audio transcription blocked: {error}")
                emit_progress("transcription", "error", str(error))
                return
            if not transcription_segments:
                emit_progress("transcription", "error", "Audio transcription failed")
                return
            try:
                checkpoint_store.save_transcription(
                    transcription_fingerprint,
                    transcription_segments,
                    require_words=transcription_backend == "openrouter",
                )
            except ValueError as error:
                print(f"Audio transcription checkpoint blocked: {error}")
                emit_progress("transcription", "error", str(error))
                return
        else:
            print("Reusing completed transcription checkpoint.")
        if transcription_backend == "mlx" and not config.transcribe_only:
            try:
                repaired = repair_mlx_word_timing(
                    audio_path, transcription_segments, config.model, config.language,
                    config.temperature,
                    audit_path=os.path.join(output_dir, ".mlx-timing-repairs.json"),
                )
                if repaired is not transcription_segments:
                    checkpoint_store.save_transcription(
                        transcription_fingerprint, repaired,
                    )
                    transcription_segments = repaired
            except (RuntimeError, ValueError, OSError) as error:
                print(f"MLX timing recovery blocked: {error}")
                emit_progress("transcription", "error", str(error))
                return
        emit_progress(
            "transcription",
            "complete",
            "Audio transcribed",
            current=len(transcription_segments),
            total=len(transcription_segments),
            pct=100,
        )

        _print_segments(
            f"Original Transcription ({config.language or 'auto'})",
            transcription_segments,
        )

        if config.transcribe_only:
            transcript = [
                segment for segment in split_long_segments(transcription_segments)
                if segment.get("text", "").strip() != "[no speech]"
            ]
            _print_segments("Transcription after Splitting", transcript)
            base = _output_base(output_dir, video_name)
            next_stage("Writing Transcript SRT")
            _write_srt(transcript, base + "_transcript.srt", "source_srt_write", "transcript")
            print("Transcribe-only mode: done (no translation or burn-in).")
            emit_progress("completion", "complete", "Hermecho pipeline completed", pct=100)
            return

        reference = load_reference_material(config.reference_file)
        locked_terms = load_locked_terms(config.locked_terms_file)
        if locked_terms is None:
            emit_progress("translation_gate", "error", "Locked Terms configuration is invalid")
            return

        timing_diagnostics = diagnose_source_word_timing(transcription_segments)
        try:
            source = _group_sentences(
                transcription_segments, transcription_fingerprint, checkpoint_store, config.force
            )
        except SentenceFirstError as error:
            print(f"Sentence-first delivery blocked: {error}")
            emit_progress("subtitle_delivery", "error", str(error))
            return
        _print_segments("Source Sentences", source)

        base = _output_base(output_dir, video_name)
        is_portrait = is_portrait_video(video_path)
        if config.save_source_transcript:
            _write_srt(source, base + "_transcript_source.srt", "source_srt_write", "source transcript")

        label = f"Translating to {config.target_language}"
        next_stage(label)
        emit_progress("translation", "running", label)
        translated = _translate(config, checkpoint_store, source, reference, locked_terms)
        if translated is None:
            print("Translation Gate blocked final SRT/video delivery.")
            emit_progress("translation", "error", "Translation Gate blocked final SRT/video delivery")
            return

        emit_progress(
            "translation", "complete", "Translation completed",
            current=len(translated), total=len(source), pct=100,
        )
        _print_segments(f"Translation ({config.target_language})", translated)
        cues = preserve_source_translation(source, translated)
        duration = _video_duration_seconds(video_path)
        bundle = write_bundle(
            base + "_subtitle_bundle.json", source, cues,
            video_fingerprint=fingerprint_file(video_path), source_language=config.language,
            target_language=config.target_language, profile=delivery_profile_for_orientation(is_portrait),
            duration=duration, source_timing_diagnostics=timing_diagnostics,
        )
        report_path = base + "_delivery_gate.txt"
        with open(report_path, "w", encoding="utf-8") as report:
            report.write("Subtitle timing preserved; quality findings are warnings.\n")
            findings = {key: bundle[key] for key in ("diagnostics", "source_timing_diagnostics", "omitted")}
            json.dump(findings, report, ensure_ascii=False, indent=2)
        emit_progress("delivery_gate", "complete", "Source subtitle timing preserved", detail=report_path)

        next_stage("Writing Subtitle SRT")
        _write_srt(cues, base + "_subtitles.srt", "translated_srt_write", "translated")
        if config.srt_only:
            print("SRT-only mode: subtitle file written, skipping video burn-in.")
        else:
            next_stage("Burning Subtitles into Video")
            _burn_translation(config, video_path, base, cues, duration)
        emit_progress("completion", "complete", "Hermecho pipeline completed", pct=100)
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


def _process_source_srt(config: PipelineConfig) -> None:
    """Translate explicitly imported source captions without ASR or invented words."""
    if config.source_srt is None:
        raise ValueError("Source SRT path is required")
    source = read_source_srt(config.source_srt)
    reference = load_reference_material(config.reference_file)
    locked = load_locked_terms(config.locked_terms_file)
    if locked is None:
        raise ValueError("Locked Terms configuration is invalid")
    video_name = os.path.splitext(config.video_filename)[0]
    output_dir = os.path.join(config.output_dir, video_name)
    os.makedirs(output_dir, exist_ok=True)
    store = CheckpointStore(os.path.join(output_dir, ".hermecho-checkpoint.json"))
    translated = _translate(config, store, source, reference, locked)
    if translated is None:
        raise ValueError("Translation Gate blocked final SRT/video delivery")
    cues = preserve_source_translation(source, translated)
    video_path = os.path.abspath(os.path.join(config.input_dir, config.video_filename))
    base = _output_base(output_dir, video_name)
    generate_srt(source, base + "_transcript_source.srt")
    generate_srt(cues, base + "_subtitles.srt")
    duration = _video_duration_seconds(video_path)
    write_bundle(
        base + "_subtitle_bundle.json", source, cues,
        video_fingerprint=fingerprint_file(video_path), source_language=config.language,
        target_language=config.target_language, profile=delivery_profile_for_orientation(is_portrait_video(video_path)),
        duration=duration,
    )
    if not config.srt_only:
        _burn_translation(config, video_path, base, cues, duration)
    emit_progress("completion", "complete", "Hermecho pipeline completed", pct=100)


def _group_sentences(
    segments: list[dict], transcription_key: str, store: CheckpointStore, force: bool
) -> list[dict]:
    # Check the actual Source Words even when a saved grouping matches.
    sentences = build_source_sentences(segments)
    key = fingerprint_data({"transcription": transcription_key, "grouping_rules": GROUPING_POLICY})
    if not force:
        cached = store.load_source_sentences(key)
        if cached is not None:
            print("Reusing completed Source Sentence grouping checkpoint.")
            return cached
    try:
        store.save_source_sentences(key, sentences)
    except ValueError as error:
        print(f"Warning: Source Sentence checkpoint skipped: {error}")
    return sentences


def _translate(
    config: PipelineConfig,
    store: CheckpointStore,
    source: list[dict],
    reference: Optional[str],
    locked_terms: dict[str, str],
) -> Optional[list[dict]]:
    """Resume accepted chunks using the existing fingerprint for each input format."""
    inputs: dict[str, Any] = {
        "model": config.translation_model,
        "target_language": config.target_language,
        "prompt": translation_prompt_fingerprint(),
        "locked_terms": locked_terms,
    }
    if config.source_srt:
        inputs.update(source=source, reference=reference)
    else:
        inputs.update(
            source=fingerprint_data(source), reference=reference or "", subtitle_delivery="sentence-first"
        )
    key = fingerprint_data(inputs)
    store.discard_stale_translation(key)

    def load_chunk(index: int, chunk: list[dict]) -> Optional[dict[str, str]]:
        if config.force:
            return None
        ids = [_translation_id(segment, i) for i, segment in enumerate(chunk)]
        return store.load_accepted_translation_chunk(key, index, fingerprint_data(chunk), ids)

    def save_chunk(index: int, chunk: list[dict], translations: dict[str, str]) -> None:
        store.save_accepted_translation_chunk(key, index, fingerprint_data(chunk), translations)

    return translate_segments(
        source,
        target_language=config.target_language,
        translation_model=config.translation_model,
        reference_material=reference,
        locked_terms=locked_terms,
        accepted_chunk_loader=load_chunk,
        accepted_chunk_saver=save_chunk,
        preserve_markers=True,
    )


def _output_base(output_dir: str, video_name: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(output_dir, f"{video_name}_{timestamp}_{uuid4().hex[:12]}")


def _write_srt(segments: list[dict], path: str, stage: str, label: str) -> None:
    emit_progress(stage, "running", f"Writing {label} SRT")
    generate_srt(segments, path)
    emit_progress(stage, "complete", f"{label.capitalize()} SRT written", detail=path, pct=100)


def _burn_translation(
    config: PipelineConfig, video_path: str, base: str, cues: list[dict], duration: Optional[float]
) -> None:
    visible, _ = render_plan(cues, duration)
    generate_srt(visible, base + "_render.srt")
    if not config.source_srt:
        base = os.path.abspath(base)
    burn_subtitles_into_video(
        video_path, base + "_render.srt", base + "_translated.mp4",
        font_name=config.font_name,
        fonts_dir=config.fonts_dir,
        font_size=config.font_size,
        outline_width=config.outline_width,
        use_box_background=config.box_background,
        margin_v=config.margin_v,
        margin_h=config.margin_h,
        alignment=config.alignment,
    )
