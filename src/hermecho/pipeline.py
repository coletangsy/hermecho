"""End-to-end video translation pipeline orchestration."""
from __future__ import annotations

import json
import math
import os
import tempfile
import time
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from uuid import uuid4
from typing import Any, Optional

from tqdm import trange

from .checkpoints import CheckpointStore, fingerprint_data, fingerprint_file, load_gpt_text, save_gpt_text
from .gpt_alignment import align_transcript, validate_timing
from .gpt_transcription import GPT_TRANSCRIPTION_MODEL, detect_silences, transcribe_gpt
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
    write_srt_contents,
)
from .sentence_first import (
    SentenceFirstError,
    SourceTimingDiagnostic,
    build_source_sentences,
    diagnose_source_word_timing,
    validate_source_words,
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
    transcription_keywords: Optional[list[str]] = None
    transcription_prompt: Optional[str] = None
    paired_srt_only: bool = False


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


def process_video(config: PipelineConfig) -> bool:
    """Return True on completion and False when a stage blocks the job."""
    if config.paired_srt_only and config.transcribe_only:
        raise ValueError("--paired-srt-only cannot be combined with --transcribe-only")
    if config.paired_srt_only:
        video_name = os.path.splitext(os.path.basename(config.video_filename))[0]
        output_dir = config.output_dir
        workspace = tempfile.TemporaryDirectory(prefix="hermecho-")
    else:
        video_name = os.path.splitext(config.video_filename)[0]
        output_dir = os.path.join(config.output_dir, video_name)
        workspace = nullcontext(output_dir)
    with track_translation_requests(), workspace as work_dir:
        return _process_video(config, video_name, output_dir, work_dir)


def _process_video(config: PipelineConfig, video_name: str, output_dir: str, work_dir: str) -> bool:
    """Run the configured Hermecho video translation pipeline."""
    if config.source_srt:
        _process_source_srt(config, video_name, output_dir, work_dir)
        return True
    comparison_evidence_dir = os.path.join(config.output_dir, "asr-comparison")
    transcription_backend = resolve_transcription_backend(
        config.transcription_backend,
        config.model,
        comparison_evidence_dir,
    )
    hybrid = transcription_backend == "gpt-transcribe"
    if hybrid and config.language is None:
        config = replace(config, language="ko")
    error = _transcription_error(config, transcription_backend)
    if error:
        print(f"Error: {error}")
        emit_progress("transcription", "error", error)
        return False

    total_stages = 3 if config.transcribe_only else 4
    if not (config.transcribe_only or config.srt_only or config.paired_srt_only):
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
    checkpoint_store = CheckpointStore(
        os.path.join(work_dir, ".hermecho-checkpoint.json")
    )
    emit_progress("audio_extraction", "running", "Extracting audio")
    with tempfile.TemporaryDirectory(prefix="hermecho-") as audio_dir:
        audio_path = extract_audio(video_path, os.path.join(audio_dir, "audio.mp3"))
        if not audio_path:
            emit_progress("audio_extraction", "error", "Audio extraction failed")
            return False
        emit_progress("audio_extraction", "complete", "Audio extracted", detail=audio_path)

        next_stage("Transcribing Audio")
        emit_progress("transcription", "running", "Transcribing audio")
        result = _transcribe(config, "mlx" if hybrid else transcription_backend, audio_path, checkpoint_store)
        if result is None:
            return False
        transcription_segments, transcription_fingerprint = result
        base = _output_base(output_dir, video_name)
        if hybrid:
            try:
                transcription_segments = _align_gpt(config, audio_path, video_path, work_dir, transcription_segments)
            except (RuntimeError, ValueError, OSError) as error:
                print(f"GPT-Transcribe blocked: {error}")
                emit_progress("transcription", "error", str(error))
                return False
            timing_diagnostics = _report_alignment(None if config.paired_srt_only else base, transcription_segments)
        emit_progress(
            "transcription", "complete", "Audio transcribed",
            current=len(transcription_segments), total=len(transcription_segments), pct=100,
        )
        _print_segments(f"Original Transcription ({config.language or 'auto'})", transcription_segments)

        if config.transcribe_only:
            transcript = transcription_segments if hybrid else [
                segment for segment in split_long_segments(transcription_segments)
                if segment.get("text", "").strip() != "[no speech]"
            ]
            _print_segments("Transcription after Splitting", transcript)
            next_stage("Writing Transcript SRT")
            _write_srt(transcript, base + "_transcript.srt", "source_srt_write", "transcript")
            print("Transcribe-only mode: done (no translation or burn-in).")
            emit_progress("completion", "complete", "Hermecho pipeline completed", pct=100)
            return True

        reference = load_reference_material(config.reference_file)
        locked_terms = load_locked_terms(config.locked_terms_file)
        if locked_terms is None:
            emit_progress("translation_gate", "error", "Locked Terms configuration is invalid")
            return False

        if hybrid:
            source = transcription_segments
        else:
            timing_diagnostics = diagnose_source_word_timing(transcription_segments)
            try:
                source = _group_sentences(
                    transcription_segments, transcription_fingerprint, checkpoint_store, config.force
                )
            except SentenceFirstError as error:
                print(f"Sentence-first delivery blocked: {error}")
                emit_progress("subtitle_delivery", "error", str(error))
                return False
        _print_segments("Source Sentences", source)

        is_portrait = not config.paired_srt_only and is_portrait_video(video_path)
        if config.save_source_transcript and not config.paired_srt_only:
            _write_srt(source, base + "_transcript_source.srt", "source_srt_write", "source transcript")

        label = f"Translating to {config.target_language}"
        next_stage(label)
        emit_progress("translation", "running", label)
        translated = _translate(config, checkpoint_store, source, reference, locked_terms)
        if translated is None:
            print("Translation Gate blocked final SRT/video delivery.")
            emit_progress("translation", "error", "Translation Gate blocked final SRT/video delivery")
            return False

        emit_progress(
            "translation", "complete", "Translation completed",
            current=len(translated), total=len(source), pct=100,
        )
        _print_segments(f"Translation ({config.target_language})", translated)
        cues = preserve_source_translation(source, translated)
        if config.paired_srt_only:
            next_stage("Writing Paired SRTs")
            _write_pair(base, source, cues)
            return True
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
        return True


def _process_source_srt(config: PipelineConfig, video_name: str, output_dir: str, work_dir: str) -> None:
    """Translate explicitly imported source captions without ASR or invented words."""
    if config.source_srt is None:
        raise ValueError("Source SRT path is required")
    source = read_source_srt(config.source_srt)
    reference = load_reference_material(config.reference_file)
    locked = load_locked_terms(config.locked_terms_file)
    if locked is None:
        raise ValueError("Locked Terms configuration is invalid")
    os.makedirs(work_dir, exist_ok=True)
    store = CheckpointStore(os.path.join(work_dir, ".hermecho-checkpoint.json"))
    translated = _translate(config, store, source, reference, locked)
    if translated is None:
        raise ValueError("Translation Gate blocked final SRT/video delivery")
    cues = preserve_source_translation(source, translated)
    video_path = os.path.abspath(os.path.join(config.input_dir, config.video_filename))
    base = _output_base(output_dir, video_name)
    if config.paired_srt_only:
        _write_pair(base, source, cues)
        return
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


def _transcription_error(config: PipelineConfig, backend: str) -> Optional[str]:
    if backend == "gpt-transcribe":
        if not os.getenv("OPENAI_API_KEY", "").strip():
            return "OPENAI_API_KEY is required for GPT-Transcribe."
        if config.language not in (None, "ko"):
            return "GPT-Transcribe alignment currently supports Korean (--language ko)."
    if backend in ("mlx", "gpt-transcribe"):
        return validate_mlx_backend(config.model)
    if backend == "openrouter":
        if not os.getenv("OPENROUTER_API_KEY", "").strip():
            return "OPENROUTER_API_KEY is required for OpenRouter transcription."
        if not config.transcription_model.strip():
            return "--transcription-model must be a nonempty OpenRouter model slug."
        if not math.isfinite(config.temperature) or not 0 <= config.temperature <= 1:
            return "OpenRouter transcription temperature must be a finite number between 0 and 1."
    return None


def _transcribe(
    config: PipelineConfig, backend: str, audio_path: str, store: CheckpointStore
) -> Optional[tuple[list[dict], str]]:
    """Return one backend's complete transcript and the key for downstream grouping."""
    output_dir = os.path.dirname(store.path)
    options: dict[str, Any] = {
        "model": config.model, "language": config.language, "temperature": config.temperature,
    }
    inputs = {"audio": fingerprint_file(audio_path), **options}
    remote = backend == "openrouter"
    if remote:
        key = fingerprint_data({
            **inputs, "backend": backend, "model": config.transcription_model,
            "rules": TRANSCRIPTION_ASSEMBLY_RULES,
        })
    else:
        key = fingerprint_data({**inputs, "backend": backend})

    segments = None if config.force else store.load_transcription(key, require_words=remote)
    if segments is not None:
        print("Reusing completed transcription checkpoint.")
    else:
        remote_options: dict[str, Any] = {}
        if remote:
            os.makedirs(output_dir, exist_ok=True)
            remote_options = {
                "transcription_model": config.transcription_model,
                "checkpoint_path": os.path.join(output_dir, ".openrouter-transcription.json"),
                "force": config.force,
            }
        try:
            segments = transcribe_audio(audio_path, backend=backend, **options, **remote_options)
        except OpenRouterRequestError as error:
            print(f"OpenRouter request failed: {error}")
            print("Re-transcribing the entire audio with local Whisper; remote chunks are not mixed into the Source Transcript.")
            emit_progress("transcription", "running", "Falling back to local Whisper for the entire audio")
            backend = "whisper"
            key = fingerprint_data({**inputs, "backend": backend})
            segments = None if config.force else store.load_transcription(key)
            if segments is None:
                segments = transcribe_audio(audio_path, backend=backend, **options)
        except RuntimeError as error:
            print(f"Audio transcription blocked: {error}")
            emit_progress("transcription", "error", str(error))
            return None

        if not segments:
            emit_progress("transcription", "error", "Audio transcription failed")
            return None
        try:
            store.save_transcription(key, segments, require_words=backend == "openrouter")
        except ValueError as error:
            print(f"Audio transcription checkpoint blocked: {error}")
            emit_progress("transcription", "error", str(error))
            return None

    if backend == "mlx" and not config.transcribe_only and config.transcription_backend != "gpt-transcribe":
        try:
            repaired = repair_mlx_word_timing(
                audio_path, segments, config.model, config.language, config.temperature,
                audit_path=os.path.join(output_dir, ".mlx-timing-repairs.json"),
            )
            if repaired is not segments:
                store.save_transcription(key, repaired)
                segments = repaired
        except (RuntimeError, ValueError, OSError) as error:
            print(f"MLX timing recovery blocked: {error}")
            emit_progress("transcription", "error", str(error))
            return None
    return segments, key


def _align_gpt(
    config: PipelineConfig, audio_path: str, video_path: str, output_dir: str, segments: list[dict],
) -> list[dict]:
    """Validate local timing before any upload. Cache text independently of alignment."""
    validate_timing(segments)
    silences = detect_silences(video_path)
    keywords = tuple(config.transcription_keywords or ())
    key = fingerprint_data({
        "model": GPT_TRANSCRIPTION_MODEL, "audio": fingerprint_file(audio_path),
        "language": config.language, "keywords": keywords, "prompt": config.transcription_prompt,
    })
    path = os.path.join(output_dir, ".gpt-transcribe.json")
    text = None if config.force else load_gpt_text(path, key)
    if text is None:
        text = transcribe_gpt(audio_path, config.language, keywords, config.transcription_prompt)
        save_gpt_text(path, key, text)
    else:
        print("Reusing GPT-Transcribe text checkpoint.")
    return align_transcript(text, segments, silences)


def _report_alignment(base: Optional[str], cues: list[dict]) -> list[SourceTimingDiagnostic]:
    weak_below = 0.65
    findings = [
        SourceTimingDiagnostic("weak_alignment", cue["start"], cue["end"],
                               f"Cue {i}: {cue['match']:.0%} text match with local Whisper.")
        for i, cue in enumerate(cues, 1) if cue["match"] < weak_below
    ]
    if base is None:
        print(f"Estimated MLX caption timing. Found {len(findings)} weak matches.")
        return findings
    path = base + "_alignment.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"text_model": GPT_TRANSCRIPTION_MODEL, "timing": "estimated-mlx-large-v3-silence",
                   "weak_below": weak_below, "cues": cues}, handle, ensure_ascii=False, allow_nan=False, indent=2)
    print(f"Estimated MLX caption timing. Review {len(findings)} weak matches in {path}")
    return findings


def _group_sentences(
    segments: list[dict], transcription_key: str, store: CheckpointStore, force: bool
) -> list[dict]:
    key = fingerprint_data({"transcription": transcription_key, "grouping_rules": GROUPING_POLICY})
    if not force:
        cached = store.load_source_sentences(key)
        if cached is not None:
            validate_source_words(segments)
            print("Reusing completed Source Sentence grouping checkpoint.")
            return cached
    sentences = build_source_sentences(segments)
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


def _write_pair(base: str, source: list[dict], cues: list[dict]) -> None:
    """Roll back only files created by this export if either write fails."""
    paths = (base + "_transcript_source.srt", base + "_subtitles.srt")
    with ExitStack() as rollback:
        for path, segments in zip(paths, (source, cues)):
            with open(path, "x", encoding="utf-8") as output:
                rollback.callback(os.unlink, path)
                write_srt_contents(segments, output)
        rollback.pop_all()
    for path in paths:
        print(f"SRT file generated at {path}")
    emit_progress("completion", "complete", "Paired SRTs written", pct=100)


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
