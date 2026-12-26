"""Translate text using OpenRouter or a directly selected OpenAI model."""
import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
import inspect
import json
import os
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from tqdm import tqdm

from .progress import emit_progress
from .prompts import (
    build_alignment_prompt,
    build_fit_repair_prompt,
    build_source_boundary_review_prompt,
    build_translation_prompt,
)
from .utils import _JSONObject


_request_counts: ContextVar[dict | None] = ContextVar("translation_request_counts", default=None)


@contextmanager
def track_translation_requests():
    """Count application SDK calls; underlying SDK transport retries are excluded."""
    counts = {}
    token = _request_counts.set(counts)
    try:
        yield counts
    finally:
        _request_counts.reset(token)


def translation_request_counts() -> dict:
    return dict(_request_counts.get() or {})


# Constants for the sliding window approach
# Approximate character threshold for a single translation request.
TOKEN_THRESHOLD = 128000  # Max characters to send in a single prompt
CHUNK_SIZE = 200          # Number of segments per chunk, increased for better performance
OVERLAP_SIZE = 3         # Number of segments to overlap

_MAX_TRANSLATION_RETRIES = 2
_CONFIGURATION_ERROR = "_configuration_error"
_TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


OPENAI_PREFIX = "openai:"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_PROVIDER_ROUTING = {
    "order": ["alibaba", "atlas-cloud/fp8"],
    "allow_fallbacks": True,
    "require_parameters": True,
}


def _prompt_fingerprint(builder: Callable[..., str]) -> str:
    try:
        source = inspect.getsource(builder)
    except (OSError, TypeError):
        code = builder.__code__
        source = repr((code.co_code, code.co_consts))
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def translation_prompt_fingerprint() -> str:
    """Return a fingerprint that changes whenever the translation prompt changes."""
    return _prompt_fingerprint(build_translation_prompt)


def source_boundary_prompt_fingerprint() -> str:
    """Return a fingerprint for the ambiguous Source Sentence review prompt."""
    return _prompt_fingerprint(build_source_boundary_review_prompt)


def _translation_retry_delay(attempt: int) -> float:
    delay = min(2.5 * (2 ** attempt), 120.0)
    return max(0.0, delay * (1.0 + random.uniform(-0.25, 0.25)))


def translation_provider(model: str) -> str:
    """Keep slash-separated model slugs on OpenRouter, including OpenAI models."""
    return "OpenAI" if model.strip().startswith(OPENAI_PREFIX) else "OpenRouter"


def _make_translation_client(provider: str) -> Any:
    direct = provider == "OpenAI"
    key_name = "OPENAI_API_KEY" if direct else "OPENROUTER_API_KEY"
    api_key = os.getenv(key_name, "").strip()
    if not api_key:
        raise ValueError(f"{key_name} is not set.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "`openai` is required for translation. Install project dependencies "
            "with `python -m pip install -e .`."
        ) from exc
    return OpenAI(api_key=api_key, base_url=OPENAI_BASE_URL if direct else OPENROUTER_BASE_URL)


def _merge_api_usage_tokens(
    totals: Dict[str, int],
    usage: Optional[Dict[str, Any]],
) -> None:
    """Accumulate token usage counts into totals."""
    if not usage or not isinstance(usage, dict):
        return
    for key in _TOKEN_FIELDS:
        val = usage.get(key)
        if val is not None:
            totals[key] = totals.get(key, 0) + int(val)


def _log_translation_api_tokens(
    label: str,
    usage: Optional[Dict[str, Any]],
) -> None:
    """Print token usage from an OpenAI-compatible chat completion response."""
    if not usage:
        print(f"{label}: (no usage metadata)")
        return
    parts = [f"{key}={usage[key]}" for key in _TOKEN_FIELDS if usage.get(key) is not None]
    if parts:
        print(f"{label}: " + ", ".join(parts))
    else:
        print(f"{label}: usage={usage!r}")


def _response_field(obj: Any, key: str) -> Any:
    """OpenAI-compatible responses can contain either SDK objects or dictionaries."""
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _usage_from_openai_response(response: Any) -> Optional[Dict[str, Any]]:
    """Keep reported counts, including zero, without inferring missing values."""
    usage = getattr(response, "usage", None)
    counts = {}
    for key in _TOKEN_FIELDS:
        value = _response_field(usage, key)
        if value is not None:
            counts[key] = int(value)
    return counts or None


def _message_content_from_openai_response(response: Any) -> str:
    """Return the first assistant message content from a chat completion."""
    choices = getattr(response, "choices", None)
    if not choices:
        raise ValueError("Translation response did not include any choices.")
    message = _response_field(choices[0], "message")
    content = _response_field(message, "content")
    if not isinstance(content, str):
        raise ValueError("Translation response message did not include text content.")
    return content


def _request_json_translation(
    prompt_text: str,
    translation_model: str,
    label: str = "Translation",
) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """Request one untrusted JSON response from the selected provider."""
    provider = translation_provider(translation_model)
    model = translation_model.strip()
    options: Dict[str, Any] = {}
    if provider == "OpenAI":
        model = model.removeprefix(OPENAI_PREFIX).strip()
        if not model:
            return None, {_CONFIGURATION_ERROR: "Expected an OpenAI model ID after 'openai:'."}
    else:
        options["temperature"] = 0
        options["extra_body"] = {"provider": OPENROUTER_PROVIDER_ROUTING}
    try:
        client = _make_translation_client(provider)
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}")
        return None, {_CONFIGURATION_ERROR: str(exc)}

    usage: Optional[Dict[str, Any]] = None
    try:
        counts = _request_counts.get()
        if counts is not None:
            counts[label] = counts.get(label, 0) + 1
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt_text}],
            response_format={"type": "json_object"},
            **options,
        )
        usage = _usage_from_openai_response(response)
        _log_translation_api_tokens(f"{label} API tokens", usage)
        response_text = _message_content_from_openai_response(response)
        return json.loads(response_text, object_pairs_hook=_JSONObject), usage
    except json.JSONDecodeError as exc:
        print(f"Warning: Invalid {provider} JSON at character {exc.pos}.")
        return None, usage
    except Exception as exc:
        action = "chunk" if label == "Translation" else label.lower()
        status = getattr(exc, "status_code", None)
        detail = f"HTTP {status}" if isinstance(status, int) else type(exc).__name__
        print(f"{provider} {action} translation failed ({detail}).")
        return None, usage


def _translate_chunk(
    chunk_segments: List[Dict],
    target_language: str,
    translation_model: str,
    reference_material: Optional[str],
    context: Dict[str, str],
    locked_terms: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """Request one untrusted JSON translation response for a chunk."""
    prompt_text = build_translation_prompt(
        chunk_segments=chunk_segments,
        target_language=target_language,
        reference_material=reference_material,
        context=context,
        locked_terms=locked_terms,
    )
    return _request_json_translation(prompt_text, translation_model)


def _translation_id(segment: Dict, index: int) -> str:
    return str(segment.get("_translation_id", index))


def _validate_translation_response(
    response_json: Any,
    requested_segments: List[Dict],
    locked_terms: Dict[str, str],
) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """Accept only exact, non-empty, Locked-Term-compliant response entries."""
    requested_by_id = {
        _translation_id(segment, index): segment
        for index, segment in enumerate(requested_segments)
    }

    def reject_all(rule: str) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
        return {}, {translation_id: [rule] for translation_id in requested_by_id}

    if (
        not isinstance(response_json, dict)
        or set(response_json) != {"translations"}
        or not isinstance(response_json["translations"], dict)
    ):
        return reject_all("malformed_response")

    duplicate_keys = getattr(response_json, "duplicate_keys", [])
    if duplicate_keys:
        return reject_all(f"duplicate_key({', '.join(sorted(duplicate_keys))})")

    translations = response_json["translations"]
    duplicate_ids = getattr(translations, "duplicate_keys", [])
    if duplicate_ids:
        return reject_all(f"duplicate_id({', '.join(sorted(duplicate_ids))})")

    if any(not isinstance(translation_id, str) for translation_id in translations):
        return reject_all("malformed_id")

    extra_ids = translations.keys() - requested_by_id.keys()
    if extra_ids:
        return reject_all(f"unexpected_id({', '.join(sorted(extra_ids))})")

    accepted: Dict[str, str] = {}
    defects: Dict[str, List[str]] = {}
    for translation_id, source_segment in requested_by_id.items():
        if translation_id not in translations:
            defects[translation_id] = ["missing_id"]
            continue

        translated_text = translations[translation_id]
        if not isinstance(translated_text, str):
            defects[translation_id] = ["malformed_value"]
            continue

        translated_text = translated_text.strip()
        if not translated_text:
            defects[translation_id] = ["empty_translation"]
            continue

        source_text = source_segment.get("text", "")
        failed_terms = [
            f"locked_term({source})"
            for source, target in locked_terms.items()
            if source in source_text and target not in translated_text
        ]
        if failed_terms:
            defects[translation_id] = failed_terms
            continue
        accepted[translation_id] = translated_text

    return accepted, defects


def fit_repair_translation_sentence(
    sentence: Dict,
    *,
    target_language: str,
    translation_model: str,
    reference_material: Optional[str],
    locked_terms: Optional[Dict[str, str]],
    profile: Any,
) -> Optional[str]:
    """Ask for one concise revision and accept it only through the Translation Gate."""
    source_text = sentence.get("source_text", sentence.get("text", ""))
    prompt = build_fit_repair_prompt(
        str(source_text),
        str(sentence.get("text", "")),
        target_language,
        reference_material,
        locked_terms,
        profile.name,
    )
    response, _usage = _request_json_translation(
        prompt,
        translation_model,
        label="Fit Repair",
    )
    requested = [{"_translation_id": "0", "text": str(source_text)}]
    accepted, defects = _validate_translation_response(
        response,
        requested,
        locked_terms or {},
    )
    return accepted.get("0") if not defects else None


def review_source_sentence_boundaries(
    candidates: List[Dict],
    *,
    translation_model: str,
) -> Optional[Any]:
    """Request one untrusted batch of ambiguous boundary decisions."""
    prompt = build_source_boundary_review_prompt(candidates)
    response, _usage = _request_json_translation(
        prompt,
        translation_model,
        label="Source Boundary Review",
    )
    return response


def align_translation_sentence(
    sentence: Dict,
    *,
    target_language: str,
    translation_model: str,
    profile: Any = None,
    feedback: Optional[List[str]] = None,
) -> Optional[List[Dict]]:
    """Ask for an unchanged target-to-Source-Word mapping."""
    profile = profile or sentence.get("_delivery_profile")
    feedback = feedback or sentence.get("_delivery_feedback", [])
    source_words = [
        {"source_word_index": index, **word}
        for index, word in zip(
            sentence.get("source_word_indices", []),
            sentence.get("source_words", []),
        )
    ]
    prompt = build_alignment_prompt(
        str(sentence.get("source_text", sentence.get("text", ""))),
        str(sentence.get("text", "")),
        source_words,
        target_language,
        profile=profile,
        feedback=feedback,
    )
    response, _usage = _request_json_translation(
        prompt,
        translation_model,
        label="Alignment",
    )
    if not isinstance(response, dict) or not isinstance(response.get("pieces"), list):
        return None
    return response["pieces"]


def _format_translation_gate_defects(defects: Dict[str, List[str]]) -> str:
    return "; ".join(
        f"{translation_id}: {', '.join(rules)}"
        for translation_id, rules in sorted(defects.items())
    )


def _report_translation_gate_failure(defects: Dict[str, List[str]]) -> None:
    detail = _format_translation_gate_defects(defects)
    print(f"Translation Gate failed: {detail}")
    emit_progress(
        "translation_gate",
        "error",
        "Translation Gate failed",
        detail=detail,
    )


def _context_for_retry(
    chunk_segments: List[Dict],
    context: Dict[str, str],
) -> Dict[str, str]:
    """Preserve outer context and add the original chunk in source order."""
    return {
        "prev": context.get("prev", ""),
        "next": context.get("next", ""),
        "full_chunk": "\n".join(
            f"{_translation_id(segment, index)}: {segment['text']}"
            for index, segment in enumerate(chunk_segments)
        ),
    }


def _translate_chunk_with_gate(
    chunk_segments: List[Dict],
    target_language: str,
    translation_model: str,
    reference_material: Optional[str],
    context: Dict[str, str],
    locked_terms: Dict[str, str],
) -> Tuple[Optional[Dict[str, str]], Dict[str, int], Dict[str, List[str]]]:
    """Translate one chunk, retrying only entries rejected by the gate."""
    accepted: Dict[str, str] = {}
    pending_segments = chunk_segments
    usage_totals: Dict[str, int] = {}
    defects: Dict[str, List[str]] = {}

    for retry in range(_MAX_TRANSLATION_RETRIES + 1):
        if retry:
            pending_ids = ", ".join(
                _translation_id(segment, index)
                for index, segment in enumerate(pending_segments)
            )
            delay = _translation_retry_delay(retry - 1)
            print(
                f"Translation Gate: retry {retry}/{_MAX_TRANSLATION_RETRIES} "
                f"for IDs {pending_ids} in {delay:.1f}s..."
            )
            time.sleep(delay)

        retry_context = (
            context
            if retry == 0
            else _context_for_retry(chunk_segments, context)
        )
        response_json, usage = _translate_chunk(
            pending_segments,
            target_language,
            translation_model,
            reference_material,
            retry_context,
            locked_terms,
        )
        _merge_api_usage_tokens(usage_totals, usage)
        if usage and _CONFIGURATION_ERROR in usage:
            return None, usage_totals, {
                "configuration": [str(usage[_CONFIGURATION_ERROR])]
            }
        newly_accepted, defects = _validate_translation_response(
            response_json,
            pending_segments,
            locked_terms,
        )
        accepted.update(newly_accepted)
        if not defects:
            return accepted, usage_totals, {}
        pending_segments = [
            segment
            for index, segment in enumerate(pending_segments)
            if _translation_id(segment, index) in defects
        ]

    return None, usage_totals, defects


def _translated_segments(
    segments: List[Dict], translations: Dict[str, str], preserve_markers: bool
) -> Optional[List[Dict]]:
    """Restore original order and optional markers without renumbering source IDs."""
    result = []
    for index, segment in enumerate(segments):
        source = segment.get("text", "").strip()
        if not source or (source == "[no speech]" and not preserve_markers):
            continue
        text = source if source == "[no speech]" else translations.get(str(index))
        if text is None:
            _report_translation_gate_failure({str(index): ["missing_id"]})
            return None
        result.append({**segment, "source_text": source, "text": text})
    return result


def translate_segments(
    segments: List[Dict],
    target_language: str,
    translation_model: str,
    reference_material: Optional[str],
    locked_terms: Optional[Dict[str, str]] = None,
    accepted_chunk_loader: Optional[
        Callable[[int, List[Dict]], Optional[Dict[str, str]]]
    ] = None,
    accepted_chunk_saver: Optional[
        Callable[[int, List[Dict], Dict[str, str]], None]
    ] = None,
    preserve_markers: bool = False,
) -> Optional[List[Dict]]:
    """
    Translates transcribed text segments using an optimized, two-layer strategy.

    For shorter texts that fit within the token threshold, it translates the entire
    content in a single batch for maximum speed. For longer texts, it uses a sliding
    window approach with a Translation Gate for every model response.

    Args:
        segments: A list of transcribed segments.
        target_language: The target language for the translation.
        translation_model: OpenRouter slug or openai:<model> for direct OpenAI.
        reference_material: Optional reference text for context-aware translation.
        locked_terms: Optional source-to-target terms enforced by the gate.
        accepted_chunk_loader: Optional source of previously accepted chunks.
        accepted_chunk_saver: Optional destination for newly accepted chunks.
        preserve_markers: Keep ``[no speech]`` cues in their original positions
            without sending them to the translation model.

    Returns:
        A list of translated segments, or None if a critical error occurs.
    """
    print("Translating text using an optimized strategy...")
    locked_terms = locked_terms or {}
    translation_segments = [
        {**segment, "_translation_id": str(index)}
        for index, segment in enumerate(segments)
        if (text := segment.get("text", "").strip()) and text != "[no speech]"
    ]
    num_segments = len(translation_segments)

    if not translation_segments:
        print("No speech segments require translation.")
        emit_progress(
            "translation",
            "complete",
            "No speech segments require translation",
            current=0,
            total=0,
            pct=100,
        )
        return _translated_segments(segments, {}, preserve_markers)

    translated_segments_text: Dict[str, str] = {}

    # Include the newlines between segments and the estimated prompt overhead.
    text_length = sum(len(segment["text"]) for segment in translation_segments) + num_segments - 1
    total_length = text_length + len(reference_material or "") + 1000

    try:
        usage_totals: Dict[str, int] = {}
        single_batch = total_length < TOKEN_THRESHOLD
        if single_batch:
            print("Text is short enough. Attempting to translate in a single batch.")
            chunk_size = num_segments
            strategy_message = "Using single batch translation"
            progress_description = "Translating (single batch)"
            progress_unit = "batch"
        else:
            print("Text is too long, using sliding window translation.")
            chunk_size = CHUNK_SIZE
            strategy_message = "Using sliding window translation"
            progress_description = "Translating in chunks"
            progress_unit = "chunk"

        num_chunks = (num_segments + chunk_size - 1) // chunk_size
        emit_progress(
            "translation_strategy",
            "running",
            strategy_message,
            total=num_chunks,
        )

        for chunk_index in tqdm(
            range(num_chunks),
            desc=progress_description,
            unit=progress_unit,
        ):
            start_index = chunk_index * chunk_size
            end_index = start_index + chunk_size
            chunk = translation_segments[start_index:end_index]

            if single_batch:
                context = {}
                emit_progress(
                    "translation",
                    "running",
                    "Translating single batch",
                )
            else:
                prev_start = max(0, start_index - OVERLAP_SIZE)
                previous = translation_segments[prev_start:start_index]
                following = translation_segments[end_index:end_index + OVERLAP_SIZE]
                context = {
                    "prev": "\n".join(seg["text"] for seg in previous),
                    "next": "\n".join(seg["text"] for seg in following),
                }
                emit_progress(
                    "translation",
                    "running",
                    f"Translating chunk {chunk_index + 1}/{num_chunks}",
                    current=chunk_index + 1,
                    total=num_chunks,
                )

            cached = (
                accepted_chunk_loader(chunk_index, chunk)
                if accepted_chunk_loader is not None else None
            )
            translated_chunk = None
            if cached is not None:
                accepted, defects = _validate_translation_response(
                    {"translations": cached}, chunk, locked_terms
                )
                if not defects:
                    translated_chunk = accepted
            if translated_chunk is None:
                translated_chunk, chunk_usage, defects = _translate_chunk_with_gate(
                    chunk,
                    target_language,
                    translation_model,
                    reference_material,
                    context,
                    locked_terms,
                )
                _merge_api_usage_tokens(usage_totals, chunk_usage)
                if translated_chunk is None:
                    _report_translation_gate_failure(defects)
                    return None
                if accepted_chunk_saver is not None:
                    accepted_chunk_saver(chunk_index, chunk, translated_chunk)

            translated_segments_text.update(translated_chunk)
            if not single_batch:
                emit_progress(
                    "translation",
                    "complete",
                    f"Translated chunk {chunk_index + 1}/{num_chunks}",
                    current=chunk_index + 1,
                    total=num_chunks,
                )

        _log_translation_api_tokens(
            "Translation API tokens — cumulative (reported chunks)",
            usage_totals,
        )

        final_segments = _translated_segments(segments, translated_segments_text, preserve_markers)
        if final_segments is None:
            return None

        print("Text translated successfully.")
        emit_progress(
            "translation",
            "complete",
            "Text translated successfully",
            current=len(final_segments),
            total=num_segments,
            pct=100,
        )
        return final_segments

    except Exception as e:
        print(f"An error occurred during text translation: {e}")
        emit_progress(
            "translation",
            "error",
            "An error occurred during text translation",
            detail=str(e),
        )
        return None
