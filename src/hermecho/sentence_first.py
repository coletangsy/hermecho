"""Sentence-first source grouping and target-language delivery."""
from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

from .subtitles import (
    DeliveryDiagnostic,
    DeliveryGateResult,
    DeliveryProfile,
    PORTRAIT_DELIVERY_PROFILE,
    apply_delivery_profile,
    delivery_candidate_score,
)
from .utils import has_contiguous_word_indices, source_content_signature


TERMINAL_PUNCTUATION = frozenset("。！？!?；;…．.")
DEFAULT_PAUSE_THRESHOLD = 0.8
DEFAULT_SAFETY_DURATION = 20.0
DEFAULT_REVIEW_MAX_WORDS = 4
DEFAULT_REVIEW_MAX_DURATION = 2.5
DEFAULT_SUSPICIOUS_SOURCE_WORD_DURATION = 5.0


@dataclass(frozen=True)
class SourceGroupingDiagnostic:
    """A non-blocking finding from ambiguous Source Sentence review."""

    code: str
    start: float
    end: float
    message: str
    outcome: str = "fallback"


@dataclass(frozen=True)
class SourceTimingDiagnostic:
    """A non-blocking finding about suspicious Source Word timing."""

    code: str
    start: float
    end: float
    message: str


@dataclass
class SourceSentenceReviewResult:
    """Reviewed Source Sentences plus diagnostics and cache eligibility."""

    sentences: List[Dict]
    diagnostics: List[SourceGroupingDiagnostic]
    cacheable: bool = True


class SentenceFirstError(ValueError):
    """Raised when immutable Source Word evidence is not usable."""


def _timestamp(value: Any, label: str) -> float:
    message = f"Sentence-first delivery requires valid Source Word timestamps ({label})."
    try:
        timestamp = float(value)
    except (TypeError, ValueError) as error:
        raise SentenceFirstError(message) from error
    if not math.isfinite(timestamp) or timestamp < 0:
        raise SentenceFirstError(message)
    return timestamp


def _word_entries(segments: List[Dict]) -> Iterator[Dict[str, Any]]:
    """Validate words in order, retaining only the pending sentence during grouping."""
    previous_end: Optional[float] = None
    for segment_index, segment in enumerate(segments):
        text = segment.get("text", "")
        if not isinstance(text, str):
            raise SentenceFirstError("Sentence-first delivery requires source text.")
        text = text.strip()
        if text in {"", "[no speech]"}:
            continue
        words = segment.get("words")
        if not isinstance(words, list) or not words:
            raise SentenceFirstError(
                "Sentence-first delivery requires Source Word timestamps."
            )
        for word_index, word in enumerate(words):
            if not isinstance(word, dict) or not isinstance(word.get("word"), str):
                raise SentenceFirstError(
                    "Sentence-first delivery requires Source Word timestamps."
                )
            if not word["word"].strip():
                raise SentenceFirstError(
                    "Sentence-first delivery requires non-empty Source Words."
                )
            start = _timestamp(word.get("start"), "start")
            end = _timestamp(word.get("end"), "end")
            if end < start and not math.isclose(end, start, abs_tol=1e-9):
                raise SentenceFirstError(
                    "Sentence-first delivery requires non-negative Source Word timing."
                )
            if (
                previous_end is not None
                and start < previous_end
                and not math.isclose(start, previous_end, abs_tol=1e-9)
            ):
                raise SentenceFirstError(
                    "Sentence-first delivery requires ordered, non-overlapping Source Word timing."
                )
            previous_end = end
            yield {
                "word": word,
                "segment_text": text,
                "segment_index": segment_index,
                "word_index": word_index,
                "segment_word_count": len(words),
                "start": start,
                "end": end,
            }


def validate_source_words(segments: List[Dict]) -> None:
    """Check word evidence without rebuilding a previously accepted grouping."""
    for _ in _word_entries(segments):
        pass


def _ends_with_terminal_punctuation(entry: Dict[str, Any]) -> bool:
    last_in_segment = entry["word_index"] + 1 == entry["segment_word_count"]
    return entry["word"]["word"].rstrip()[-1] in TERMINAL_PUNCTUATION or (
        last_in_segment and entry["segment_text"][-1] in TERMINAL_PUNCTUATION
    )


def _best_safety_split(
    pending: List[Dict[str, Any]],
    next_entry: Dict[str, Any],
    safety_duration: float,
) -> int:
    target = pending[0]["start"] + safety_duration
    candidates = []
    for index, left in enumerate(pending):
        right = pending[index + 1] if index + 1 < len(pending) else next_entry
        gap = max(0.0, right["start"] - left["end"])
        candidates.append((round(gap, 6), -abs(left["end"] - target), -(index + 1), index + 1))
    return max(candidates)[3]


def _source_sentence(entries: List[Dict[str, Any]], indices: List[int]) -> Dict:
    counts = Counter(entry["segment_index"] for entry in entries)
    parts: List[str] = []
    for entry in entries:
        # A complete ASR segment may preserve spacing or punctuation missing from its words.
        if entry["word_index"] == 0 and counts[entry["segment_index"]] == entry["segment_word_count"]:
            parts.append(entry["segment_text"])
        elif not parts or parts[-1] != entry["segment_text"]:
            parts.append(entry["word"]["word"])
    text = ""
    for part in parts:
        text = _append_source_part(text, part)
    return {
        "start": entries[0]["start"],
        "end": entries[-1]["end"],
        "text": text.strip(),
        "source_words": [copy.deepcopy(entry["word"]) for entry in entries],
        "source_word_indices": indices,
    }


def _append_source_part(text: str, part: str) -> str:
    if text and text[-1].isascii() and part[0].isascii() and text[-1].isalnum() and part[0].isalnum():
        text += " "
    return text + part


def _assemble_source_text(words: Sequence[Dict]) -> str:
    """Join Source Words while respecting observed spaces and script boundaries."""
    text = ""
    for word in words:
        part = str(word.get("word", ""))
        if not part:
            continue
        if text and not text[-1].isspace() and part[0].isspace():
            text += " "
        stripped = part.strip()
        if stripped:
            text = _append_source_part(text, stripped)
    return text.strip()


def _merged_source_sentence(
    sentences: Sequence[Dict],
    *,
    text: Optional[str] = None,
) -> Dict:
    """Merge adjacent Source Sentences without changing Source Word evidence."""
    if not sentences:
        raise SentenceFirstError("Cannot merge an empty Source Sentence group.")
    words: List[Dict] = []
    indices: List[int] = []
    for sentence in sentences:
        sentence_words, sentence_indices = _sentence_words(sentence, 0)
        if indices and sentence_indices[0] != indices[-1] + 1:
            raise SentenceFirstError("Source Sentence groups must be contiguous.")
        words.extend(sentence_words)
        indices.extend(sentence_indices)
    original = _assemble_source_text(words)
    merged_text = text.strip() if isinstance(text, str) else original
    expected = source_content_signature(original)
    if not expected or source_content_signature(merged_text) != expected:
        raise SentenceFirstError("Source Sentence review rewrote Source Words.")
    return {
        "start": float(words[0]["start"]),
        "end": float(words[-1]["end"]),
        "text": merged_text,
        "source_words": words,
        "source_word_indices": indices,
    }


def _sentence_has_terminal_punctuation(sentence: Dict) -> bool:
    text = str(sentence.get("text", "")).rstrip()
    return bool(text and text[-1] in TERMINAL_PUNCTUATION)


def ambiguous_source_boundaries(
    sentences: Sequence[Dict],
    *,
    max_words: int = DEFAULT_REVIEW_MAX_WORDS,
    max_duration: float = DEFAULT_REVIEW_MAX_DURATION,
) -> List[Dict]:
    """Select only short, nearby, or apparently incomplete boundaries for review."""
    candidates: List[Dict] = []
    for boundary_index, (left, right) in enumerate(zip(sentences, sentences[1:])):
        left_words = left.get("source_words")
        right_words = right.get("source_words")
        if not isinstance(left_words, list) or not isinstance(right_words, list):
            continue
        if not left_words or not right_words:
            continue
        try:
            gap = max(0.0, float(right["start"]) - float(left["end"]))
            left_duration = float(left["end"]) - float(left["start"])
            start = float(left["start"])
            end = float(right["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in (gap, left_duration, start, end)):
            continue
        short_left = len(left_words) <= max_words or left_duration <= max_duration
        nearby = gap < DEFAULT_PAUSE_THRESHOLD
        incomplete = not _sentence_has_terminal_punctuation(left)
        if not (
            (short_left and (nearby or (incomplete and gap <= max_duration)))
            or (incomplete and nearby)
        ):
            continue
        reasons = []
        if short_left:
            reasons.append("short preceding sentence")
        if incomplete:
            reasons.append("apparently incomplete preceding sentence")
        if nearby:
            reasons.append("short pause")
        candidates.append(
            {
                "boundary_index": boundary_index,
                "start": start,
                "end": end,
                "gap": gap,
                "reason": "; ".join(reasons),
                "left": {
                    "text": str(left.get("text", "")),
                    "start": float(left["start"]),
                    "end": float(left["end"]),
                    "source_word_indices": list(left.get("source_word_indices", [])),
                },
                "right": {
                    "text": str(right.get("text", "")),
                    "start": float(right["start"]),
                    "end": float(right["end"]),
                    "source_word_indices": list(right.get("source_word_indices", [])),
                },
            }
        )
    return candidates


def _review_decision_map(response: Any, candidate_indices: Sequence[int]) -> Dict[int, Dict[str, Any]]:
    """Parse the small, strict decision shape used by the boundary review API."""
    if not isinstance(response, dict):
        raise ValueError("Source Sentence review did not return a JSON object.")
    raw_decisions = response.get("decisions")
    decisions: Dict[int, Dict[str, Any]] = {}

    def add(index: int, decision: Any) -> None:
        if index in decisions:
            raise ValueError("Source Sentence review repeated a boundary index.")
        if isinstance(decision, bool):
            decision = {"merge": decision}
        elif isinstance(decision, str) and decision in {"merge", "keep"}:
            decision = {"action": decision}
        if not isinstance(decision, dict):
            raise ValueError("Source Sentence review contained an invalid decision.")
        merge = decision.get("merge")
        if merge is None and isinstance(decision.get("action"), str):
            merge = decision["action"] == "merge"
        if type(merge) is not bool:
            raise ValueError("Source Sentence review contained an invalid merge action.")
        decisions[index] = {"merge": merge, "text": decision.get("text")}

    if isinstance(raw_decisions, list):
        for decision in raw_decisions:
            if not isinstance(decision, dict):
                raise ValueError("Source Sentence review contained an invalid decision.")
            index = decision.get("boundary_index", decision.get("index"))
            if type(index) is not int:
                raise ValueError("Source Sentence review contained an invalid boundary index.")
            add(index, decision)
    elif isinstance(raw_decisions, dict):
        for key, decision in raw_decisions.items():
            try:
                index = int(key)
            except (TypeError, ValueError) as error:
                raise ValueError("Source Sentence review contained an invalid boundary index.") from error
            add(index, decision)
    elif isinstance(response.get("merge_boundaries"), list):
        merge_boundaries = response["merge_boundaries"]
        if any(type(index) is not int for index in merge_boundaries):
            raise ValueError("Source Sentence review contained an invalid boundary index.")
        if any(index not in candidate_indices for index in merge_boundaries):
            raise ValueError("Source Sentence review referenced a clear boundary.")
        decisions = {
            index: {"merge": index in merge_boundaries, "text": None}
            for index in candidate_indices
        }
    else:
        raise ValueError("Source Sentence review did not include decisions.")

    expected = set(candidate_indices)
    if set(decisions) != expected:
        raise ValueError("Source Sentence review did not cover every candidate boundary.")
    return decisions


def apply_source_boundary_decisions(
    sentences: Sequence[Dict],
    response: Any,
    candidates: Optional[Sequence[Dict]] = None,
) -> List[Dict]:
    """Validate and apply an accepted boundary-review response."""
    candidates = list(candidates or ambiguous_source_boundaries(sentences))
    decisions = _review_decision_map(
        response,
        [int(candidate["boundary_index"]) for candidate in candidates],
    )
    result: List[Dict] = []
    group_start = 0
    for boundary_index in range(len(sentences) - 1):
        decision = decisions.get(boundary_index)
        if decision is None or not decision["merge"]:
            result.append(_merged_source_sentence(sentences[group_start : boundary_index + 1]))
            group_start = boundary_index + 1
    if group_start < len(sentences):
        group = sentences[group_start:]
        text = None
        if len(group) == 2:
            decision = decisions.get(group_start)
            if decision and isinstance(decision.get("text"), str):
                text = decision["text"]
        result.append(_merged_source_sentence(group, text=text))
    return result


def review_ambiguous_source_boundaries(
    sentences: Sequence[Dict],
    review: Optional[Callable[[List[Dict]], Any]] = None,
) -> SourceSentenceReviewResult:
    """Review selected boundaries once and safely fall back on invalid output."""
    source_sentences = [copy.deepcopy(sentence) for sentence in sentences]
    candidates = ambiguous_source_boundaries(source_sentences)
    if not candidates or review is None:
        return SourceSentenceReviewResult(source_sentences, [], True)
    try:
        reviewed = apply_source_boundary_decisions(
            source_sentences,
            review(candidates),
            candidates,
        )
    except Exception as error:
        first = candidates[0]
        diagnostic = SourceGroupingDiagnostic(
            "source_boundary_review_failed",
            float(first["start"]),
            float(first["end"]),
            f"{error}; retained deterministic Source Sentence grouping",
        )
        return SourceSentenceReviewResult(source_sentences, [diagnostic], False)
    return SourceSentenceReviewResult(reviewed, [], True)


def diagnose_source_word_timing(
    segments: Sequence[Dict],
    *,
    max_duration: float = DEFAULT_SUSPICIOUS_SOURCE_WORD_DURATION,
) -> List[SourceTimingDiagnostic]:
    """Report unusually long Source Word spans without inventing replacement times."""
    diagnostics: List[SourceTimingDiagnostic] = []
    for segment in segments:
        if not isinstance(segment, dict) or segment.get("text", "").strip() == "[no speech]":
            continue
        words = segment.get("words")
        if not isinstance(words, list):
            continue
        for word in words:
            if not isinstance(word, dict):
                continue
            try:
                start = float(word["start"])
                end = float(word["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in (start, end)) or end <= start:
                continue
            if end - start > max_duration:
                diagnostics.append(
                    SourceTimingDiagnostic(
                        "long_source_word",
                        start,
                        end,
                        f"Source Word {word.get('word', '')!r} spans {end - start:g}s",
                    )
                )
    return diagnostics


def build_source_sentences(
    segments: List[Dict],
    *,
    pause_threshold: float = DEFAULT_PAUSE_THRESHOLD,
    safety_duration: float = DEFAULT_SAFETY_DURATION,
) -> List[Dict]:
    """Group immutable Source Words into deterministic Source Sentences."""
    if pause_threshold < 0 or safety_duration <= 0:
        raise ValueError("Sentence boundary thresholds must be positive.")
    sentences: List[Dict] = []
    pending: List[Dict[str, Any]] = []
    next_source_index = 0

    def flush(values: List[Dict[str, Any]]) -> None:
        nonlocal next_source_index
        if not values:
            return
        indices = list(range(next_source_index, next_source_index + len(values)))
        sentences.append(_source_sentence(values, indices))
        next_source_index += len(values)

    for entry in _word_entries(segments):
        while pending:
            gap = entry["start"] - pending[-1]["end"]
            if gap >= pause_threshold:
                flush(pending)
                pending = []
                break
            elapsed = entry["start"] - pending[0]["start"]
            if elapsed < safety_duration:
                break
            split_at = _best_safety_split(pending, entry, safety_duration)
            flush(pending[:split_at])
            pending = pending[split_at:]

        pending.append(entry)
        if _ends_with_terminal_punctuation(entry):
            flush(pending)
            pending = []

    flush(pending)
    return sentences


def _sentence_words(sentence: Dict, sentence_index: int) -> tuple[List[Dict], List[int]]:
    words = sentence.get("source_words")
    indices = sentence.get("source_word_indices")
    if not isinstance(words, list) or not words:
        raise SentenceFirstError(
            f"Source Sentence {sentence_index} has no Source Word timestamps."
        )
    if not isinstance(indices, list) or len(indices) != len(words):
        raise SentenceFirstError(
            f"Source Sentence {sentence_index} has invalid Source Word coverage."
        )
    if not has_contiguous_word_indices(indices):
        raise SentenceFirstError(
            f"Source Sentence {sentence_index} has non-continuous Source Word coverage."
        )
    for word in words:
        if not isinstance(word, dict):
            raise SentenceFirstError(
                f"Source Sentence {sentence_index} has invalid Source Word timing."
            )
        start = _timestamp(word.get("start"), "start")
        end = _timestamp(word.get("end"), "end")
        if end < start and not math.isclose(end, start, abs_tol=1e-9):
            raise SentenceFirstError(
                f"Source Sentence {sentence_index} has invalid Source Word timing."
            )
    return copy.deepcopy(words), list(indices)


def _delivery_cue(
    sentence: Dict,
    text: str,
    words: List[Dict],
    indices: List[int],
) -> Dict:
    return {
        "start": float(words[0]["start"]),
        "end": float(words[-1]["end"]),
        "text": text,
        "source_text": sentence.get("source_text", sentence.get("text", "")),
        "source_words": words,
        "source_word_indices": indices,
    }


_TEXT_REPAIR_CODES = frozenset({"cps", "cue_cells", "line_cells", "rendered_lines"})


def _has_text_repair_limit(result: DeliveryGateResult) -> bool:
    return any(
        diagnostic.severity == "Repair Limit"
        and diagnostic.code in _TEXT_REPAIR_CODES
        for diagnostic in result.diagnostics
    )


def _should_fit_repair(result: DeliveryGateResult) -> bool:
    return _has_text_repair_limit(result) or any(
        diagnostic.code == "rendered_lines" for diagnostic in result.diagnostics
    )


def _has_alignment_repair_limit(
    result: DeliveryGateResult,
    *,
    can_split_duration: bool,
    profile: DeliveryProfile,
) -> bool:
    if _should_fit_repair(result):
        return True
    if not can_split_duration:
        return False
    for diagnostic in result.diagnostics:
        if diagnostic.code != "duration" or diagnostic.start is None or diagnostic.end is None:
            continue
        duration = diagnostic.end - diagnostic.start
        if duration > profile.warning_max_duration:
            return True
        if diagnostic.severity == "Repair Limit" and "outside" in diagnostic.message:
            return True
    return False


def _delivery_feedback(result: DeliveryGateResult) -> List[str]:
    return [
        f"{diagnostic.code}: {diagnostic.message}"
        for diagnostic in result.diagnostics
        if diagnostic.severity in {"Warning", "Repair Limit"}
    ]


def _combine_cues(left: Dict, right: Dict) -> Dict:
    return {
        **left,
        "end": right["end"],
        "text": left["text"] + right["text"],
        "source_words": left["source_words"] + right["source_words"],
        "source_word_indices": left["source_word_indices"] + right["source_word_indices"],
    }


def _merge_adjacent_short_cues(
    cues: List[Dict],
    profile: DeliveryProfile,
) -> List[Dict]:
    """Merge short adjacent alignment pieces when the merged candidate remains usable."""
    merged: List[Dict] = []
    for cue in cues:
        if not merged:
            merged.append(cue)
            continue
        previous = merged[-1]
        duration = cue["end"] - cue["start"]
        previous_duration = previous["end"] - previous["start"]
        if min(duration, previous_duration) >= profile.warning_min_duration:
            merged.append(cue)
            continue
        combined = _combine_cues(previous, cue)
        separate_result = apply_delivery_profile([previous, cue], profile)
        combined_result = apply_delivery_profile([combined], profile)
        if (
            not combined_result.blocked
            and not _has_text_repair_limit(combined_result)
            and delivery_candidate_score(combined_result, profile)
            <= delivery_candidate_score(separate_result, profile)
        ):
            merged[-1] = combined
        else:
            merged.append(cue)
    return merged


def _aligned_cues(
    sentence: Dict,
    text: str,
    words: List[Dict],
    indices: List[int],
    pieces: object,
) -> List[Dict]:
    if not isinstance(pieces, list) or not pieces:
        raise ValueError("Alignment returned no pieces.")
    cues: List[Dict] = []
    start = 0
    for piece in pieces:
        if not isinstance(piece, dict) or not isinstance(piece.get("text"), str):
            raise ValueError("Alignment returned an invalid target piece.")
        if not piece["text"]:
            raise ValueError("Alignment returned an empty target piece.")
        for key in ("end_source_word_index", "source_word_end_index", "end_word_index", "end_index"):
            end = piece.get(key)
            if end is not None:
                break
        if type(end) is not int:
            raise ValueError("Alignment Source Word ranges are not ordered.")
        # _sentence_words guarantees contiguous indices. Prefer absolute indices
        # over sentence-relative offsets when both interpretations are possible.
        if indices[0] <= end <= indices[-1]:
            end -= indices[0]
        elif not 0 <= end < len(indices):
            raise ValueError("Alignment Source Word ranges are outside the sentence.")
        if end < start:
            raise ValueError("Alignment Source Word ranges are not ordered.")
        cue = _delivery_cue(sentence, piece["text"], words[start:end + 1], indices[start:end + 1])
        if cues and (
            math.isclose(cue["start"], cue["end"], abs_tol=1e-9)
            or math.isclose(cues[-1]["start"], cues[-1]["end"], abs_tol=1e-9)
        ):
            cues[-1] = _combine_cues(cues[-1], cue)
        else:
            cues.append(cue)
        start = end + 1

    if start != len(words) or "".join(cue["text"] for cue in cues) != text:
        raise ValueError("Alignment must cover Source Words and concatenate exactly.")
    return cues


def _best_alignment(
    sentence: Dict,
    cue: Dict,
    result: DeliveryGateResult,
    profile: DeliveryProfile,
    align: Callable[[Dict], Optional[List[Dict]]],
) -> tuple[List[Dict], bool]:
    """Return the best accepted pieces and whether they still exceed a limit."""
    words = cue["source_words"]
    feedback = _delivery_feedback(result)
    best_score = None
    best = None
    for _ in range(2):
        try:
            pieces = align({
                **sentence,
                "text": cue["text"],
                "_delivery_profile": profile,
                "_delivery_feedback": feedback,
            })
            aligned = _aligned_cues(sentence, cue["text"], words, cue["source_word_indices"], pieces)
            aligned = _merge_adjacent_short_cues(aligned, profile)
            candidate = apply_delivery_profile(aligned, profile)
            if candidate.blocked:
                raise ValueError("alignment candidate has a Structural Defect")
        except (TypeError, ValueError) as error:
            feedback = [str(error)]
            continue

        unresolved = _has_alignment_repair_limit(
            candidate, can_split_duration=len(words) > 1, profile=profile
        )
        score = delivery_candidate_score(candidate, profile)
        if best_score is None or score < best_score:
            best = aligned, unresolved
            best_score = score
        if not unresolved:
            break
        feedback = _delivery_feedback(candidate)
    if best is None:
        raise ValueError(feedback[0])
    return best


def build_delivery_cues(
    translated_sentences: List[Dict],
    profile: Optional[DeliveryProfile] = None,
    *,
    fit_repair: Optional[Callable[[Dict, DeliveryProfile], Optional[str]]] = None,
    align: Optional[Callable[[Dict], Optional[List[Dict]]]] = None,
) -> DeliveryGateResult:
    """Turn accepted Translation Sentences into timed Delivery Cues."""
    profile = profile or PORTRAIT_DELIVERY_PROFILE
    cues: List[Dict] = []
    diagnostics: List[DeliveryDiagnostic] = []
    for sentence_index, sentence in enumerate(translated_sentences, start=1):
        try:
            words, indices = _sentence_words(sentence, sentence_index)
        except SentenceFirstError as error:
            start = None
            end = None
            try:
                start = float(sentence["start"])
                end = float(sentence["end"])
            except (KeyError, TypeError, ValueError):
                pass
            diagnostics.append(
                DeliveryDiagnostic(
                    "Structural Defect",
                    "missing_source_word_timing",
                    sentence_index,
                    str(error),
                    start=start,
                    end=end,
                )
            )
            continue
        text = sentence.get("text")
        if not isinstance(text, str) or not text.strip():
            diagnostics.append(
                DeliveryDiagnostic(
                    "Structural Defect",
                    "empty_piece",
                    sentence_index,
                    "Translation Sentence is empty",
                    start=float(words[0]["start"]),
                    end=float(words[-1]["end"]),
                )
            )
            continue
        cue = _delivery_cue(sentence, text, words, indices)
        if fit_repair is None and align is None:
            cues.append(cue)
            continue

        result = apply_delivery_profile([cue], profile)
        fit_succeeded = None
        if fit_repair is not None and _should_fit_repair(result):
            fit_succeeded = False
            for _ in range(2):
                repaired = fit_repair({**sentence, "text": text}, profile)
                if not isinstance(repaired, str) or not repaired.strip():
                    continue
                candidate = {**cue, "text": repaired}
                checked = apply_delivery_profile([candidate], profile)
                if not checked.blocked:
                    cue, result = candidate, checked
                    fit_succeeded = True
                    break

        alignment_error = None
        if align is not None and _has_alignment_repair_limit(
            result, can_split_duration=len(words) > 1, profile=profile
        ):
            try:
                aligned, unresolved = _best_alignment(sentence, cue, result, profile, align)
            except ValueError as error:
                alignment_error = str(error)
            else:
                cues.extend(aligned)
                if unresolved:
                    diagnostics.append(DeliveryDiagnostic(
                        "Repair Limit", "alignment_unresolved", len(cues),
                        "Best accepted Alignment candidate still exceeds a Delivery Profile limit",
                        start=cue["start"], end=cue["end"],
                        outcome="candidate retained for Best-effort Delivery",
                    ))
                continue

        cues.append(cue)
        retained = "full Translation Sentence retained"
        if fit_succeeded is False:
            diagnostics.append(DeliveryDiagnostic(
                "Repair Limit", "fit_repair_failed", len(cues),
                "Fit Repair did not return a Translation-Gate-accepted sentence",
                start=cue["start"], end=cue["end"],
                outcome="Alignment fallback also failed" if alignment_error is not None else retained,
            ))
        if alignment_error is not None:
            diagnostics.append(DeliveryDiagnostic(
                "Repair Limit", "alignment_failed", len(cues), alignment_error,
                start=cue["start"], end=cue["end"],
                outcome="accepted Fit Repair retained" if fit_succeeded else retained,
            ))

    result = apply_delivery_profile(cues, profile)
    diagnostics.extend(result.diagnostics)
    return DeliveryGateResult(result.cues, diagnostics)
