"""
This module contains functions for generating, adjusting, and cleaning subtitles.
"""
import math
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, TextIO, Tuple

from .utils import has_contiguous_word_indices

PORTRAIT_SUBTITLE_PUNCTUATION = frozenset("，。！？；：、")
DELIVERY_BREAK_PUNCTUATION = PORTRAIT_SUBTITLE_PUNCTUATION | frozenset(",.!?;:")
HALF_WIDTH_WORD_CONNECTORS = frozenset("_-'./:@?&=%+#~’")


@dataclass(frozen=True)
class DeliveryProfile:
    name: str
    warning_line_cells: float
    repair_line_cells: float
    warning_cue_cells: float
    repair_cue_cells: float
    warning_cps: float = 8.0
    repair_cps: float = 12.0
    warning_min_duration: float = 1.0
    warning_max_duration: float = 7.0
    repair_min_duration: float = 0.5
    repair_max_duration: float = 10.0
    target_rendered_lines: int = 1
    max_rendered_lines: int = 2


PORTRAIT_DELIVERY_PROFILE = DeliveryProfile(
    name="portrait",
    warning_line_cells=10,
    repair_line_cells=12,
    warning_cue_cells=20,
    repair_cue_cells=24,
)
LANDSCAPE_DELIVERY_PROFILE = DeliveryProfile(
    name="landscape",
    warning_line_cells=16,
    repair_line_cells=20,
    warning_cue_cells=32,
    repair_cue_cells=40,
)


@dataclass(frozen=True)
class DeliveryDiagnostic:
    severity: str
    code: str
    cue_index: int
    message: str
    start: Optional[float] = None
    end: Optional[float] = None
    outcome: Optional[str] = None


@dataclass
class DeliveryGateResult:
    cues: List[Dict]
    diagnostics: List[DeliveryDiagnostic]

    @property
    def blocked(self) -> bool:
        return any(
            diagnostic.severity == "Structural Defect"
            for diagnostic in self.diagnostics
        )


def delivery_profile_for_orientation(is_portrait: bool) -> DeliveryProfile:
    """Return the deterministic profile for the displayed video orientation."""
    return PORTRAIT_DELIVERY_PROFILE if is_portrait else LANDSCAPE_DELIVERY_PROFILE


def visual_cell_count(text: str) -> float:
    """Return the display width of subtitle text in Visual Cells."""
    return sum(
        1.0 if unicodedata.east_asian_width(character) in {"F", "W"} else 0.5
        for character in text
        if character != "\n" and not unicodedata.category(character).startswith("M")
    )


def _presentation_diagnostic(
    diagnostics: List[DeliveryDiagnostic],
    cue_index: int,
    code: str,
    value: float,
    warning_limit: float,
    repair_limit: float,
    unit: str,
    start: Optional[float] = None,
    end: Optional[float] = None,
) -> None:
    if value > repair_limit:
        severity = "Repair Limit"
        limit = repair_limit
    elif value > warning_limit:
        severity = "Warning"
        limit = warning_limit
    else:
        return
    diagnostics.append(
        DeliveryDiagnostic(
            severity,
            code,
            cue_index,
            f"{value:g} {unit} exceeds {limit:g}",
            start=start,
            end=end,
        )
    )


def _segment_timing(segment: Optional[Dict]) -> Tuple[Optional[float], Optional[float]]:
    if not isinstance(segment, dict):
        return None, None
    try:
        start = float(segment["start"])
        end = float(segment["end"])
    except (KeyError, TypeError, ValueError):
        return None, None
    if not math.isfinite(start) or not math.isfinite(end):
        return None, None
    return start, end


def _word_timing_error(
    words: List[Dict], *, require_positive_duration: bool = False
) -> Optional[Tuple[str, str]]:
    """Point timings are valid evidence, but cannot drive transcript splitting."""
    previous_end = None
    for word in words:
        if not isinstance(word, dict):
            return "missing_source_word_timing", "a Source Word has no usable timing"
        try:
            start, end = float(word["start"]), float(word["end"])
        except (KeyError, TypeError, ValueError):
            return "missing_source_word_timing", "a Source Word has no usable timing"
        if not math.isfinite(start) or not math.isfinite(end):
            return "invalid_source_word_timing", "a Source Word has non-finite timing"
        if start < 0 or end < 0:
            return "invalid_source_word_timing", "a Source Word has a negative timestamp"
        if require_positive_duration and end <= start:
            return "non_positive_duration", "a Source Word has no positive duration"
        if end < start and not math.isclose(end, start, abs_tol=1e-9):
            return "invalid_source_word_timing", "a Source Word has reversed timing"
        if previous_end is not None and start < previous_end and not math.isclose(
            start, previous_end, abs_tol=1e-9
        ):
            return "overlap_timing", "Source Word timings overlap"
        previous_end = end
    return None


def _source_word_error(segment: Dict) -> Optional[Tuple[str, str]]:
    words = segment.get("source_words")
    if words is None:
        words = segment.get("words")
    indices = segment.get("source_word_indices")
    if words is None:
        if indices is not None:
            return "missing_source_word_timing", "mapped cue has no Source Word timing"
        return None
    if not isinstance(words, list) or not words:
        return "missing_source_word_timing", "cue Source Words are missing"

    error = _word_timing_error(words)
    if error:
        return error
    if indices is not None and not (
        isinstance(indices, list)
        and len(indices) == len(words)
        and has_contiguous_word_indices(indices)
    ):
        return "invalid_source_coverage", "Source Word indices must cover one continuous range"
    return None


def _is_half_width_word_character(character: str) -> bool:
    return (
        unicodedata.east_asian_width(character) not in {"F", "W"}
        and (
            character.isalnum()
            or character in HALF_WIDTH_WORD_CONNECTORS
            or bool(unicodedata.combining(character))
        )
    )


def _wrap_delivery_text(text: str, profile: DeliveryProfile) -> str:
    """Wrap text into at most two deterministic lines without splitting words."""
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    total_cells = visual_cell_count(text)
    if total_cells <= profile.repair_line_cells:
        return text

    # Score boundaries without retaining a pair of substrings for every cut.
    # Long repetitive model output otherwise needs quadratic time and memory.
    left_cells = 0.0
    best_index: Optional[int] = None
    best_score: Optional[Tuple[float, ...]] = None
    for index in range(1, len(text)):
        left_cells += visual_cell_count(text[index - 1])
        if (
            _is_half_width_word_character(text[index - 1])
            and _is_half_width_word_character(text[index])
        ):
            continue
        right_cells = total_cells - left_cells
        if text[index - 1] in DELIVERY_BREAK_PUNCTUATION:
            boundary_kind = 0
        elif text[index - 1].isspace() or text[index].isspace():
            boundary_kind = 1
        else:
            boundary_kind = 2
        max_cells = max(left_cells, right_cells)
        balance = abs(left_cells - right_cells)
        if max_cells <= profile.repair_line_cells:
            score = (0, balance, boundary_kind, index)
        else:
            score = (1, max_cells - profile.repair_line_cells, boundary_kind, balance, index)
        if best_score is None or score < best_score:
            best_score = score
            best_index = index

    if best_index is None:
        return text
    return f"{text[:best_index]}\n{text[best_index:]}"


def estimated_rendered_line_count(text: str, profile: DeliveryProfile) -> int:
    """Estimate the visible subtitle rows after Hermecho's deterministic wrap."""
    wrapped = _wrap_delivery_text(text, profile)
    return max(1, len(wrapped.splitlines()))


def delivery_candidate_score(
    result: DeliveryGateResult,
    profile: Optional[DeliveryProfile] = None,
) -> Tuple[int, int, int, int, int, int]:
    """Return a stable score for choosing among valid Delivery Cue candidates.

    Repair limits are considered before cue count so a single unreadable cue does
    not win merely because it has fewer switches. Once candidates are usable,
    the score prefers one-line cues, fewer short cues, fewer cues, and then fewer
    warnings.
    """
    profile = profile or PORTRAIT_DELIVERY_PROFILE
    structural = sum(
        diagnostic.severity == "Structural Defect"
        for diagnostic in result.diagnostics
    )
    repairs = sum(
        diagnostic.severity == "Repair Limit"
        for diagnostic in result.diagnostics
    )
    multiline = sum(
        diagnostic.severity in {"Warning", "Repair Limit"}
        and diagnostic.code == "rendered_lines"
        for diagnostic in result.diagnostics
    )
    short_cues = sum(
        diagnostic.code == "duration"
        and diagnostic.severity in {"Warning", "Repair Limit"}
        and diagnostic.start is not None
        and diagnostic.end is not None
        and diagnostic.end - diagnostic.start < profile.warning_min_duration
        for diagnostic in result.diagnostics
    )
    warnings = sum(diagnostic.severity == "Warning" for diagnostic in result.diagnostics)
    return (
        structural,
        repairs,
        multiline,
        short_cues,
        len(result.cues),
        warnings,
    )


def delivery_metrics(
    result: DeliveryGateResult,
    profile: DeliveryProfile,
) -> Dict[str, int]:
    """Summarize observable cue and Rendered Line metrics for comparisons."""
    short_cues = 0
    long_cues = 0
    rendered_lines = 0
    multiline_cues = 0
    for cue in result.cues:
        try:
            duration = float(cue["end"]) - float(cue["start"])
        except (KeyError, TypeError, ValueError):
            continue
        line_count = estimated_rendered_line_count(str(cue.get("text", "")), profile)
        rendered_lines += line_count
        multiline_cues += line_count > profile.target_rendered_lines
        short_cues += duration < profile.warning_min_duration
        long_cues += duration > profile.warning_max_duration
    return {
        "cues": len(result.cues),
        "rendered_lines": rendered_lines,
        "multiline_cues": multiline_cues,
        "short_cues": short_cues,
        "long_cues": long_cues,
    }


def _cue_timing(
    segment: Dict, cue_index: int, previous_end: Optional[float], diagnostics: List[DeliveryDiagnostic]
) -> Optional[Tuple[float, float]]:
    """Record timing and mapping findings before measuring a display candidate."""
    def defect(code: str, message: str) -> None:
        start, end = _segment_timing(segment)
        diagnostics.append(DeliveryDiagnostic(
            "Structural Defect", code, cue_index, message, start=start, end=end,
        ))

    text = segment.get("text")
    if not isinstance(text, str) or not text.strip():
        defect("empty_piece", "cue text is empty")
        return None
    try:
        start, end = float(segment["start"]), float(segment["end"])
    except (KeyError, TypeError, ValueError):
        defect("invalid_timing", "cue start and end must be numeric")
        return None
    if not math.isfinite(start) or not math.isfinite(end):
        defect("invalid_timing", "cue start and end must be finite")
        return None

    negative_timestamp = start < 0 or end < 0
    if negative_timestamp:
        defect("invalid_timing", "cue start and end must not be negative")
    if math.isclose(end, start, abs_tol=1e-9):
        diagnostics.append(DeliveryDiagnostic(
            "Warning", "non_positive_duration", cue_index, "zero-duration cue was omitted",
            start=start, end=end,
        ))
        return None
    if end < start:
        defect("reversed_timing", "cue end precedes its start")
        return None
    if negative_timestamp:
        return None

    if previous_end is not None and start < previous_end and not math.isclose(
        start, previous_end, abs_tol=1e-9
    ):
        defect("overlap_timing", "cue overlaps the previous cue")
    word_error = _source_word_error(segment)
    if word_error:
        defect(*word_error)
    return start, end


def apply_delivery_profile(
    segments: List[Dict],
    profile: DeliveryProfile,
) -> DeliveryGateResult:
    """Evaluate subtitle cues against a Delivery Profile without blocking warnings."""
    cues: List[Dict] = []
    diagnostics: List[DeliveryDiagnostic] = []
    previous_end = None
    cue_index = 0

    for segment in segments:
        text = segment.get("text")
        if segment.get("source_text") == "[no speech]" and (
            not isinstance(text, str) or not text.strip()
        ):
            continue
        cue_index += 1
        timing = _cue_timing(segment, cue_index, previous_end, diagnostics)
        if timing is None:
            continue
        start, end = timing
        previous_end = max(previous_end, end) if previous_end is not None else end

        cue = segment.copy()
        cue["text"] = _wrap_delivery_text(segment["text"], profile)
        cues.append(cue)
        duration = end - start
        cells = visual_cell_count(cue["text"])
        lines = cue["text"].splitlines() or [cue["text"]]
        rendered_lines = len(lines)
        if rendered_lines > profile.target_rendered_lines:
            diagnostics.append(
                DeliveryDiagnostic(
                    "Warning",
                    "rendered_lines",
                    cue_index,
                    f"{rendered_lines} Rendered Lines exceeds target "
                    f"{profile.target_rendered_lines}",
                    start=start,
                    end=end,
                )
            )
        _presentation_diagnostic(
            diagnostics, cue_index, "cps", cells / duration,
            profile.warning_cps, profile.repair_cps, "cells/s", start, end,
        )
        _presentation_diagnostic(
            diagnostics, cue_index, "cue_cells", cells,
            profile.warning_cue_cells, profile.repair_cue_cells, "cells", start, end,
        )
        for line in lines:
            _presentation_diagnostic(
                diagnostics, cue_index, "line_cells", visual_cell_count(line),
                profile.warning_line_cells, profile.repair_line_cells, "cells", start, end,
            )
        for severity, minimum, maximum in (
            ("Repair Limit", profile.repair_min_duration, profile.repair_max_duration),
            ("Warning", profile.warning_min_duration, profile.warning_max_duration),
        ):
            if duration < minimum or duration > maximum:
                limit = minimum if duration < minimum else maximum
                diagnostics.append(DeliveryDiagnostic(
                    severity, "duration", cue_index, f"{duration:g}s is outside the {limit:g}s limit",
                    start=start, end=end,
                ))
                break

    return DeliveryGateResult(cues, diagnostics)


def delivery_gate_report(
    result: DeliveryGateResult,
    profile: DeliveryProfile,
    *,
    source_grouping_diagnostics: Optional[Sequence[object]] = None,
    source_timing_diagnostics: Optional[Sequence[object]] = None,
) -> str:
    """Return a compact, reviewable Delivery Gate report."""
    metrics = delivery_metrics(result, profile)
    lines = [
        f"Delivery Gate ({profile.name})",
        f"Cues: {metrics['cues']}",
        f"Rendered Lines: {metrics['rendered_lines']}",
        f"Multiline Cues: {metrics['multiline_cues']}",
        f"Short Cues: {metrics['short_cues']}",
        f"Long Cues: {metrics['long_cues']}",
    ]
    for severity in ("Warning", "Repair Limit", "Structural Defect"):
        count = sum(diagnostic.severity == severity for diagnostic in result.diagnostics)
        lines.append(f"{severity}s: {count}")
    for diagnostic in result.diagnostics:
        outcome = f"; outcome={diagnostic.outcome}" if diagnostic.outcome else ""
        timing = ""
        if diagnostic.start is not None and diagnostic.end is not None:
            timing = f" [time={diagnostic.start:g}s–{diagnostic.end:g}s]"
        lines.append(
            f"{diagnostic.severity} cue {diagnostic.cue_index}: "
            f"{diagnostic.code} ({diagnostic.message}{outcome}){timing}"
        )
    for label, source_diagnostics in (
        ("Source Sentence Diagnostics", source_grouping_diagnostics or []),
        ("Source Timing Diagnostics", source_timing_diagnostics or []),
    ):
        if not source_diagnostics:
            continue
        lines.append(f"{label}: {len(source_diagnostics)}")
        for diagnostic in source_diagnostics:
            start = getattr(diagnostic, "start", None)
            end = getattr(diagnostic, "end", None)
            location = ""
            if start is not None and end is not None:
                location = f" [{float(start):g}s–{float(end):g}s]"
            message = str(getattr(diagnostic, "message", diagnostic))
            outcome = getattr(diagnostic, "outcome", None)
            if outcome:
                message += f"; outcome={outcome}"
            lines.append(
                f"{label.removesuffix(' Diagnostics')} {getattr(diagnostic, 'code', 'finding')}"
                f"{location}: {message}"
            )
    return "\n".join(lines)


def _split_no_words(
    text: str, start: float, end: float, max_chars: int, max_duration: float
) -> List[Dict]:
    """Split a long transcript proportionally when word timing is unavailable."""
    duration = end - start
    n_by_duration = math.ceil(duration / max_duration) if max_duration > 0 else 1
    n_by_chars = math.ceil(len(text) / max_chars) if max_chars > 0 else 1
    n_splits = max(n_by_duration, n_by_chars, 2)
    target_chars = math.ceil(len(text) / n_splits)

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for token in text.split():
        token_len = len(token) + (1 if current else 0)  # +1 for joining space
        current.append(token)
        current_len += token_len
        if current_len >= target_chars:
            chunks.append(" ".join(current))
            current = []
            current_len = 0

    if current:
        chunks.append(" ".join(current))

    result = []
    char_pos = 0
    chunk_start = start
    for i, chunk in enumerate(chunks):
        char_pos += len(chunk)
        chunk_end = end if i == len(chunks) - 1 else start + (char_pos / len(text)) * duration
        result.append({"text": chunk, "start": round(chunk_start, 3), "end": round(chunk_end, 3)})
        chunk_start = chunk_end
    return result


def _has_usable_word_timestamps(words: object) -> bool:
    return (
        isinstance(words, list)
        and bool(words)
        and _word_timing_error(words, require_positive_duration=True) is None
    )


def split_long_segments(segments: List[Dict], max_chars: int = 40, max_duration: float = 7.0) -> List[Dict]:
    """
    Splits segments that exceed ``max_chars`` or ``max_duration``.

    Whisper segments (with per-word timestamps) are split at word boundaries.
    Without usable word timing the split is proportional to text length.
    """
    split_segments = []

    for source_segment in segments:
        text = source_segment.get("text", "").strip()
        start, end = _segment_timing(source_segment)
        if not text or start is None or end is None or end <= start:
            continue
        seg = {**source_segment, "start": start, "end": end}
        duration = end - start
        words = seg.get("words")
        if words is not None and not _has_usable_word_timestamps(words):
            seg.pop("words")
            words = None

        if len(text) <= max_chars and duration <= max_duration:
            split_segments.append(seg)
            continue

        if words is None:
            split_segments.extend(_split_no_words(text, start, end, max_chars, max_duration))
            continue

        chunk = []
        for index, word in enumerate(words):
            chunk.append(word)
            chunk_start = chunk[0]["start"]
            chunk_text = "".join(item["word"] for item in chunk).strip()
            if index + 1 < len(words):
                upcoming = words[index + 1]
                next_length = len(chunk_text) + len(upcoming["word"])
                next_duration = upcoming["end"] - chunk_start
                if not (next_length > max_chars or next_duration > max_duration):
                    continue
            split_segments.append({
                "text": chunk_text, "start": chunk_start, "end": word["end"], "words": chunk,
            })
            chunk = []

    return split_segments


def _srt_timestamp(seconds: float) -> str:
    # Round once to integer milliseconds, as in the subtitle bundle.
    total = round(float(seconds) * 1000)
    sign = "-" if total < 0 else ""
    hours, remainder = divmod(abs(total), 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole, milliseconds = divmod(remainder, 1000)
    return f"{sign}{hours:02}:{minutes:02}:{whole:02},{milliseconds:03}"


def write_srt_contents(segments: List[Dict], output: TextIO) -> None:
    """Write every cue using its saved text and millisecond timing."""
    for index, segment in enumerate(segments, 1):
        start = _srt_timestamp(segment["start"])
        end = _srt_timestamp(segment["end"])
        output.write(f"{index}\n{start} --> {end}\n{segment['text']}\n\n")


def generate_srt(segments: List[Dict], output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as output:
        write_srt_contents(segments, output)
    print(f"SRT file generated at {output_path}")
