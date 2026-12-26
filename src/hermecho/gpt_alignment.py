"""Align an external transcript to ordered Whisper word timings.

The matcher is deliberately local and deterministic.  It uses a bounded
character-level edit alignment to find word anchors, then chooses a monotonic
cue partition over those anchors.  It never invents source words or rewrites
the supplied transcript text.
"""
from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from typing import Any


# The trace table is quadratic in the normalised transcript and word text.
# Keep the limit explicit so an unusually large input fails before allocating
# an unbounded table.
MAX_ALIGNMENT_CELLS = 20_000_000
MAX_STREAM_CHARACTERS = 10_000
MAX_TRANSCRIPT_TOKENS = 5_000
MAX_TOKENS_PER_CUE = 28
MIN_CUE_DURATION = 1.15

__all__ = ["align_transcript", "validate_timing"]


@dataclass(frozen=True)
class _Boundary:
    """Timing at a token boundary used by the cue partitioner.

    ``end_time`` is the latest time a cue ending at this boundary may use.
    ``start_time`` is the earliest time a cue starting at this boundary may use.
    ``gap`` is the pause between those two edges.
    """

    end_time: float
    start_time: float
    gap: float


def align_transcript(
    text: str,
    segments: list[dict],
    silences: list[tuple[float, float]],
) -> list[dict]:
    """Return monotonic timed cues for ``text`` using Whisper word evidence.

    ``segments`` must contain non-empty ``words`` lists with finite, ordered
    ``start`` and ``end`` values.  ``silences`` contains absolute
    ``(start, end)`` intervals used only to trim cue edges.  Invalid timing,
    missing word evidence, an empty transcript, and an alignment table larger
    than :data:`MAX_ALIGNMENT_CELLS` raise :class:`ValueError` with a visible
    reason.
    """
    tokens = _transcript_tokens(text)
    words = validate_timing(segments)
    silence_intervals = _silence_intervals(silences)

    transcript_chars = "".join(_normalise(token) for token in tokens)
    word_chars, char_to_word = _word_character_stream(words)
    if not transcript_chars:
        raise ValueError("Transcript has no alignable characters.")
    if len(transcript_chars) > MAX_STREAM_CHARACTERS:
        raise ValueError(
            f"Transcript alignment has {len(transcript_chars)} characters; "
            f"the limit is {MAX_STREAM_CHARACTERS}."
        )
    if len(transcript_chars) * len(word_chars) > MAX_ALIGNMENT_CELLS:
        raise ValueError(
            "Transcript alignment is too large: "
            f"{len(transcript_chars)}x{len(word_chars)} exceeds "
            f"{MAX_ALIGNMENT_CELLS} cells."
        )

    hits = _character_alignment(transcript_chars, word_chars, char_to_word)
    if not hits:
        raise ValueError("Transcript and word timing have no exact alignment anchors.")
    spans = _token_spans(tokens, hits)
    cuts = _boundary_candidates(tokens, spans, words)
    path = _cue_path(tokens, cuts)
    cues = [
        {
            "start": cuts[start].start_time,
            "end": cuts[end].end_time,
            "text": " ".join(tokens[start:end]),
            "match": round(
                sum(span["hits"] for span in spans[start:end])
                / max(1, sum(span["chars"] for span in spans[start:end])),
                3,
            ),
        }
        for start, end in path
    ]
    _trim_cue_edges(cues, silence_intervals, words[-1]["end"])
    _validate_output(cues, text, words[-1]["end"])
    return cues


def _transcript_tokens(text: str) -> list[str]:
    if not isinstance(text, str):
        raise ValueError("Transcript text must be a string.")
    tokens = text.strip().split()
    if not tokens:
        raise ValueError("Transcript text is empty.")
    if len(tokens) > MAX_TRANSCRIPT_TOKENS:
        raise ValueError(
            f"Transcript has {len(tokens)} tokens; the limit is {MAX_TRANSCRIPT_TOKENS}."
        )
    return tokens


def _timed_words(segments: list[dict]) -> list[dict[str, Any]]:
    if not isinstance(segments, list) or not segments:
        raise ValueError("Transcription contains no segments.")

    words: list[dict[str, Any]] = []
    previous_start: float | None = None
    previous_end: float | None = None
    for segment_index, segment in enumerate(segments):
        if not isinstance(segment, dict) or not isinstance(segment.get("words"), list):
            raise ValueError(
                f"Transcription segment {segment_index} has no usable word timings."
            )
        if "start" in segment or "end" in segment:
            if "start" not in segment or "end" not in segment:
                raise ValueError(f"Transcription segment {segment_index} has incomplete timing.")
            segment_start = _finite_time(segment["start"], f"segment {segment_index} start")
            segment_end = _finite_time(segment["end"], f"segment {segment_index} end")
            if segment_start < 0 or segment_end < segment_start:
                raise ValueError(f"Transcription segment {segment_index} has unusable timing.")
        raw_words = segment["words"]
        if not raw_words and str(segment.get("text", "")).strip():
            raise ValueError(
                f"Transcription segment {segment_index} has text without word timings."
            )
        for word_index, raw_word in enumerate(raw_words):
            if not isinstance(raw_word, dict) or not isinstance(raw_word.get("word"), str):
                raise ValueError(
                    f"Transcription word {segment_index}:{word_index} is invalid."
                )
            raw_text = raw_word["word"]
            if not raw_text.strip():
                continue
            start = _finite_time(raw_word.get("start"), f"word {segment_index}:{word_index} start")
            end = _finite_time(raw_word.get("end"), f"word {segment_index}:{word_index} end")
            if start < 0 or end < start:
                raise ValueError(
                    f"Transcription word {segment_index}:{word_index} has unusable timing."
                )
            if previous_start is not None and start < previous_start:
                raise ValueError("Transcription word timings are not monotonic.")
            if previous_end is not None and start < previous_end:
                raise ValueError("Transcription word timings overlap or are not monotonic.")
            words.append({"word": raw_text, "start": start, "end": end})
            previous_start = start
            previous_end = end
    if not words:
        raise ValueError("Transcription contains no non-empty word timings.")
    return words


def validate_timing(segments: list[dict]) -> list[dict[str, Any]]:
    """Validate and return ordered word timings before any upload or matching.

    This public guard keeps unusable timing out of downstream requests.  It
    requires a positive total span and at least one normalised word character.
    """
    words = _timed_words(segments)
    if any(word["end"] <= word["start"] for word in words):
        raise ValueError("Transcription contains a zero-length word span.")
    if words[-1]["end"] <= words[0]["start"]:
        raise ValueError("Transcription timing has no positive span.")
    normalised, _ = _word_character_stream(words)
    if not normalised:
        raise ValueError("Transcription has no normalized word stream.")
    if len(normalised) > MAX_STREAM_CHARACTERS:
        raise ValueError(
            f"Word timing has {len(normalised)} normalized characters; "
            f"the limit is {MAX_STREAM_CHARACTERS}."
        )
    return words


def _finite_time(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} is not a finite number.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} is not a finite number.") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} is not a finite number.")
    return result


def _silence_intervals(silences: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not isinstance(silences, list):
        raise ValueError("Silence intervals must be a list.")
    result: list[tuple[float, float]] = []
    for index, interval in enumerate(silences):
        if not isinstance(interval, (tuple, list)) or len(interval) != 2:
            raise ValueError(f"Silence interval {index} is invalid.")
        start = _finite_time(interval[0], f"silence {index} start")
        end = _finite_time(interval[1], f"silence {index} end")
        if start < 0 or end < start:
            raise ValueError(f"Silence interval {index} has unusable timing.")
        result.append((start, end))
    return sorted(result)


def _normalise(value: str) -> str:
    return "".join(
        character
        for character in unicodedata.normalize("NFKC", value).lower()
        if character.isalnum()
    )


def _word_character_stream(words: list[dict[str, Any]]) -> tuple[str, list[int]]:
    characters: list[str] = []
    char_to_word: list[int] = []
    for index, word in enumerate(words):
        normalised = _normalise(word["word"])
        characters.extend(normalised)
        char_to_word.extend([index] * len(normalised))
    return "".join(characters), char_to_word


def _character_alignment(
    transcript: str,
    words: str,
    char_to_word: list[int],
) -> dict[int, int]:
    previous = list(range(len(words) + 1))
    trace: list[bytearray] = [bytearray([2] * (len(words) + 1))]
    for row_index, character in enumerate(transcript, start=1):
        row = [row_index]
        row_trace = bytearray([1])
        for column_index, word_character in enumerate(words, start=1):
            diagonal = previous[column_index - 1] + (0 if character == word_character else 1.4)
            value = min(diagonal, previous[column_index] + 1, row[-1] + 1)
            row_trace.append(
                0
                if value == diagonal
                else 1
                if value == previous[column_index] + 1
                else 2
            )
            row.append(value)
        trace.append(row_trace)
        previous = row

    hits: dict[int, int] = {}
    row_index, column_index = len(transcript), len(words)
    while row_index or column_index:
        operation = trace[row_index][column_index]
        if operation == 0 and transcript[row_index - 1] == words[column_index - 1]:
            hits[row_index - 1] = char_to_word[column_index - 1]
        row_index -= operation != 2
        column_index -= operation != 1
    return hits


def _token_spans(tokens: list[str], hits: dict[int, int]) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    offset = 0
    for token in tokens:
        character_count = len(_normalise(token))
        word_indices = [hits[index] for index in range(offset, offset + character_count) if index in hits]
        spans.append(
            {
                "chars": character_count,
                "hits": len(word_indices),
                "first": min(word_indices) if word_indices else None,
                "last": max(word_indices) if word_indices else None,
            }
        )
        offset += character_count
    return spans


def _boundary_candidates(
    tokens: list[str],
    spans: list[dict[str, Any]],
    words: list[dict[str, Any]],
) -> dict[int, _Boundary]:
    """Anchor unmatched tokens to the nearest timed words on either side."""
    next_first = [len(words) - 1] * (len(spans) + 1)
    for index in range(len(spans) - 1, -1, -1):
        span = spans[index]
        next_first[index] = span["first"] if span["hits"] else next_first[index + 1]

    cuts = {0: _Boundary(0.0, words[0]["start"], 0.0)}
    left_word = 0
    for index in range(1, len(tokens)):
        previous = spans[index - 1]
        if previous["hits"]:
            left_word = previous["last"]
        right_word = next_first[index]
        if left_word >= right_word:
            continue
        if not spans[index]["hits"] and (
            tokens[index - 1][-1] not in ".?!…,"
            or (index + 1 < len(tokens) and not spans[index + 1]["hits"])
        ):
            continue
        left_edge = words[left_word]["end"]
        right_edge = words[right_word]["start"]
        if not previous["hits"] and right_word > left_word + 1:
            if (
                index > 1
                and tokens[index - 1][-1] in ",…"
                and tokens[index - 2][-1] in ".?!,"
                and spans[index - 2]["hits"]
            ):
                continue
            left_edge = words[right_word - 1]["end"]
        if right_edge < left_edge:
            continue
        cuts[index] = _Boundary(left_edge, right_edge, right_edge - left_edge)
    cuts[len(tokens)] = _Boundary(words[-1]["end"], words[-1]["end"], 0.0)
    return cuts


def _cue_path(
    tokens: list[str],
    cuts: dict[int, _Boundary],
) -> list[tuple[int, int]]:
    best: dict[int, tuple[float, list[tuple[int, int]]]] = {0: (0, [])}
    for end, boundary in cuts.items():
        if not end:
            continue
        candidates: list[tuple[float, list[tuple[int, int]]]] = []
        for start in reversed(best):
            if end - start > MAX_TOKENS_PER_CUE:
                break
            start_time = cuts[start].start_time
            elapsed = boundary.end_time - start_time
            if elapsed <= 0:
                continue
            sentence = " ".join(tokens[start:end])
            stop = sentence[-1] in ".!?…"
            loss = (
                1.0
                + 0.18 * (elapsed - 3) ** 2
                + max(0, 1.15 - elapsed) * 5
                + max(0, elapsed - 5.6) ** 2 * 4
                + max(0, len(sentence) - 33) ** 2 * 0.08
            )
            loss += sum(
                4 * min(cuts[inner].gap - 0.4, 3)
                for inner in range(start + 1, end)
                if inner in cuts and cuts[inner].gap > 0.55
            )
            loss += sum(4.3 for token in tokens[start : end - 1] if token[-1] in ".!?…")
            loss += max(0, len(sentence) - elapsed * 10) * 0.48
            if tokens[end - 1] in {
                "그", "제", "좀", "그리고", "뭔가", "진짜", "뭐", "아니면", "아픈", "근데", "이제", "되게", "제가",
            }:
                loss += 3
            if sentence.endswith(("니까", "고요", "는데", "하고", "어도", "해서", "으로", "려면", "지만")):
                loss -= 1.1
            if not stop and boundary.gap <= 0.5:
                loss += 0.8 if sentence.endswith(",") or boundary.gap > 0.22 else 2
            candidates.append((best[start][0] + loss, best[start][1] + [(start, end)]))
        if candidates:
            best[end] = min(candidates)
    if len(tokens) not in best:
        raise ValueError("Could not find a monotonic cue partition for the transcript.")
    return best[len(tokens)][1]


def _trim_cue_edges(
    cues: list[dict[str, Any]],
    silences: list[tuple[float, float]],
    final_end: float,
) -> None:
    for index, cue in enumerate(cues):
        start, end = cue["start"], cue["end"]
        for silence_start, silence_end in silences:
            if silence_start - 0.08 <= start < silence_end - 0.48 and end > silence_end + 0.15:
                start = round(silence_end - 0.12, 3)
            if silence_start + 0.55 < end <= silence_end + 0.03 and start < silence_start - 0.25:
                end = round(silence_start + 0.22, 3)
        next_start = cues[index + 1]["start"] if index + 1 < len(cues) else final_end
        cue["start"] = start
        cue["end"] = min(next_start, max(end, start + MIN_CUE_DURATION))


def _validate_output(cues: list[dict[str, Any]], source_text: str, final_end: float) -> None:
    if not cues:
        raise ValueError("Alignment produced no cues.")
    if " ".join(cue["text"] for cue in cues) != " ".join(source_text.strip().split()):
        raise ValueError("Alignment changed the supplied transcript text.")
    previous_end = -math.inf
    for index, cue in enumerate(cues):
        start, end = cue["start"], cue["end"]
        match = cue["match"]
        if not (math.isfinite(start) and math.isfinite(end) and start >= 0 and start < end):
            raise ValueError(f"Alignment cue {index} has unusable timing.")
        if round(start * 1000) >= round(end * 1000):
            raise ValueError(f"Alignment cue {index} has no duration at millisecond precision.")
        if end > final_end + 1e-6 or start < previous_end - 1e-6:
            raise ValueError(f"Alignment cue {index} is not monotonic.")
        if not isinstance(cue["text"], str) or not cue["text"].strip():
            raise ValueError(f"Alignment cue {index} has no transcript text.")
        if not isinstance(match, (int, float)) or not 0 <= match <= 1:
            raise ValueError(f"Alignment cue {index} has an invalid match fraction.")
        previous_end = end
