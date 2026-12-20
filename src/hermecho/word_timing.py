"""Normalize, validate and join word timestamps without performing I/O."""
from __future__ import annotations

import math
from typing import Any, Callable, Optional

from .utils import source_content_signature

OVERLAP_SECONDS = 1.0
OVERLAP_TIMESTAMP_TOLERANCE = 0.25


def _normalise_words(response: dict[str, Any], duration: float) -> list[dict[str, Any]]:
    raw_words = response.get("words")
    if raw_words is None and isinstance(response.get("segments"), list):
        raw_words = []
        for segment in response["segments"]:
            if not isinstance(segment, dict) or not isinstance(segment.get("words"), list):
                raise ValueError("Response contains a segment without word-level timestamps")
            raw_words.extend(segment["words"])
    if not isinstance(raw_words, list) or not raw_words:
        raise ValueError("Response has no word-level timestamps")
    words = []
    previous_end = 0.0
    for index, raw in enumerate(raw_words):
        if not isinstance(raw, dict) or not isinstance(raw.get("word"), str) or not raw["word"].strip():
            raise ValueError("Response contains a malformed word")
        try:
            if isinstance(raw["start"], bool) or isinstance(raw["end"], bool):
                raise ValueError("Boolean timestamps are not numeric evidence")
            start, end = float(raw["start"]), float(raw["end"])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError("Response contains a word without numeric timestamps") from error
        if (not math.isfinite(start) or not math.isfinite(end) or start < 0
                or start > end or end > duration + 2 or start < previous_end):
            raise ValueError(
                "Response contains invalid or unordered word timestamps "
                f"at word {index}: start={start:g}, end={end:g}, "
                f"previous_end={previous_end:g}, duration={duration:g}"
            )
        words.append({"word": raw["word"], "start": start, "end": end})
        previous_end = end
    return words


def _offset_words(words: list[dict[str, Any]], offset: float) -> list[dict[str, Any]]:
    """Return word timings relative to the parent audio, leaving the evidence intact."""
    return [
        {"word": word["word"], "start": float(word["start"]) + offset, "end": float(word["end"]) + offset}
        for word in words
    ]


def _overlap_matches(first: dict, second: dict, *, anchor: bool = False) -> bool:
    if not (
        abs(first["start"] - second["start"]) <= OVERLAP_TIMESTAMP_TOLERANCE
        and abs(first["end"] - second["end"]) <= OVERLAP_TIMESTAMP_TOLERANCE
    ):
        return False
    # Punctuation alone can agree in an overlap but cannot anchor a repair.
    text = source_content_signature(first["word"])
    if anchor and not text:
        return False
    return text.casefold() == source_content_signature(second["word"]).casefold()


def _words_for_output(
    chunks: list[tuple[dict[str, float], dict[str, Any]]],
    duration: float,
    *,
    boundary_resolver: Callable[..., list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Reconcile shared word evidence before joining adjacent audio chunks."""
    kept: list[dict[str, Any]] = []
    previous_spec: Optional[dict[str, float]] = None
    for spec, record in chunks:
        absolute_words = _offset_words(record["words"], spec["start"])
        if previous_spec is not None:
            overlap_start = spec["start"]
            overlap_end = previous_spec["end"]

            def in_overlap(word: dict[str, Any]) -> bool:
                return (
                    word["end"] >= overlap_start
                    or math.isclose(word["end"], overlap_start, abs_tol=1e-9, rel_tol=0)
                ) and (
                    word["start"] <= overlap_end
                    or math.isclose(word["start"], overlap_end, abs_tol=1e-9, rel_tol=0)
                )

            left = [word for word in kept if in_overlap(word)]
            right = [word for word in absolute_words if in_overlap(word)]
            if len(left) != len(right) or any(
                not _overlap_matches(first, second)
                for first, second in zip(left, right)
            ):
                if boundary_resolver is not None:
                    kept = boundary_resolver(spec["core_start"], kept, absolute_words)
                    previous_spec = spec
                    continue
                raise RuntimeError(
                    f"OpenRouter overlapping transcripts disagree near {spec['core_start']:g}s; "
                    "cannot reconcile complete Source Word evidence."
                )
            # Keep the earlier chunk's exact evidence once, regardless of which
            # side of the core boundary either response assigned to that word.
            absolute_words = [word for word in absolute_words if not in_overlap(word)]
        kept.extend(absolute_words)
        previous_spec = spec

    _validate_absolute_words(kept, duration)
    return kept


def _splice_boundary_words(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    bridge: list[dict[str, Any]],
    boundary: float,
    *,
    backend_label: str = "OpenRouter",
) -> list[dict[str, Any]]:
    """Join at matching three-word/time anchors outside the disputed overlap.

    The middle comes from one new audio response. No conflicting words or
    timestamps are guessed, interpolated, or copied into that response.
    """
    def anchors(original, side):
        found = []
        for i in range(len(original) - 2):
            if side == "left" and original[i + 2]["end"] > boundary - OVERLAP_SECONDS:
                continue
            if side == "right" and original[i]["start"] < boundary + OVERLAP_SECONDS:
                continue
            for j in range(len(bridge) - 2):
                if all(_overlap_matches(original[i + k], bridge[j + k], anchor=True) for k in range(3)):
                    found.append((i, j))
        return found

    left_anchors, right_anchors = anchors(left, "left"), anchors(right, "right")
    if not left_anchors or not right_anchors:
        raise RuntimeError(
            f"{backend_label} boundary near {boundary:g}s has no matching word/time anchors."
        )
    for li, lb in reversed(left_anchors):
        for ri, rb in right_anchors:
            if (sum(i == li or j == lb for i, j in left_anchors) != 1
                    or sum(i == ri or j == rb for i, j in right_anchors) != 1):
                raise RuntimeError(f"{backend_label} boundary near {boundary:g}s has ambiguous anchors.")
            if lb + 3 > rb:
                continue
            joined = left[:li + 3] + bridge[lb + 3:rb] + right[ri:]
            # Timestamp drift at an otherwise matching anchor must never
            # create a positive overlap between old and newly acquired words.
            if all(a["end"] <= b["start"] for a, b in zip(joined, joined[1:])):
                return joined
    raise RuntimeError(
        f"{backend_label} boundary near {boundary:g}s has overlapping word evidence "
        "at every matching anchor."
    )


def _segments_from_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not words:
        return []
    return [
        {
            "start": words[0]["start"],
            "end": words[-1]["end"],
            "text": " ".join(word["word"].strip() for word in words),
            "words": words,
        }
    ]


def _validate_absolute_words(words: list[dict[str, Any]], duration: float) -> None:
    if not words:
        return
    try:
        normalised = _normalise_words({"words": words}, duration)
    except (TypeError, ValueError, KeyError, OverflowError) as error:
        raise RuntimeError(f"OpenRouter transcription has invalid absolute word timing: {error}") from error
    if normalised != words or any(word["end"] > duration for word in words):
        raise RuntimeError("OpenRouter transcription has invalid absolute word timing.")
