"""Atomic, versioned checkpoints for resumable pipeline stages."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, TypeGuard


CHECKPOINT_VERSION = 1


def fingerprint_data(value: Any) -> str:
    """Return a stable fingerprint for JSON-compatible stage inputs."""
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def fingerprint_file(path: str) -> str:
    """Return a content fingerprint without retaining the source audio."""
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _json_object_without_duplicates(pairs: List[tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint key: {key}")
        result[key] = value
    return result


def _is_stage_record(record: Any, status: str, payload: str) -> bool:
    return (
        isinstance(record, dict)
        and set(record) == {"status", "fingerprint", payload}
        and record["status"] == status
        and isinstance(record["fingerprint"], str)
        and bool(record["fingerprint"])
    )


def _is_complete_transcription(record: Any) -> bool:
    return (
        _is_stage_record(record, "complete", "segments")
        and isinstance(record["segments"], list)
        and bool(record["segments"])
        and all(_is_transcription_segment(segment) for segment in record["segments"])
    )


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is_transcription_segment(segment: Any) -> bool:
    return (
        isinstance(segment, dict)
        and isinstance(segment.get("text"), str)
        and _is_finite_number(segment.get("start"))
        and _is_finite_number(segment.get("end"))
        and segment["start"] <= segment["end"]
    )


def _has_complete_source_words(segments: List[Dict]) -> bool:
    """Require ordered word evidence covering every cached transcript segment."""
    previous_end = 0.0
    for segment in segments:
        words = segment.get("words")
        if not _matches_source_words(segment, words) or words[0]["start"] < previous_end:
            return False
        previous_end = words[-1]["end"]
    return True


def _is_accepted_chunk(record: Any) -> bool:
    return (
        _is_stage_record(record, "accepted", "translations")
        and isinstance(record["translations"], dict)
        and bool(record["translations"])
        and all(
            isinstance(translation_id, str)
            and isinstance(text, str)
            and bool(text.strip())
            for translation_id, text in record["translations"].items()
        )
    )


def _source_content_signature(value: str) -> str:
    return "".join(
        character
        for character in value
        if not character.isspace()
        and not unicodedata.category(character).startswith("P")
    )


def _is_source_sentence(sentence: Any) -> bool:
    if not _is_transcription_segment(sentence):
        return False
    words = sentence.get("source_words")
    indices = sentence.get("source_word_indices")
    return (
        _matches_source_words(sentence, words)
        and isinstance(indices, list)
        and len(indices) == len(words)
        and all(type(index) is int and index >= 0 for index in indices)
        and all(right == left + 1 for left, right in zip(indices, indices[1:]))
    )


def _matches_source_words(segment: Dict, words: Any) -> bool:
    """Check ordered word evidence against an already validated text and time span."""
    if not isinstance(words, list) or not words:
        return False
    previous_end = None
    for word in words:
        if (
            not isinstance(word, dict)
            or not isinstance(word.get("word"), str)
            or not word["word"].strip()
            or not _is_finite_number(word.get("start"))
            or not _is_finite_number(word.get("end"))
            or word["start"] > word["end"]
        ):
            return False
        if previous_end is not None and word["start"] < previous_end:
            return False
        previous_end = word["end"]
    if segment["start"] != words[0]["start"] or segment["end"] != words[-1]["end"]:
        return False
    expected = _source_content_signature("".join(word["word"] for word in words))
    return bool(expected) and _source_content_signature(segment["text"]) == expected


def _is_source_grouping(record: Any) -> bool:
    if not (
        _is_stage_record(record, "accepted", "sentences")
        and isinstance(record["sentences"], list)
        and bool(record["sentences"])
        and all(_is_source_sentence(sentence) for sentence in record["sentences"])
    ):
        return False
    next_index = 0
    for sentence in record["sentences"]:
        indices = sentence["source_word_indices"]
        if indices[0] != next_index:
            return False
        next_index = indices[-1] + 1
    return True


def _is_checkpoint_state(value: Any) -> bool:
    version = value.get("version") if isinstance(value, dict) else None
    if (
        not isinstance(value, dict)
        or isinstance(version, bool)
        or version != CHECKPOINT_VERSION
    ):
        return False
    if set(value) - {"version", "transcription", "source_grouping", "translation"}:
        return False

    transcription = value.get("transcription")
    if transcription is not None and not _is_complete_transcription(transcription):
        return False

    source_grouping = value.get("source_grouping")
    if source_grouping is not None and not _is_source_grouping(source_grouping):
        return False

    translation = value.get("translation")
    if translation is None:
        return True
    if (
        not isinstance(translation, dict)
        or set(translation) != {"fingerprint", "chunks"}
        or not isinstance(translation["fingerprint"], str)
        or not translation["fingerprint"]
        or not isinstance(translation["chunks"], dict)
        or not translation["chunks"]
    ):
        return False
    return all(
        isinstance(chunk_index, str) and _is_accepted_chunk(chunk)
        for chunk_index, chunk in translation["chunks"].items()
    )


class CheckpointStore:
    """Keep one current, validated checkpoint set for one video."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._state = self._load_state()

    def _load_state(self) -> Dict[str, Any]:
        try:
            with open(self.path, encoding="utf-8") as checkpoint:
                state = json.load(checkpoint, object_pairs_hook=_json_object_without_duplicates)
        except (OSError, ValueError):
            return {"version": CHECKPOINT_VERSION}
        return state if _is_checkpoint_state(state) else {"version": CHECKPOINT_VERSION}

    def _write_state(self, state: Dict[str, Any]) -> None:
        """Publish a replacement snapshot only after the atomic write succeeds."""
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=f".{os.path.basename(self.path)}.",
            suffix=".tmp",
            dir=directory,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as temporary_file:
                json.dump(
                    state,
                    temporary_file,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, self.path)
        finally:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)
        self._state = state

    def load_transcription(
        self, fingerprint: str, *, require_words: bool = False,
    ) -> Optional[List[Dict]]:
        record = self._state.get("transcription")
        if not _is_complete_transcription(record) or record["fingerprint"] != fingerprint:
            return None
        if require_words and not _has_complete_source_words(record["segments"]):
            return None
        return copy.deepcopy(record["segments"])

    def save_transcription(
        self, fingerprint: str, segments: List[Dict], *, require_words: bool = False,
    ) -> None:
        record = {
            "status": "complete",
            "fingerprint": fingerprint,
            "segments": copy.deepcopy(segments),
        }
        if not _is_complete_transcription(record):
            raise ValueError("only completed transcriptions can be checkpointed")
        if require_words and not _has_complete_source_words(record["segments"]):
            raise ValueError("complete ordered Source Words are required for this transcription")
        self._write_state({"version": CHECKPOINT_VERSION, "transcription": record})

    def load_source_sentences(self, fingerprint: str) -> Optional[List[Dict]]:
        """Load a matching, fully validated Source Sentence grouping."""
        record = self._state.get("source_grouping")
        if not _is_source_grouping(record) or record["fingerprint"] != fingerprint:
            return None
        return copy.deepcopy(record["sentences"])

    def save_source_sentences(self, fingerprint: str, sentences: List[Dict]) -> None:
        """Persist an accepted Source Sentence grouping atomically."""
        record = {
            "status": "accepted",
            "fingerprint": fingerprint,
            "sentences": copy.deepcopy(sentences),
        }
        if not _is_source_grouping(record):
            raise ValueError("only complete Source Sentence groupings can be checkpointed")
        state = self._state.copy()
        if state.get("source_grouping") != record:
            state.pop("translation", None)
        state["source_grouping"] = record
        self._write_state(state)

    def discard_stale_translation(self, fingerprint: str) -> None:
        """Drop translation chunks that cannot belong to this stage input."""
        translation = self._state.get("translation")
        if not isinstance(translation, dict) or translation.get("fingerprint") == fingerprint:
            return
        state = self._state.copy()
        del state["translation"]
        self._write_state(state)

    def load_accepted_translation_chunk(
        self,
        translation_fingerprint: str,
        chunk_index: int,
        chunk_fingerprint: str,
        expected_ids: Sequence[str],
    ) -> Optional[Dict[str, str]]:
        translation = self._state.get("translation")
        if (
            not isinstance(translation, dict)
            or translation.get("fingerprint") != translation_fingerprint
        ):
            return None
        chunk = translation.get("chunks", {}).get(str(chunk_index))
        if not _is_accepted_chunk(chunk) or chunk["fingerprint"] != chunk_fingerprint:
            return None
        expected_id_set = set(expected_ids)
        translations = chunk["translations"]
        if len(expected_id_set) != len(expected_ids) or set(translations) != expected_id_set:
            return None
        return translations.copy()

    def save_accepted_translation_chunk(
        self,
        translation_fingerprint: str,
        chunk_index: int,
        chunk_fingerprint: str,
        translations: Dict[str, str],
    ) -> None:
        record = {
            "status": "accepted",
            "fingerprint": chunk_fingerprint,
            "translations": copy.deepcopy(translations),
        }
        if not _is_accepted_chunk(record):
            raise ValueError("only Translation-Gate-accepted chunks can be checkpointed")

        existing = self._state.get("translation")
        chunks = {}
        if existing is not None and existing["fingerprint"] == translation_fingerprint:
            chunks = existing["chunks"].copy()
        chunks[str(chunk_index)] = record
        translation = {"fingerprint": translation_fingerprint, "chunks": chunks}
        self._write_state({**self._state, "translation": translation})
