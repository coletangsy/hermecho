import unittest
from unittest.mock import patch

from hermecho.gpt_alignment import (
    _Boundary,
    _boundary_candidates,
    align_transcript,
    validate_timing,
)


def _segments() -> list[dict]:
    return [
        {
            "text": "hello world.",
            "words": [
                {"word": " hello", "start": 0.0, "end": 1.0},
                {"word": " world.", "start": 1.0, "end": 2.0},
            ],
        },
        {
            "text": "bye now.",
            "words": [
                {"word": " bye", "start": 3.0, "end": 4.0},
                {"word": " now.", "start": 4.0, "end": 5.0},
            ],
        },
    ]


class TestGptAlignment(unittest.TestCase):
    def test_aligns_monotonically_without_inventing_text(self) -> None:
        cues = align_transcript("hello world. bye now.", _segments(), [])

        self.assertEqual(" ".join(cue["text"] for cue in cues), "hello world. bye now.")
        self.assertEqual([cue["match"] for cue in cues], [1.0, 1.0])
        self.assertTrue(all(set(cue) == {"start", "end", "text", "match"} for cue in cues))
        self.assertTrue(all(cue["start"] < cue["end"] for cue in cues))
        self.assertTrue(all(left["end"] <= right["start"] for left, right in zip(cues, cues[1:])))

    def test_validate_timing_rejects_missing_overlap_zero_span_and_unusable_stream(self) -> None:
        with self.assertRaisesRegex(ValueError, "without word timings"):
            validate_timing([{"text": "hello", "words": []}])

        overlapping = _segments()
        overlapping[1]["words"][0]["start"] = 1.5
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_timing(overlapping)

        zero_span = _segments()
        zero_span[0]["words"][0]["end"] = 0.0
        with self.assertRaisesRegex(ValueError, "zero-length"):
            validate_timing(zero_span)

        punctuation = [{"text": "...", "words": [{"word": "...", "start": 0.0, "end": 1.0}]}]
        with self.assertRaisesRegex(ValueError, "normalized word stream"):
            validate_timing(punctuation)

    def test_alignment_fails_when_there_are_no_exact_anchors(self) -> None:
        with self.assertRaisesRegex(ValueError, "no exact alignment anchors"):
            align_transcript(
                "zzzz",
                [{"text": "hello", "words": [{"word": " hello", "start": 0.0, "end": 1.0}]}],
                [],
            )

    def test_submillisecond_cue_cannot_be_exported(self) -> None:
        with self.assertRaisesRegex(ValueError, "millisecond"):
            align_transcript("hello", [{"words": [{"word": "hello", "start": 0, "end": 0.0001}]}], [])

    def test_silence_trims_leading_and_trailing_edges(self) -> None:
        cues = align_transcript("hello world. bye now.", _segments(), [(0, 0.8), (3.8, 5)])
        self.assertEqual(cues[0]["start"], 0.68)
        self.assertAlmostEqual(cues[-1]["end"], 4.15)

    def test_unmatched_punctuation_uses_nearest_anchors(self) -> None:
        tokens = ["one.", "filler,", "filler", "two."]
        spans = [
            {"chars": 3, "hits": 3, "first": 0, "last": 0},
            {"chars": 6, "hits": 0, "first": None, "last": None},
            {"chars": 6, "hits": 0, "first": None, "last": None},
            {"chars": 3, "hits": 3, "first": 1, "last": 1},
        ]
        words = [
            {"word": "one", "start": 0.0, "end": 1.0},
            {"word": "two", "start": 2.0, "end": 3.0},
        ]

        cuts = _boundary_candidates(tokens, spans, words)

        self.assertEqual(cuts[3], _Boundary(1.0, 2.0, 1.0))
        self.assertEqual(cuts[4], _Boundary(3.0, 3.0, 0.0))

    def test_alignment_limits_are_checked_before_large_work(self) -> None:
        with patch("hermecho.gpt_alignment.MAX_STREAM_CHARACTERS", 2):
            with self.assertRaisesRegex(ValueError, "normalized characters"):
                align_transcript("hello", _segments(), [])

        with patch("hermecho.gpt_alignment.MAX_TRANSCRIPT_TOKENS", 2):
            with self.assertRaisesRegex(ValueError, "tokens"):
                align_transcript("hello world bye", _segments(), [])


if __name__ == "__main__":
    unittest.main()
