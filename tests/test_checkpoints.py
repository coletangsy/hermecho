import os
import tempfile
import unittest
from unittest.mock import patch

from hermecho.checkpoints import CheckpointStore


class TestCheckpointStore(unittest.TestCase):
    def test_checkpoint_records_are_isolated_from_saved_inputs_and_loaded_copies(self) -> None:
        word = {"word": "hello", "start": 0.0, "end": 1.0}
        segment = {"start": 0.0, "end": 1.0, "text": "hello", "words": [word]}
        sentence = {**segment, "source_words": [word], "source_word_indices": [0]}
        with tempfile.TemporaryDirectory() as root:
            store = CheckpointStore(os.path.join(root, "checkpoint.json"))
            store.save_transcription("audio", [segment])
            store.save_source_sentences("group", [sentence])
            store.save_accepted_translation_chunk("translation", 0, "chunk", {"0": "你好"})
            word["word"] = "changed"
            store.load_transcription("audio")[0]["words"].clear()
            store.load_source_sentences("group")[0]["source_words"].clear()
            store.load_accepted_translation_chunk("translation", 0, "chunk", ["0"]).clear()

            self.assertEqual(store.load_transcription("audio")[0]["words"][0]["word"], "hello")
            self.assertEqual(store.load_source_sentences("group")[0]["source_words"][0]["word"], "hello")
            self.assertEqual(
                store.load_accepted_translation_chunk("translation", 0, "chunk", ["0"]), {"0": "你好"}
            )

    def test_remote_transcription_requires_complete_ordered_words(self) -> None:
        valid = [{"start": 0.0, "end": 1.0, "text": "hello.",
                  "words": [{"word": "hello.", "start": 0.0, "end": 1.0}]}]
        invalid_cases = [
            [{"start": 0.0, "end": 1.0, "text": "missing"}],
            [{**valid[0], "text": "unmapped words"}],
            [valid[0], valid[0]],
            [{**valid[0], "words": [{"word": "hello.", "start": -1.0, "end": 1.0}]}],
        ]
        with tempfile.TemporaryDirectory() as root:
            store = CheckpointStore(os.path.join(root, "checkpoint.json"))
            store.save_transcription("remote", valid, require_words=True)
            self.assertEqual(store.load_transcription("remote", require_words=True), valid)
            for segments in invalid_cases:
                with self.subTest(segments=segments):
                    with self.assertRaises(ValueError):
                        store.save_transcription("remote", segments, require_words=True)
                    store.save_transcription("legacy", segments)
                    self.assertIsNone(store.load_transcription("legacy", require_words=True))

    def test_source_sentence_grouping_is_persisted_and_invalidates_translation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = os.path.join(temporary_dir, "checkpoint.json")
            first_sentence = {
                "start": 0.0,
                "end": 1.0,
                "text": "안녕하세요.",
                "source_words": [
                    {"word": "안녕", "start": 0.0, "end": 0.5},
                    {"word": "하세요.", "start": 0.5, "end": 1.0},
                ],
                "source_word_indices": [0, 1],
            }
            store = CheckpointStore(checkpoint_path)
            store.save_accepted_translation_chunk("translation", 0, "chunk", {"0": "你好。"})
            store.save_source_sentences("grouping", [first_sentence])

            self.assertEqual(store.load_source_sentences("grouping"), [first_sentence])
            self.assertIsNone(store.load_accepted_translation_chunk("translation", 0, "chunk", ["0"]))

            store.save_accepted_translation_chunk("translation", 0, "chunk", {"0": "你好。"})
            split_sentences = [
                {
                    "start": 0.0,
                    "end": 0.5,
                    "text": "안녕",
                    "source_words": [first_sentence["source_words"][0]],
                    "source_word_indices": [0],
                },
                {
                    "start": 0.5,
                    "end": 1.0,
                    "text": "하세요.",
                    "source_words": [first_sentence["source_words"][1]],
                    "source_word_indices": [1],
                },
            ]
            store.save_source_sentences("grouping", split_sentences)
            self.assertIsNone(store.load_accepted_translation_chunk("translation", 0, "chunk", ["0"]))

            resumed = CheckpointStore(checkpoint_path)
            self.assertEqual(resumed.load_source_sentences("grouping"), split_sentences)

    def test_invalid_source_sentence_grouping_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = os.path.join(temporary_dir, "checkpoint.json")
            with open(checkpoint_path, "w", encoding="utf-8") as checkpoint:
                checkpoint.write(
                    '{"version": 1, "source_grouping": {"status": "accepted", '
                    '"fingerprint": "grouping", "sentences": [{"start": 0.0, '
                    '"end": 1.0, "text": "bad", "source_words": [{'
                    '"word": "good", "start": 0.0, "end": 1.0}], '
                    '"source_word_indices": [0]}]}}'
                )

            store = CheckpointStore(checkpoint_path)

            self.assertIsNone(store.load_source_sentences("grouping"))

    def test_interrupted_atomic_replace_keeps_previous_completed_transcription(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = os.path.join(temporary_dir, "checkpoint.json")
            segments = [{"start": 0.0, "end": 1.0, "text": "first"}]
            store = CheckpointStore(checkpoint_path)
            store.save_transcription("first", segments)

            with patch(
                "hermecho.checkpoints.os.replace",
                side_effect=OSError("interrupted write"),
            ):
                with self.assertRaises(OSError):
                    store.save_transcription("second", [{"start": 1.0, "end": 2.0, "text": "second"}])

            resumed = CheckpointStore(checkpoint_path)
            self.assertEqual(resumed.load_transcription("first"), segments)
            self.assertIsNone(resumed.load_transcription("second"))

    def test_interrupted_chunk_write_preserves_memory_and_disk_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint.json")
            store = CheckpointStore(path)
            accepted = {"0": "你好"}
            store.save_accepted_translation_chunk("job", 0, "first", accepted)
            accepted["0"] = "modified after save"
            loaded = store.load_accepted_translation_chunk("job", 0, "first", ["0"])
            self.assertEqual(loaded, {"0": "你好"})
            loaded["0"] = "modified after load"

            with patch("hermecho.checkpoints.os.replace", side_effect=OSError("interrupted")):
                with self.assertRaises(OSError):
                    store.save_accepted_translation_chunk("job", 1, "second", {"1": "再見"})

            for snapshot in (store, CheckpointStore(path)):
                self.assertEqual(
                    snapshot.load_accepted_translation_chunk("job", 0, "first", ["0"]),
                    {"0": "你好"},
                )
                self.assertIsNone(snapshot.load_accepted_translation_chunk("job", 1, "second", ["1"]))

    def test_partial_or_version_incompatible_checkpoint_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = os.path.join(temporary_dir, "checkpoint.json")
            with open(checkpoint_path, "w", encoding="utf-8") as checkpoint:
                checkpoint.write('{"version":')

            store = CheckpointStore(checkpoint_path)
            self.assertIsNone(store.load_transcription("fingerprint"))

            with open(checkpoint_path, "w", encoding="utf-8") as checkpoint:
                checkpoint.write('{"version": 999}')

            store = CheckpointStore(checkpoint_path)
            self.assertIsNone(store.load_transcription("fingerprint"))

    def test_checkpoint_diagnostics_are_not_accepted_translation_work(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = os.path.join(temporary_dir, "checkpoint.json")
            with open(checkpoint_path, "w", encoding="utf-8") as checkpoint:
                checkpoint.write(
                    '{"version": 1, "transcription": {'
                    '"status": "complete", "fingerprint": "asr", '
                    '"segments": [{"start": 0.0, "end": 1.0, "text": "source"}]}, '
                    '"translation": {"fingerprint": "translation", "chunks": {'
                    '"0": {"status": "accepted", "fingerprint": "chunk", '
                    '"translations": {"0": "accepted"}, "diagnostics": ["rejected"]}}}}'
                )

            store = CheckpointStore(checkpoint_path)
            self.assertIsNone(
                store.load_accepted_translation_chunk(
                    "translation",
                    0,
                    "chunk",
                    ["0"],
                )
            )

    def test_translation_checkpoint_without_local_transcription_is_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = os.path.join(temporary_dir, "checkpoint.json")
            with open(checkpoint_path, "w", encoding="utf-8") as checkpoint:
                checkpoint.write(
                    '{"version": 1, "translation": {"fingerprint": "translation", '
                    '"chunks": {"0": {"status": "accepted", "fingerprint": "chunk", '
                    '"translations": {"0": "accepted"}}}}}'
                )

            store = CheckpointStore(checkpoint_path)

            self.assertEqual(
                store.load_accepted_translation_chunk(
                    "translation",
                    0,
                    "chunk",
                    ["0"],
                ),
                {"0": "accepted"},
            )


if __name__ == "__main__":
    unittest.main()
