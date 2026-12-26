import importlib.util
import json
import os
import sys
import types
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from hermecho.checkpoints import CheckpointStore
from hermecho.transcription import (
    _normalise_mlx_result,
    _transcribe_with_mlx,
    resolve_transcription_backend,
    transcribe_audio,
    validate_mlx_backend,
)


class TestTranscribeAudio(unittest.TestCase):
    def setUp(self) -> None:
        self.mlx_core = MagicMock()
        self.mlx_core.set_cache_limit.return_value = 4 * 1024**3
        self.fake_mlx_package = types.SimpleNamespace(core=self.mlx_core)

    def test_mlx_validation_does_not_import_native_runtime(self) -> None:
        with patch("platform.system", return_value="Darwin"), \
            patch("platform.machine", return_value="arm64"), \
            patch("importlib.util.find_spec", return_value=object()), \
            patch("builtins.__import__", side_effect=AssertionError("unexpected import")):
            self.assertIsNone(validate_mlx_backend("large"))

    def test_auto_promotes_mlx_only_when_runtime_and_evidence_are_approved(self) -> None:
        with patch("hermecho.transcription.validate_mlx_backend", return_value=None), \
            patch("hermecho.transcription.evidence_allows_mlx", return_value=True):
            self.assertEqual(resolve_transcription_backend("auto", "large"), "mlx")

        with patch("hermecho.transcription.validate_mlx_backend", return_value="unsupported"), \
            patch("hermecho.transcription.evidence_allows_mlx", return_value=True):
            self.assertEqual(resolve_transcription_backend("auto", "large"), "whisper")

        with patch("hermecho.transcription.validate_mlx_backend", return_value=None), \
            patch("hermecho.transcription.evidence_allows_mlx", return_value=False):
            self.assertEqual(resolve_transcription_backend("auto", "large"), "whisper")

    def test_explicit_mlx_is_never_downgraded_by_auto_policy(self) -> None:
        with patch("hermecho.transcription.validate_mlx_backend", return_value="unsupported"), \
            patch("hermecho.transcription.evidence_allows_mlx", return_value=False):
            self.assertEqual(resolve_transcription_backend("mlx", "large"), "mlx")

    @patch("hermecho.transcription.os.path.exists", return_value=False)
    def test_missing_audio_path_returns_none(self, _mock_exists: MagicMock) -> None:
        out = transcribe_audio("/missing/audio.mp3", model="tiny", language="ko")

        self.assertIsNone(out)

    def test_auto_and_explicit_whisper_use_whisper_with_no_prompt_options(self) -> None:
        mock_whisper_model = MagicMock()
        segments = [{"start": 0.0, "end": 1.0, "text": "hello"}]
        mock_whisper_model.transcribe.return_value = {
            "segments": segments,
            "language": "ko",
        }

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            path = tmp.name
            tmp.write(b"fake")

        try:
            fake_whisper = types.SimpleNamespace(load_model=MagicMock(return_value=mock_whisper_model))
            with patch.dict(sys.modules, {"whisper": fake_whisper}), \
                patch("hermecho.transcription.evidence_allows_mlx", return_value=False):
                for backend in ("auto", "whisper"):
                    with self.subTest(backend=backend):
                        fake_whisper.load_model.reset_mock()
                        mock_whisper_model.transcribe.reset_mock()
                        out = transcribe_audio(
                            path,
                            model="base",
                            language=None,
                            temperature=0.2,
                            backend=backend,
                        )

                        self.assertEqual(out, segments)
                        fake_whisper.load_model.assert_called_once_with("base")
                        mock_whisper_model.transcribe.assert_called_once()
                        kwargs = mock_whisper_model.transcribe.call_args.kwargs
                        self.assertNotIn("initial_prompt", kwargs)
                        self.assertNotIn("carry_initial_prompt", kwargs)
                        self.assertIsNone(kwargs["language"])
                        self.assertEqual(kwargs["temperature"], 0.2)
                        self.assertTrue(kwargs["word_timestamps"])
                        self.assertFalse(kwargs["fp16"])
                        self.assertFalse(kwargs["condition_on_previous_text"])
                        self.assertEqual(kwargs["no_speech_threshold"], 0.85)
                        self.assertEqual(kwargs["compression_ratio_threshold"], 1.7)
        finally:
            os.unlink(path)

    def test_whisper_loads_large_v3_aliases_from_configured_directory(self) -> None:
        whisper = types.SimpleNamespace(load_model=MagicMock())
        whisper.load_model.return_value.transcribe.return_value = {"segments": []}

        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "large-v3.pt").touch()
            audio_path = model_dir / "audio.mp3"
            audio_path.touch()

            with patch.dict(sys.modules, {"whisper": whisper}), \
                patch.dict(os.environ, {"HERMECHO_WHISPER_LARGE_V3_DIR": directory}):
                for model in ("large", "large-v3", "base"):
                    with self.subTest(model=model):
                        whisper.load_model.reset_mock()
                        result = transcribe_audio(str(audio_path), model, None, backend="whisper")

                        self.assertEqual(result, [])
                        if model == "base":
                            whisper.load_model.assert_called_once_with(model)
                        else:
                            whisper.load_model.assert_called_once_with(model, download_root=directory)

    def test_whisper_reports_missing_configured_large_v3_before_loading(self) -> None:
        whisper = types.SimpleNamespace(load_model=MagicMock())

        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "audio.mp3"
            audio_path.touch()

            with patch.dict(sys.modules, {"whisper": whisper}), \
                patch.dict(os.environ, {"HERMECHO_WHISPER_LARGE_V3_DIR": directory}), \
                patch("builtins.print") as output:
                self.assertIsNone(transcribe_audio(str(audio_path), "large", None, backend="whisper"))

            whisper.load_model.assert_not_called()
            self.assertIn(str(Path(directory) / "large-v3.pt"), str(output.call_args))

    def test_mlx_large_models_use_large_v3_and_normalise_segments_and_words(self) -> None:
        mlx_result = {
            "language": "ko",
            "segments": [
                {
                    "id": 0,
                    "start": 0,
                    "end": 1,
                    "text": " 안녕",
                    "words": [
                        {
                            "word": " 안녕",
                            "start": 0,
                            "end": 1,
                            "probability": 0.99,
                        }
                    ],
                }
            ],
        }
        fake_mlx = types.SimpleNamespace(transcribe=MagicMock(return_value=mlx_result))
        fake_huggingface_hub = types.SimpleNamespace(
            try_to_load_from_cache=MagicMock(return_value=None)
        )

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            path = tmp.name
            tmp.write(b"fake")

        try:
            with patch("platform.system", return_value="Darwin"), \
                patch("platform.machine", return_value="arm64"), \
                patch("importlib.util.find_spec", return_value=object()), \
                patch.dict(
                    sys.modules,
                    {
                        "mlx": self.fake_mlx_package,
                        "mlx_whisper": fake_mlx,
                        "huggingface_hub": fake_huggingface_hub,
                    },
                ), \
                patch("builtins.print") as mock_print:
                for model in ("large", "large-v3"):
                    with self.subTest(model=model):
                        fake_mlx.transcribe.reset_mock()
                        self.mlx_core.reset_mock()
                        out = transcribe_audio(
                            path,
                            model=model,
                            language="ko",
                            temperature=0.2,
                            backend="mlx",
                        )

                        self.assertEqual(
                            out,
                            [
                                {
                                    "start": 0.0,
                                    "end": 1.0,
                                    "text": " 안녕",
                                    "words": [
                                        {
                                            "word": " 안녕",
                                            "start": 0.0,
                                            "end": 1.0,
                                        }
                                    ],
                                }
                            ],
                        )
                        self.assertEqual(self.mlx_core.mock_calls, [
                            call.set_cache_limit(512 * 1024**2),
                            call.set_cache_limit(4 * 1024**3),
                            call.clear_cache(),
                        ])
                        fake_mlx.transcribe.assert_called_once_with(
                            path,
                            path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
                            language="ko",
                            word_timestamps=True,
                            verbose=True,
                            temperature=0.2,
                            condition_on_previous_text=False,
                            no_speech_threshold=0.85,
                            compression_ratio_threshold=1.7,
                        )
        finally:
            os.unlink(path)

        self.assertIsInstance(out[0]["start"], float)
        self.assertIsInstance(out[0]["words"][0]["start"], float)
        mock_print.assert_any_call("MLX Whisper detected language: ko")

    def test_mlx_excludes_non_finite_values_before_checkpointing(self) -> None:
        _language, segments = _normalise_mlx_result(
            {
                "language": "ko",
                "segments": [
                    {
                        "start": 0,
                        "end": 1,
                        "text": "valid",
                        "avg_logprob": float("nan"),
                        "words": [
                            {
                                "word": "valid",
                                "start": 0,
                                "end": 1,
                                "probability": float("nan"),
                            }
                        ],
                    },
                    {
                        "start": float("nan"),
                        "end": 2,
                        "text": "invalid segment",
                        "words": [],
                    },
                    {
                        "start": 2,
                        "end": 3,
                        "text": "valid segment, invalid word",
                        "words": [
                            {
                                "word": "invalid word",
                                "start": float("nan"),
                                "end": 3,
                            }
                        ],
                    },
                ],
            }
        )

        self.assertEqual(
            segments,
            [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "valid",
                    "words": [{"word": "valid", "start": 0.0, "end": 1.0}],
                }
            ],
        )
        json.dumps(segments, allow_nan=False)

        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = str(Path(temporary_dir) / "checkpoint.json")
            store = CheckpointStore(checkpoint_path)
            store.save_transcription("mlx", segments)
            self.assertEqual(store.load_transcription("mlx"), segments)

    def test_mlx_skips_blank_segments_without_source_words(self) -> None:
        _language, segments = _normalise_mlx_result(
            {
                "language": "ko",
                "segments": [
                    {"start": 0, "end": 1, "text": "", "words": []},
                    {
                        "start": 1,
                        "end": 2,
                        "text": "안녕",
                        "words": [{"word": "안녕", "start": 1, "end": 2}],
                    },
                ],
            }
        )

        self.assertEqual([segment["text"] for segment in segments], ["안녕"])

    def test_mlx_uses_a_cached_snapshot_when_available(self) -> None:
        fake_mlx = types.SimpleNamespace(
            transcribe=MagicMock(return_value={"language": "ko", "segments": []})
        )
        with tempfile.TemporaryDirectory() as cache_dir, \
            tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            cache_path = Path(cache_dir)
            cached_config = cache_path / "config.json"
            cached_config.touch()
            (cache_path / "weights.safetensors").touch()
            fake_huggingface_hub = types.SimpleNamespace(
                try_to_load_from_cache=MagicMock(return_value=str(cached_config))
            )
            path = tmp.name
            tmp.write(b"fake")

            try:
                with patch("platform.system", return_value="Darwin"), \
                    patch("platform.machine", return_value="arm64"), \
                    patch("importlib.util.find_spec", return_value=object()), \
                    patch.dict(
                        sys.modules,
                        {
                            "mlx": self.fake_mlx_package,
                            "mlx_whisper": fake_mlx,
                            "huggingface_hub": fake_huggingface_hub,
                        },
                    ):
                    out = transcribe_audio(path, model="large", language="ko", backend="mlx")
            finally:
                os.unlink(path)

        self.assertEqual(out, [])
        fake_huggingface_hub.try_to_load_from_cache.assert_called_once_with(
            repo_id="mlx-community/whisper-large-v3-mlx",
            filename="config.json",
        )
        self.assertEqual(
            fake_mlx.transcribe.call_args.kwargs["path_or_hf_repo"],
            str(cache_path),
        )

    def test_mlx_uses_remote_repo_for_incomplete_cached_snapshot(self) -> None:
        fake_mlx = types.SimpleNamespace(
            transcribe=MagicMock(return_value={"language": "ko", "segments": []})
        )
        with tempfile.TemporaryDirectory() as cache_dir, \
            tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            cached_config = Path(cache_dir) / "config.json"
            cached_config.touch()
            fake_huggingface_hub = types.SimpleNamespace(
                try_to_load_from_cache=MagicMock(return_value=str(cached_config))
            )
            path = tmp.name
            tmp.write(b"fake")

            try:
                with patch("platform.system", return_value="Darwin"), \
                    patch("platform.machine", return_value="arm64"), \
                    patch("importlib.util.find_spec", return_value=object()), \
                    patch.dict(
                        sys.modules,
                        {
                            "mlx": self.fake_mlx_package,
                            "mlx_whisper": fake_mlx,
                            "huggingface_hub": fake_huggingface_hub,
                        },
                    ):
                    out = transcribe_audio(path, model="large", language="ko", backend="mlx")
            finally:
                os.unlink(path)

        self.assertEqual(out, [])
        self.assertEqual(
            fake_mlx.transcribe.call_args.kwargs["path_or_hf_repo"],
            "mlx-community/whisper-large-v3-mlx",
        )

    def test_mlx_requires_apple_silicon(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            path = tmp.name
            tmp.write(b"fake")

        try:
            with patch("platform.system", return_value="Darwin"), \
                patch("platform.machine", return_value="x86_64"), \
                patch("builtins.print") as mock_print:
                out = transcribe_audio(path, model="large", language="ko", backend="mlx")
        finally:
            os.unlink(path)

        self.assertIsNone(out)
        self.assertIn("requires Apple Silicon", str(mock_print.call_args_list))

    def test_mlx_missing_runtime_has_install_message(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            path = tmp.name
            tmp.write(b"fake")

        try:
            with patch("platform.system", return_value="Darwin"), \
                patch("platform.machine", return_value="arm64"), \
                patch("importlib.util.find_spec", return_value=None), \
                patch("builtins.print") as mock_print:
                out = transcribe_audio(path, model="large", language="ko", backend="mlx")
        finally:
            os.unlink(path)

        self.assertIsNone(out)
        self.assertIn('install -e ".[mlx]"', str(mock_print.call_args_list))

    def test_clipped_mlx_decode_preserves_disabled_cache_and_timing_options(self) -> None:
        self.mlx_core.set_cache_limit.return_value = 0
        decoder = MagicMock(return_value={"language": "ko", "segments": []})
        self.mlx_core.attach_mock(decoder, "decode")
        with patch("hermecho.transcription.validate_mlx_backend", return_value=None), \
                patch("hermecho.transcription._mlx_model_path", return_value="local-model"), \
                patch.dict(sys.modules, {
                    "mlx": self.fake_mlx_package,
                    "mlx_whisper": types.SimpleNamespace(transcribe=decoder),
                }):
            result = _transcribe_with_mlx("audio.mp3", "large", "ko", 0.2, clip_timestamps="408,432")

        self.assertEqual(result, [])
        self.assertEqual(self.mlx_core.mock_calls, [
            call.set_cache_limit(512 * 1024**2),
            call.set_cache_limit(0),
            call.decode(
                "audio.mp3", path_or_hf_repo="local-model", language="ko", temperature=0.2,
                word_timestamps=True, verbose=True, condition_on_previous_text=False,
                no_speech_threshold=0.85, compression_ratio_threshold=1.7, clip_timestamps="408,432",
            ),
            call.set_cache_limit(0),
            call.clear_cache(),
        ])

    def test_mlx_runtime_failure_does_not_fallback_to_whisper(self) -> None:
        self.mlx_core.set_cache_limit.return_value = 64 * 1024**2
        fake_mlx = types.SimpleNamespace(transcribe=MagicMock(side_effect=RuntimeError("failed")))
        fake_whisper = types.SimpleNamespace(load_model=MagicMock())

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            path = tmp.name
            tmp.write(b"fake")

        try:
            with patch("platform.system", return_value="Darwin"), \
                patch("platform.machine", return_value="arm64"), \
                patch("importlib.util.find_spec", return_value=object()), \
                patch.dict(sys.modules, {
                    "mlx": self.fake_mlx_package, "mlx_whisper": fake_mlx, "whisper": fake_whisper,
                }):
                out = transcribe_audio(path, model="large", language="ko", backend="mlx")
        finally:
            os.unlink(path)

        self.assertIsNone(out)
        fake_whisper.load_model.assert_not_called()
        self.assertEqual(self.mlx_core.mock_calls, [
            call.set_cache_limit(512 * 1024**2),
            call.set_cache_limit(64 * 1024**2),
            call.set_cache_limit(64 * 1024**2),
            call.clear_cache(),
        ])

    def test_empty_whisper_segments_returns_empty_list(self) -> None:
        mock_whisper_model = MagicMock()
        mock_whisper_model.transcribe.return_value = {
            "segments": [],
            "language": "ko",
        }

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            path = tmp.name
            tmp.write(b"fake")

        try:
            fake_whisper = types.SimpleNamespace(load_model=MagicMock(return_value=mock_whisper_model))
            with patch.dict(sys.modules, {"whisper": fake_whisper}):
                out = transcribe_audio(path, model="tiny", language="ko")
        finally:
            os.unlink(path)

        self.assertEqual(out, [])


if __name__ == "__main__":
    unittest.main()
