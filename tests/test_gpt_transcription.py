"""Offline tests for direct GPT transcription and FFmpeg silence detection."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from hermecho.gpt_transcription import (
    MAX_AUDIO_BYTES,
    SILENCE_FILTER,
    detect_silences,
    transcribe_gpt,
)


class TestGptTranscription(unittest.TestCase):
    def _audio_file(self, directory: str, name: str = "sample.wav") -> Path:
        path = Path(directory) / name
        path.write_bytes(b"synthetic audio")
        return path

    def test_transcription_uses_direct_endpoint_hints_and_returns_text(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200,
                json={"text": "안녕하세요.", "usage": {"seconds": 1.2}},
                request=request,
            )

        transport = httpx.MockTransport(handler)

        def send(client, request, *, stream=False, auth=None, follow_redirects=None):
            del client, stream, auth, follow_redirects
            return transport.handle_request(request)

        with tempfile.TemporaryDirectory() as temporary_dir, patch.dict(
            os.environ, {"OPENAI_API_KEY": "synthetic-openai-key"}, clear=True
        ), patch.object(httpx.Client, "send", new=send):
            audio_path = self._audio_file(temporary_dir)
            text = transcribe_gpt(
                str(audio_path),
                "ko",
                ("tripleS", "김유연"),
                "A tripleS member speaks to WAV fans.",
            )

        self.assertEqual(text, "안녕하세요.")
        self.assertEqual(len(requests), 1)
        request = requests[0]
        self.assertEqual(str(request.url), "https://api.openai.com/v1/audio/transcriptions")
        self.assertEqual(request.headers["authorization"], "Bearer synthetic-openai-key")
        body = request.content
        self.assertIn(b'name="model"', body)
        self.assertIn(b"gpt-transcribe", body)
        self.assertIn(b'name="languages[]"', body)
        self.assertIn(b"ko", body)
        self.assertIn(b'name="keywords[]"', body)
        self.assertIn("김유연".encode(), body)
        self.assertIn(b'name="prompt"', body)
        self.assertIn(b"tripleS member", body)

    def test_missing_key_fails_before_upload(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir, patch.dict(
            os.environ, {}, clear=True
        ):
            audio_path = self._audio_file(temporary_dir)
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                transcribe_gpt(str(audio_path), None, (), None)

    def test_upload_size_cap_is_checked_before_client_creation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            audio_path = Path(temporary_dir) / "large.wav"
            with audio_path.open("wb") as audio_file:
                audio_file.truncate(MAX_AUDIO_BYTES + 1)
            with patch(
                "hermecho.gpt_transcription._openai_client"
            ) as make_client:
                with self.assertRaisesRegex(RuntimeError, "25 MB"):
                    transcribe_gpt(str(audio_path), None, (), None)
            make_client.assert_not_called()

    def test_provider_failure_is_sanitized_and_not_retried(self) -> None:
        calls = 0

        def fail_send(_client, request, *, stream=False, auth=None, follow_redirects=None):
            nonlocal calls
            del stream, auth, follow_redirects
            calls += 1
            raise httpx.ConnectError(
                "sensitive response containing synthetic-openai-key",
                request=request,
            )

        with tempfile.TemporaryDirectory() as temporary_dir, patch.dict(
            os.environ, {"OPENAI_API_KEY": "synthetic-openai-key"}, clear=True
        ), patch.object(httpx.Client, "send", new=fail_send):
            audio_path = self._audio_file(temporary_dir)
            with self.assertRaises(RuntimeError) as raised:
                transcribe_gpt(str(audio_path), "ko", (), None)

        self.assertEqual(calls, 1)
        self.assertIn("OpenAI transcription request failed", str(raised.exception))
        self.assertNotIn("sensitive response", str(raised.exception))
        self.assertNotIn("synthetic-openai-key", str(raised.exception))

    def test_sdk_client_is_closed_after_transcription(self) -> None:
        client = unittest.mock.Mock()
        client.audio.transcriptions.create.return_value = {"text": "ok"}
        with tempfile.TemporaryDirectory() as temporary_dir, patch(
            "hermecho.gpt_transcription._openai_client", return_value=client
        ):
            audio_path = self._audio_file(temporary_dir)
            self.assertEqual(transcribe_gpt(str(audio_path), None, (), None), "ok")
        client.close.assert_called_once_with()

    def test_hints_are_trimmed_without_arbitrary_character_restrictions(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={"text": "ok"}, request=request)

        transport = httpx.MockTransport(handler)

        def send(client, request, *, stream=False, auth=None, follow_redirects=None):
            del client, stream, auth, follow_redirects
            return transport.handle_request(request)

        with tempfile.TemporaryDirectory() as temporary_dir, patch.dict(
            os.environ, {"OPENAI_API_KEY": "synthetic-openai-key"}, clear=True
        ), patch.object(httpx.Client, "send", new=send):
            audio_path = self._audio_file(temporary_dir)
            self.assertEqual(
                transcribe_gpt(
                    str(audio_path),
                    " ko ",
                    (" bad\nkeyword ",),
                    " <context> ",
                ),
                "ok",
            )
        self.assertEqual(len(requests), 1)
        body = requests[0].content
        self.assertIn(b"bad\nkeyword", body)
        self.assertIn(b"<context>", body)

    def test_empty_or_whitespace_response_is_rejected(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"text": " \n\t "}, request=request)

        transport = httpx.MockTransport(handler)

        def send(client, request, *, stream=False, auth=None, follow_redirects=None):
            del client, stream, auth, follow_redirects
            return transport.handle_request(request)

        with tempfile.TemporaryDirectory() as temporary_dir, patch.dict(
            os.environ, {"OPENAI_API_KEY": "synthetic-openai-key"}, clear=True
        ), patch.object(httpx.Client, "send", new=send):
            audio_path = self._audio_file(temporary_dir)
            with self.assertRaisesRegex(RuntimeError, "non-empty text"):
                transcribe_gpt(str(audio_path), None, (), None)


class TestSilenceDetection(unittest.TestCase):
    def _audio_file(self, directory: str) -> Path:
        path = Path(directory) / "sample.wav"
        path.write_bytes(b"synthetic audio")
        return path

    def test_parses_complete_silence_intervals_from_ffmpeg_stderr(self) -> None:
        stderr = """
[silencedetect @ 0x1] silence_start: 0
[silencedetect @ 0x1] silence_end: 0.85 | silence_duration: 0.85
[silencedetect @ 0x1] silence_start: 2.4
[silencedetect @ 0x1] silence_end: 3.0 | silence_duration: 0.6
"""
        completed = unittest.mock.Mock(returncode=0, stdout="", stderr=stderr)
        with tempfile.TemporaryDirectory() as temporary_dir, patch(
            "hermecho.gpt_transcription.subprocess.run", return_value=completed
        ) as run:
            intervals = detect_silences(str(self._audio_file(temporary_dir)))

        self.assertEqual(intervals, [(0.0, 0.85), (2.4, 3.0)])
        command = run.call_args.args[0]
        self.assertIn("-vn", command)
        self.assertIn("-af", command)
        self.assertEqual(command[command.index("-af") + 1], SILENCE_FILTER)
        self.assertFalse(run.call_args.kwargs["check"])

    def test_ignores_unclosed_or_invalid_silence_events(self) -> None:
        completed = unittest.mock.Mock(
            returncode=0,
            stdout="",
            stderr=(
                "silence_start: 4.0\n"
                "silence_end: 3.5\n"
                "silence_start: 5.0\n"
            ),
        )
        with tempfile.TemporaryDirectory() as temporary_dir, patch(
            "hermecho.gpt_transcription.subprocess.run", return_value=completed
        ):
            self.assertEqual(
                detect_silences(str(self._audio_file(temporary_dir))), []
            )

    def test_nonzero_ffmpeg_exit_is_sanitized(self) -> None:
        completed = unittest.mock.Mock(returncode=1, stdout="", stderr="private details")
        with tempfile.TemporaryDirectory() as temporary_dir, patch(
            "hermecho.gpt_transcription.subprocess.run", return_value=completed
        ):
            with self.assertRaisesRegex(RuntimeError, "FFmpeg silence detection failed"):
                detect_silences(str(self._audio_file(temporary_dir)))


if __name__ == "__main__":
    unittest.main()
