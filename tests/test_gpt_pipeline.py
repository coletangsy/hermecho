import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hermecho import cli, pipeline, translation
from hermecho.subtitle_bundle import read_source_srt


class TestGptPipeline(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.output = Path(temp) / "clip"
        self.video = Path(temp) / "clip.mp4"
        self.video.write_bytes(b"video")
        self.audio = Path(temp) / "audio.mp3"
        self.audio.write_bytes(b"audio")
        self.config = cli.config_from_args(cli.parse_args([
            "clip.mp4", "--transcription-backend", "gpt-transcribe", "--stage-cooldown", "0",
            "--transcription-keyword", "one", "--transcription-keyword", "two",
            "--transcription-prompt", "context", "--input_dir", temp, "--output_dir", temp,
            "--transcribe-only",
        ]))
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="offline"))
        self.mock("validate_mlx_backend", None)
        self.extract = self.mock("extract_audio", str(self.audio))
        self.mock("detect_silences", [])
        self.local = self.mock("transcribe_audio", [{
            "start": 0, "end": 2, "text": "안녕하세요",
            "words": [{"word": "안녕하세요", "start": 0, "end": 2}],
        }])
        self.remote = self.mock("transcribe_gpt", "안녕하세요.")
        self.mock("_video_duration_seconds", 3)
        self.mock("is_portrait_video", False)
        self.mock("load_reference_material", "")
        self.mock("load_locked_terms", {})
        self.translate = self.mock("translate_segments", [{"text": "你好。", "start": 0, "end": 2}])

    def mock(self, name, result):
        return self.enterContext(patch.object(pipeline, name, return_value=result))

    def test_source_then_translation_preserves_timing_and_reuses_text(self):
        self.assertTrue(cli.process_video(self.config))
        self.remote.assert_called_once_with(str(self.audio), "ko", ("one", "two"), "context")
        self.assertEqual(self.local.call_args.kwargs["backend"], "mlx")
        self.translate.assert_not_called()
        original = read_source_srt(next(self.output.glob("*_transcript.srt")))
        self.assertEqual([c["text"] for c in original], ["안녕하세요."])
        self.config.transcribe_only = False
        self.config.save_source_transcript = self.config.srt_only = True
        self.assertTrue(cli.process_video(self.config))
        self.remote.assert_called_once()
        self.local.assert_called_once()
        self.assertEqual(read_source_srt(next(self.output.glob("*_transcript_source.srt"))), original)
        self.assertEqual(read_source_srt(next(self.output.glob("*_subtitles.srt"))),
                         [{**original[0], "text": "你好。"}])
        bundle = json.loads(next(self.output.glob("*_bundle.json")).read_text())
        self.assertEqual(bundle["source_cues"][0]["source_words"], [])
        self.assertEqual(bundle["source_language"], "ko")

    def test_paired_export_keeps_gpt_alignment_without_reports_or_checkpoints(self):
        self.config.transcribe_only = False
        self.config.paired_srt_only = True
        with patch.object(pipeline, "align_transcript", wraps=pipeline.align_transcript) as align:
            self.assertTrue(cli.process_video(self.config))
        align.assert_called_once()
        output = Path(self.config.output_dir)
        source, = output.glob("*_transcript_source.srt")
        translated, = output.glob("*_subtitles.srt")
        self.assertEqual(set(output.rglob("*")), {self.video, self.audio, source, translated})
        self.assertEqual(read_source_srt(source)[0]["text"], "안녕하세요.")
        self.assertEqual(read_source_srt(translated), [{**read_source_srt(source)[0], "text": "你好。"}])

    def test_auto_stays_local_even_with_key_and_hints(self):
        self.config.transcription_backend = "auto"
        self.assertTrue(cli.process_video(self.config))
        self.assertIn(self.local.call_args.kwargs["backend"], ("whisper", "mlx"))
        self.remote.assert_not_called()

    def test_translation_cache_tracks_aligned_content_and_translation_model(self):
        self.config.transcribe_only = False
        self.config.srt_only = True
        self.translate.side_effect = translation.translate_segments

        def response(chunk, *args, **kwargs):
            return {"translations": {item["_translation_id"]: "你好。" for item in chunk}}, None

        with patch.object(translation, "_translate_chunk", side_effect=response) as request:
            self.assertTrue(cli.process_video(self.config))
            self.assertTrue(cli.process_video(self.config))
            request.assert_called_once()
            self.config.translation_model = "another/model"
            self.assertTrue(cli.process_video(self.config))
            self.remote.assert_called_once()
            self.assertEqual(request.call_count, 2)
            self.config.transcription_prompt = "updated"
            self.remote.return_value = "안녕하세요!"
            self.assertTrue(cli.process_video(self.config))
            self.assertEqual(request.call_count, 3)
            self.assertEqual(self.remote.call_count, 2)

    def test_resume_after_alignment_failure_and_invalidation(self):
        with patch.object(pipeline, "align_transcript", side_effect=ValueError("no match")):
            self.assertFalse(cli.process_video(self.config))
        self.assertFalse(list(self.output.glob("*.srt")))
        self.assertTrue(cli.process_video(self.config))
        self.remote.assert_called_once()
        self.config.transcription_prompt = "updated"
        self.assertTrue(cli.process_video(self.config))
        self.config.transcription_keywords = ["new"]
        self.assertTrue(cli.process_video(self.config))
        self.assertEqual(self.remote.call_count, 3)
        self.local.assert_called_once()
        self.audio.write_bytes(b"changed")
        self.assertTrue(cli.process_video(self.config))
        self.config.force = True
        self.assertTrue(cli.process_video(self.config))
        self.assertEqual(self.local.call_count, 3)
        self.assertEqual(self.remote.call_count, 5)

    def test_preflight_and_invalid_words_prevent_upload(self):
        with patch.dict(os.environ, OPENAI_API_KEY=""):
            self.assertFalse(cli.process_video(self.config))
        with patch.object(pipeline, "validate_mlx_backend", return_value="unsupported"):
            self.assertFalse(cli.process_video(self.config))
        self.extract.assert_not_called()
        self.local.return_value[0]["words"] = []
        self.assertFalse(cli.process_video(self.config))
        self.remote.assert_not_called()

    def test_damaged_text_checkpoint_does_not_trigger_new_charge(self):
        self.assertTrue(cli.process_video(self.config))
        path = self.output / ".gpt-transcribe.json"
        data = json.loads(path.read_text())
        data["text"] = "corrupt"
        path.write_text(json.dumps(data))
        self.assertFalse(cli.process_video(self.config))
        path.write_text("{")
        self.assertFalse(cli.process_video(self.config))
        self.remote.assert_called_once()

    def test_damaged_checkpoint_blocks_even_after_prompt_change_until_forced(self):
        self.assertTrue(cli.process_video(self.config))
        path = self.output / ".gpt-transcribe.json"
        saved = json.loads(path.read_text())
        self.assertEqual(set(saved), {"fingerprint", "text", "digest"})
        damaged = {**saved, "digest": "invalid"}
        path.write_text(json.dumps(damaged))
        self.config.transcription_prompt = "new context"
        self.assertFalse(cli.process_video(self.config))
        self.remote.assert_called_once()
        self.assertEqual(json.loads(path.read_text()), damaged)
        self.config.force = True
        self.assertTrue(cli.process_video(self.config))
        self.assertEqual(self.remote.call_count, 2)
        self.assertNotEqual(json.loads(path.read_text())["fingerprint"], saved["fingerprint"])

    def test_only_scores_below_reported_threshold_are_weak(self):
        cues = [
            {"start": i, "end": i + 1, "text": "test", "match": score}
            for i, score in enumerate((0.649, 0.65, 0.651))
        ]
        with patch.object(pipeline, "align_transcript", return_value=cues):
            self.assertTrue(cli.process_video(self.config))
        report = json.loads(next(self.output.glob("*_alignment.json")).read_text())
        self.assertEqual(report["weak_below"], 0.65)
        self.assertEqual(report["cues"], cues)
        self.config.transcribe_only = False
        self.config.srt_only = True
        self.translate.return_value = cues
        with patch.object(pipeline, "align_transcript", return_value=cues):
            self.assertTrue(cli.process_video(self.config))
        bundle = json.loads(next(self.output.glob("*_bundle.json")).read_text())
        warnings = bundle["source_timing_diagnostics"]
        self.assertEqual([(w["code"], w["start"]) for w in warnings], [("weak_alignment", 0)])

    def test_provider_error_never_delivers_local_transcript(self):
        self.remote.side_effect = RuntimeError("request failed")
        self.assertFalse(cli.process_video(self.config))
        self.local.assert_called_once()
        self.assertFalse(list(self.output.glob("*.srt")))

    def test_source_srt_skips_both_transcribers(self):
        self.config.transcribe_only = False
        self.config.srt_only = True
        source = self.video.with_suffix(".srt")
        source.write_text("1\n00:00:00,000 --> 00:00:02,000\nHello\n")
        self.config.source_srt = str(source)
        with patch.dict(os.environ, OPENAI_API_KEY=""):
            self.assertTrue(cli.process_video(self.config))
        self.extract.assert_not_called()
        self.remote.assert_not_called()

    def test_weak_match_report_and_bundle(self):
        self.config.transcribe_only = False
        self.config.srt_only = True
        aligned = [{"start": 0, "end": 2, "text": "안녕하세요.", "match": 0.5}]
        with patch.object(pipeline, "align_transcript", return_value=aligned):
            self.assertTrue(cli.process_video(self.config))
        report = json.loads(next(self.output.glob("*_alignment.json")).read_text())
        self.assertEqual(report["cues"], aligned)
        bundle = json.loads(next(self.output.glob("*_bundle.json")).read_text())
        self.assertEqual(bundle["source_timing_diagnostics"][0]["code"], "weak_alignment")
