import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from hermecho.subtitles import PORTRAIT_DELIVERY_PROFILE
from hermecho.translation import (
    _translate_chunk,
    align_translation_sentence,
    fit_repair_translation_sentence,
    review_source_sentence_boundaries,
    translate_segments,
)
from hermecho.utils import load_locked_terms


class TestTranslation(unittest.TestCase):
    def test_locked_terms_mapping_is_machine_readable(self) -> None:
        locked_terms = load_locked_terms("references/locked_terms.json")

        self.assertEqual(locked_terms["트리플에스"], "tripleS")

    def test_contextual_names_do_not_force_partial_matches_through_the_gate(self) -> None:
        source = ["린이랑", "설린이", "혜린이", "눌린", "걸린", "유연해"]
        expected = ["和 Lynn", "Sullin", "HyeRin", "被壓住的", "掛著的", "很靈活"]
        response = {"translations": {str(i): text for i, text in enumerate(expected)}}
        with patch(
            "hermecho.translation._request_json_translation", return_value=(response, None)
        ) as request, patch("hermecho.translation.time.sleep"):
            result = translate_segments(
                [{"start": i, "end": i + 1, "text": text} for i, text in enumerate(source)],
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material="린 may refer to Lynn when addressing a person.",
                locked_terms=load_locked_terms("references/locked_terms.json"),
            )

        request.assert_called_once()
        self.assertEqual([segment["text"] for segment in result], expected)

    def test_name_variants_use_context_without_a_global_replacement(self) -> None:
        reference = "설린 is Sullin. 설리 can refer to Sulli in a different discussion."
        source = ["설린이 왔어요.", "설리가 웃어요.", "이제 f(x) 설리 얘기예요."]
        with patch("hermecho.translation._request_json_translation") as request:
            _translate_chunk(
                [{"text": text} for text in source], "zh-Hant", "test-model", reference, {},
                load_locked_terms("references/locked_terms.json"),
            )

        prompt = request.call_args.args[0]
        self.assertIn("across transcription variants", prompt)
        self.assertIn("when the subject changes", prompt)
        self.assertIn(reference, prompt)
        self.assertNotIn('"설리":', prompt)
        self.assertIn(json.dumps({"segments": dict(enumerate(source))}, ensure_ascii=False), prompt)

    def test_locked_terms_normalize_whitespace_before_enforcement(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            encoding="utf-8",
            delete=False,
        ) as tmp:
            locked_terms_path = tmp.name
            tmp.write('{" 트리플에스 ": " tripleS "}')

        try:
            locked_terms = load_locked_terms(locked_terms_path)
        finally:
            os.unlink(locked_terms_path)

        self.assertEqual(locked_terms, {"트리플에스": "tripleS"})
        with patch(
            "hermecho.translation._translate_chunk",
            return_value=({"translations": {"0": "錯誤名稱"}}, None),
        ) as translate_chunk, patch("hermecho.translation.time.sleep"):
            translated = translate_segments(
                [{"start": 0.0, "end": 1.0, "text": "트리플에스"}],
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
                locked_terms=locked_terms,
            )

        self.assertIsNone(translated)
        self.assertEqual(translate_chunk.call_count, 3)

    def test_locked_terms_reject_duplicate_trimmed_and_invalid_mappings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            mappings = {
                "duplicate": '{"term": "first", "term": "second"}',
                "trim_collision": '{" term ": "first", "term": "second"}',
                "invalid_schema": '{"term": 1}',
            }
            for label, content in mappings.items():
                with self.subTest(mapping=label):
                    locked_terms_path = os.path.join(temporary_dir, f"{label}.json")
                    with open(locked_terms_path, "w", encoding="utf-8") as locked_terms_file:
                        locked_terms_file.write(content)
                    with patch("builtins.print") as mock_print:
                        locked_terms = load_locked_terms(locked_terms_path)

                    self.assertIsNone(locked_terms)
                    messages = [
                        str(call.args[0])
                        for call in mock_print.call_args_list
                        if call.args
                    ]
                    self.assertTrue(
                        any(
                            "--locked-terms-file" in message
                            and locked_terms_path in message
                            for message in messages
                        )
                    )

    def test_missing_locked_terms_path_names_the_option(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            locked_terms_path = os.path.join(temporary_dir, "missing.json")
            with patch("builtins.print") as mock_print:
                locked_terms = load_locked_terms(locked_terms_path)

        self.assertIsNone(locked_terms)
        mock_print.assert_any_call(
            f"Error: --locked-terms-file not found at {locked_terms_path}"
        )

    def test_missing_openrouter_api_key_fails_cleanly(self) -> None:
        with patch.dict(os.environ, {}, clear=True), patch("builtins.print") as mock_print:
            translated, usage = _translate_chunk(
                [{"start": 0.0, "end": 1.0, "text": "hello"}],
                target_language="Traditional Chinese (Taiwan)",
                translation_model="deepseek/deepseek-v4.1-flash",
                reference_material=None,
                context={},
            )

        self.assertIsNone(translated)
        self.assertEqual(
            usage,
            {"_configuration_error": "OPENROUTER_API_KEY is not set."},
        )
        mock_print.assert_any_call("Error: OPENROUTER_API_KEY is not set.")

    def test_translate_chunk_calls_openrouter_chat_completions(self) -> None:
        response = MagicMock()
        response.choices = [
            types.SimpleNamespace(
                message=types.SimpleNamespace(
                    content=json.dumps({"translations": {"0": "你好"}})
                )
            )
        ]
        response.usage = types.SimpleNamespace(
            prompt_tokens=11,
            completion_tokens=7,
            total_tokens=18,
        )

        client = MagicMock()
        client.chat.completions.create.return_value = response
        openai_module = types.SimpleNamespace(OpenAI=MagicMock(return_value=client))

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}, clear=True), \
            patch.dict(sys.modules, {"openai": openai_module}):
            translated, usage = _translate_chunk(
                [{"start": 0.0, "end": 1.0, "text": "hello"}],
                target_language="Traditional Chinese (Taiwan)",
                translation_model="deepseek/deepseek-v4.1-flash",
                reference_material=None,
                context={},
            )

        self.assertEqual(translated, {"translations": {"0": "你好"}})
        self.assertEqual(
            usage,
            {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        )
        openai_module.OpenAI.assert_called_once_with(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
        )
        client.chat.completions.create.assert_called_once()
        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "deepseek/deepseek-v4.1-flash")
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(kwargs["messages"][0]["role"], "user")
        self.assertIn("hello", kwargs["messages"][0]["content"])
        self.assertEqual(
            kwargs["extra_body"]["provider"],
            {
                "order": ["alibaba", "atlas-cloud/fp8"],
                "allow_fallbacks": True,
                "require_parameters": True,
            },
        )

    def test_openai_prefix_selects_endpoint_and_credentials_without_router_options(self) -> None:
        env = {
            "OPENAI_API_KEY": "direct-test",
            "OPENROUTER_API_KEY": "router-test",
            "OPENAI_BASE_URL": "https://unused.invalid",
        }
        for selector, key, endpoint, model in (
            ("openai:gpt-4.1-mini", "direct-test", "https://api.openai.com/v1", "gpt-4.1-mini"),
            ("openai/gpt-4.1-mini", "router-test", "https://openrouter.ai/api/v1", "openai/gpt-4.1-mini"),
        ):
            with self.subTest(selector=selector), patch.dict(os.environ, env, clear=True):
                sdk = MagicMock()
                create = sdk.OpenAI.return_value.chat.completions.create
                response = create.return_value
                response.usage = None
                response.choices = [MagicMock()]
                response.choices[0].message.content = '{"translations":{"0":"你好"}}'
                with patch.dict(sys.modules, {"openai": sdk}):
                    result, _ = _translate_chunk([{"text": "안녕"}], "zh-TW", selector, None, {})
                self.assertEqual(result, {"translations": {"0": "你好"}})
                sdk.OpenAI.assert_called_once_with(api_key=key, base_url=endpoint)
                kwargs = create.call_args.kwargs
                self.assertEqual(kwargs["model"], model)
                self.assertEqual(kwargs["response_format"], {"type": "json_object"})
                self.assertEqual("extra_body" in kwargs, key == "router-test")
                self.assertEqual("temperature" in kwargs, key == "router-test")

    def test_direct_translation_rejects_missing_key_or_model_without_fallback(self) -> None:
        for model, error in (("openai:gpt-4.1-mini", "OPENAI_API_KEY"), ("openai: ", "model ID")):
            with self.subTest(model=model), patch.dict(
                os.environ, {"OPENROUTER_API_KEY": "router-test", "OPENAI_API_KEY": " "}, clear=True
            ), patch.dict(sys.modules, {"openai": MagicMock()}):
                result, usage = _translate_chunk([{"text": "안녕"}], "zh-TW", model, None, {})
                self.assertIsNone(result)
                self.assertIn(error, usage["_configuration_error"])
                sys.modules["openai"].OpenAI.assert_not_called()

    def test_translate_segments_emits_structured_chunk_progress(self) -> None:
        segments = [
            {"start": float(i), "end": float(i + 1), "text": f"line {i}"}
            for i in range(201)
        ]

        def fake_translate_chunk(chunk, *_args, **_kwargs):
            return {
                "translations": {
                    segment["_translation_id"]: f"translated {i}"
                    for i, segment in enumerate(chunk)
                }
            }, None

        with patch("hermecho.translation.TOKEN_THRESHOLD", 1), \
            patch("hermecho.translation._translate_chunk", side_effect=fake_translate_chunk), \
            patch("builtins.print") as mock_print:
            translated = translate_segments(
                segments,
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
            )

        self.assertEqual(len(translated or []), 201)
        progress_lines = [
            call.args[0]
            for call in mock_print.call_args_list
            if call.args and call.args[0].startswith("HERMECHO_PROGRESS ")
        ]
        events = [
            json.loads(line.removeprefix("HERMECHO_PROGRESS "))
            for line in progress_lines
        ]

        self.assertIn(
            {
                "stage": "translation_strategy",
                "status": "running",
                "message": "Using sliding window translation",
                "total": 2,
            },
            events,
        )
        self.assertIn(
            {
                "stage": "translation",
                "status": "running",
                "message": "Translating chunk 2/2",
                "current": 2,
                "total": 2,
            },
            events,
        )

    def test_translate_segments_retry_keeps_original_chunk_source_context(self) -> None:
        segments = [
            {"start": float(i), "end": float(i + 1), "text": f"line {i}"}
            for i in range(3)
        ]
        client = MagicMock()
        client.chat.completions.create.side_effect = [
            types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content=json.dumps({"translations": {"0": "甲", "2": "丙"}})
                        )
                    )
                ],
                usage=None,
            ),
            types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content=json.dumps({"translations": {"1": "乙"}})
                        )
                    )
                ],
                usage=None,
            ),
        ]
        openai_module = types.SimpleNamespace(OpenAI=MagicMock(return_value=client))

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}, clear=True), \
            patch.dict(sys.modules, {"openai": openai_module}), \
            patch("hermecho.translation.time.sleep"):
            translated = translate_segments(
                segments,
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
            )

        self.assertEqual([segment["text"] for segment in translated], ["甲", "乙", "丙"])
        self.assertEqual(client.chat.completions.create.call_count, 2)
        retry_prompt = client.chat.completions.create.call_args_list[1].kwargs[
            "messages"
        ][0]["content"]
        chunk_context = (
            "Original Chunk Context (for context, do not translate or include in output):\n"
            "---\n0: line 0\n1: line 1\n2: line 2\n---"
        )
        self.assertIn(chunk_context, retry_prompt)
        self.assertLess(
            retry_prompt.index(chunk_context),
            retry_prompt.index("Main Text to Translate (JSON Object):"),
        )
        self.assertIn('{"segments": {"1": "line 1"}}', retry_prompt)

    def test_translate_segments_retry_context_keeps_non_contiguous_accepted_source(self) -> None:
        segments = [
            {"start": float(i), "end": float(i + 1), "text": f"line {i}"}
            for i in range(3)
        ]
        client = MagicMock()
        client.chat.completions.create.side_effect = [
            types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content=json.dumps({"translations": {"1": "乙"}})
                        )
                    )
                ],
                usage=None,
            ),
            types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content=json.dumps(
                                {"translations": {"0": "甲", "2": "丙"}}
                            )
                        )
                    )
                ],
                usage=None,
            ),
        ]
        openai_module = types.SimpleNamespace(OpenAI=MagicMock(return_value=client))

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}, clear=True), \
            patch.dict(sys.modules, {"openai": openai_module}), \
            patch("hermecho.translation.time.sleep"):
            translated = translate_segments(
                segments,
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
            )

        self.assertEqual([segment["text"] for segment in translated], ["甲", "乙", "丙"])
        retry_prompt = client.chat.completions.create.call_args_list[1].kwargs[
            "messages"
        ][0]["content"]
        context_start = retry_prompt.index(
            "Original Chunk Context (for context, do not translate or include in output):"
        )
        first_source = retry_prompt.index("0: line 0", context_start)
        accepted_source = retry_prompt.index("1: line 1", context_start)
        last_source = retry_prompt.index("2: line 2", context_start)
        self.assertLess(first_source, accepted_source)
        self.assertLess(accepted_source, last_source)
        self.assertLess(
            context_start,
            retry_prompt.index("Main Text to Translate (JSON Object):"),
        )
        self.assertIn(
            '{"segments": {"0": "line 0", "2": "line 2"}}',
            retry_prompt,
        )

    def test_translate_segments_rejects_duplicate_translation_ids(self) -> None:
        response = MagicMock()
        response.choices = [
            types.SimpleNamespace(
                message=types.SimpleNamespace(
                    content='{"translations": {"0": "甲", "0": "乙"}}'
                )
            )
        ]
        response.usage = None
        client = MagicMock()
        client.chat.completions.create.return_value = response
        openai_module = types.SimpleNamespace(OpenAI=MagicMock(return_value=client))

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}, clear=True), \
            patch.dict(sys.modules, {"openai": openai_module}), \
            patch("hermecho.translation.time.sleep"), \
            patch("builtins.print") as mock_print:
            translated = translate_segments(
                [{"start": 0.0, "end": 1.0, "text": "hello"}],
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
            )

        self.assertIsNone(translated)
        self.assertEqual(client.chat.completions.create.call_count, 3)
        messages = [str(call.args[0]) for call in mock_print.call_args_list if call.args]
        self.assertTrue(any("duplicate_id(0)" in message for message in messages))

    def test_translate_segments_retries_extra_ids(self) -> None:
        segments = [
            {"start": 0.0, "end": 1.0, "text": "first"},
            {"start": 1.0, "end": 2.0, "text": "second"},
        ]

        with patch(
            "hermecho.translation._translate_chunk",
            side_effect=[
                ({"translations": {"0": "甲", "1": "乙", "9": "extra"}}, None),
                ({"translations": {"0": "甲", "1": "乙"}}, None),
            ],
        ) as translate_chunk, patch("hermecho.translation.time.sleep"):
            translated = translate_segments(
                segments,
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
            )

        self.assertEqual([segment["text"] for segment in translated], ["甲", "乙"])
        self.assertEqual(translate_chunk.call_count, 2)
        self.assertEqual(
            [segment["_translation_id"] for segment in translate_chunk.call_args_list[1].args[0]],
            ["0", "1"],
        )

    def test_translate_segments_retries_malformed_and_empty_ids(self) -> None:
        segments = [
            {"start": 0.0, "end": 1.0, "text": "first"},
            {"start": 1.0, "end": 2.0, "text": "second"},
        ]

        with patch(
            "hermecho.translation._translate_chunk",
            side_effect=[
                ({"translations": {"0": 3, "1": "  "}}, None),
                ({"translations": {"0": "甲", "1": "乙"}}, None),
            ],
        ) as translate_chunk, patch("hermecho.translation.time.sleep"):
            translated = translate_segments(
                segments,
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
            )

        self.assertEqual([segment["text"] for segment in translated], ["甲", "乙"])
        self.assertEqual(
            [segment["_translation_id"] for segment in translate_chunk.call_args_list[1].args[0]],
            ["0", "1"],
        )

    def test_translate_segments_retries_locked_term_failures_only(self) -> None:
        segments = [
            {"start": 0.0, "end": 1.0, "text": "트리플에스"},
            {"start": 1.0, "end": 2.0, "text": "ordinary"},
        ]

        with patch(
            "hermecho.translation._translate_chunk",
            side_effect=[
                ({"translations": {"0": "錯誤名稱", "1": "正確"}}, None),
                ({"translations": {"0": "tripleS"}}, None),
            ],
        ) as translate_chunk, patch("hermecho.translation.time.sleep"):
            translated = translate_segments(
                segments,
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
                locked_terms={"트리플에스": "tripleS"},
            )

        self.assertEqual([segment["text"] for segment in translated], ["tripleS", "正確"])
        self.assertEqual(
            [segment["_translation_id"] for segment in translate_chunk.call_args_list[1].args[0]],
            ["0"],
        )

    def test_translate_segments_omits_non_speech_before_translation(self) -> None:
        segments = [
            {"start": 0.0, "end": 1.0, "text": "first"},
            {"start": 1.0, "end": 2.0, "text": "[no speech]"},
            {"start": 2.0, "end": 3.0, "text": "  "},
            {"start": 3.0, "end": 4.0, "text": "second"},
        ]

        with patch(
            "hermecho.translation._translate_chunk",
            return_value=({"translations": {"0": "甲", "3": "乙"}}, None),
        ) as translate_chunk:
            translated = translate_segments(
                segments,
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
            )

        self.assertEqual([segment["text"] for segment in translated], ["甲", "乙"])
        self.assertEqual(
            [segment["_translation_id"] for segment in translate_chunk.call_args.args[0]],
            ["0", "3"],
        )

    def test_translate_segments_preserves_punctuation(self) -> None:
        segments = [{"start": 0.0, "end": 1.0, "text": "hello"}]

        with patch(
            "hermecho.translation._translate_chunk",
            return_value=({"translations": {"0": "你好，世界。"}}, None),
        ):
            translated = translate_segments(
                segments,
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
            )

        self.assertEqual(translated[0]["text"], "你好，世界。")

    def test_translation_gate_accepts_missing_terminal_punctuation(self) -> None:
        with patch(
            "hermecho.translation._translate_chunk",
            return_value=({"translations": {"0": "你好"}}, None),
        ) as translate_chunk, patch("hermecho.translation.time.sleep"):
            translated = translate_segments(
                [{"start": 0.0, "end": 1.0, "text": "안녕하세요."}],
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
            )

        self.assertEqual(translated[0]["text"], "你好")
        self.assertEqual(translate_chunk.call_count, 1)

    def test_missing_openrouter_key_fails_without_translation_retries(self) -> None:
        with patch.dict(os.environ, {}, clear=True), patch(
            "hermecho.translation._make_translation_client",
            side_effect=ValueError("OPENROUTER_API_KEY is not set."),
        ) as make_client, patch("hermecho.translation.time.sleep") as sleep:
            translated = translate_segments(
                [{"start": 0.0, "end": 1.0, "text": "안녕하세요."}],
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
            )

        self.assertIsNone(translated)
        make_client.assert_called_once_with("OpenRouter")
        sleep.assert_not_called()

    def test_fit_repair_is_revalidated_by_the_translation_gate(self) -> None:
        with patch(
            "hermecho.translation._request_json_translation",
            return_value=({"translations": {"0": "短句。"}}, None),
        ) as request:
            repaired = fit_repair_translation_sentence(
                {"source_text": "안녕하세요.", "text": "這是一段過長的翻譯。"},
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
                locked_terms={},
                profile=PORTRAIT_DELIVERY_PROFILE,
            )

        self.assertEqual(repaired, "短句。")
        self.assertIn("Keep the accepted names and titles", request.call_args.args[0])

    def test_source_boundary_review_uses_one_batch_request(self) -> None:
        response = {"decisions": [{"boundary_index": 0, "merge": True}]}
        with patch(
            "hermecho.translation._request_json_translation",
            return_value=(response, None),
        ) as request:
            reviewed = review_source_sentence_boundaries(
                [
                    {
                        "boundary_index": 0,
                        "start": 0.0,
                        "end": 1.0,
                        "gap": 0.1,
                        "reason": "short pause",
                        "left": {"text": "안녕.", "start": 0.0, "end": 0.4, "source_word_indices": [0]},
                        "right": {"text": "하세요.", "start": 0.5, "end": 1.0, "source_word_indices": [1]},
                    }
                ],
                translation_model="test-model",
            )

        self.assertEqual(reviewed, response)
        request.assert_called_once()
        prompt = request.call_args.args[0]
        self.assertIn("Review only the listed ambiguous boundaries", prompt)
        self.assertIn("boundary_index", prompt)
        self.assertEqual(request.call_args.kwargs["label"], "Source Boundary Review")

    def test_alignment_prompt_contains_profile_and_previous_failures(self) -> None:
        with patch(
            "hermecho.translation._request_json_translation",
            return_value=(
                {"pieces": [{"text": "甲乙", "end_source_word_index": 1}]},
                None,
            ),
        ) as request:
            pieces = align_translation_sentence(
                {
                    "source_text": "안녕.",
                    "text": "甲乙",
                    "source_words": [
                        {"word": "안", "start": 0.0, "end": 0.4},
                        {"word": "녕.", "start": 0.4, "end": 1.0},
                    ],
                    "source_word_indices": [0, 1],
                    "_delivery_feedback": ["rendered_lines: 2 exceeds target 1"],
                },
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                profile=PORTRAIT_DELIVERY_PROFILE,
            )

        self.assertEqual(pieces, [{"text": "甲乙", "end_source_word_index": 1}])
        prompt = request.call_args.args[0]
        self.assertIn("Delivery Profile", prompt)
        self.assertIn("rendered_lines", prompt)
        self.assertIn("Source Word", prompt)

    def test_cached_chunk_must_still_pass_locked_terms_before_reuse(self) -> None:
        source = [{"start": 0.0, "end": 1.0, "text": "트리플에스"}]
        save_chunk = MagicMock()
        with patch(
            "hermecho.translation._translate_chunk",
            return_value=({"translations": {"0": "tripleS"}}, None),
        ) as translate:
            result = translate_segments(
                source, "zh-TW", "test", None,
                locked_terms={"트리플에스": "tripleS"},
                accepted_chunk_loader=lambda index, chunk: {"0": "錯誤名稱"},
                accepted_chunk_saver=save_chunk,
            )

        self.assertEqual(result[0]["text"], "tripleS")
        translate.assert_called_once()
        save_chunk.assert_called_once_with(0, translate.call_args.args[0], {"0": "tripleS"})

    def test_translate_segments_saves_only_gate_accepted_chunks(self) -> None:
        segments = [{"start": 0.0, "end": 1.0, "text": "first"}]
        save_chunk = MagicMock()

        with patch(
            "hermecho.translation._translate_chunk",
            return_value=({"translations": {"0": "甲"}}, None),
        ):
            translated = translate_segments(
                segments,
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
                accepted_chunk_saver=save_chunk,
            )

        self.assertEqual([segment["text"] for segment in translated or []], ["甲"])
        save_chunk.assert_called_once()

        with patch(
            "hermecho.translation._translate_chunk",
            return_value=({"translations": {"0": "  "}}, None),
        ), patch("hermecho.translation.time.sleep"):
            translated = translate_segments(
                segments,
                target_language="Traditional Chinese (Taiwan)",
                translation_model="test-model",
                reference_material=None,
                accepted_chunk_saver=save_chunk,
            )

        self.assertIsNone(translated)
        self.assertEqual(save_chunk.call_count, 1)


if __name__ == "__main__":
    unittest.main()
