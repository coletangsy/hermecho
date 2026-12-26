"""Prompt construction helpers for translation."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


def build_translation_prompt(
    chunk_segments: List[Dict],
    target_language: str,
    reference_material: Optional[str],
    context: Dict[str, str],
    locked_terms: Optional[Dict[str, str]] = None,
) -> str:
    """Build the strict JSON translation prompt for a segment chunk."""
    main_text_dict = {
        str(segment.get("_translation_id", index)): segment["text"]
        for index, segment in enumerate(chunk_segments)
    }
    main_text_json = json.dumps({"segments": main_text_dict}, ensure_ascii=False)
    output_shape = json.dumps(
        {
            "translations": {
                translation_id: f"<{target_language} string>"
                for translation_id in main_text_dict
            }
        },
        ensure_ascii=False,
    )

    prev_context = context.get("prev", "")
    next_context = context.get("next", "")
    full_chunk_context = context.get("full_chunk", "")

    prompt_text = (
        f"You are an expert translator and editor specializing in Korean to {target_language}.\n"
        "Your task is two-fold: \n"
        "1. Translate a JSON object of Korean strings. \n"
        "2. Correct transcription errors in the translation only when supported by context.\n\n"
        "Contextual Information:\n"
        "To ensure accuracy, use the 'previous' and 'next' text segments for context, but **do not translate them or include them in your output**. Only translate the main JSON object.\n\n"
        "Critical Rules for Your Output:\n"
        f"1. **Translate to {target_language}**: Your primary goal is to translate the Korean text accurately.\n"
        "2. **Strict JSON Output**: Your response MUST be a single, valid JSON object with a single key named \"translations\". The value of this key must be a JSON object (dict) where each key exactly matches an input segment ID and each value is the translated string. Include exactly one entry per input segment. Do not include any conversational text, explanations, or markdown.\n"
        "3. **Preserve English Words**: If a segment contains English words, acronyms, or established brand names (e.g., 'OK', 'iPhone', 'fighting'), they MUST be kept in English. Do not translate them.\n"
        "4. **Names**: Use the official English spelling for identified people in the reference. "
        "Preserve full names and short names as spoken. Do not add a surname to a short name.\n"
        "5. **Resolve ambiguity**: Check the sentence and surrounding dialogue before identifying "
        "a person or title. Account for Korean particles, missing spaces and speech recognition errors. "
        "When the dialogue establishes who is being discussed, keep that person's spelling "
        "across transcription variants while the same discussion continues. Reassess the name "
        "when the subject changes or the dialogue identifies someone else. "
        "A substring or similar sound alone is insufficient. Keep ordinary words in their ordinary sense "
        "and never infer a second person from part of a longer name. If the identity is unclear, "
        "preserve the ambiguity instead of guessing. Locked Terms still apply.\n"
        "6. **Preserve Original Tone**: Maintain the original meaning and natural tone of the dialogue.\n"
        "7. **Korean short-form and 반말 (directness)**: When Korean uses "
        "informal **반말**, dropped verb endings, heavy ellipsis, slang, "
        "or telegraphic phrasing, translate with a **similarly direct** "
        f"equivalent in {target_language}—contractions, informal register "
        "where natural, and **minimal padding** of implied subjects or "
        "politeness. Do not expand short lines into long formal sentences "
        "unless the source clearly signals that level of formality.\n"
        "8. **Korean terms & direct rendering**: For fixed names, stage names, "
        "group or show titles, slogans, and any glossary-style entries in the "
        "**Reference Material**, use the **canonical wording** in the target language "
        "when the context matches the entry. Prefer a **direct, conventional** "
        "rendering over creative paraphrase. For Korean **loanwords** "
        "already written in Latin letters in the transcript, match official "
        "or reference spellings; do not invent alternate forms. When the "
        "same Korean term has one standard fan or industry translation, "
        "use it consistently across segments.\n"
    )

    if reference_material:
        prompt_text += (
            "\nReference Material for specific terms:\n"
            f"---\n{reference_material}\n---\n"
        )

    if locked_terms:
        locked_terms_json = json.dumps(locked_terms, ensure_ascii=False)
        prompt_text += (
            "\nLocked Terms (when the source appears, use the exact target):\n"
            f"---\n{locked_terms_json}\n---\n"
        )

    prompt_text += (
        "\nPrevious Context (for context, do not translate):\n"
        f"---\n{prev_context}\n---\n"
    )
    if full_chunk_context:
        prompt_text += (
            "\nOriginal Chunk Context (for context, do not translate or include in output):\n"
            f"---\n{full_chunk_context}\n---\n"
        )
    prompt_text += (
        "\nMain Text to Translate (JSON Object):\n"
        f"---\n{main_text_json}\n---\n"
        "\nNext Context (for context, do not translate):\n"
        f"---\n{next_context}\n---\n"
        "\nYour output MUST be exactly this JSON object shape and nothing else:\n"
        f"{output_shape}\n"
        f"The dict must have exactly {len(chunk_segments)} key(s): {', '.join(main_text_dict)}."
    )
    return prompt_text


def build_source_boundary_review_prompt(candidates: List[Dict]) -> str:
    """Build one strict review request for selected ambiguous Source boundaries."""
    review_items = [
        {
            "boundary_index": candidate["boundary_index"],
            "start": candidate["start"],
            "end": candidate["end"],
            "gap": candidate["gap"],
            "reason": candidate["reason"],
            "left": candidate["left"],
            "right": candidate["right"],
        }
        for candidate in candidates
    ]
    output_shape = {
        "decisions": [
            {
                "boundary_index": candidate["boundary_index"],
                "merge": True,
                "text": "<optional assembled Source Sentence text>",
            }
            for candidate in candidates
        ]
    }
    return (
        "Review only the listed ambiguous boundaries between deterministic Source "
        "Sentences. Decide whether each adjacent pair belongs to one complete "
        "meaning. Return one decision for every boundary index. A merge may join "
        "only the adjacent Source Word spans; it must not omit, duplicate, reorder, "
        "or rewrite any recognized Source Word or timestamp. The optional text may "
        "normalize spaces and sentence punctuation only. Clear boundaries should "
        "be kept. Return one valid JSON object and no explanation.\n"
        f"Candidates:\n{json.dumps(review_items, ensure_ascii=False)}\n"
        f"Required shape:\n{json.dumps(output_shape, ensure_ascii=False)}"
    )


def build_fit_repair_prompt(
    source_text: str,
    translation_sentence: str,
    target_language: str,
    reference_material: Optional[str],
    locked_terms: Optional[Dict[str, str]],
    profile_name: str,
) -> str:
    """Build a targeted prompt for shortening one accepted Translation Sentence."""
    locked_terms_json = json.dumps(locked_terms or {}, ensure_ascii=False)
    reference_text = reference_material or "(none)"
    return (
        f"Shorten this one {target_language} Translation Sentence for the "
        f"{profile_name} Delivery Profile. Preserve meaning, terminal punctuation, "
        "and every Locked Term. Keep the accepted names and titles without "
        "expanding short names or introducing new identities. Return only the JSON object shown.\n"
        f"Source Sentence: {source_text}\n"
        f"Accepted Translation Sentence: {translation_sentence}\n"
        f"Reference Material: {reference_text}\n"
        f"Locked Terms: {locked_terms_json}\n"
        '{"translations": {"0": "shortened translation"}}'
    )


def build_alignment_prompt(
    source_text: str,
    translation_sentence: str,
    source_words: List[Dict],
    target_language: str,
    profile: Optional[Any] = None,
    feedback: Optional[List[str]] = None,
) -> str:
    """Build a targeted prompt for mapping unchanged target text to Source Words."""
    delivery_profile = {
        "name": getattr(profile, "name", "unknown"),
        "target_rendered_lines": getattr(profile, "target_rendered_lines", 1),
        "max_rendered_lines": getattr(profile, "max_rendered_lines", 2),
        "warning_line_cells": getattr(profile, "warning_line_cells", None),
        "repair_line_cells": getattr(profile, "repair_line_cells", None),
        "warning_cue_cells": getattr(profile, "warning_cue_cells", None),
        "repair_cue_cells": getattr(profile, "repair_cue_cells", None),
        "warning_cps": getattr(profile, "warning_cps", None),
        "repair_cps": getattr(profile, "repair_cps", None),
        "warning_min_duration": getattr(profile, "warning_min_duration", None),
        "warning_max_duration": getattr(profile, "warning_max_duration", None),
    }
    feedback_text = json.dumps(feedback or [], ensure_ascii=False)
    return (
        f"Map this accepted {target_language} Translation Sentence to the ordered Source Words. "
        "Do not rewrite, omit, duplicate, or add any target text. Return only JSON.\n"
        f"Source Sentence: {source_text}\n"
        f"Translation Sentence: {translation_sentence}\n"
        f"Source Words: {json.dumps(source_words, ensure_ascii=False)}\n"
        f"Delivery Profile: {json.dumps(delivery_profile, ensure_ascii=False)}\n"
        f"Specific problems from the previous candidate: {feedback_text}\n"
        "Prefer the fewest natural consecutive pieces that meet the profile. "
        "Each piece must be a non-empty exact substring of the Translation Sentence; "
        "pieces must concatenate exactly and cover one continuous Source Word range. "
        "Use Source Word start/end timestamps as the only timing evidence.\n"
        '{"pieces": [{"text": "exact target piece", "end_source_word_index": 0}]}'
    )
