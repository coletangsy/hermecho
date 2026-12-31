# Hermecho Architecture

## Purpose and trust boundary

Hermecho turns Korean-audio video or explicitly imported source subtitles into Traditional Chinese (Taiwan) subtitles and, optionally, a burned-in MP4. It is a local CLI with external model and media-tool boundaries. The normal transcription backend is local Whisper. Uploading audio to OpenRouter requires the explicit OpenRouter backend flag and credentials.

## GPT-Transcribe for Korean

Only explicit `--transcription-backend gpt-transcribe` enables OpenAI audio upload.
The pipeline validates local MLX timing and runs FFmpeg silence detection first.
`gpt_transcription.py` sends audio and optional hints directly to OpenAI.
The atomic `.gpt-transcribe.json` text checkpoint is independent of MLX timing,
grouping and translation. `checkpoints.py` validates the stored text and digest
before comparing request fingerprints. A damaged record blocks a new upload
even when hints have changed, unless the operator explicitly uses `--force`.
`gpt_alignment.py` matches normalized characters in
order and uses pauses to estimate cue boundaries while retaining the GPT wording.
These cues bypass word-based grouping. The alignment report retains match scores
and the translated bundle has empty word evidence and warns on weak matches.
Translation still fingerprints the complete aligned source and its own settings.

## Pipeline

```text
Video                                                --source-srt
  ↓                                                    ↓
Extract audio                                        Read imported cues
  ↓                                                    │
Transcribe → --transcribe-only → transcript SRT        │
  ↓                                                    │
Group Source Words into sentences                      │
  └───────────────────────┬────────────────────────────┘
                          ↓
           Translation Gate + Locked Terms → --paired-srt-only → source and translated SRTs
                          ↓
            Saved SRT and subtitle bundle
                          ↓  unless --srt-only
              Render SRT → FFmpeg → MP4
```

The translation path pairs each translated cue with one source cue. The saved SRT keeps every source interval, including zero-duration cues. Only the render SRT clips intervals to the video or omits cues without a visible interval. The bundle records both the complete pairs and the reasons for omissions.

`--paired-srt-only` keeps ASR comparison evidence lookup in the configured output directory and isolates checkpoints and backend work in a temporary directory. GPT alignment prints the weak-match count without saving a report. Both input paths validate the translated pairs before creating either file. They use only the video basename for output names directly under `--output_dir`. Exclusive creation protects existing files. A write failure removes files created by that export. The pipeline skips bundle generation, delivery reports and rendering. Each retry starts fresh.

## Code structure

The installed command runs `src/hermecho/cli.py`. The compatibility entry point `src/main.py` delegates to it. The modules below live in `src/hermecho/`.

| Responsibility | Modules |
| --- | --- |
| CLI and orchestration | `cli.py` uses the defaults from `PipelineConfig` in `pipeline.py`, with a CLI-specific font directory. The pipeline owns a temporary directory for each video job, passes a fresh MP3 path to FFmpeg, and removes the directory on exit. It selects the input path and coordinates progress through `progress.py`. |
| Transcription | `transcription.py` selects the backend and runs local Whisper or MLX. `openrouter_transcription.py` manages remote chunks, timestamp recovery and request accounting. `word_timing.py` validates and joins word evidence for remote and local recovery. Existing helper imports remain available through `openrouter_transcription.py`. |
| Source timing | `sentence_first.py` validates Source Words and groups them into sentences. `subtitle_bundle.py` reads imported SRT cues directly, preserving their boundaries. |
| Translation | `prompts.py` builds requests. `translation.py` sends `openai:<model>` directly to OpenAI and other slugs to OpenRouter with separate credentials. It validates translated IDs and Locked Terms, retries rejected entries and restores markers. The full selector stays in the translation fingerprint and comparison metadata. `utils.py` loads reference material and provides shared validators. |
| Resume | `checkpoints.py` validates records on load and before saving. Each stage checks its fingerprint. A cached grouping still requires valid transcription words. |
| Output | `subtitles.py` generates SRT and measures presentation quality. `subtitle_bundle.py` pairs cues, records diagnostics and calculates visible intervals. `video_processing.py` runs FFmpeg and ffprobe. |

Boundary review, Fit Repair and Alignment remain available as standalone helpers. The CLI uses deterministic grouping and saves translations with their original timing, without requesting those additional model calls.

## Evaluation and operational boundaries

- Each MLX Whisper decode, including a timing repair window, uses at most 512 MiB of free-buffer cache and respects a lower caller limit. On success or failure the wrapper restores the previous limit and clears the cache.
- `asr_comparison.py` checks Whisper and MLX under the same CLI settings. Automatic MLX selection requires a supported runtime, complete evidence, a faster median transcription time and explicit human approval.
- `openrouter_asr_evaluation.py` uses the transcription and media helpers to produce separate review artifacts under its own spending limit.
- Invalid word timings, missing anchors, malformed responses, authentication failures, and missing credentials block the relevant path. Do not invent a local fallback for a request that explicitly requires remote evidence.
- `ffmpeg` with subtitle filter support is required for burn-in. Keep `.env`, model weights, media, and generated output local.
- Run `pytest -q` and inspect the expected artifacts even when the CLI exits successfully. `process_video` returns a boolean completion result. The CLI exits with status 1 when a stage returns failure. Unhandled exceptions still propagate.
