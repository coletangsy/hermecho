# Changelog

## [Unreleased]

### Changed

- Ask the translator to preserve short names and resolve ambiguous names and titles in context. Custom references no longer receive built-in tripleS name examples.
- Moved owner assignment and merged remote branch cleanup from GitHub Actions to local commands.
- Separated word timing validation and assembly from provider requests while keeping existing imports and checkpoint formats.

### Fixed

- Keep established names consistent across transcription variants while allowing a change of subject.
- Limit the MLX free-buffer cache during transcription and timing repair to reduce memory pressure on long recordings.
- Return a nonzero CLI exit status when FFmpeg is unavailable or a pipeline stage blocks delivery.
- Isolate extracted audio per run so processing or resuming a video preserves existing MP3 files beside it.

### Added

- Add `--paired-srt-only` to export just the source and translated SRTs directly in the output directory for video or imported SRT input. Retries start fresh and may incur new API charges.
- Support direct OpenAI subtitle translation with `--translation_model openai:<model>` and `OPENAI_API_KEY`. Existing model slugs continue to use OpenRouter.
- Allow the local Whisper backend to load `large-v3.pt` from a configured directory, including an external drive.
- Add opt-in Korean GPT-Transcribe with local MLX timing, explicit hints, separate text reuse and alignment warnings.
- Added merged same-repository branch cleanup with pre-delete branch checks, an explicit SHA lease, and 22 regression tests.

### Changed

- Simplified transcription, translation and subtitle delivery. Sentence grouping now processes Source Words incrementally and reuses accepted groupings after validating the transcript.

### Documentation

- Added English contribution guidelines, issue and PR templates, and automatic owner assignment for new issues and same-repository PRs.
- Updated [AGENTS.md](AGENTS.md) to cover task branches for every change, a local commit after each verified step, and checks in the Hermecho Python environment.
- Documented module responsibilities and the files produced by each video and imported SRT workflow.
- Added repository guidance links, a transcription and delivery architecture overview, and a changelog on 2026-11-07.

This file begins tracking from 2026-11-07. Earlier pipeline history remains in Git, the README, and existing design/ADR records.
