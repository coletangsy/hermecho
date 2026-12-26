# Repository Guidelines

## Project Structure & Module Organization
- Core code lives in `src/`.
- CLI entrypoint: `src/main.py` is a compatibility wrapper; packaged CLI code lives in `src/hermecho/cli.py`.
- Pipeline orchestration lives in `src/hermecho/pipeline.py`.
- Pipeline modules: `transcription.py`, `translation.py`, `subtitles.py`, and `video_processing.py`.
- Translation uses the `openai` package for OpenRouter slugs and direct OpenAI selectors (`openai:<model>`). Keep routing and keys separate. Do not add new runtime dependencies on `gemini_sdk.py`.
- Shared helpers live in `prompts.py`, `progress.py`, and `utils.py`.
- Tests live in `tests/` (notably `test_main_cli.py`, `test_transcription.py`, `test_translation.py`, and `test_video_processing.py`).
- Runtime folders: `input/` for source media, `output/` for generated artifacts, and `references/` for glossary/context files.
- Use `.agents/skills/run-hermecho-job/` for Hermecho runtime jobs; its user-facing commands remain in `README.md`.
- Local design notes and implementation plans may live under `docs/`, but `docs/` is ignored and not tracked in Git. Put durable setup, workflow, or operational guidance in `README.md` or `AGENTS.md`.

## Build, Test, and Development Commands
Run these commands from the repo root in the Hermecho environment. If Conda cannot find `hermecho` by name, use the full paths to the environment's `python` and `hermecho` executables. If the installed CLI points to another checkout, run `python src/main.py` with the same arguments.

- Install or update dependencies: `python -m pip install -e ".[dev]"`
- Compatibility install: `python -m pip install -r requirements.txt`
- Run tests: `python -m pytest tests/ -q`
- Run full pipeline: `hermecho <video_file>.mp4`
- Check CLI options: `hermecho --help`

`ffmpeg` must be installed and available on PATH.
Normal transcription auto-detects the source language from the first 30 seconds by default; pass `--language` to force a specific language.
On macOS, use the default `Heiti TC` font for burn-in; `PingFang TC` may render Chinese glyphs as replacement boxes through FFmpeg/libass.

## Coding Style & Naming Conventions
- Language: Python 3.11+.
- Use 4-space indentation, type hints, and clear function names.
- Follow existing naming patterns:
  - modules/files: `snake_case.py`
  - functions/variables: `snake_case`
  - classes: `PascalCase`
  - constants: `UPPER_SNAKE_CASE`
- Keep pipeline stages modular; prefer adding behavior to the stage module that owns it instead of expanding `main.py`.
- No formatter/linter config is committed; match surrounding style and keep imports/typing consistent with nearby code.

## Testing Guidelines
- Framework: `pytest` (tests are written in `unittest.TestCase` style and executed by pytest).
- Test files: `tests/test_*.py`; test methods: `test_*`.
- Add or update focused unit tests for any logic changes, especially around transcription normalization, OpenRouter translation chunking/fallback behavior, and subtitle burn-in handling.

## Branches and Delivery
- Check the branch and worktree before editing. Use `main` as the base and PR target for task branches, including documentation and maintenance work.
- Review the full branch diff against `main` before pushing or merging. Report the checks run and any gaps.
- Update `README.md` when behavior, setup, commands, dependencies, examples, workflows, or user-facing output change.
- For a Hermecho Cloud portrait rollout, install the compatible Hermecho release on the processor Mac before deploying Cloud; the pipeline owns the portrait subtitle cue limit.

## Commit & Pull Request Guidelines
- Give each verified step a local commit with a concise, imperative subject (e.g., `Add stage cooldown between API-heavy steps`).
- Conventional prefixes are used in history and recommended when useful: `feat:`, `refactor:`, `docs:`.
- PRs should include:
  - what changed and why
  - key CLI flags/behavior impacted
  - test evidence (command + result)
  - sample output path or screenshots only when UI/output formatting changes are relevant

## Security & Configuration Tips
- Keep secrets in `.env` only (`OPENROUTER_API_KEY`, `OPENAI_API_KEY`). Never commit keys.
- Avoid committing large generated artifacts under `output/` unless explicitly required for review.

## Agent skills

The guides under `docs/agents/` and decisions under `docs/adr/` are local references. Consult them when present.

### Issue tracker

Issues and specs are tracked in GitHub Issues for `coletangsy/hermecho`. See `docs/agents/issue-tracker.md`.

### Triage labels

Use the canonical triage roles `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, and `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Use the shared glossary in [CONTEXT.md](CONTEXT.md). See `docs/agents/domain.md` for the local design notes.

## Documentation

- [README](README.md) is the CLI, backend, media, and operator entry point.
- [ARCHITECTURE.md](ARCHITECTURE.md) summarizes transcription, translation, delivery, checkpoint, and rendering boundaries.
- [CHANGELOG.md](CHANGELOG.md) records delivered behavior and documentation changes.
- Update `ARCHITECTURE.md` when backends, timing/translation gates, checkpoints, output contracts, or rendering boundaries change. Update `CHANGELOG.md` for user-visible or operator-visible changes.

## Repository language

Use Hong Kong Traditional Chinese for conversation unless the user requests another language.

Always write repository guidance, technical documentation, file and branch names, code identifiers, comments, changelogs, templates, test descriptions, issues, commit messages, pull requests and reviews in English.

Preserve the source language of transcripts and the requested language of subtitles. Preserve exact quotations, source data and externally defined identifiers when accuracy depends on the original wording. Write any accompanying explanation in English.

## GitHub issue tracking

Follow the user's authorization for each action. These instructions do not authorize commits, remote changes, merges or deployments.

1. Read the README, relevant code, tests and local instructions. Check `git status --short --branch` and verify the remote, account and default branch.
2. For features and bug fixes, reuse or create [an issue](.github/ISSUE_TEMPLATE/task.md) and confirm the expected behavior, acceptance criteria and verification steps before branching. Documentation-only, maintenance-only and configuration-only changes may skip issue creation. Without an issue, keep the task branch prefix, omit the issue number and remove issue placeholders and closing keywords from the PR.
3. Verify the personal owner login. Include `--assignee OWNER` in `gh issue create` and same-repository `gh pr create`. Check `gh issue view N --json assignees` or `gh pr view N --json assignees`. If missing, use `gh issue edit N --add-assignee OWNER` or `gh pr edit N --add-assignee OWNER` and verify again. Preserve other assignees. Report any unauthorized write as pending.

### Work on a feature branch

1. Start from the latest remote default branch. Use `feature/<short-description>` or include the issue number when tracked, for example `feature/42-export-csv`. Never work directly on the default branch.
2. For work that will resolve the issue on merge, use **Development → Create a branch** on the issue and check out that branch locally. Verify the link. For partial work, use an unlinked feature branch so the issue can stay open.
3. Keep the diff focused. Preserve unrelated edits and exclude credentials, local settings and private data. Add a focused check for changed behavior, run the applicable project checks and review both staged and unstaged diffs.

### Open and verify the pull request

1. Target the default branch unless the project specifies an integration branch. Use the [PR template](.github/pull_request_template.md), include test evidence and remaining risks, and verify the owner is assigned to the PR.
2. Put one `Closes #42` line per completed issue in the PR body when merging into the default branch meets all acceptance criteria. Replace the example number and remove any unused placeholder.
3. Use `Refs #42` for partial work, integration PRs or pending release, deployment or acceptance checks. Verify the PR's Development section lists only issues intended to close. Check for automatic links from branches and closing keywords in commits.
4. After merge, verify the merge SHA, issue states and closure reasons. Run `python3 .github/scripts/cleanup-merged-branch.py N` from a trusted checkout with the PR number. Review the origin, branch and SHA. Repeat with `--apply` only when remote cleanup is authorized. Report deletion or retention. Leave local branches and worktrees alone unless cleanup was requested.
5. Report what was verified locally, on GitHub and in any deployed environment separately. Record the PR and required acceptance evidence on the issue. Close it as `completed` only after every criterion passes. Otherwise leave it open with the next step.

## Local maintenance checks

Use authenticated GitHub CLI, Git and Python 3.9+ from the repository root. Web-created items need a separate assignment check. Keep automatic head branch deletion off. The local command skips forks, protected or changed tips and open PR dependencies. Its SHA lease protects newer commits. Run `python3 -B .github/scripts/test_cleanup.py` after changes to cleanup.
