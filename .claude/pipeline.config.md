# Pipeline config — video-harness
<!-- Read by the pipeline skills. Edit by hand when the project changes. Written by the force-run orchestrator from the /pipeline-init template (2026-12-04): /pipeline-init is the owner's command. -->

## Project
- slug: video-harness
- stack: Python 3.13 (uv) CLI `harness` + Remotion 4 (TypeScript, React) in `remotion/` + Claude Code plugin (skills)
- package_manager: uv (Python), npm (remotion/)
- main_branch: main
- language: ru

## Task state
- task_path: .claude/tasks/
- memory_path: .claude/memory/
- verify_map: —

## Commands
- dev: —
- build: —
- lint: uv run ruff check . && cd remotion && npx eslint src  # eslint: правила @remotion/eslint-config-flat (детерминированный рендер)
- type_check: cd remotion && npx tsc --noEmit  # baseline: 0 after stage 1
- test: uv run pytest -q
- lint_files: —
- test_related: —
- bundle_size: —
- e2e: —

## Models
- review_model: opus

## Static analysis (dead-code / deps-audit)
- unused_code: —
- unused_deps: —
- import_graph: —

## Dev server
- url: —

## Design sources of truth (figma-compare / figma-spec)
- tokens: —
- palette: —
- ui_lib: —
- kit_overrides: off
- breakpoints: —
- icons: —
- i18n: —

## Code layout (dedup audit / feature-checker)
- components: remotion/src/
- composables: —
- page_components: —
- stores: —
- server_api: —
- tests: tests/
- reuse_baseline: —

## Platforms / related repos (optional, multi-context)
- transcribe: ../TranscribeTool (`.words.json` / `.frames.json`, stage 2)
- marketplace: ../claude-pipeline (`.claude-plugin/marketplace.json`, stage 8)

## Conventions
- The project conventions are in CLAUDE.md (pro-review rubric A reads it).
