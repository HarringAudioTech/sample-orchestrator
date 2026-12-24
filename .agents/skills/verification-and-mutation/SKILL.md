---
name: verification-and-mutation
description: >-
  Verification, linting, branch coverage, and mutmut 2.5.1 mutation testing
  runbook for Sample Orchestrator. Use before completing changes, when measuring
  coverage, or when running mutation campaigns.
---

# Verification and Mutation

Use these commands and constraints to verify changes accurately in this
environment.

## 1. Standard Test Commands

Override `pytest.ini`'s verbose/live-logging defaults with `-q -o log_cli=false`:

```bash
.venv/bin/python -m pytest <paths> -q -o log_cli=false
```

### Key Suites

- **Loop engine & planning suite:**
  ```bash
  .venv/bin/python -m pytest tests/core/test_loop_evaluator.py tests/core/test_loop_evaluator_mutants.py tests/core/test_audio_analysis_mutants.py tests/core/stages/test_loop_detection_stage.py tests/core/stages/test_slice_planning_stage.py tests/core/stages/test_slice_planning_mutants.py tests/core/stages/test_slicing_real_audio.py -q -o log_cli=false
  ```
- **UI integration & Playwright E2E suite** (requires preinstalled Chromium;
  fixtures start an isolated server and SQLite DB with hardware stubbed):
  ```bash
  .venv/bin/python -m pytest tests/ui tests/e2e -q -o log_cli=false
  ```
- **Database session check** (when touching session management):
  ```bash
  .venv/bin/python -m tests.utils.db_session_checker
  ```

## 2. Formatting, Linting & CSS Build

- Format changed Python files (including tests):
  ```bash
  .venv/bin/python -m black <files>
  ```
- Lint changed Python files (**Ruff is on `PATH`, not inside `.venv`**):
  ```bash
  ruff check <files>
  ```
- Rebuild Tailwind/DaisyUI stylesheet after changing templates, CSS, theme
  tokens, or static JS classes:
  ```bash
  npm run build:css
  ```

## 3. Branch Coverage

Use directory-based `--source=src/core` and filter target modules in
`coverage report`:

```bash
coverage run --branch --source=src/core -m pytest <paths> -q -o log_cli=false
coverage report -m
```

Directory-based source selection avoids importing optional stage dependencies
before test stubs are configured; module-based selection has produced NumPy
re-import collection errors in this environment.

## 4. Static Annotation Checks

`TestStaticAnnotations` runs a preinstalled `pyright` executable against the
real evaluator source with the current interpreter and Python 3.12
compatibility. This checks non-executed local annotations and generic
declarations. The test explicitly skips if Pyright is unavailable — **never
claim static mutation kills from a skipped run**. No checker is installed
automatically.

## 5. Mutation Testing (`mutmut 2.5.1`)

Before running any mutation campaign or interpreting cached results, read
[mutmut-runbook.md](./references/mutmut-runbook.md) for the disposable-worktree
protocol, exact evaluator/adapter commands, and reporting rules.
