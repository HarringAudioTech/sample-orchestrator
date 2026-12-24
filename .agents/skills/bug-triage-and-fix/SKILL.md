---
name: bug-triage-and-fix
description: >-
  Systematic workflow for diagnosing, reproducing, and fixing bugs or test
  failures in Sample Orchestrator. Use when investigating regressions, broken
  routes, audio processing defects, UI glitches, or failing tests.
---

# Bug Triage and Fix

Follow this sequence to isolate root causes accurately without disturbing
existing invariants.

## 1. Load Domain Context

Map the failing file, route, or symptom to its Tier 2 skill and read it before
hypothesizing a fix (see the routing table in [AGENTS.md](../../../AGENTS.md)).
If delegating investigation or fixes to a subagent, include the relevant Tier 2
skill name(s) in the prompt.

## 2. Reproduce with a Failing Test

Run the narrowest failing test command first:

```bash
.venv/bin/python -m pytest <target> -q -o log_cli=false
```

Remember what `tests/conftest.py` sets up globally:
- `patchlab`, `soundcard`, `mido`, and `mido.ports` are stubbed with
  `MagicMock` at import time.
- `_ensure_stage_registry` (autouse) calls `ensure_all_stages_registered()`
  before every test because some suites clear `STAGE_REGISTRY`.
- `engine`, `session`, and `client` fixtures use a shared in-memory SQLite DB
  and override `get_db` via `app.dependency_overrides[get_db]`.

If the bug lacks coverage, write a minimal failing regression test before
changing production code.

## 3. High-Frequency Root-Cause Checklist

- **DB / SQLModel:**
  - PEP 585/604 annotations (`list[...]`, `X | None`) silently break SQLModel
    relationship fields in `src/database/models.py` — must use `typing.List` /
    `typing.Optional`.
  - Calling `next(get_db())` or leaving sessions unclosed outside FastAPI — use
    `with session_scope() as session:`.
  - Corrupt or non-dict/non-list JSON text columns bypassing
    `_json_dict_field` / `_json_list_field`.
- **Stages & Workflows:**
  - Stage missing from module import or `ensure_all_stages_registered()` in
    `src/core/stages/__init__.py` causing "Unknown stage" after a registry clear.
  - Editing or expecting the removed `src/core/workflows.py` instead of the
    `src/core/workflows/` package.
- **Loop & Audition:**
  - Stale audition token, cross-recording token reuse, or changed source
    revision rejected by `src/ui/loop_audition.py`.
  - Audition or `/accept-loops` bypassing `SlicingStage.render_loop_audio` /
    `render_loop_file` and breaking byte equality.
  - `loop_relationships` JSON metadata dropped downstream, or boundary edits
    overwriting `planned_candidate` provenance.
- **UI & CSS:**
  - Stale `src/static/css/output.css` because `npm run build:css` was skipped
    after template or JS class changes.
  - Flask-style `request.path` or `request.endpoint` used instead of
    `request.url.path` / `request.path_params`.
  - Tailwind display utility (`flex`, `grid`, etc.) placed on the same element
    as the native `hidden` attribute, overriding hiding.

## 4. Fix & Verify

1. Apply the smallest fix that resolves the root cause and preserves domain
   invariants.
2. Confirm the new regression test passes.
3. Run related unit, mutant (`*_mutants.py`), integration, and UI/E2E suites
   plus `black` / `ruff` following `verification-and-mutation`.
4. Commit fixes on a `feature/*` (or `fix/*`) branch created from
   `origin/trunk` and merge upstream via a GitHub pull request — never commit
   directly to `trunk`.
