# Sample Orchestrator — Agent Instructions

## Ground-Truth Stack

- **Backend:** Python 3.14 (Ruff target `py312`), FastAPI, SQLModel, SQLite
- **Frontend:** Jinja2 templates, Tailwind CSS 3, DaisyUI 4 (`studio` theme),
  Playwright E2E — **no React, Bootstrap, or Redux**
- **Audio:** `librosa`, `numpy`, `pedalboard`, `torch`/`torchaudio`, `soundcard`,
  `mido`; optional private integrations `amanuensis` and `patchlab`

## Universal Commands

- **Tests:** `.venv/bin/python -m pytest <paths> -q -o log_cli=false`
  (overrides `pytest.ini` verbosity/live logging)
- **Format:** `.venv/bin/python -m black <files>`
- **Lint:** `ruff check <files>` (Ruff is on `PATH`, not inside `.venv`)
- **CSS build:** `npm run build:css` (required after changing templates, CSS,
  theme tokens, or static JS classes)

## Universal Footguns

- **SQLModel typing:** Never replace `typing.List` / `typing.Optional` with PEP
  585/604 annotations in `src/database/models.py` — it silently breaks
  relationships.
- **Hardware stubs:** `tests/conftest.py` globally stubs `patchlab`,
  `soundcard`, `mido`, and `mido.ports`, and restores `STAGE_REGISTRY` via
  `ensure_all_stages_registered()` before every test.
- **FastAPI templates:** Use `request.url.path` and `request.path_params`, never
  Flask's `request.path` or `request.endpoint`.
- **Audition parity:** Loop auditions must use `SlicingStage.render_loop_audio`
  / `render_loop_file`; `/accept-loops` copies exact audition artifacts.
- **Git workflow:** Never commit directly to `trunk`. Always work on a
  `feature/*` branch (branched from `origin/trunk`) and merge changes upstream
  via a GitHub pull request.

## Skill Routing Table

Read the matching skill(s) under `.agents/skills/` **before** designing, editing,
or diagnosing code. When delegating to a subagent, name the relevant Tier 2
skill(s) in the prompt so context propagates consistently.

### Tier 1 — Workflow Skills

| Task | Skill |
| :--- | :--- |
| New feature, endpoint, stage, workflow, model, or UI flow | `.agents/skills/feature-delivery/SKILL.md` |
| Bug diagnosis, regression, broken route, or failing test | `.agents/skills/bug-triage-and-fix/SKILL.md` |
| Tests, linting, branch coverage, Pyright, or `mutmut 2.5.1` | `.agents/skills/verification-and-mutation/SKILL.md` |

### Tier 2 — Domain Skills

| Paths / Area | Skill |
| :--- | :--- |
| `loop_evaluator.py`, `audio_analysis.py`, `loop_detection_stage.py`, `slice_planning_stage.py`, `slicing_stage.py`, `loop_audition.py`, `loop-workbench.js`, guided recording routes | `.agents/skills/loop-engine-and-audition/SKILL.md` |
| `stage_runner.py`, `processing_stages.py`, `src/core/stages/`, `src/core/workflows/`, `sample_quality.py`, `vocal_chop_evaluator.py` | `.agents/skills/pipeline-stages-and-workflows/SKILL.md` |
| `src/app.py`, `src/api/routes.py`, `src/ui/`, `src/templates/`, `src/static/`, `tailwind.config.js` | `.agents/skills/fastapi-ui-and-templates/SKILL.md` |
| `src/database/models.py`, `src/database/utils.py`, `src/core/project.py`, `src/core/project_manager.py` | `.agents/skills/data-model-and-sessions/SKILL.md` |
| `dspreset_generator.py`, `manifest_evaluator.py`, `construction_kit_exporter.py`, `amanuensis_service.py`, `patchlab_service.py`, `midi_capture.py`, `audio_recorder.py`, `loop_orchestrator.py` | `.agents/skills/instruments-kits-and-hardware/SKILL.md` |
