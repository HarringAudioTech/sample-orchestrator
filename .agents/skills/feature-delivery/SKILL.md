---
name: feature-delivery
description: >-
  End-to-end workflow for designing, implementing, and verifying new features in
  Sample Orchestrator. Use when adding endpoints, UI flows, processing stages,
  workflows, database models, or export formats.
---

# Feature Delivery

Follow this workflow when implementing any new feature in Sample Orchestrator so
domain invariants and cross-layer contracts stay aligned.

## 1. Scope & Load Domain Context

Ensure you are working on a `feature/*` branch created from `origin/trunk` —
never commit directly to `trunk`; merge changes upstream via a GitHub pull
request.

Identify which project types are affected (`sample_pack`, `virtual_instrument`,
`construction_kit`), then read every matching Tier 2 skill **before** designing
or editing code (see the routing table in [AGENTS.md](../../../AGENTS.md)):

- Loop search, recurrence families, guided processing, or audition →
  `loop-engine-and-audition`
- Audio processing stages, stage chains, or workflows →
  `pipeline-stages-and-workflows`
- FastAPI app wiring, API/UI routes, Jinja2 templates, CSS/JS, or E2E →
  `fastapi-ui-and-templates`
- SQLModel schema, JSON columns, or DB session lifecycle →
  `data-model-and-sessions`
- Decent Sampler `.dspreset`, Construction Kit manifests, or hardware/private
  integrations (`amanuensis`, `patchlab`, `mido`, `soundcard`) →
  `instruments-kits-and-hardware`

## 2. Propagate Context to Subagents

When delegating implementation or research to a subagent, explicitly name the
relevant Tier 2 skill(s) (e.g., `.agents/skills/loop-engine-and-audition/SKILL.md`)
in the subagent prompt so workers load the same invariants from disk rather than
relying on ad-hoc summaries.

## 3. Vertical Slice Checklist

Trace every layer the feature crosses and keep contracts consistent:

1. **Database layer** (`src/database/models.py`, `src/database/utils.py`):
   - Keep `typing.List` / `typing.Optional` on SQLModel relationship fields.
   - Reuse `_json_dict_field` / `_json_list_field` for JSON text columns.
   - Use `Depends(get_db)` in FastAPI routes and `session_scope()` outside
     request handlers.
2. **Core logic / pipeline** (`src/core/`):
   - Register new stages in **both** the stage module and
     `src/core/stages/__init__.py` (`ensure_all_stages_registered()`).
   - Register new workflows in `src/core/workflows/` and export them from
     `src/core/workflows/__init__.py`.
   - Preserve versioned `loop_relationships` JSON metadata across stage
     boundaries.
3. **API & UI routes** (`src/api/routes.py`, `src/ui/`):
   - Scope recording/sample operations to project-owned rows.
   - Keep `src/api/routes.py` and `src/ui/` consistent with FastAPI/Starlette
     request semantics (no Flask helpers).
4. **Templates, JS & styles** (`src/templates/`, `src/static/`):
   - Reuse `src/templates/macros/ui.html` and `src/static/css/input.css`.
   - Rebuild CSS with `npm run build:css` whenever templates, styles, theme
     tokens, or static JS classes change.
   - Keep layout display utilities inside wrappers that carry the `hidden`
     attribute.

## 4. Verification Gate

1. Add focused unit, integration, and (for UI flows) Playwright E2E tests
   matching the repository's existing layout under `tests/`.
2. Run formatting, linting, and targeted suites per
   `verification-and-mutation`.
3. For changes to `loop_evaluator.py`, `audio_analysis.py`,
   `loop_detection_stage.py`, or `slice_planning_stage.py`, also run the loop
   verification suite and review whether mutation testing is warranted.
