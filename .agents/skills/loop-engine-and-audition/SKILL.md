---
name: loop-engine-and-audition
description: >-
  Domain invariants for loop search, recurrence relationships, guided recording
  processing, and byte-identical loop audition/export. Use when editing
  loop_evaluator.py, audio_analysis.py, loop_detection_stage.py,
  slice_planning_stage.py, slicing_stage.py, loop_audition.py, or
  loop-workbench.js.
---

# Loop Engine and Audition

This skill owns the core loop-search algorithm, relationship metadata, guided
loop-planning routes, and audition-to-sample rendering pipeline.

## Owned Paths

- `src/core/loop_evaluator.py`
- `src/core/audio_analysis.py`
- `src/core/stages/loop_detection_stage.py`
- `src/core/stages/slice_planning_stage.py`
- `src/core/stages/slicing_stage.py`
- `src/ui/loop_audition.py`
- `src/static/loop-workbench.js`
- Guided routes in `src/ui/routes.py` (`/overview`, `/source`, `/plan`,
  `/waveform`, `/regions`, `/audition`, `/accept-loops`)

## High-Signal Rules

1. **Byte-identical rendering:** Auditions MUST call
   `SlicingStage.render_loop_audio` / `render_loop_file` (never an
   approximation). `/accept-loops` copies those exact audition WAV artifacts
   into sample storage without re-rendering or replanning.
2. **Token & revision integrity:** `src/ui/loop_audition.py` stores
   recording-scoped WAV artifacts and server-owned manifests in
   `data/loop_auditions`. Reject cross-recording tokens and changed source
   revisions; preserve `planned_candidate` provenance on boundary edits.
3. **Guided vs. legacy processing:** Guided creation goes through
   `/accept-loops`; legacy `/process` rejects guided requests instead of
   silently recomputing a different plan.
4. **Search & relationship invariants:** Read
   [loop-invariants.md](./references/loop-invariants.md) before modifying
   `silence_top_db`, `max_raw_candidates`, heap/tier merging, timeline regions,
   recurrence families, or `loop_relationships` metadata.
5. **UI/JS hygiene:** `loop-workbench.js` invalidates plans on search changes
   and guards against stale requests. Tailwind scans static JS, so run
   `npm run build:css` after changing classes; keep layout display classes
   inside wrappers with the `hidden` attribute.

## Verification

```bash
.venv/bin/python -m pytest \
  tests/core/test_loop_evaluator.py \
  tests/core/test_loop_evaluator_mutants.py \
  tests/core/test_audio_analysis_mutants.py \
  tests/core/stages/test_loop_detection_stage.py \
  tests/core/stages/test_slice_planning_stage.py \
  tests/core/stages/test_slice_planning_mutants.py \
  tests/core/stages/test_slicing_real_audio.py \
  -q -o log_cli=false
```

For audition/workbench changes, also run:

```bash
.venv/bin/python -m pytest tests/ui/test_loop_audition.py tests/ui/test_recording_routes.py tests/e2e -q -o log_cli=false
```
