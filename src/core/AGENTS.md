# Core Audio & Pipeline Rules

Read the matching domain skill before modifying code in `src/core/`:

- **Stages & workflows** (`stage_runner.py`, `processing_stages.py`,
  `src/core/stages/`, `src/core/workflows/`):
  `../../.agents/skills/pipeline-stages-and-workflows/SKILL.md`
- **Loop search, relationships & rendering** (`loop_evaluator.py`,
  `audio_analysis.py`, `loop_detection_stage.py`, `slice_planning_stage.py`,
  `slicing_stage.py`):
  `../../.agents/skills/loop-engine-and-audition/SKILL.md`
- **Decent Sampler, manifests & hardware services** (`dspreset_generator.py`,
  `manifest_evaluator.py`, `construction_kit_exporter.py`,
  `amanuensis_service.py`, `patchlab_service.py`, `midi_capture.py`,
  `audio_recorder.py`, `loop_orchestrator.py`):
  `../../.agents/skills/instruments-kits-and-hardware/SKILL.md`

Quick reminders:
- Register every new stage **both** via `register_stage(...)` in its module and
  inside `ensure_all_stages_registered()` in `src/core/stages/__init__.py`.
- Workflows live in the `src/core/workflows/` package (not `workflows.py`);
  import and export new workflows from `src/core/workflows/__init__.py`.
