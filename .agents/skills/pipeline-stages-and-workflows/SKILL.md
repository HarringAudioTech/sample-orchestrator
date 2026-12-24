---
name: pipeline-stages-and-workflows
description: >-
  Guide for creating and modifying audio processing stages, stage chains, and
  workflows in src/core/. Use when touching stage_runner.py,
  processing_stages.py, src/core/stages/, src/core/workflows/,
  sample_quality.py, or vocal_chop_evaluator.py.
---

# Pipeline Stages and Workflows

## Owned Paths

- `src/core/stage_runner.py` (canonical `BaseStage`, `STAGE_REGISTRY`,
  `register_stage`, `execute_stage_chain`, `DATA_TYPE_*` constants)
- `src/core/processing_stages.py` (legacy bridge re-exporting `BaseStage` as
  `AudioProcessingStage`)
- `src/core/stages/` (all built-in stage modules and `__init__.py`)
- `src/core/workflows/` (`base.py`, workflow modules, and `__init__.py`)
- `src/core/sample_quality.py` and `src/core/vocal_chop_evaluator.py`

## Adding or Modifying a Stage

1. Create or edit `src/core/stages/<stage_name>.py`.
2. Subclass `BaseStage` (from `src/core/stage_runner.py`; aliased as
   `AudioProcessingStage` in `src/core/processing_stages.py`).
3. Implement the required abstract properties and method:
   - `name` (unique `snake_case` string)
   - `description`
   - `input_type` and `output_type` using `DATA_TYPE_*` constants:
     - `DATA_TYPE_AUDIO_BUFFER_MONO`
     - `DATA_TYPE_AUDIO_BUFFER_STEREO`
     - `DATA_TYPE_FILE_PATH`
     - `DATA_TYPE_LIST_OF_SAMPLE_DATA`
     - `DATA_TYPE_METADATA`
     - `DATA_TYPE_MIDI_DATA`
   - `default_params` (dictionary)
   - `process(...)`
4. **Dual Registration Rule (Mandatory):**
   - Call `register_stage(YourStageClass)` at the bottom of the stage module.
   - Import the module in `src/core/stages/__init__.py`.
   - Add the class to `ensure_all_stages_registered()` in
     `src/core/stages/__init__.py` so `tests/conftest.py`'s autouse fixture can
     restore it if another test clears `STAGE_REGISTRY`.
   - *Known gap:* `VocalChopPerfectionStage` is imported at module level in
     `src/core/stages/__init__.py` but is currently omitted from
     `ensure_all_stages_registered()` — do not copy that omission for new
     stages.

## Adding or Modifying a Workflow

Workflows live in the **`src/core/workflows/`** package (the old
`src/core/workflows.py` file no longer exists).

1. Add or edit a module under `src/core/workflows/` subclassing `BaseWorkflow`
   from `src/core/workflows/base.py`.
2. Implement `name`, `description`, and `stages_definition` (list of dicts
   defining stage sequence and params).
3. Call `register_workflow(YourWorkflowClass)` (registry key is derived via
   `_camel_to_snake(class_name)`).
4. Import and export the workflow in `src/core/workflows/__init__.py`.
5. Note: `BaseWorkflow._merged_stages_definition(context)` reads
   `context['stage_param_overrides']` keyed by stage index (`int` or `str`) and
   passes unknown indexes/params through for the stage to validate.

## Testing

- Stage tests: `tests/core/stages/test_<stage>.py` (and matching `*_mutants.py`
  where present).
- Workflow tests: `tests/core/test_workflows.py` and `tests/core/workflows/`.
- Example verification:
  ```bash
  .venv/bin/python -m pytest tests/core/stages tests/core/workflows tests/core/test_workflows.py tests/core/test_stage_runner.py -q -o log_cli=false
  ```
