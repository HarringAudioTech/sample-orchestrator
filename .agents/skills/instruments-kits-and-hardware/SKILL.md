---
name: instruments-kits-and-hardware
description: >-
  Guidelines for Decent Sampler .dspreset export, Construction Kit manifests,
  and hardware or private-library integrations (amanuensis, patchlab, mido,
  soundcard). Use when editing dspreset_generator.py, manifest_evaluator.py,
  construction_kit_exporter.py, amanuensis_service.py, patchlab_service.py,
  midi_capture.py, audio_recorder.py, or loop_orchestrator.py.
---

# Instruments, Kits, and Hardware

## Owned Paths

- **Virtual Instruments (Decent Sampler):** `src/core/dspreset_generator.py`,
  `src/core/stages/decent_sampler_export_stage.py`, `src/core/instrument_data.py`
- **Construction Kits & Manifests:** `src/core/manifest_evaluator.py`,
  `src/core/construction_kit_exporter.py`, `src/ui/manifest_routes.py`
- **Hardware & Private Integrations:** `src/core/amanuensis_service.py`,
  `src/core/patchlab_service.py`, `src/core/midi_capture.py`,
  `src/core/audio_recorder.py`, `src/core/loop_orchestrator.py`

## Hardware & Private-Dependency Boundary

- `tests/conftest.py` globally stubs `patchlab`, `soundcard`, `mido`, and
  `mido.ports` with `MagicMock` before imports so tests run without physical
  MIDI or audio devices.
- `amanuensis` and `patchlab` are optional/private git dependencies (commented
  out in `pyproject.toml`). Keep service modules import-safe and all unit tests
  runnable without live devices or private network access.

## Subsystem Notes

- **Decent Sampler (`.dspreset`):** XML preset generation maps samples via
  `VelocityGroupModel` and `SampleMappingItemModel` (key range, root note,
  velocity bounds). Only `virtual_instrument` projects expose preset settings.
- **Construction Kits & Manifests:** `ManifestModel` owns `ManifestRuleModel`
  entries whose `required_tags_json` is parsed via `_json_dict_field`. Keep
  manifest evaluation and archive export aligned with `SampleModel.meta_data`.
- **Loop Orchestration & Capture:** `loop_orchestrator.py` coordinates
  `amanuensis_service.py` (musical IR generation configs) with
  `patchlab_service.py` / `midi_capture.py` / `audio_recorder.py` (rendering
  configs).

## Verification

Run the relevant slice:

```bash
# Decent Sampler
.venv/bin/python -m pytest tests/core/test_dspreset_generator_mutants.py tests/core/stages/test_decent_sampler_export_stage.py tests/ui/test_dspreset_routes.py -q -o log_cli=false

# Construction Kits & Manifests
.venv/bin/python -m pytest tests/core/test_manifest_evaluator.py tests/core/test_construction_kit_exporter.py tests/ui/test_construction_kit_routes.py tests/ui/test_manifest_routes_mutants.py -q -o log_cli=false

# Hardware & Orchestration Services
.venv/bin/python -m pytest tests/core/test_amanuensis_service.py tests/core/test_patchlab_service.py tests/core/test_midi_capture.py tests/core/test_audio_recorder.py tests/core/test_loop_orchestrator.py -q -o log_cli=false
```
