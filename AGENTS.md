# Project Development Plan

## Overall Strategy
The primary goal is to extend the application to support two distinct project types: **Virtual Instruments** and **Sample Packs**. This requires foundational changes to the data model and branching UI/API logic based on the selected project type.

---

## Phase 1: Foundational Changes - Project Types

1.  **Update Database Model:**
    *   Modify the `ProjectModel` in `src/database/models.py`.
    *   Add a `project_type` field (e.g., String) to distinguish between "Virtual Instrument" and "Sample Pack".

2.  **Update Project Creation (API):**
    *   Modify the `POST /projects` endpoint in `src/api/routes.py`.
    *   Require a `project_type` field in the JSON payload.

3.  **Update Project Creation (UI):**
    *   Modify the `create_project.html` template to include a dropdown or radio buttons for selecting the project type.
    *   Implement the logic in the `/ui/projects/create` route in `src/ui/routes.py` to handle the form submission and call the updated API.

---

## Phase 2: "Virtual Instrument" Workflow

This phase focuses on integrating the existing `DecentSamplerPresetGenerator`.

1.  **Create API Endpoint:**
    *   Add a new route: `POST /projects/<int:project_id>/dspreset` in `src/api/routes.py`.
    *   This endpoint will be responsible for initiating the `.dspreset` generation.
    *   It should only be available for projects with `project_type` of "Virtual Instrument".
    *   It will accept instrument metadata (name, author) and a list of sample IDs. It should also handle an optional file upload for UI artwork.

2.  **Create UI:**
    *   Create a new `generate_dspreset.html` template for a form to collect instrument metadata, select samples, and upload artwork.
    *   Add a `GET /projects/<int:project_id>/dspreset` route to `src/ui/routes.py` to render this page.
    *   Add a `POST` route to handle the form submission, which will call the new API endpoint.
    *   Update the `dashboard.html` template to show a "Generate Instrument" button/link, but *only* for "Virtual Instrument" projects.

---

## Phase 3: "Sample Pack" Workflow & Sample Librarian

This phase focuses on building out features for managing collections of samples.

1.  **Research Open-Source Sample Librarian:**
    *   Investigate existing open-source sample librarian tools.
    *   **Constraint:** The tool should be written in Python or Rust to facilitate easy integration.
    *   The goal is to find a suitable backend/frontend component to accelerate development.

2.  **Define Core Librarian Features:**
    *   **UI:** A grid or list view for browsing samples with waveform visualization.
    *   **Metadata:** Support for viewing, adding, and editing tags (e.g., "loop", "one-shot", "kick", key, BPM).
    *   **Search/Filter:** Robust filtering based on filename and metadata tags.
    *   **Audio Preview:** In-browser playback of samples.
    *   **Export:** Functionality to select multiple samples and download them as a `.zip` archive.

3.  **Propose Implementation Plan:**
    *   Based on the research, present a final plan. This will either be a plan to integrate an existing tool or a plan to build the librarian functionality from scratch.

## UI Development and Verification

- The active web UI uses Jinja templates, Tailwind CSS 3, and DaisyUI 4. Reuse `src/templates/macros/ui.html` and the shared components in `src/static/css/input.css`; Bootstrap is not installed.
- The `studio` theme is defined in `tailwind.config.js`. Rebuild the tracked stylesheet with `npm run build:css` after changing templates, styles, or theme tokens.
- Use `request.url.path` and `request.path_params` for navigation in templates; Flask's `request.path` and `request.endpoint` are not available.
- Run UI integration and real-browser tests with `.venv/bin/python -m pytest tests/ui tests/e2e -q -o log_cli=false`. The E2E fixtures start an isolated server and SQLite database with hardware libraries stubbed; Chromium must already be installed for Playwright.
- Responsive browser checks cover 320, 390, 768, and 1280 pixel widths, keyboard skip navigation, form labels, contained table overflow, and project/configuration navigation.
- Format changed Python tests with `.venv/bin/python -m black <files>` and lint with `ruff check <files>` (Ruff is available on PATH, not in the current virtualenv).

## Guided Recording Processing

- The sample-pack processing page defaults to guided loop planning (1, 2, and 4 bar phrases in 4/4). `_guided_loop_params` in `src/ui/routes.py` translates musical choices using estimated BPM for planning. Advanced mode retains typed stage overrides; guided mode uses musical presets. Guided creation goes through `/accept-loops`; the legacy `/process` submission rejects guided requests rather than silently recomputing a different plan.
- Recording `/overview`, `/source`, `/plan`, `/waveform`, `/regions`, `/audition`, and `/accept-loops` routes resolve files from project-owned recording rows. The timeline shades the planner's actual excluded gaps, reloads source detail when zooming, and supports pointer/keyboard boundary edits. Fully silent sources are not offered for loop search.
- Audition must use the real production implementation, never a separate approximation. `SlicingStage.render_loop_audio` is shared by pipeline exports and `render_loop_file`; auditions include the same seam alignment, crossfade, normalization, PCM encoding, and loop metadata. Web Audio repeats the decoded rendered WAV continuously. `/accept-loops` copies those exact audition artifacts into sample storage without re-rendering or replanning. Test both byte equality against pipeline output and byte identity between audition and saved sample.
- `src/ui/loop_audition.py` stores recording-scoped WAV artifacts and server-owned plan manifests in `data/loop_auditions`. Tokens cannot refer to another recording, and changed source revisions are rejected. Preserve relationship metadata for unchanged candidates; boundary edits retain original provenance under `planned_candidate` rather than misrepresenting old scores as current scores.
- `src/static/loop-workbench.js` invalidates plans on search changes and only re-renders on boundary or seam-setting changes; stale requests cannot replace the current audition. Tailwind scans all static JavaScript; rebuild CSS when changing its classes. Keep layout display classes inside wrappers with the `hidden` attribute, since display utilities can override native hiding.

## Loop Search and Relationships

- `LoopEvaluator.silence_top_db` (constructor, default `None`) restricts candidate search to non-silent regions via `librosa.effects.split`, so recordings with long silent gaps don't spend the candidate budget on loops spanning dead air. Both stage defaults pass `40.0`; `None` searches the whole file, and a fully silent input falls back to the whole file. `_active_regions` returns sample-index bounds; beat-grid and fallback-grid enumeration run inside each region while scoring, budgets, and families stay global over the full audio.
- `LoopEvaluator.max_raw_candidates` is the expensive-scoring budget, not an early-stop limit. Global, duration, timeline-region, and recurrence-family heaps search the full recording with bounded candidate storage; cached spectral features still scale with recording length. Tier merging seeds global/duration/regional coverage, then traverses coverage, families, and global queues by depth. Do not reintroduce a separate family-preseeding quota: depth-zero traversal already visits those family seeds in the same order. Limit traversal to populated queue depth, while retaining the early exit when the scoring budget is full.
- Candidate offers must lie within source time bounds and span at least one source sample before feature extraction. Search requires positive sample rates; timeline regions use `start_sample * 8 // len(audio)` without floating-point epsilon floors or clamps. Beat-grid tests must provide audio spanning their mocked beat positions, not one-sample placeholders.
- Recurrence families use gain-normalized, time-ordered spectral descriptors at the same loop-length scale. `recurrence_similarity` defaults to 0.97; immutable anchors prevent transitive similarity drift. Family representatives use the final heuristic score, not the coarse search score.
- `LoopDetectionResult.families` and `.containments` describe the retained inventory, including unselected alternatives. Containment links choose the nearest larger-scale temporal container, not proof of musical repetition. IDs are source/analysis-sample-rate local and family membership can change with search settings.
- Stage output and audio-analysis dictionaries expose versioned `loop_relationships` metadata. Preserve this JSON metadata when passing slices downstream; retained occurrence counts are not exhaustive recording-wide recurrence counts. Relationship intervals refer to analysis-source bounds, before downstream seam nudging or rendering.
- Verify loop changes with `.venv/bin/python -m pytest tests/core/test_loop_evaluator.py tests/core/test_loop_evaluator_mutants.py tests/core/test_audio_analysis_mutants.py tests/core/stages/test_loop_detection_stage.py tests/core/stages/test_slice_planning_stage.py tests/core/stages/test_slice_planning_mutants.py tests/core/stages/test_slicing_real_audio.py -q -o log_cli=false`.

## Mutation Verification

- The current environment has mutmut 2.5.1. It rewrites source files during testing: use a disposable worktree containing the current source and tests, never the primary dirty working tree. Use absolute paths to the primary virtualenv executables in worktrees without a `.venv`.
- Run mutmut commands serially within each worktree, including `results` and `show`; inspect its cache only after `run` exits. Preserve artifacts and restart with a fresh cache if the tool reports a cache/line synchronization error. Tool crashes, skipped mutants, and timeouts are not evidence of an assertion kill.
- Evaluator command: `.venv/bin/mutmut run --paths-to-mutate=src/core/loop_evaluator.py --runner='.venv/bin/python -m pytest --confcutdir=tests/core -x -q -p no:cacheprovider -o log_cli=false tests/core/test_loop_evaluator_mutants.py tests/core/test_loop_evaluator.py' --tests-dir=tests/core --simple-output`. The unit-only `--confcutdir` avoids unrelated hardware/stage autouse fixtures; run normal stage/integration tests separately without it.
- Adapter mutation scope is `src/core/stages/loop_detection_stage.py,src/core/stages/slice_planning_stage.py,src/core/audio_analysis.py`, with `tests/core/test_audio_analysis_mutants.py`, `tests/core/stages/test_loop_detection_stage.py`, `tests/core/stages/test_slice_planning_mutants.py`, and `tests/core/stages/test_slice_planning_stage.py` as the pytest runner targets.
- Changed-lines mode (`--use-patch-file`) requires the optional `whatthepatch` dependency, which is not installed. Do not add it silently; whole-module testing needs no extra dependency.
- Keep equivalent-mutant justifications separate from test kills. Do not add exclusions or assert private counter values just to inflate the mutation score. Existing `# pragma: no mutate` exclusions also limit the claim that can be made about the tested mutant population.
- `TestStaticAnnotations` runs a preinstalled `pyright` executable against the real evaluator source with the current interpreter and Python 3.12 compatibility. This checks non-executed local annotations and generic declarations. The test explicitly skips if Pyright is unavailable; do not claim static mutation kills from such a run. No checker is installed automatically.
- Full-budget retention tests must measure traversal work, not just the returned inventory: the admission helper independently enforces capacity. Observe the real merge-depth iterator and assert that coverage-seeded full inventories exit at the first depth check; this distinguishes `>=` from `>` and `break` from `continue` without wall-clock timing assertions.
- Mutmut caches killed statuses across additive test changes. Record the full campaign and incremental reruns honestly; do not describe an incremental rerun as an independent fresh campaign. Its timing cache does not distinguish different runners for the same test fingerprint: switching from a targeted subset back to the full evaluator runner requires a fresh full-run baseline and retries of any resulting spurious timeouts.
- `_BoundedLoopHeap` uses a per-instance monotonic iterator as its final tie-breaker. Preserve observed behavior: newest-first ordering for exact-priority ties, oldest-first eviction among tied minima, and no replacement on equal-priority offers when full. Test ordering and retained object ownership, not private sequence values.
- Keep the fallback-search progress contract before other search calls in the mutation runner: otherwise a broken increment can hang an earlier test before the progress assertion executes. RMS equality at `1e-10` is reachable using constant one-sample frames; do not assume floating-point thresholds are unreachable.
- For branch coverage, use `coverage run --branch --source=src/core -m pytest ...` and filter the four loop modules in `coverage report`. Directory-based source selection avoids importing optional stage dependencies before test stubs are configured; module-based selection produced NumPy re-import collection errors in this environment.
