# Mutation Verification Runbook (`mutmut 2.5.1`)

Detailed constraints for running mutation campaigns in Sample Orchestrator.

## Worktree & Cache Safety

- The current environment has **mutmut 2.5.1**, which rewrites source files in
  place during testing. Always run in a **disposable git worktree** containing
  the current source and tests — never in the primary dirty working tree.
- In worktrees without a `.venv`, invoke the primary virtualenv executables by
  absolute path.
- Run mutmut commands **serially** within each worktree, including `results`
  and `show`; inspect its cache only after `run` exits.
- Preserve artifacts and restart with a fresh cache if the tool reports a
  cache/line synchronization error.
- Tool crashes, skipped mutants, and timeouts are **not** evidence of an
  assertion kill.

## Scopes & Exact Commands

### Evaluator (`src/core/loop_evaluator.py`)

```bash
.venv/bin/mutmut run \
  --paths-to-mutate=src/core/loop_evaluator.py \
  --runner='.venv/bin/python -m pytest --confcutdir=tests/core -x -q -p no:cacheprovider -o log_cli=false tests/core/test_loop_evaluator_mutants.py tests/core/test_loop_evaluator.py' \
  --tests-dir=tests/core \
  --simple-output
```

The unit-only `--confcutdir=tests/core` avoids unrelated hardware/stage
autouse fixtures; run normal stage and integration tests separately without it.

### Loop Adapters

- `--paths-to-mutate`:
  `src/core/stages/loop_detection_stage.py,src/core/stages/slice_planning_stage.py,src/core/audio_analysis.py`
- Pytest runner targets:
  - `tests/core/test_audio_analysis_mutants.py`
  - `tests/core/stages/test_loop_detection_stage.py`
  - `tests/core/stages/test_slice_planning_mutants.py`
  - `tests/core/stages/test_slice_planning_stage.py`

### Changed-Lines Mode

`--use-patch-file` requires the optional `whatthepatch` dependency, which is
**not** installed. Do not add it silently; whole-module testing needs no extra
dependency.

## Reporting & Test-Design Rules

- Keep equivalent-mutant justifications separate from test kills.
- Do not add exclusions or assert private counter values just to inflate the
  mutation score. Existing `# pragma: no mutate` exclusions also limit the
  claim that can be made about the tested mutant population.
- **Full-budget retention tests** must measure traversal work, not just the
  returned inventory: the admission helper independently enforces capacity.
  Observe the real merge-depth iterator and assert that coverage-seeded full
  inventories exit at the first depth check; this distinguishes `>=` from `>`
  and `break` from `continue` without wall-clock timing assertions.
- **Incremental vs. fresh runs:** Mutmut caches killed statuses across additive
  test changes. Record the full campaign and incremental reruns honestly; do
  not describe an incremental rerun as an independent fresh campaign.
- **Timing cache caveat:** Mutmut's timing cache does not distinguish different
  runners for the same test fingerprint. Switching from a targeted subset back
  to the full evaluator runner requires a fresh full-run baseline and retries
  of any resulting spurious timeouts.
- **`_BoundedLoopHeap` tie-breaking:** Uses a per-instance monotonic iterator as
  its final tie-breaker. Preserve observed behavior: newest-first ordering for
  exact-priority ties, oldest-first eviction among tied minima, and no
  replacement on equal-priority offers when full. Test ordering and retained
  object ownership, not private sequence values.
- **Runner ordering & thresholds:** Keep the fallback-search progress contract
  before other search calls in the mutation runner; otherwise a broken
  increment can hang an earlier test before the progress assertion executes.
  RMS equality at `1e-10` is reachable using constant one-sample frames; do not
  assume floating-point thresholds are unreachable.
- **Static checks:** `TestStaticAnnotations` runs a preinstalled `pyright`
  executable against the real evaluator source (Python 3.12 compatibility). It
  skips if Pyright is unavailable — do not claim static mutation kills from a
  skipped run.
