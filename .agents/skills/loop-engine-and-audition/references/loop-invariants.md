# Loop Search, Relationships & Guided Processing Invariants

## Guided Recording Processing

- The sample-pack processing page defaults to guided loop planning (1, 2, and 4
  bar phrases in 4/4). `_guided_loop_params` in `src/ui/routes.py` translates
  musical choices using estimated BPM for planning. Advanced mode retains typed
  stage overrides; guided mode uses musical presets. Guided creation goes
  through `/accept-loops`; the legacy `/process` submission rejects guided
  requests rather than silently recomputing a different plan.
- Recording `/overview`, `/source`, `/plan`, `/waveform`, `/regions`,
  `/audition`, and `/accept-loops` routes resolve files from project-owned
  recording rows. The timeline shades the planner's actual excluded gaps,
  reloads source detail when zooming, and supports pointer/keyboard boundary
  edits. Fully silent sources are not offered for loop search.
- Audition must use the real production implementation, never a separate
  approximation. `SlicingStage.render_loop_audio` is shared by pipeline exports
  and `render_loop_file`; auditions include the same seam alignment, crossfade,
  normalization, PCM encoding, and loop metadata. Web Audio repeats the decoded
  rendered WAV continuously. `/accept-loops` copies those exact audition
  artifacts into sample storage without re-rendering or replanning. Test both
  byte equality against pipeline output and byte identity between audition and
  saved sample.
- `src/ui/loop_audition.py` stores recording-scoped WAV artifacts and
  server-owned plan manifests in `data/loop_auditions`. Tokens cannot refer to
  another recording, and changed source revisions are rejected. Preserve
  relationship metadata for unchanged candidates; boundary edits retain original
  provenance under `planned_candidate` rather than misrepresenting old scores as
  current scores.
- `src/static/loop-workbench.js` invalidates plans on search changes and only
  re-renders on boundary or seam-setting changes; stale requests cannot replace
  the current audition. Tailwind scans all static JavaScript; rebuild CSS when
  changing its classes. Keep layout display classes inside wrappers with the
  `hidden` attribute, since display utilities can override native hiding.

## Loop Search and Relationships

- `LoopEvaluator.silence_top_db` (constructor, default `None`) restricts
  candidate search to non-silent regions via `librosa.effects.split`, so
  recordings with long silent gaps don't spend the candidate budget on loops
  spanning dead air. Both stage defaults pass `40.0`; `None` searches the whole
  file, and a fully silent input falls back to the whole file. `_active_regions`
  returns sample-index bounds; beat-grid and fallback-grid enumeration run
  inside each region while scoring, budgets, and families stay global over the
  full audio.
- `LoopEvaluator.max_raw_candidates` is the expensive-scoring budget, not an
  early-stop limit. Global, duration, timeline-region, and recurrence-family
  heaps search the full recording with bounded candidate storage; cached
  spectral features still scale with recording length. Tier merging seeds
  global/duration/regional coverage, then traverses coverage, families, and
  global queues by depth. **Do not reintroduce a separate family-preseeding
  quota:** depth-zero traversal already visits those family seeds in the same
  order. Limit traversal to populated queue depth, while retaining the early
  exit when the scoring budget is full.
- Candidate offers must lie within source time bounds and span at least one
  source sample before feature extraction. Search requires positive sample
  rates; timeline regions use `start_sample * 8 // len(audio)` without
  floating-point epsilon floors or clamps. Beat-grid tests must provide audio
  spanning their mocked beat positions, not one-sample placeholders.
- Recurrence families use gain-normalized, time-ordered spectral descriptors at
  the same loop-length scale. `recurrence_similarity` defaults to `0.97`;
  immutable anchors prevent transitive similarity drift. Family
  representatives use the final heuristic score, not the coarse search score.
- `LoopDetectionResult.families` and `.containments` describe the retained
  inventory, including unselected alternatives. Containment links choose the
  nearest larger-scale temporal container, not proof of musical repetition. IDs
  are source/analysis-sample-rate local and family membership can change with
  search settings.
- Stage output and audio-analysis dictionaries expose versioned
  `loop_relationships` metadata. Preserve this JSON metadata when passing slices
  downstream; retained occurrence counts are not exhaustive recording-wide
  recurrence counts. Relationship intervals refer to analysis-source bounds,
  before downstream seam nudging or rendering.
