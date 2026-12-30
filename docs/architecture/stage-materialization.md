# Stage Materialization Policy (ADR)

**Status:** Accepted (Phase B1)  
**Context:** Sample Orchestrator transforms long hardware/DAW recordings into curated, BPM-locked loop packs. Eagerly writing WAV files at every intermediate stage multiplies disk usage, slows re-parameterization, and makes parallel unattended background passes riskier and harder to clean up. At the same time, auditions and exported samples must remain byte-identical.

## Decision

Keep every intermediate stage **virtual in SQLite** (span references into the immutable upload plus persisted analysis metadata) until the user deliberately materializes finished audio artifacts or a documented technical requirement forces an earlier PCM cache.

| Stage | Default Output | Persisted in SQLite Immediately? | Disk WAV Created? | Why This Choice | Trigger to Change |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0. Upload** | Source `RecordingModel` (`recording_role="upload"`) | Yes | **Yes** (immutable source) | Canonical source of truth; never mutated. WAV, AIFF, and FLAC support O(1) frame-accurate `soundfile` seeks, enabling zero-copy virtual spans downstream. | If non-seekable compressed formats (e.g., VBR MP3, M4A) become common, decode once on ingest to a seekable PCM cache so spans remain sample-accurate. |
| **1. Silence Passage Detection** | Virtual `RecordingModel` spans (`recording_role="passage_chunk"`, `is_materialized=False`, `file_path=""`, `source_start_time`, `source_end_time`, `padded_start_time`, `padded_end_time`, BPM + confidence) | Yes (plus timeline peaks/RMS) | **No** (opt-in) | Zero disk duplication; re-chunking costs 0 bytes and completes in seconds; safe for parallel unattended runs. Explicit **"Materialize Passage WAVs"** remains available, and existing materialized Phase A chunks (`is_materialized=True`) stay fully supported. | Materialize by default only if external CLI tools require standalone passage files on disk or if seeking latency over network storage becomes a bottleneck. |
| **2. Exhaustive Extraction (Pass 1 + Pass 2)** | Virtual `LoopCandidateModel` rows (`loop_candidates`) | Yes (committed per passage) | **No** | Exhaustive two-pass runs yield hundreds of candidates per upload. Storing bounds, scores, and compact fingerprints avoids disk bloat and keeps heuristic tuning instantaneous. | Add a disk feature cache (e.g., `.npz` STFT/CQT/chroma) only if re-scoring/re-clustering latency exceeds acceptable interactive thresholds. |
| **3. Pluggable Relation Grouping** | `LoopRelationEdgeModel`, `LoopClusterModel`, `LoopClusterMemberModel` (within-passage & cross-passage across the entire upload) | Yes | **No** | Purely analytical over stored candidate descriptors and fingerprints. New detectors can be added and re-run without touching source audio. | None expected; grouping should stay database-backed and audio-write-free. |
| **4. Audition & Seam Inspection** | On-demand render cache (`data/loop_auditions/`) | Seam settings, boundary edits, notes, and triage persisted immediately to SQLite | Temp WAV on play only | Preserves the byte-identical audition-to-export invariant by routing through `SlicingStage.render_loop_file` using span-seeking reads (`[span_offset_sec, span_end_sec]`) instead of loading a 30+ min upload into RAM. | Add periodic LRU eviction for `data/loop_auditions/` if temporary audition caches grow large. |
| **5. Export / Materialize Samples** | Materialized `SampleModel` + WAV (`data/samples/` or pack export) | Yes (`samples` row + `candidate.triage_status="exported"`, `sample_id` FK) | **Yes** (deliberate trigger) | User explicitly promotes auditioned loops (copying exact audition WAVs without re-rendering) with full provenance to upload, passage, candidate, and cluster. | Future Phase D pack-export bundles can export directly from materialized `SampleModel` files or materialize on demand into pack directories. |

## Safety & Invariants

1. **Virtual passages never store the parent `file_path`.** They store `file_path=""` and resolve audio through `src/core/audio_span.py:resolve_recording_span(db, recording)` so no legacy deletion or cleanup routine can ever unlink the parent upload WAV.
2. **Span-local coordinates match materialized WAVs.** For a virtual passage spanning `[padded_start_time, padded_end_time]` of its parent upload, `SlicingStage.render_loop_file(..., span_offset_sec=..., span_end_sec=...)` reads only that window and evaluates loop bounds relative to the span start—matching a materialized passage WAV sample-for-sample.
3. **Preservation contract.** Candidate/passage records carrying user intent (`starred`, `kept`, `exported`, custom seam settings, edited boundaries, notes, or linked `SampleModel` rows) are preserved by default on re-runs. Force-replacing them requires confirming a preflight impact report itemized via `src/core/preservation_service.py`.
4. **Backward compatibility.** Existing Phase A `RecordingModel` chunks (`is_materialized=True` with real WAV paths) continue to work identically alongside new virtual passages.

## Cost & Change-Impact Estimates

- **Storage per 30-min 24-bit/44.1 kHz stereo upload (~476 MB):**
  - Materialized Phase A chunks: ~476 MB–950 MB (duplicate PCM across passages + padding).
  - Virtual Phase B1 passages + exhaustive candidates + clusters: **0 MB extra WAVs** (a few MB of SQLite rows).
- **Re-chunking / re-extraction cost:**
  - Virtual: metadata scan + DB upsert of unprotected rows only.
  - Switching a stage back to materialized: add disk write I/O (`~2x` runtime), cleanup logic on re-run, and extra orphaned-file handling.
