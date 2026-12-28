"""Async background job runner for silence-based passage chunking."""

from __future__ import annotations

import dataclasses
import json
import logging
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from sqlmodel import Session, select

from src.core.audio_span import analyze_passage_span
from src.core.passage_chunker import (
    ChunkingConfig,
    DetectedPassage,
    detect_passages,
    write_passage_wav,
)
from src.core.preservation_service import (
    PreservationConflictError,
    analyze_upload_rechunk_impact,
    is_passage_protected,
    verify_confirmation_token,
)
from src.database.models import (
    LoopCandidateModel,
    LoopClusterMemberModel,
    LoopClusterModel,
    LoopRelationEdgeModel,
    ProcessingJobModel,
    RecordingModel,
)

logger = logging.getLogger(__name__)

CHUNK_ROOT = Path("data/uploads")

_executor_lock = threading.Lock()
_executor: ThreadPoolExecutor | None = None


def _get_executor() -> ThreadPoolExecutor:
    """Return the lazily initialized passage-chunker thread pool."""
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="passage-chunker"
            )
        return _executor


def shutdown_chunking_executor() -> None:
    """Gracefully shut down the background chunking executor on app exit."""
    global _executor
    with _executor_lock:
        if _executor is not None:
            _executor.shutdown(wait=False, cancel_futures=False)
            _executor = None


def enqueue_chunking_job(
    db: Session,
    recording: RecordingModel,
    config: ChunkingConfig,
    replace_existing: bool = True,
    run_sync: bool = False,
    materialize_wavs: bool = False,
    force_replace_all: bool = False,
    confirmation_token: str | None = None,
) -> ProcessingJobModel:
    """Create and schedule a silence-chunking job for an uploaded recording."""
    if recording.recording_role != "upload":
        raise ValueError("Cannot chunk a derived passage chunk")
    if not Path(recording.file_path).is_file():
        raise FileNotFoundError(f"Recording file not found: {recording.file_path}")

    if replace_existing and force_replace_all and recording.id is not None:
        impact = analyze_upload_rechunk_impact(db, recording.id, force_replace_all=True)
        if impact.has_at_risk_work and not verify_confirmation_token(
            impact, confirmation_token
        ):
            raise PreservationConflictError(impact)

    active_job = db.exec(
        select(ProcessingJobModel)
        .where(
            ProcessingJobModel.recording_id == recording.id,
            ProcessingJobModel.job_type == "silence_chunking",
            ProcessingJobModel.status.in_(("queued", "running")),
        )
        .order_by(ProcessingJobModel.id.desc())
    ).first()
    if active_job is not None:
        return active_job

    params = {
        **dataclasses.asdict(config),
        "replace_existing": replace_existing,
        "materialize_wavs": materialize_wavs,
        "force_replace_all": force_replace_all,
    }
    job = ProcessingJobModel(
        project_id=recording.project_id,
        recording_id=recording.id,
        job_type="silence_chunking",
        stage_name="silence_chunking",
        status="queued",
        progress=0.0,
        message="Queued for silence-based passage chunking",
        params_json=json.dumps(params),
    )
    recording.status = "chunking"
    db.add(job)
    db.add(recording)
    db.commit()
    db.refresh(job)

    bind = db.get_bind()
    if run_sync:
        execute_chunking_job(job.id, bind)
        db.refresh(job)
        db.refresh(recording)
        return job

    url = getattr(bind, "url", None)
    db_name = getattr(url, "database", None) if url is not None else None
    if url is not None and db_name not in (None, "", ":memory:"):
        repo_root = Path(__file__).resolve().parents[2]
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "src.core.chunking_worker",
                str(job.id),
                url.render_as_string(hide_password=False),
                str(CHUNK_ROOT),
            ],
            cwd=str(repo_root),
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return job

    _get_executor().submit(execute_chunking_job, job.id, bind)
    return job


def execute_chunking_job(job_id: int, bind: Any) -> None:
    """Run silence-based passage detection and write child RecordingModel chunks."""
    try:
        with Session(bind) as session:
            job = session.get(ProcessingJobModel, job_id)
            if job is None or job.recording_id is None:
                return
            parent = session.get(RecordingModel, job.recording_id)
            if parent is None:
                job.status = "failed"
                job.error_message = "Parent recording not found"
                job.message = "Chunking failed: parent recording not found"
                session.add(job)
                session.commit()
                return
            parent_id = parent.id
            parent_name = parent.name
            parent_path = parent.file_path
            project_id = parent.project_id
            raw_params = job.params
            replace_existing = bool(raw_params.pop("replace_existing", True))
            materialize_wavs = bool(raw_params.pop("materialize_wavs", False))
            force_replace_all = bool(raw_params.pop("force_replace_all", False))
            config = ChunkingConfig(**raw_params)

            job.status = "running"
            job.progress = 0.02
            job.message = "Scanning audio noise floor and silence gaps…"
            session.add(job)
            session.commit()

        last_pct = 0.0

        def on_progress(frac: float, msg: str) -> None:
            nonlocal last_pct
            scaled = 0.02 + 0.28 * max(0.0, min(1.0, frac))
            if scaled - last_pct < 0.05 and frac < 1.0:
                return
            last_pct = scaled
            with Session(bind) as session:
                cur = session.get(ProcessingJobModel, job_id)
                if cur is not None:
                    cur.progress = scaled
                    cur.message = msg
                    session.add(cur)
                    session.commit()

        detection = detect_passages(parent_path, config, progress_cb=on_progress)

        preserved_count = 0
        if replace_existing:
            with Session(bind) as session:
                existing_chunks = session.exec(
                    select(RecordingModel).where(
                        RecordingModel.parent_recording_id == parent_id
                    )
                ).all()
                for chunk in existing_chunks:
                    if chunk.id is None:
                        continue
                    has_exported_sample = False
                    if force_replace_all:
                        from src.database.models import SampleModel

                        has_exported_sample = (
                            session.exec(
                                select(SampleModel.id).where(
                                    SampleModel.recording_id == chunk.id
                                )
                            ).first()
                            is not None
                        )
                    should_preserve = (
                        has_exported_sample
                        if force_replace_all
                        else is_passage_protected(session, chunk.id)
                    )
                    if should_preserve:
                        preserved_count += 1
                        continue
                    # Remove unexported candidates/edges/cluster memberships tied to this chunk.
                    chunk_candidates = session.exec(
                        select(LoopCandidateModel).where(
                            LoopCandidateModel.passage_recording_id == chunk.id
                        )
                    ).all()
                    cand_ids = [c.id for c in chunk_candidates if c.id is not None]
                    if cand_ids:
                        for member in session.exec(
                            select(LoopClusterMemberModel).where(
                                LoopClusterMemberModel.candidate_id.in_(cand_ids)
                            )
                        ).all():
                            session.delete(member)
                        for edge in session.exec(
                            select(LoopRelationEdgeModel).where(
                                (
                                    LoopRelationEdgeModel.source_candidate_id.in_(
                                        cand_ids
                                    )
                                )
                                | (
                                    LoopRelationEdgeModel.target_candidate_id.in_(
                                        cand_ids
                                    )
                                )
                            )
                        ).all():
                            session.delete(edge)
                        for cluster in session.exec(
                            select(LoopClusterModel).where(
                                LoopClusterModel.passage_recording_id == chunk.id
                            )
                        ).all():
                            session.delete(cluster)
                        for cand in chunk_candidates:
                            session.delete(cand)
                    if chunk.is_materialized and chunk.file_path:
                        Path(chunk.file_path).unlink(missing_ok=True)
                    session.delete(chunk)
                session.commit()

        base_result: dict[str, Any] = {
            "duration": detection.duration,
            "noise_floor_db": detection.noise_floor_db,
            "threshold_enter_db": detection.threshold_enter_db,
            "threshold_exit_db": detection.threshold_exit_db,
            "total_active_seconds": detection.total_active_seconds,
            "silence_removed_seconds": detection.silence_removed_seconds,
            "timeline_peaks": detection.timeline_peaks,
            "timeline_rms_db": detection.timeline_rms_db,
            "silence_gaps": [[s, e] for s, e in detection.silence_gaps],
            "planned_passages": [
                {
                    "index": p.index,
                    "active_start": p.active_start,
                    "active_end": p.active_end,
                    "padded_start": p.padded_start,
                    "padded_end": p.padded_end,
                    "duration": p.duration,
                    "rms_db": p.rms_db,
                    "peak_db": p.peak_db,
                    "split_reason": p.split_reason,
                }
                for p in detection.passages
            ],
            "tempo_splits_count": detection.tempo_splits_count,
            "chunk_ids": [],
            "chunk_count": 0,
            "preserved_count": preserved_count,
            "materialized": materialize_wavs,
            "silent": detection.silent,
            "single_continuous": detection.single_continuous,
        }

        if detection.silent:
            with Session(bind) as session:
                job = session.get(ProcessingJobModel, job_id)
                parent = session.get(RecordingModel, parent_id)
                if job is not None:
                    job.status = "completed"
                    job.progress = 1.0
                    job.message = "No audible passages found above silence threshold."
                    job.result_json = json.dumps(base_result)
                    session.add(job)
                if parent is not None:
                    parent.status = "uploaded"
                    session.add(parent)
                session.commit()
            return

        if detection.single_continuous:
            with Session(bind) as session:
                job = session.get(ProcessingJobModel, job_id)
                parent = session.get(RecordingModel, parent_id)
                if job is not None:
                    job.status = "completed"
                    job.progress = 1.0
                    job.message = "Recording is one continuous passage (no extended silence to split)."
                    base_result["silence_removed_seconds"] = 0.0
                    job.result_json = json.dumps(base_result)
                    session.add(job)
                if parent is not None:
                    parent.status = "uploaded"
                    session.add(parent)
                session.commit()
            return

        # Persist full timeline & planned passages immediately so the UI renders the map live.
        with Session(bind) as session:
            job = session.get(ProcessingJobModel, job_id)
            if job is not None:
                job.progress = 0.30
                action_label = (
                    "extracting WAV files…"
                    if materialize_wavs
                    else "creating virtual passage spans…"
                )
                job.message = (
                    f"Found {len(detection.passages)} passages — {action_label}"
                )
                job.result_json = json.dumps(base_result)
                session.add(job)
                session.commit()

        chunk_dir = (
            CHUNK_ROOT / f"project_{project_id}" / "chunks" / f"recording_{parent_id}"
        )
        chunk_ids: list[int] = []
        total_passages = len(detection.passages)
        for i, passage in enumerate(detection.passages, start=1):
            if materialize_wavs:
                dest_path = chunk_dir / f"chunk_{passage.index:03d}.wav"
                info = write_passage_wav(parent_path, passage, dest_path)
                child_file_path = str(dest_path)
                bpm_confidence = float(info["bpm_confidence"])
                needs_bpm_review = bool(info["needs_bpm_review"])
            else:
                info = analyze_passage_span(parent_path, passage)
                child_file_path = ""
                bpm_confidence = float(info["bpm_confidence"])
                needs_bpm_review = bool(info["needs_bpm_review"])
            meta = {
                "provenance": {
                    "parent_recording_id": parent_id,
                    "parent_name": parent_name,
                    "chunk_index": passage.index,
                    "active_start": passage.active_start,
                    "active_end": passage.active_end,
                    "padded_start": passage.padded_start,
                    "padded_end": passage.padded_end,
                    "pad_pre_seconds": passage.active_start - passage.padded_start,
                    "pad_post_seconds": passage.padded_end - passage.active_end,
                    "split_reason": passage.split_reason,
                },
                "detected_bpm": info["detected_bpm"],
                "raw_bpm": info["raw_bpm"],
                "bpm_snapped": info["bpm_snapped"],
                "bpm_confidence": bpm_confidence,
                "needs_bpm_review": needs_bpm_review,
                "tempo_candidates": list(info.get("tempo_candidates") or []),
                "bpm_grid_lock": float(info.get("bpm_grid_lock", 0.0)),
                "bpm_grid_error_ms": info.get("bpm_grid_error_ms"),
                "bpm_grid_drift_ms": info.get("bpm_grid_drift_ms"),
                "rms_db": passage.rms_db,
                "peak_db": passage.peak_db,
            }
            with Session(bind) as session:
                child = RecordingModel(
                    project_id=project_id,
                    parent_recording_id=parent_id,
                    chunk_index=passage.index,
                    source_start_time=passage.active_start,
                    source_end_time=passage.active_end,
                    padded_start_time=passage.padded_start,
                    padded_end_time=passage.padded_end,
                    recording_role="passage_chunk",
                    is_materialized=materialize_wavs,
                    bpm_confidence=bpm_confidence,
                    needs_bpm_review=needs_bpm_review,
                    name=f"{parent_name} — Passage {passage.index:02d}",
                    file_path=child_file_path,
                    file_size_bytes=info["file_size_bytes"],
                    duration=info["duration"],
                    sample_rate=info["sample_rate"],
                    channels=info["channels"],
                    file_format="wav",
                    status="chunk_ready",
                    metadata_json=json.dumps(meta),
                )
                session.add(child)
                session.flush()
                chunk_ids.append(child.id)
                base_result["chunk_ids"] = list(chunk_ids)
                base_result["chunk_count"] = len(chunk_ids)

                job = session.get(ProcessingJobModel, job_id)
                if job is not None:
                    job.progress = 0.30 + 0.70 * (i / total_passages)
                    verb = "Extracted" if materialize_wavs else "Indexed"
                    job.message = (
                        f"{verb} passage {i}/{total_passages} "
                        f"({passage.duration:.1f}s, ~{info['detected_bpm']:.0f} BPM)"
                    )
                    job.result_json = json.dumps(base_result)
                    session.add(job)
                session.commit()

        with Session(bind) as session:
            job = session.get(ProcessingJobModel, job_id)
            parent = session.get(RecordingModel, parent_id)
            if job is not None:
                job.status = "completed"
                job.progress = 1.0
                preserved_note = (
                    f" ({preserved_count} earlier passage(s) with samples kept)"
                    if preserved_count
                    else ""
                )
                tempo_note = (
                    f", {detection.tempo_splits_count} tempo-change split"
                    f"{'s' if detection.tempo_splits_count != 1 else ''}"
                    if detection.tempo_splits_count
                    else ""
                )
                job.message = (
                    f"Split into {len(chunk_ids)} passages "
                    f"({detection.silence_removed_seconds:.1f}s of silence removed{tempo_note})."
                    f"{preserved_note}"
                )
                base_result["chunk_ids"] = chunk_ids
                base_result["chunk_count"] = len(chunk_ids)
                job.result_json = json.dumps(base_result)
                session.add(job)
            if parent is not None:
                parent.status = "chunked"
                session.add(parent)
            session.commit()
    except Exception as exc:
        logger.exception("Chunking job %s failed", job_id)
        with Session(bind) as session:
            job = session.get(ProcessingJobModel, job_id)
            if job is not None:
                job.status = "failed"
                job.error_message = str(exc)
                job.message = f"Chunking failed: {exc}"
                session.add(job)
                if job.recording_id is not None:
                    parent = session.get(RecordingModel, job.recording_id)
                    if parent is not None:
                        parent.status = "chunk_failed"
                        session.add(parent)
            session.commit()


def materialize_upload_passages(
    db: Session,
    upload: RecordingModel,
    passage_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Write standalone WAV files on disk for virtual passages of an upload."""
    if upload.recording_role != "upload":
        raise ValueError("Can only materialize passages for a parent upload recording")
    if not upload.file_path or not Path(upload.file_path).is_file():
        raise FileNotFoundError(f"Parent recording file not found: {upload.file_path}")

    stmt = (
        select(RecordingModel)
        .where(RecordingModel.parent_recording_id == upload.id)
        .order_by(RecordingModel.chunk_index)
    )
    chunks = list(db.exec(stmt).all())
    if passage_ids is not None:
        wanted = set(passage_ids)
        chunks = [c for c in chunks if c.id in wanted]

    chunk_dir = (
        CHUNK_ROOT
        / f"project_{upload.project_id}"
        / "chunks"
        / f"recording_{upload.id}"
    )
    materialized_ids: list[int] = []
    already_materialized_count = 0
    for chunk in chunks:
        if (
            chunk.is_materialized
            and chunk.file_path
            and Path(chunk.file_path).is_file()
        ):
            already_materialized_count += 1
            continue
        meta = chunk.meta_data
        idx = int(chunk.chunk_index or 1)
        p_start = chunk.effective_span_start
        p_end = chunk.effective_span_end
        if p_end is None:
            p_end = p_start + float(chunk.duration or 0.0)
        passage = DetectedPassage(
            index=idx,
            active_start=float(chunk.source_start_time or p_start),
            active_end=float(chunk.source_end_time or p_end),
            padded_start=p_start,
            padded_end=p_end,
            duration=max(0.0, p_end - p_start),
            rms_db=float(meta.get("rms_db", -24.0)),
            peak_db=float(meta.get("peak_db", -6.0)),
        )
        dest_path = chunk_dir / f"chunk_{idx:03d}.wav"
        info = write_passage_wav(upload.file_path, passage, dest_path)
        chunk.file_path = str(dest_path)
        chunk.file_size_bytes = info["file_size_bytes"]
        chunk.duration = info["duration"]
        chunk.sample_rate = info["sample_rate"]
        chunk.channels = info["channels"]
        chunk.is_materialized = True
        db.add(chunk)
        if chunk.id is not None:
            materialized_ids.append(chunk.id)
    db.commit()
    return {
        "materialized_count": len(materialized_ids),
        "already_materialized_count": already_materialized_count,
        "passage_ids": materialized_ids,
    }
