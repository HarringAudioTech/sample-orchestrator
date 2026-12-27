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

from src.core.passage_chunker import ChunkingConfig, detect_passages, write_passage_wav
from src.database.models import ProcessingJobModel, RecordingModel, SampleModel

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
) -> ProcessingJobModel:
    """Create and schedule a silence-chunking job for an uploaded recording."""
    if recording.recording_role != "upload":
        raise ValueError("Cannot chunk a derived passage chunk")
    if not Path(recording.file_path).is_file():
        raise FileNotFoundError(f"Recording file not found: {recording.file_path}")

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

    params = {**dataclasses.asdict(config), "replace_existing": replace_existing}
    job = ProcessingJobModel(
        project_id=recording.project_id,
        recording_id=recording.id,
        job_type="silence_chunking",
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
                    has_samples = (
                        session.exec(
                            select(SampleModel.id).where(
                                SampleModel.recording_id == chunk.id
                            )
                        ).first()
                        is not None
                    )
                    if has_samples:
                        preserved_count += 1
                    else:
                        if chunk.file_path:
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
                }
                for p in detection.passages
            ],
            "chunk_ids": [],
            "chunk_count": 0,
            "preserved_count": preserved_count,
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
                job.message = (
                    f"Found {len(detection.passages)} passages — extracting WAV files…"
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
            dest_path = chunk_dir / f"chunk_{passage.index:03d}.wav"
            info = write_passage_wav(parent_path, passage, dest_path)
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
                },
                "detected_bpm": info["detected_bpm"],
                "raw_bpm": info["raw_bpm"],
                "bpm_snapped": info["bpm_snapped"],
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
                    recording_role="passage_chunk",
                    name=f"{parent_name} — Passage {passage.index:02d}",
                    file_path=str(dest_path),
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
                    job.message = (
                        f"Extracted passage {i}/{total_passages} "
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
                job.message = (
                    f"Split into {len(chunk_ids)} passages "
                    f"({detection.silence_removed_seconds:.1f}s of silence removed)."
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
