"""Data-related UI routes for the sample orchestrator using FastAPI and SQLModel."""

import mimetypes
import os
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select

from src.database.models import ProcessingJobModel, RecordingModel, SampleModel
from src.database.utils import get_db
from src.ui.template_helpers import asset_version, build_passage_timeline_svg

templates = Jinja2Templates(directory="src/templates")
templates.env.globals["asset_v"] = asset_version
data_router = APIRouter(prefix="/ui/projects/{project_id}", tags=["Data"])


@data_router.get("/recordings/{recording_id}", response_class=HTMLResponse)
def view_recording(
    project_id: int, recording_id: int, request: Request, db: Session = Depends(get_db)
):
    """Renders the page for viewing a single recording, its chunks, and its samples."""
    recording = db.get(RecordingModel, recording_id)
    if not recording or recording.project_id != project_id:
        raise HTTPException(
            status_code=404, detail=f"Recording with ID {recording_id} not found."
        )

    # Explicitly query for samples
    statement = select(SampleModel).where(SampleModel.recording_id == recording_id)
    samples = db.exec(statement).all()

    parent_recording = None
    prev_chunk = None
    next_chunk = None
    child_chunks: list[RecordingModel] = []
    chunk_sample_counts: dict[int, int] = {}
    latest_chunk_job = None
    previous_chunk_job = None
    timeline_svg_inner = ""
    level_svg_inner = ""
    chunk_form_defaults = {
        "min_silence_seconds": 2.0,
        "min_chunk_seconds": 1.5,
        "pad_seconds": 0.25,
        "fixed_threshold_db": "",
        "split_on_tempo_changes": True,
    }

    if recording.parent_recording_id is not None:
        parent_recording = db.get(RecordingModel, recording.parent_recording_id)
        siblings = db.exec(
            select(RecordingModel)
            .where(RecordingModel.parent_recording_id == recording.parent_recording_id)
            .order_by(RecordingModel.chunk_index)
        ).all()
        for idx, sib in enumerate(siblings):
            if sib.id == recording.id:
                if idx > 0:
                    prev_chunk = siblings[idx - 1]
                if idx + 1 < len(siblings):
                    next_chunk = siblings[idx + 1]
                break
    else:
        child_chunks = list(
            db.exec(
                select(RecordingModel)
                .where(RecordingModel.parent_recording_id == recording_id)
                .order_by(RecordingModel.chunk_index)
            ).all()
        )
        for chunk in child_chunks:
            chunk_sample_counts[chunk.id] = len(
                db.exec(
                    select(SampleModel.id).where(SampleModel.recording_id == chunk.id)
                ).all()
            )
        recent_jobs = list(
            db.exec(
                select(ProcessingJobModel)
                .where(
                    ProcessingJobModel.recording_id == recording_id,
                    ProcessingJobModel.job_type == "silence_chunking",
                )
                .order_by(ProcessingJobModel.id.desc())
                .limit(2)
            ).all()
        )
        latest_chunk_job = recent_jobs[0] if recent_jobs else None
        if len(recent_jobs) > 1 and recent_jobs[1].status == "completed":
            previous_chunk_job = recent_jobs[1]
        if latest_chunk_job is not None:
            params = latest_chunk_job.params
            if params.get("min_silence_seconds") is not None:
                chunk_form_defaults["min_silence_seconds"] = params[
                    "min_silence_seconds"
                ]
            if params.get("min_chunk_seconds") is not None:
                chunk_form_defaults["min_chunk_seconds"] = params["min_chunk_seconds"]
            if params.get("pad_seconds") is not None:
                chunk_form_defaults["pad_seconds"] = params["pad_seconds"]
            if params.get("fixed_threshold_db") is not None:
                chunk_form_defaults["fixed_threshold_db"] = params["fixed_threshold_db"]
            if params.get("split_on_tempo_changes") is not None:
                chunk_form_defaults["split_on_tempo_changes"] = bool(
                    params["split_on_tempo_changes"]
                )
            ready_indices = {
                c.chunk_index for c in child_chunks if c.chunk_index is not None
            }
            timeline_svg_inner, level_svg_inner = build_passage_timeline_svg(
                latest_chunk_job.result, ready_indices
            )

    return templates.TemplateResponse(
        request=request,
        name="ui/view_recording.html",
        context={
            "title": f"Recording - {recording.name}",
            "recording": recording,
            "samples": samples,
            "parent_recording": parent_recording,
            "prev_chunk": prev_chunk,
            "next_chunk": next_chunk,
            "child_chunks": child_chunks,
            "has_virtual_chunks": any(c.is_virtual_span for c in child_chunks),
            "chunk_sample_counts": chunk_sample_counts,
            "latest_chunk_job": latest_chunk_job,
            "previous_chunk_job": previous_chunk_job,
            "timeline_svg_inner": timeline_svg_inner,
            "level_svg_inner": level_svg_inner,
            "chunk_form_defaults": chunk_form_defaults,
            "now": datetime.now(UTC),
        },
    )


@data_router.get("/samples/{sample_id}", response_class=HTMLResponse)
async def view_sample(
    project_id: int, sample_id: int, request: Request, db: Session = Depends(get_db)
):
    """Renders the page for viewing a single sample."""
    sample = db.get(SampleModel, sample_id)
    if not sample or not sample.recording or sample.recording.project_id != project_id:
        raise HTTPException(
            status_code=404, detail=f"Sample with ID {sample_id} not found."
        )

    return templates.TemplateResponse(
        request=request,
        name="ui/view_sample.html",
        context={
            "sample": sample,
            "audio_available": bool(
                sample.file_path and os.path.isfile(sample.file_path)
            ),
            "now": datetime.now(UTC),
        },
    )


@data_router.get("/samples/{sample_id}/audio")
async def sample_audio(
    project_id: int,
    sample_id: int,
    download: bool = False,
    db: Session = Depends(get_db),
):
    """Streams a sample's audio file for in-browser preview or download."""
    sample = db.get(SampleModel, sample_id)
    if not sample or not sample.recording or sample.recording.project_id != project_id:
        raise HTTPException(status_code=404, detail="Sample not found")
    if not sample.file_path or not os.path.isfile(sample.file_path):
        raise HTTPException(status_code=404, detail="Sample audio file not found")

    media_type = mimetypes.guess_type(sample.file_path)[0] or "application/octet-stream"
    return FileResponse(
        sample.file_path,
        media_type=media_type,
        filename=os.path.basename(sample.file_path) if download else None,
    )
