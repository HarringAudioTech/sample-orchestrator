"""
UI routes for the Sample Orchestrator using FastAPI and SQLModel.
"""

import asyncio
import contextlib
import json
import logging
import math
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi import File as FastAPIFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
)
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select

from src.core.loop_orchestrator import LoopOrchestrator
from src.core.project import Project as CoreProject
from src.core.project_manager import ProjectManager
from src.core.stage_runner import STAGE_REGISTRY
from src.core.workflows import WORKFLOW_REGISTRY
from src.database.models import (
    LoopGenerationConfigModel,
    LoopRenderingConfigModel,
    ProcessingJobModel,
    ProjectModel,
    ProjectType,
    RecordingModel,
    SampleMappingItemModel,
    SampleModel,
    VelocityGroupModel,
)
from src.database.utils import get_db
from src.ui.template_helpers import asset_version

# pylint: disable=no-member

logger = logging.getLogger(__name__)


def _parse_int(raw: str, field: str) -> int:
    """Parse a required integer form/query value, raising 422 on bad input."""
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail=f"Invalid '{field}'")


# Initialize templates
templates = Jinja2Templates(directory="src/templates")
templates.env.globals["asset_v"] = asset_version

# Custom filters for Jinja2 (matching Flask's behavior if needed)
templates.env.filters["replace"] = lambda s, old, new: s.replace(old, new)

ui_router = APIRouter(tags=["UI"])


@ui_router.get("/", response_class=HTMLResponse)
async def index(request: Request, db: Session = Depends(get_db)):
    """Renders the main entry page showing all projects."""
    statement = select(ProjectModel).order_by(ProjectModel.created_at.desc())
    projects = db.exec(statement).all()
    return templates.TemplateResponse(
        request=request,
        name="ui/project_list.html",
        context={"projects": projects, "now": datetime.now(UTC)},
    )


@ui_router.get("/projects/new", response_class=HTMLResponse)
async def create_project_form(request: Request):
    """Renders the HTML form for creating a new project."""
    # Pre-format project types for the template
    project_types_formatted = [
        (t.value, t.value.replace("_", " ").title()) for t in ProjectType
    ]
    return templates.TemplateResponse(
        request=request,
        name="ui/create_project.html",
        context={
            "title": "Create Project",
            "now": datetime.now(UTC),
            "project_types": project_types_formatted,
            "selected_type": ProjectType.SAMPLE_PACK.value,
        },
    )


@ui_router.post("/projects/create")
async def create_project_submit(
    project_name: str = Form(...),
    project_description: str | None = Form(None),
    project_type: str = Form(ProjectType.SAMPLE_PACK.value),
    db: Session = Depends(get_db),
):
    """Handles the submission of the new project creation form."""
    if project_type not in {t.value for t in ProjectType}:
        raise HTTPException(status_code=422, detail="Invalid project type")
    new_project = ProjectModel(
        name=project_name, description=project_description, project_type=project_type
    )
    db.add(new_project)
    db.commit()
    db.refresh(new_project)
    ProjectManager.create_project_directory(
        project_id=new_project.id,
        project_type=new_project.project_type,
        app_config={},
    )

    # Redirect to dashboard
    return RedirectResponse(
        url=f"/projects/{new_project.id}", status_code=status.HTTP_303_SEE_OTHER
    )


@ui_router.get("/projects/{project_id}", response_class=HTMLResponse)
async def dashboard(project_id: int, request: Request, db: Session = Depends(get_db)):
    """Renders the project dashboard."""
    project = db.get(ProjectModel, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Show top-level uploaded recordings; derived passage chunks appear inside their parent.
    statement = select(RecordingModel).where(
        RecordingModel.project_id == project_id,
        RecordingModel.parent_recording_id.is_(None),
    )
    recordings = db.exec(statement).all()
    chunk_rows = db.exec(
        select(RecordingModel.parent_recording_id).where(
            RecordingModel.project_id == project_id,
            RecordingModel.parent_recording_id.is_not(None),
        )
    ).all()
    chunk_counts: dict[int, int] = {}
    for parent_id in chunk_rows:
        if parent_id is not None:
            chunk_counts[parent_id] = chunk_counts.get(parent_id, 0) + 1

    return templates.TemplateResponse(
        request=request,
        name="ui/dashboard.html",
        context={
            "project": project,
            "recordings": recordings,
            "chunk_counts": chunk_counts,
            "now": datetime.now(UTC),
        },
    )


@ui_router.get("/styleguide", response_class=HTMLResponse)
async def styleguide(request: Request):
    """Renders the design system styleguide."""
    return templates.TemplateResponse(
        request=request, name="ui/styleguide.html", context={"now": datetime.now(UTC)}
    )


@ui_router.get("/projects/{project_id}/import_audio", response_class=HTMLResponse)
async def import_project_audio_ui(
    project_id: int, request: Request, db: Session = Depends(get_db)
):
    """Renders the audio import page."""
    project = db.get(ProjectModel, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    return templates.TemplateResponse(
        request=request,
        name="ui/import_audio.html",
        context={
            "project_id": project.id,
            "project_name": project.name,
            "now": datetime.now(UTC),
        },
    )


def _parse_chunking_config(
    min_silence_seconds: float,
    min_chunk_seconds: float,
    pad_seconds: float = 0.25,
    fixed_threshold_db: str | None = None,
    split_on_tempo_changes: bool = True,
):
    """Build and validate a ChunkingConfig from form fields."""
    from src.core.passage_chunker import ChunkingConfig

    threshold: float | None = None
    if fixed_threshold_db is not None and str(fixed_threshold_db).strip() != "":
        try:
            threshold = float(str(fixed_threshold_db).strip())
        except ValueError:
            raise HTTPException(
                status_code=422, detail="Invalid fixed_threshold_db value"
            )
    try:
        return ChunkingConfig(
            min_silence_seconds=float(min_silence_seconds),
            min_chunk_seconds=float(min_chunk_seconds),
            pad_seconds=float(pad_seconds),
            fixed_threshold_db=threshold,
            split_on_tempo_changes=bool(split_on_tempo_changes),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@ui_router.post("/projects/{project_id}/import_audio")
async def import_project_audio_submit(
    project_id: int,
    request: Request,
    name: str = Form(...),
    file: UploadFile = FastAPIFile(...),
    auto_chunk: str | None = Form(None),
    min_silence_seconds: float = Form(2.0),
    min_chunk_seconds: float = Form(1.5),
    fixed_threshold_db: str | None = Form(None),
    db: Session = Depends(get_db),
):
    """Handles the audio import form: saves the upload and optionally queues chunking."""
    from src.core.chunking_jobs import enqueue_chunking_job

    project = db.get(ProjectModel, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    should_chunk = auto_chunk is not None and auto_chunk.lower() not in (
        "",
        "false",
        "0",
        "off",
    )
    chunk_config = (
        _parse_chunking_config(
            min_silence_seconds=min_silence_seconds,
            min_chunk_seconds=min_chunk_seconds,
            fixed_threshold_db=fixed_threshold_db,
        )
        if should_chunk
        else None
    )

    project_upload_dir = Path(f"data/uploads/project_{project_id}")
    project_upload_dir.mkdir(parents=True, exist_ok=True)

    file_path = project_upload_dir / Path(file.filename).name
    out_file = await asyncio.to_thread(file_path.open, "wb")
    try:
        while chunk := await file.read(1024 * 1024):
            await asyncio.to_thread(out_file.write, chunk)
    finally:
        await asyncio.to_thread(out_file.close)

    try:
        core_proj = CoreProject(project_id=project_id, db_session=db)
        recording = core_proj.add_recording(file_path=str(file_path), name=name)
    except ValueError as e:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        file_path.unlink(missing_ok=True)
        raise

    job = None
    if should_chunk and chunk_config is not None:
        db.commit()
        db.refresh(recording)
        job = enqueue_chunking_job(db, recording, chunk_config)

    redirect_url = str(
        request.url_for(
            "view_recording",
            project_id=project_id,
            recording_id=recording.id,
        )
    )
    accept = request.headers.get("accept", "")
    if (
        accept.startswith("application/json")
        or request.headers.get("x-requested-with") == "fetch"
    ):
        return {
            "recording_id": recording.id,
            "job_id": job.id if job is not None else None,
            "redirect_url": redirect_url,
        }

    return RedirectResponse(
        url=redirect_url,
        status_code=status.HTTP_303_SEE_OTHER,
    )


@ui_router.post("/projects/{project_id}/recordings/{recording_id}/chunk")
async def chunk_recording_submit(
    project_id: int,
    recording_id: int,
    request: Request,
    min_silence_seconds: float = Form(2.0),
    min_chunk_seconds: float = Form(1.5),
    pad_seconds: float = Form(0.25),
    fixed_threshold_db: str | None = Form(None),
    split_on_tempo_changes: bool = Form(True),
    replace_existing: bool = Form(True),
    materialize_wavs: bool = Form(False),
    force_replace_all: bool = Form(False),
    confirmation_token: str | None = Form(None),
    db: Session = Depends(get_db),
):
    """Queue an async silence-based passage chunking job for an uploaded recording."""
    from src.core.chunking_jobs import enqueue_chunking_job
    from src.core.preservation_service import PreservationConflictError

    recording = _preview_recording(db, project_id, recording_id)
    config = _parse_chunking_config(
        min_silence_seconds=min_silence_seconds,
        min_chunk_seconds=min_chunk_seconds,
        pad_seconds=pad_seconds,
        fixed_threshold_db=fixed_threshold_db,
        split_on_tempo_changes=split_on_tempo_changes,
    )
    try:
        job = enqueue_chunking_job(
            db,
            recording,
            config,
            replace_existing=replace_existing,
            materialize_wavs=materialize_wavs,
            force_replace_all=force_replace_all,
            confirmation_token=confirmation_token,
        )
    except PreservationConflictError as exc:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={
                "detail": exc.impact.summary_message,
                "impact": exc.impact.to_dict(),
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    accept = request.headers.get("accept", "")
    if (
        accept.startswith("application/json")
        or request.headers.get("x-requested-with") == "fetch"
    ):
        return {
            "job_id": job.id,
            "status": job.status,
            "status_url": str(
                request.url_for(
                    "project_job_status",
                    project_id=project_id,
                    job_id=job.id,
                )
            ),
        }

    return RedirectResponse(
        url=str(
            request.url_for(
                "view_recording",
                project_id=project_id,
                recording_id=recording_id,
            )
        ),
        status_code=status.HTTP_303_SEE_OTHER,
    )


@ui_router.get("/jobs/active", name="active_jobs_status")
def active_jobs_status(
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return all queued or running background jobs for the global progress bar."""
    active_jobs = db.exec(
        select(ProcessingJobModel)
        .where(ProcessingJobModel.status.in_(("queued", "running")))
        .order_by(ProcessingJobModel.created_at.desc())
    ).all()
    payload = []
    for job in active_jobs:
        rec = (
            db.get(RecordingModel, job.recording_id)
            if job.recording_id is not None
            else None
        )
        view_url = (
            str(
                request.url_for(
                    "view_recording",
                    project_id=job.project_id,
                    recording_id=job.recording_id,
                )
            )
            if job.recording_id is not None
            else str(request.url_for("dashboard", project_id=job.project_id))
        )
        payload.append(
            {
                "job_id": job.id,
                "project_id": job.project_id,
                "recording_id": job.recording_id,
                "recording_name": (
                    rec.name if rec is not None else f"Recording #{job.recording_id}"
                ),
                "job_type": job.job_type,
                "status": job.status,
                "progress": job.progress,
                "message": job.message,
                "view_url": view_url,
            }
        )
    return {"jobs": payload}


@ui_router.get("/projects/{project_id}/jobs/{job_id}", name="project_job_status")
def project_job_status(
    project_id: int,
    job_id: int,
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return live progress and extracted passage chunks for a background job."""
    job = db.get(ProcessingJobModel, job_id)
    if job is None or job.project_id != project_id:
        raise HTTPException(status_code=404, detail="Job not found")

    chunks_payload: list[dict[str, Any]] = []
    if job.recording_id is not None:
        chunks = db.exec(
            select(RecordingModel)
            .where(RecordingModel.parent_recording_id == job.recording_id)
            .order_by(RecordingModel.chunk_index)
        ).all()
        for chunk in chunks:
            sample_count = len(
                db.exec(
                    select(SampleModel.id).where(SampleModel.recording_id == chunk.id)
                ).all()
            )
            meta = chunk.meta_data
            chunks_payload.append(
                {
                    "id": chunk.id,
                    "chunk_index": chunk.chunk_index,
                    "name": chunk.name,
                    "source_start_time": chunk.source_start_time,
                    "source_end_time": chunk.source_end_time,
                    "duration": chunk.duration,
                    "is_materialized": chunk.is_materialized,
                    "bpm": meta.get("detected_bpm"),
                    "rms_db": meta.get("rms_db"),
                    "sample_count": sample_count,
                    "view_url": str(
                        request.url_for(
                            "view_recording",
                            project_id=project_id,
                            recording_id=chunk.id,
                        )
                    ),
                    "process_url": str(
                        request.url_for(
                            "process_recording_ui",
                            project_id=project_id,
                            recording_id=chunk.id,
                        )
                    ),
                    "audio_url": str(
                        request.url_for(
                            "recording_source_audio",
                            project_id=project_id,
                            recording_id=chunk.id,
                        )
                    ),
                }
            )

    return {
        "job_id": job.id,
        "recording_id": job.recording_id,
        "job_type": job.job_type,
        "status": job.status,
        "progress": job.progress,
        "message": job.message,
        "result": job.result,
        "error_message": job.error_message,
        "chunks": chunks_payload,
    }


@ui_router.post(
    "/projects/{project_id}/recordings/{recording_id}/preflight-impact",
    name="recording_preflight_impact",
)
def recording_preflight_impact(
    project_id: int,
    recording_id: int,
    action: str = Form("rechunk"),
    force_replace_all: bool = Form(False),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return an itemized preservation impact report before a destructive re-run."""
    from src.core.preservation_service import (
        analyze_passage_reextract_impact,
        analyze_upload_rechunk_impact,
    )

    recording = _preview_recording(db, project_id, recording_id)
    if action == "rechunk":
        if recording.recording_role != "upload":
            raise HTTPException(
                status_code=422, detail="Preflight rechunk requires a parent upload"
            )
        impact = analyze_upload_rechunk_impact(
            db, recording.id, force_replace_all=force_replace_all
        )
    elif action == "reextract":
        impact = analyze_passage_reextract_impact(
            db, recording.id, force_replace_all=force_replace_all
        )
    else:
        raise HTTPException(
            status_code=422, detail=f"Unknown preflight action: {action}"
        )
    return impact.to_dict()


@ui_router.post(
    "/projects/{project_id}/recordings/{recording_id}/materialize-passages",
    name="materialize_recording_passages",
)
def materialize_recording_passages(
    project_id: int,
    recording_id: int,
    request: Request,
    passage_ids: list[int] | None = Form(None),
    db: Session = Depends(get_db),
):
    """Explicitly write standalone WAV files for virtual passages of an upload."""
    from src.core.chunking_jobs import materialize_upload_passages

    recording = _preview_recording(db, project_id, recording_id)
    try:
        result = materialize_upload_passages(db, recording, passage_ids=passage_ids)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    accept = request.headers.get("accept", "")
    if (
        accept.startswith("application/json")
        or request.headers.get("x-requested-with") == "fetch"
    ):
        return result
    return RedirectResponse(
        url=str(
            request.url_for(
                "view_recording", project_id=project_id, recording_id=recording_id
            )
        ),
        status_code=status.HTTP_303_SEE_OTHER,
    )


@ui_router.get("/projects/{project_id}/loop_generation", response_class=HTMLResponse)
async def loop_generation_ui(
    project_id: int, request: Request, db: Session = Depends(get_db)
):
    """Renders the loop generation batch page."""
    project = db.get(ProjectModel, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    gen_configs = db.exec(select(LoopGenerationConfigModel)).all()
    render_configs = db.exec(select(LoopRenderingConfigModel)).all()
    return templates.TemplateResponse(
        request=request,
        name="ui/loop_generation.html",
        context={
            "project": project,
            "gen_configs": gen_configs,
            "render_configs": render_configs,
            "now": datetime.now(UTC),
        },
    )


@ui_router.post("/projects/{project_id}/loop_generation")
async def run_loop_generation(
    project_id: int,
    batch_label: str = Form(...),
    gen_config_id: int = Form(...),
    render_config_id: int = Form(...),
    count: int = Form(4),
    db: Session = Depends(get_db),
):
    """Generates and captures a batch of loops via the LoopOrchestrator."""
    project = db.get(ProjectModel, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    try:
        orchestrator = LoopOrchestrator(db)
        orchestrator.capture_loop_batch_with_config(
            project_id=project_id,
            batch_label=batch_label,
            count=count,
            gen_config_id=gen_config_id,
            render_config_id=render_config_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except (OSError, RuntimeError) as e:
        logger.exception("Loop generation batch failed")
        raise HTTPException(status_code=500, detail=f"Batch generation failed: {e!s}")

    return RedirectResponse(
        url=f"/projects/{project_id}/loop_generation",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@ui_router.get("/configs/generation", response_class=HTMLResponse)
async def edit_gen_config(
    request: Request,
    config_id: int | None = None,
    db: Session = Depends(get_db),
):
    """Create or edit a MIDI generation configuration."""
    config = db.get(LoopGenerationConfigModel, config_id) if config_id else None
    return templates.TemplateResponse(
        request=request,
        name="ui/edit_gen_config.html",
        context={"config": config, "now": datetime.now(UTC)},
    )


@ui_router.post("/configs/generation")
async def edit_gen_config_submit(
    request: Request,
    name: str = Form(...),
    engine_id: str = Form("bass"),
    tempo: float = Form(120.0),
    key: str = Form("C"),
    meter: str = Form("4/4"),
    bars: int = Form(4),
    seed: int = Form(42),
    engine_options_json: str = Form("{}"),
    db: Session = Depends(get_db),
):
    """Create or update a MIDI generation configuration."""
    try:
        json.loads(engine_options_json)
    except json.JSONDecodeError:
        raise HTTPException(status_code=422, detail="engine_options must be valid JSON")

    config_id = request.query_params.get("config_id")
    if config_id:
        config = db.get(LoopGenerationConfigModel, _parse_int(config_id, "config_id"))
        if config is None:
            raise HTTPException(status_code=404, detail="Config not found")
    else:
        config = LoopGenerationConfigModel(name=name)
        db.add(config)
    config.name = name
    config.engine_id = engine_id
    config.tempo = tempo
    config.key = key
    config.meter = meter
    config.bars = bars
    config.seed = seed
    config.engine_options_json = engine_options_json
    db.commit()
    return RedirectResponse(
        url=request.query_params.get("next") or "/",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@ui_router.get("/configs/rendering", response_class=HTMLResponse)
async def edit_render_config(
    request: Request,
    config_id: int | None = None,
    db: Session = Depends(get_db),
):
    """Create or edit an audio rendering configuration."""
    config = db.get(LoopRenderingConfigModel, config_id) if config_id else None
    return templates.TemplateResponse(
        request=request,
        name="ui/edit_render_config.html",
        context={"config": config, "now": datetime.now(UTC)},
    )


@ui_router.post("/configs/rendering")
async def edit_render_config_submit(
    request: Request,
    name: str = Form(...),
    midi_port: str = Form(...),
    audio_device_index: int | None = Form(None),
    capture_tail_seconds: float = Form(2.0),
    patch_data_json: str = Form("{}"),
    db: Session = Depends(get_db),
):
    """Create or update an audio rendering configuration."""
    try:
        json.loads(patch_data_json)
    except json.JSONDecodeError:
        raise HTTPException(status_code=422, detail="patch_data must be valid JSON")

    config_id = request.query_params.get("config_id")
    if config_id:
        config = db.get(LoopRenderingConfigModel, _parse_int(config_id, "config_id"))
        if config is None:
            raise HTTPException(status_code=404, detail="Config not found")
    else:
        config = LoopRenderingConfigModel(name=name, midi_port=midi_port)
        db.add(config)
    config.name = name
    config.midi_port = midi_port
    config.audio_device_index = audio_device_index
    config.capture_tail_seconds = capture_tail_seconds
    config.patch_data_json = patch_data_json
    db.commit()
    return RedirectResponse(
        url=request.query_params.get("next") or "/",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@ui_router.get("/projects/{project_id}/dspreset_settings", response_class=HTMLResponse)
async def dspreset_settings_form(
    project_id: int, request: Request, db: Session = Depends(get_db)
):
    """Stub for DSPreset settings form."""
    project = db.get(ProjectModel, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    if project.project_type != ProjectType.VIRTUAL_INSTRUMENT:
        raise HTTPException(
            status_code=403,
            detail="DSPreset settings only available for virtual instruments",
        )

    return templates.TemplateResponse(
        request=request,
        name="ui/dspreset_settings.html",
        context={"project": project, "now": datetime.now(UTC)},
    )


@ui_router.post("/projects/{project_id}/dspreset_settings")
async def dspreset_settings_submit(
    project_id: int,
    request: Request,
    project_name: str = Form(...),
    author: str | None = Form(None),
    base_note: int | None = Form(None),
    round_robins: int | None = Form(None),
    artwork: UploadFile | None = FastAPIFile(None),
    db: Session = Depends(get_db),
):
    """Persists the DSPreset settings form: project fields, velocity groups,
    artwork, and per-sample mapping items."""
    project = db.get(ProjectModel, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.project_type != ProjectType.VIRTUAL_INSTRUMENT:
        raise HTTPException(
            status_code=403,
            detail="DSPreset settings only available for virtual instruments",
        )

    form = await request.form()

    def _int_field(key: str, default: int | None = None) -> int | None:
        raw = form.get(key)
        if raw is None or raw == "":
            return default
        try:
            return int(str(raw))
        except ValueError:
            raise HTTPException(
                status_code=422, detail=f"Invalid integer value for '{key}'"
            )

    project.name = project_name
    project.base_note = base_note
    project.round_robins = round_robins

    meta = project.meta_data
    if author is not None:
        meta["author"] = author
    if artwork is not None and artwork.filename:
        artwork_dir = Path(f"data/projects/{project_id}/artwork")
        artwork_dir.mkdir(parents=True, exist_ok=True)
        artwork_path = artwork_dir / Path(artwork.filename).name
        artwork_path.write_bytes(await artwork.read())
        meta["artwork_path"] = str(artwork_path)
    project.metadata_json = json.dumps(meta)
    db.add(project)

    # Velocity groups: update existing, create "new_*", delete marked ones
    deleted = set(form.getlist("deleted_layers"))
    for raw_id in form.getlist("layer_id"):
        if raw_id in deleted:
            if not raw_id.startswith("new_"):
                group = db.get(VelocityGroupModel, _parse_int(raw_id, "layer_id"))
                if group and group.project_id == project_id:
                    for item in db.exec(
                        select(SampleMappingItemModel).where(
                            SampleMappingItemModel.velocity_group_id == group.id
                        )
                    ).all():
                        item.velocity_group_id = None
                    db.delete(group)
            continue
        name = str(form.get(f"layer_name_{raw_id}") or "default")
        low = _int_field(f"layer_low_vel_{raw_id}", 0)
        high = _int_field(f"layer_high_vel_{raw_id}", 127)
        if raw_id.startswith("new_"):
            db.add(
                VelocityGroupModel(
                    project_id=project_id, name=name, low_vel=low, high_vel=high
                )
            )
        else:
            group = db.get(VelocityGroupModel, _parse_int(raw_id, "layer_id"))
            if group and group.project_id == project_id:
                group.name = name
                group.low_vel = low
                group.high_vel = high
    db.flush()

    # Sample mappings: upsert one SampleMappingItemModel per selected sample
    selected = {int(s) for s in form.getlist("selected_samples")}
    samples = db.exec(
        select(SampleModel)
        .join(RecordingModel)
        .where(RecordingModel.project_id == project_id)
    ).all()
    for sample in samples:
        mapping = (
            sample.sample_mapping_items[0] if sample.sample_mapping_items else None
        )
        if sample.id in selected:
            if mapping is None:
                mapping = SampleMappingItemModel(sample_id=sample.id)
                db.add(mapping)
            mapping.root_note = _int_field(f"sample_root_note_{sample.id}")
            mapping.key_range_start = _int_field(f"sample_lo_key_{sample.id}")
            mapping.key_range_end = _int_field(f"sample_hi_key_{sample.id}")
            vg_id = _int_field(f"sample_velocity_group_{sample.id}")
            if vg_id is not None:
                group = db.get(VelocityGroupModel, vg_id)
                if group is None or group.project_id != project_id:
                    vg_id = None
            mapping.velocity_group_id = vg_id
        elif mapping is not None:
            db.delete(mapping)
    db.commit()

    return RedirectResponse(
        url=f"/projects/{project_id}/dspreset_settings",
        status_code=status.HTTP_303_SEE_OTHER,
    )


def _param_kind(value: Any) -> str:
    """Map a default param value to the form widget kind used to edit it."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if value is None:
        return "none"
    if isinstance(value, dict):
        return "dict"
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return "readonly"
    return "json"


def _seed_stage_defaults(name: str, value: Any) -> Any:
    """Expand dict params recursively, seeding empty dicts from same-named stages.

    Stages like ``intelligent_slicing`` expose pass-through dicts keyed by
    sub-stage name with empty defaults. Seeding them with the registered
    stage's ``default_params`` makes every nested key editable; the runtime
    merge is unaffected since it applies the same defaults.
    """
    if not isinstance(value, dict):
        return value
    if not value and name in STAGE_REGISTRY:
        try:
            value = dict(STAGE_REGISTRY[name]().default_params)
        except Exception:  # noqa: BLE001 - a bad stage shouldn't break the page
            logger.warning("Could not read default params for sub-stage '%s'", name)
    return {key: _seed_stage_defaults(key, val) for key, val in value.items()}


def _param_schema(stage_info: dict) -> dict:
    """Effective stage params with nested dicts expanded for editing."""
    return {
        pname: _seed_stage_defaults(pname, pvalue)
        for pname, pvalue in _effective_stage_params(stage_info).items()
    }


def _param_spec(name: str, value: Any, field: str) -> dict:
    """Widget spec for one param; dict values recurse into typed leaf fields.

    ``field`` is the dotted form field name, e.g.
    ``param_2_loop_detection.min_score``.
    """
    kind = _param_kind(value)
    spec = {"name": name, "kind": kind, "field": field}
    if kind == "dict":
        spec["fields"] = [
            _param_spec(key, val, f"{field}.{key}") for key, val in value.items()
        ]
    elif kind == "readonly":
        # Show a stable name for callables/objects, not a memory address.
        qualname = getattr(value, "__qualname__", None)
        module = getattr(value, "__module__", None)
        if qualname:
            spec["value"] = f"{module}.{qualname}" if module else qualname
        else:
            spec["value"] = str(value)
    else:
        spec["value"] = value
        spec["json"] = json.dumps(value, default=str)
    return spec


def _effective_stage_params(stage_info: dict) -> dict:
    """Stage defaults merged with the workflow's configured params."""
    stage_cls = STAGE_REGISTRY.get(stage_info["stage_name"])
    effective: dict = {}
    if stage_cls is not None:
        try:
            effective = dict(stage_cls().default_params)
        except Exception:  # noqa: BLE001 - a bad stage shouldn't break the page
            logger.warning(
                "Could not read default params for stage '%s'",
                stage_info["stage_name"],
            )
    effective.update(stage_info.get("params") or {})
    return effective


def _workflow_config(workflow) -> list[dict]:
    """Per-stage parameter specs used to render workflow configuration forms."""
    stages = []
    for idx, stage_info in enumerate(workflow.stages_definition):
        params = [
            _param_spec(pname, pvalue, f"param_{idx}_{pname}")
            for pname, pvalue in _param_schema(stage_info).items()
        ]
        stages.append(
            {"index": idx, "stage_name": stage_info["stage_name"], "params": params}
        )
    return stages


def _coerce_param_field(raw: str, kind: str) -> Any:
    """Coerce a posted leaf field to the type implied by its default."""
    if kind == "int":
        return int(raw)
    if kind == "float":
        return float(raw)
    if kind == "str":
        return str(raw)
    if kind == "none":
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return json.loads(raw)


def _collect_param_fields(schema: dict, prefix: str, form) -> dict:
    """Build a param dict from posted fields, mirroring the schema's nesting.

    ``prefix`` ends in the separator for this level: ``param_{idx}_`` at the
    top, then a trailing dot for nested dict keys.
    """
    params: dict = {}
    for key, default in schema.items():
        kind = _param_kind(default)
        field = f"{prefix}{key}"
        if kind == "dict":
            nested = _collect_param_fields(default, f"{field}.", form)
            if nested:
                params[key] = nested
        elif kind == "readonly":
            continue
        elif kind == "bool":
            params[key] = form.get(field) is not None
        else:
            raw = form.get(field)
            if raw is None or raw == "":
                continue
            params[key] = _coerce_param_field(raw, kind)
    return params


def _parse_param_overrides(form, workflow) -> dict[str, dict]:
    """Coerce posted workflow param fields into stage_param_overrides.

    Field names are ``param_{stage_index}_{param_name}`` with nested dict
    keys joined by dots; values are coerced to the type of the effective
    default (checkbox absent means False, read-only fields are skipped).
    """
    overrides: dict[str, dict] = {}
    stages_definition = getattr(workflow, "stages_definition", None) or []
    for idx, stage_info in enumerate(stages_definition):
        try:
            stage_params = _collect_param_fields(
                _param_schema(stage_info), f"param_{idx}_", form
            )
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=422,
                detail=f"Invalid parameter value (stage '{stage_info['stage_name']}')",
            )
        if stage_params:
            overrides[str(idx)] = stage_params
    return overrides


def _parse_bpm_override(form: Any) -> float | None:
    """Parse optional guided BPM override, rejecting invalid or out-of-range values."""
    raw = form.get("loop_bpm")
    if raw is None or str(raw).strip() == "":
        return None
    try:
        value = float(str(raw).strip())
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid BPM value")
    if not math.isfinite(value) or not (20.0 <= value <= 300.0):
        raise HTTPException(status_code=422, detail="BPM must be between 20 and 300")
    return value


def _guided_loop_params(form: Any, bpm: float) -> dict[str, Any]:
    """Translate musical intent into uncapped exhaustive loop-extraction settings."""
    bpm_override = _parse_bpm_override(form)
    effective_bpm = bpm_override if bpm_override is not None else bpm
    try:
        minimum = int(form.get("loop_min_bars", "1"))
        maximum = int(form.get("loop_max_bars", "4"))
        selectivity = str(form.get("loop_selectivity", "balanced"))
        preset = {
            "explore": {
                "min_score": 0.48,
                "seam_policy": "permissive",
                "reject_unclean_seams": False,
                "exclude_drones": False,
                "max_same_scale_overlap": None,
            },
            "balanced": {
                "min_score": 0.65,
                "seam_policy": "clean",
                "reject_unclean_seams": True,
                "exclude_drones": True,
                "max_same_scale_overlap": 0.75,
            },
            "strict": {
                "min_score": 0.74,
                "seam_policy": "strict",
                "reject_unclean_seams": True,
                "exclude_drones": True,
                "max_same_scale_overlap": 0.50,
            },
        }[selectivity]
        silence = {
            "off": None,
            "none": None,
            "keep": 60.0,
            "balanced": 40.0,
            "strong": 25.0,
        }[form.get("loop_silence", "off")]
        if minimum not in (1, 2, 4, 8) or maximum not in (1, 2, 4, 8):
            raise ValueError
        if minimum > maximum:
            raise ValueError
        if not math.isfinite(effective_bpm) or effective_bpm <= 0:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise HTTPException(status_code=422, detail="Invalid guided loop settings")
    bar_seconds = 240.0 / effective_bpm
    bar_counts = tuple(b for b in (1, 2, 4, 8) if minimum <= b <= maximum)
    return {
        "one_shot_detection": {"enabled": False},
        "loop_detection": {
            "enabled": True,
            "exhaustive": True,
            "bar_counts": bar_counts,
            "min_loop_length": minimum * bar_seconds,
            "max_loop_length": maximum * bar_seconds,
            "min_score": preset["min_score"],
            "seam_policy": preset["seam_policy"],
            "reject_unclean_seams": preset["reject_unclean_seams"],
            "exclude_drones": preset["exclude_drones"],
            "max_same_scale_overlap": preset["max_same_scale_overlap"],
            "silence_top_db": silence,
            "bpm_override": effective_bpm,
        },
    }


def _load_audio_or_span(
    file_path: str,
    span_offset_sec: float = 0.0,
    span_end_sec: float | None = None,
):
    """Load full file via librosa or fast-seek a virtual span window."""
    if span_offset_sec > 0.0 or span_end_sec is not None:
        from src.core.audio_span import read_audio_span

        return read_audio_span(
            file_path,
            start_sec=span_offset_sec,
            end_sec=span_end_sec,
            target_sr=None,
            mono=True,
        )
    import librosa

    return librosa.load(file_path, sr=None, mono=True)


@contextlib.contextmanager
def _span_as_source_path(span: Any) -> Iterator[str]:
    """Yield a readable file path, materializing a transient WAV only for virtual spans."""
    if not span.is_virtual:
        yield span.source_path
        return
    from src.core.audio_span import render_span_wav_bytes

    raw_bytes = render_span_wav_bytes(span.source_path, span.start_sec, span.end_sec)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name
    try:
        yield tmp_path
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _source_overview(
    file_path: str,
    span_offset_sec: float = 0.0,
    span_end_sec: float | None = None,
) -> dict[str, Any]:
    """Read source waveform and RMS at the planner's native analysis rate."""
    import audioread
    import librosa
    import numpy as np

    from src.core.loop_evaluator import LoopEvaluator

    try:
        audio, sr = _load_audio_or_span(file_path, span_offset_sec, span_end_sec)
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError("Empty or non-finite audio")
        rms = librosa.feature.rms(y=audio)[0]
        peak = float(np.max(np.abs(audio)))
        reference = float(np.max(rms))
        bpm_info = LoopEvaluator._detect_bpm_info(audio, int(sr))
        bpm = float(bpm_info["bpm"])
        raw_bpm = float(bpm_info["raw_bpm"])
        bpm_snapped = bool(bpm_info["snapped"])
        fallback = not math.isfinite(bpm) or bpm <= 0
        bpm_confidence = 0.0 if fallback else float(bpm_info.get("confidence", 0.0))
        return {
            "duration": len(audio) / sr,
            "sample_rate": int(sr),
            "bpm": 120.0 if fallback else bpm,
            "raw_bpm": 120.0 if fallback else raw_bpm,
            "bpm_snapped": False if fallback else bpm_snapped,
            "bpm_confidence": bpm_confidence,
            "needs_bpm_review": bool(fallback or bpm_confidence < 0.45),
            "bpm_grid_lock": (
                0.0 if fallback else float(bpm_info.get("grid_lock", 0.0))
            ),
            "bpm_grid_error_ms": (None if fallback else bpm_info.get("grid_error_ms")),
            "bpm_grid_drift_ms": (None if fallback else bpm_info.get("grid_drift_ms")),
            "tempo_candidates": (
                [] if fallback else list(bpm_info.get("tempo_candidates") or [])
            ),
            "tempo_fallback": fallback,
            "peak": peak,
            "rms_reference": reference,
            "silent": reference < 1e-8,
            "regions": {
                name: (
                    [
                        [start / sr, end / sr]
                        for start, end in LoopEvaluator(
                            silence_top_db=threshold
                        )._active_regions(audio)
                    ]
                    if reference >= 1e-8
                    else []
                )
                for name, threshold in (
                    ("keep", 60.0),
                    ("balanced", 40.0),
                    ("strong", 25.0),
                )
            },
            "waveform": [
                [float(np.min(part)), float(np.max(part))]
                for part in np.array_split(audio, min(1200, len(audio)))
            ],
            "peaks": [
                float(np.max(np.abs(part)))
                for part in np.array_split(audio, min(1200, len(audio)))
            ],
            "rms": [
                float(np.max(part)) for part in np.array_split(rms, min(1200, len(rms)))
            ],
        }
    except (OSError, RuntimeError, ValueError, audioread.DecodeError) as exc:
        logger.warning("Source preview unavailable: %s", exc)
        raise HTTPException(status_code=422, detail="Unable to analyze source audio")


class _PlannedSlices(list):
    """List subclass carrying pass-1 exclusion zones and grouping stats."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        excluded_start_zones: list[list[float]],
        cluster_count: int = 0,
        rejected_unclean_seams: int = 0,
    ) -> None:
        super().__init__(items)
        self.excluded_start_zones = excluded_start_zones
        self.cluster_count = cluster_count
        self.rejected_unclean_seams = rejected_unclean_seams


def _preview_loop_plan(file_path: str, params: dict[str, Any]) -> list[dict]:
    """Run uncapped exhaustive extraction (guided) or legacy planner (advanced)."""
    loop_cfg = params.get("loop_detection") or {}
    if loop_cfg.get("exhaustive"):
        import librosa

        from src.core.exhaustive_loop_extractor import (
            ExtractionConfig,
            extract_loops_from_audio,
        )
        from src.core.loop_grouping import group_extracted_candidates

        y, sr = librosa.load(file_path, sr=None, mono=True)
        min_score = float(loop_cfg.get("min_score", 0.58))
        cfg = ExtractionConfig(
            bar_counts=tuple(loop_cfg.get("bar_counts", (1, 2, 4))),
            min_score=min_score,
            run_pass2_fragments=False,
            silence_top_db=loop_cfg.get("silence_top_db"),
            bpm_override=loop_cfg.get("bpm_override"),
            reject_unclean_seams=bool(loop_cfg.get("reject_unclean_seams", True)),
            seam_policy=loop_cfg.get("seam_policy"),
            exclude_drones=bool(loop_cfg.get("exclude_drones", False)),
            max_same_scale_overlap=loop_cfg.get("max_same_scale_overlap"),
        )
        result = extract_loops_from_audio(y, int(sr), cfg)
        ordered_indices, grouping_meta = group_extracted_candidates(result.candidates)
        score_keys = (
            "seam_score",
            "musicality_score",
            "rendered_continuity",
            "fade_integrity",
            "boundary_timbre",
            "harmonic_similarity",
            "activity_score",
            "musical_coherence",
            "beat_alignment",
        )
        slices: list[dict[str, Any]] = []
        for idx, (orig_idx, gmeta) in enumerate(
            zip(ordered_indices, grouping_meta, strict=True)
        ):
            cand = result.candidates[orig_idx]
            details = cand.scores or {}
            diag = details.get("seam_diagnostics") or {}
            issues: list[str] = list(details.get("musical_issues") or [])
            if not diag.get("seam_clean", True):
                issues.extend(diag.get("seam_rejection_reasons") or [])
            if cand.is_static_drone:
                issues.append("Static drone")
            loop_scores = {
                k: float(details[k])
                for k in score_keys
                if isinstance(details.get(k), (int, float))
            }
            slices.append(
                {
                    "start_time": cand.start_time,
                    "end_time": cand.end_time,
                    "type": "loop",
                    "metadata": {
                        "confidence": cand.overall_score,
                        "source": "loop_detection",
                        "rank": idx + 1,
                        "bpm": cand.bpm,
                        "duration_bars": cand.duration_bars,
                        "is_static_drone": cand.is_static_drone,
                        "seam_score": cand.seam_score,
                        "musicality_score": cand.musicality_score,
                        "loop_scores": loop_scores,
                        "musical_scores": dict(details.get("musical_scores") or {}),
                        "issues": issues,
                        "default_seam_settings": dict(cand.seam_settings),
                        "cluster_id": gmeta["cluster_id"],
                        "cluster_role": gmeta["cluster_role"],
                        "cluster_size": gmeta["cluster_size"],
                        "lead_index": gmeta["lead_index"],
                        "relation_type": gmeta["relation_type"],
                        "relation_summary": gmeta["relation_summary"],
                    },
                }
            )
        cluster_count = len({g["cluster_id"] for g in grouping_meta})
        viable_thresh = max(min_score, 0.35)
        excluded_zones = [
            [c.start_time, c.start_time + 0.90 * c.duration]
            for c in result.candidates
            if not c.is_static_drone and c.overall_score >= viable_thresh
        ]
        return _PlannedSlices(
            slices,
            excluded_zones,
            cluster_count=cluster_count,
            rejected_unclean_seams=result.rejected_unclean_seams,
        )

    from src.core.fragment_finder import perfect_loop_exclusion_zones
    from src.core.stages.slice_planning_stage import SlicePlanningStage

    context: dict[str, Any] = {"file_path": file_path}
    slices = SlicePlanningStage().process([], params, context)
    filtered = [
        segment
        for segment in slices
        if segment.get("metadata", {}).get("source") == "loop_detection"
    ]
    result = context.get("loop_detection_result")
    min_score = float(params.get("loop_detection", {}).get("min_score", 0.3))
    excluded_zones = (
        [
            [lo, hi]
            for lo, hi in perfect_loop_exclusion_zones(result.all_candidates, min_score)
        ]
        if result is not None
        else [
            [
                float(seg["start_time"]),
                float(seg["start_time"])
                + 0.90 * (float(seg["end_time"]) - float(seg["start_time"])),
            ]
            for seg in filtered
            if "start_time" in seg
            and "end_time" in seg
            and float(seg["end_time"]) > float(seg["start_time"])
        ]
    )
    return _PlannedSlices(filtered, excluded_zones)


def _attach_loop_waveforms(
    file_path: str,
    slices: list[dict[str, Any]],
    bins: int = 240,
    span_offset_sec: float = 0.0,
    span_end_sec: float | None = None,
) -> list[dict[str, Any]]:
    """Attach downsampled min/max waveform bins for each planned loop without mutating it."""
    if not slices:
        return []
    if not any("start_time" in item and "end_time" in item for item in slices):
        return [dict(item) for item in slices]
    import audioread
    import numpy as np

    try:
        audio, sr = _load_audio_or_span(file_path, span_offset_sec, span_end_sec)
    except (OSError, RuntimeError, ValueError, EOFError, audioread.DecodeError):
        return [dict(item) for item in slices]
    enriched: list[dict[str, Any]] = []
    for item in slices:
        if "start_time" not in item or "end_time" not in item:
            enriched.append(dict(item))
            continue
        start_idx = max(0, min(round(float(item["start_time"]) * sr), len(audio)))
        end_idx = max(start_idx, min(round(float(item["end_time"]) * sr), len(audio)))
        segment = audio[start_idx:end_idx]
        meta = item.get("metadata") or {}
        if (
            meta.get("source") == "fractional_repeat"
            and meta.get("target_duration")
            and len(segment) > 0
        ):
            target_samples = max(1, round(float(meta["target_duration"]) * sr))
            stretch = float(meta.get("stretch_factor", 1.0))
            if abs(stretch - 1.0) > 1e-4:
                eff_len = max(1, round(len(segment) / stretch))
                x_old = np.linspace(0.0, 1.0, len(segment))
                x_new = np.linspace(0.0, 1.0, eff_len)
                segment = np.interp(x_new, x_old, segment)
            reps = (target_samples + len(segment) - 1) // len(segment)
            segment = np.tile(segment, reps)[:target_samples]
        if len(segment) == 0:
            waveform: list[list[float]] = []
        else:
            n_bins = min(bins, len(segment))
            waveform = [
                [float(np.min(part)), float(np.max(part))]
                for part in np.array_split(segment, n_bins)
            ]
        enriched.append({**item, "preview_waveform": waveform})
    return enriched


def _preview_recording_with_span(db: Session, project_id: int, recording_id: int):
    """Resolve a recording and its backing audio span (materialized or virtual)."""
    from src.core.audio_span import resolve_recording_span

    project = db.get(ProjectModel, project_id)
    recording = db.get(RecordingModel, recording_id)
    if not project or not recording or recording.project_id != project_id:
        raise HTTPException(status_code=404, detail="Recording not found")
    try:
        span = resolve_recording_span(db, recording)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Source audio not found")
    return recording, span


def _preview_recording(
    db: Session, project_id: int, recording_id: int
) -> RecordingModel:
    """Resolve the source from the database, never from a client-supplied path."""
    recording, _ = _preview_recording_with_span(db, project_id, recording_id)
    return recording


@ui_router.get("/projects/{project_id}/recordings/{recording_id}/source")
def recording_source_audio(
    project_id: int,
    recording_id: int,
    request: Request,
    db: Session = Depends(get_db),
) -> Response:
    """Stream the original recording or a frame-exact WAV slice for virtual passages."""
    from src.core.audio_span import parse_byte_range, render_span_wav_bytes

    _, span = _preview_recording_with_span(db, project_id, recording_id)
    if not span.is_virtual:
        return FileResponse(span.source_path)

    wav_bytes = render_span_wav_bytes(span.source_path, span.start_sec, span.end_sec)
    total = len(wav_bytes)
    range_header = request.headers.get("range")
    parsed_range = parse_byte_range(range_header, total)
    if parsed_range is not None:
        start_b, end_b = parsed_range
        return Response(
            content=wav_bytes[start_b : end_b + 1],
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            media_type="audio/wav",
            headers={
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes {start_b}-{end_b}/{total}",
                "Content-Length": str(end_b - start_b + 1),
            },
        )
    return Response(
        content=wav_bytes,
        status_code=status.HTTP_200_OK,
        media_type="audio/wav",
        headers={"Accept-Ranges": "bytes", "Content-Length": str(total)},
    )


@ui_router.get("/projects/{project_id}/recordings/{recording_id}/overview")
async def recording_source_overview(
    project_id: int, recording_id: int, db: Session = Depends(get_db)
) -> dict[str, Any]:
    """Analyze the source before planning so settings have visual context."""
    _, span = _preview_recording_with_span(db, project_id, recording_id)
    if span.is_virtual:
        return await asyncio.to_thread(
            _source_overview, span.source_path, span.start_sec, span.end_sec
        )
    return await asyncio.to_thread(_source_overview, span.source_path)


@ui_router.post("/projects/{project_id}/recordings/{recording_id}/plan")
async def preview_recording_plan(
    project_id: int,
    recording_id: int,
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return proposed loops for review without running the rendering workflow."""
    from src.ui.loop_audition import store_plan

    recording, span = _preview_recording_with_span(db, project_id, recording_id)
    form = await request.form()
    overview = (
        await asyncio.to_thread(
            _source_overview, span.source_path, span.start_sec, span.end_sec
        )
        if span.is_virtual
        else await asyncio.to_thread(_source_overview, span.source_path)
    )
    if form.get("processing_mode") == "advanced":
        workflow_cls = WORKFLOW_REGISTRY["sample_pack_workflow"]
        workflow = workflow_cls(db)
        overrides = _parse_param_overrides(form, workflow)
        params = overrides.get("2", {})
        effective_bpm = overview["bpm"]
    else:
        params = _guided_loop_params(form, overview["bpm"])
        effective_bpm = params["loop_detection"]["bpm_override"]

    def _run_plan() -> list[dict]:
        with _span_as_source_path(span) as src_path:
            return _preview_loop_plan(src_path, params)

    slices = await asyncio.to_thread(_run_plan) if not overview.get("silent") else []
    excluded_zones = getattr(slices, "excluded_start_zones", None)
    if excluded_zones is None:
        excluded_zones = [
            [
                float(seg["start_time"]),
                float(seg["start_time"])
                + 0.90 * (float(seg["end_time"]) - float(seg["start_time"])),
            ]
            for seg in slices
            if "start_time" in seg
            and "end_time" in seg
            and float(seg["end_time"]) > float(seg["start_time"])
        ]
    plan_token = (
        await asyncio.to_thread(
            store_plan,
            recording,
            slices,
            excluded_start_zones=excluded_zones,
            source_path=span.source_path,
            span_offset_sec=span.start_sec,
            span_end_sec=span.end_sec,
        )
        if not overview.get("silent")
        else None
    )
    if slices:
        response_slices = (
            await asyncio.to_thread(
                _attach_loop_waveforms,
                span.source_path,
                slices,
                240,
                span.start_sec,
                span.end_sec,
            )
            if span.is_virtual
            else await asyncio.to_thread(
                _attach_loop_waveforms, span.source_path, slices
            )
        )
    else:
        response_slices = []
    return {
        "slices": response_slices,
        "plan_token": plan_token,
        "bpm": effective_bpm,
        "silent": overview.get("silent", False),
        "cluster_count": getattr(slices, "cluster_count", len(response_slices)),
        "rejected_unclean_seams": getattr(slices, "rejected_unclean_seams", 0),
    }


@ui_router.post("/projects/{project_id}/recordings/{recording_id}/plan-fragments")
async def preview_recording_fragments(
    project_id: int,
    recording_id: int,
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Run second-pass fractional-repeat search outside pass-1 perfect loops."""
    import dataclasses

    from src.core.fragment_finder import FragmentLoopFinder
    from src.ui.loop_audition import load_plan, store_plan

    recording, span = _preview_recording_with_span(db, project_id, recording_id)
    form = await request.form()
    plan_token = str(form.get("plan_token") or "")
    if not plan_token:
        raise HTTPException(
            status_code=422, detail="Run Find loops before searching for fragments"
        )
    try:
        plan = await asyncio.to_thread(
            load_plan, recording, plan_token, source_path=span.source_path
        )
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    overview = (
        await asyncio.to_thread(
            _source_overview, span.source_path, span.start_sec, span.end_sec
        )
        if span.is_virtual
        else await asyncio.to_thread(_source_overview, span.source_path)
    )
    if overview.get("silent"):
        return {"fragments": [], "plan_token": plan_token, "excluded_zone_count": 0}

    guided = _guided_loop_params(form, overview["bpm"])
    loop_cfg = guided["loop_detection"]
    effective_bpm = loop_cfg["bpm_override"]
    min_bars = int(form.get("loop_min_bars", "1"))
    max_bars = int(form.get("loop_max_bars", "4"))
    allow_stretch = form.get("allow_marginal_stretch") is not None
    excluded_zones = [
        (float(zone[0]), float(zone[1]))
        for zone in plan.get("excluded_start_zones", [])
    ]

    finder = FragmentLoopFinder(
        min_bars=min_bars,
        max_bars=max_bars,
        min_score=loop_cfg["min_score"],
        allow_marginal_stretch=allow_stretch,
        silence_top_db=loop_cfg["silence_top_db"],
        exhaustive=True,
    )

    def _run_fragments():
        with _span_as_source_path(span) as src_path:
            return finder.evaluate_file(src_path, effective_bpm, excluded_zones)

    found, _ = await asyncio.to_thread(_run_fragments)

    fragment_slices: list[dict[str, Any]] = []
    for sc in found:
        c = sc.candidate
        fragment_slices.append(
            {
                "start_time": c.start_time,
                "end_time": c.end_time,
                "type": "loop",
                "metadata": {
                    "confidence": sc.overall_score,
                    "source": "fractional_repeat",
                    "rank": sc.rank,
                    "bpm": c.bpm,
                    "duration_bars": float(c.target_bars),
                    "target_bars": c.target_bars,
                    "target_duration": c.target_duration,
                    "fragment_duration": c.fragment_duration,
                    "repeat_count": c.repeat_count,
                    "stretch_factor": c.stretch_factor,
                    "seam_slide_source_end": c.seam_slide_source_end,
                    "seam_slide_ratio": c.seam_slide_ratio,
                    "loop_scores": dataclasses.asdict(sc.scores),
                    "musical_scores": dict(sc.musical_scores),
                    "issues": list(sc.issues),
                    "cluster_role": "lead",
                    "cluster_size": 1,
                    "relation_summary": "Lead",
                },
            }
        )

    combined = [*plan["slices"], *fragment_slices]
    new_plan_token = await asyncio.to_thread(
        store_plan,
        recording,
        combined,
        excluded_start_zones=[list(z) for z in excluded_zones],
        source_path=span.source_path,
        span_offset_sec=span.start_sec,
        span_end_sec=span.end_sec,
    )
    if fragment_slices:
        response_fragments = (
            await asyncio.to_thread(
                _attach_loop_waveforms,
                span.source_path,
                fragment_slices,
                240,
                span.start_sec,
                span.end_sec,
            )
            if span.is_virtual
            else await asyncio.to_thread(
                _attach_loop_waveforms, span.source_path, fragment_slices
            )
        )
    else:
        response_fragments = []
    return {
        "fragments": response_fragments,
        "plan_token": new_plan_token,
        "excluded_zone_count": len(excluded_zones),
    }


def _waveform_window(
    file_path: str,
    start: float,
    end: float,
    span_offset_sec: float = 0.0,
    span_end_sec: float | None = None,
) -> dict[str, Any]:
    """Read actual source detail for a zoomed timeline, not enlarged overview pixels."""
    import librosa
    import numpy as np

    if not all(math.isfinite(value) for value in (start, end)) or not (
        0 <= start < end and end - start <= 3600
    ):
        raise ValueError("Invalid waveform window")
    if span_offset_sec > 0.0 or span_end_sec is not None:
        from src.core.audio_span import read_audio_span

        abs_start = span_offset_sec + start
        abs_end = span_offset_sec + end
        if span_end_sec is not None:
            abs_end = min(abs_end, span_end_sec)
        if abs_end <= abs_start:
            raise ValueError("Waveform window is outside the recording")
        audio, sr = read_audio_span(
            file_path, start_sec=abs_start, end_sec=abs_end, target_sr=None, mono=True
        )
    else:
        audio, sr = librosa.load(
            file_path, sr=None, mono=True, offset=start, duration=end - start
        )
    if not len(audio):
        raise ValueError("Waveform window is outside the recording")
    return {
        "start": start,
        "end": start + len(audio) / sr,
        "waveform": [
            [float(np.min(part)), float(np.max(part))]
            for part in np.array_split(audio, min(1600, len(audio)))
        ],
    }


@ui_router.get("/projects/{project_id}/recordings/{recording_id}/waveform")
async def recording_waveform_window(
    project_id: int,
    recording_id: int,
    start: float,
    end: float,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Supply source-resolution waveform detail when navigating the timeline."""
    _, span = _preview_recording_with_span(db, project_id, recording_id)
    try:
        if span.is_virtual:
            return await asyncio.to_thread(
                _waveform_window,
                span.source_path,
                start,
                end,
                span.start_sec,
                span.end_sec,
            )
        return await asyncio.to_thread(_waveform_window, span.source_path, start, end)
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(status_code=422, detail="Unable to read waveform window")


def _source_regions(
    file_path: str,
    threshold: float | None,
    span_offset_sec: float = 0.0,
    span_end_sec: float | None = None,
) -> list[list[float]]:
    """Expose the planner's exact active source intervals for advanced settings."""
    import numpy as np

    from src.core.loop_evaluator import LoopEvaluator

    if threshold is not None and (
        not math.isfinite(threshold) or not 0 <= threshold <= 120
    ):
        raise ValueError("Silence threshold must be between 0 and 120 dB")
    audio, sr = _load_audio_or_span(file_path, span_offset_sec, span_end_sec)
    if not len(audio) or float(np.max(np.abs(audio))) < 1e-8:
        return []
    return [
        [start / sr, end / sr]
        for start, end in LoopEvaluator(silence_top_db=threshold)._active_regions(audio)
    ]


@ui_router.get("/projects/{project_id}/recordings/{recording_id}/regions")
async def recording_active_regions(
    project_id: int,
    recording_id: int,
    top_db: float = 40.0,
    enabled: bool = True,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Show actual planner exclusions instead of making the user interpret thresholds."""
    _, span = _preview_recording_with_span(db, project_id, recording_id)
    try:
        if span.is_virtual:
            regions = await asyncio.to_thread(
                _source_regions,
                span.source_path,
                top_db if enabled else None,
                span.start_sec,
                span.end_sec,
            )
        else:
            regions = await asyncio.to_thread(
                _source_regions,
                span.source_path,
                top_db if enabled else None,
            )
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(status_code=422, detail="Unable to analyze quiet passages")
    return {"regions": regions}


def _audition_settings(form: Any, db: Session) -> dict[str, Any]:
    """Resolve the same slicing settings used by loop production."""
    if form.get("processing_mode") == "advanced":
        workflow = WORKFLOW_REGISTRY["sample_pack_workflow"](db)
        return _parse_param_overrides(form, workflow).get("4", {})
    presets: dict[str, dict[str, Any]] = {
        "auto": {
            "seam_strategy": "auto",
            "loop_crossfade_ms": 0.0,
            "crossfade_curve": "smoothstep",
            "crossfade_mode": "auto",
            "seam_nudge_mode": "zero_crossing",
            "seam_search_ms": 15.0,
        },
        "natural": {
            "seam_strategy": "manual",
            "loop_crossfade_ms": 0.0,
            "crossfade_curve": "smoothstep",
            "crossfade_mode": "auto",
            "seam_nudge_mode": "zero_crossing",
            "seam_search_ms": 15.0,
        },
        "smooth": {
            "seam_strategy": "manual",
            "loop_crossfade_ms": 10.0,
            "crossfade_curve": "smoothstep",
            "crossfade_mode": "auto",
            "seam_nudge_mode": "zero_crossing",
            "seam_search_ms": 15.0,
        },
        "soft": {
            "seam_strategy": "manual",
            "loop_crossfade_ms": 30.0,
            "crossfade_curve": "smoothstep",
            "crossfade_mode": "auto",
            "seam_nudge_mode": "zero_crossing",
            "seam_search_ms": 15.0,
        },
        "custom": {
            "seam_strategy": "manual",
            "loop_crossfade_ms": 0.0,
            "crossfade_curve": "smoothstep",
            "crossfade_mode": "auto",
            "seam_nudge_mode": "zero_crossing",
            "seam_search_ms": 15.0,
        },
    }
    preset_name = str(form.get("loop_seam", "auto"))
    try:
        settings = dict(presets[preset_name])
    except KeyError:
        raise HTTPException(status_code=422, detail="Unknown seam treatment")
    try:
        if preset_name != "auto" and form.get("loop_crossfade_ms") not in (None, ""):
            settings["loop_crossfade_ms"] = float(str(form.get("loop_crossfade_ms")))
        if form.get("loop_seam_search_ms") not in (None, ""):
            settings["seam_search_ms"] = float(str(form.get("loop_seam_search_ms")))
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid seam numeric setting")
    if preset_name != "auto":
        if form.get("loop_crossfade_curve") not in (None, ""):
            settings["crossfade_curve"] = str(form.get("loop_crossfade_curve"))
        if form.get("loop_crossfade_mode") not in (None, ""):
            settings["crossfade_mode"] = str(form.get("loop_crossfade_mode"))
        if form.get("loop_seam_nudge_mode") not in (None, ""):
            settings["seam_nudge_mode"] = str(form.get("loop_seam_nudge_mode"))
    return settings


@ui_router.post("/projects/{project_id}/recordings/{recording_id}/audition")
async def render_recording_audition(
    project_id: int,
    recording_id: int,
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Render the actual export artifact for continuous loop audition."""
    from src.ui.loop_audition import render_audition

    _, span = _preview_recording_with_span(db, project_id, recording_id)
    form = await request.form()
    settings = _audition_settings(form, db)
    try:
        manifest = await asyncio.to_thread(
            render_audition,
            span.source_path,
            project_id,
            recording_id,
            float(form.get("start", "")),
            float(form.get("end", "")),
            settings,
            form.get("plan_token") or None,
            int(form.get("candidate_index", "0")),
            span.start_sec,
            span.end_sec,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {
        "token": manifest["token"],
        "metadata": manifest["metadata"],
        "audio_url": str(
            request.url_for(
                "recording_audition_audio",
                project_id=project_id,
                recording_id=recording_id,
                token=manifest["token"],
            )
        ),
    }


@ui_router.get("/projects/{project_id}/recordings/{recording_id}/audition/{token}")
def recording_audition_audio(
    project_id: int,
    recording_id: int,
    token: str,
    db: Session = Depends(get_db),
) -> FileResponse:
    """Stream only a rendered WAV owned by this source recording."""
    from src.ui.loop_audition import audition_asset

    recording, span = _preview_recording_with_span(db, project_id, recording_id)
    try:
        path, _ = audition_asset(recording, token, source_path=span.source_path)
    except (OSError, ValueError):
        raise HTTPException(
            status_code=404, detail="Audition unavailable; render it again"
        )
    return FileResponse(str(path), media_type="audio/wav")


@ui_router.get(
    "/projects/{project_id}/recordings/{recording_id}/audition/{token}/seam-data"
)
async def recording_audition_seam_data(
    project_id: int,
    recording_id: int,
    token: str,
    half_ms: float = 25.0,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return raw vs rendered seam waveform data and diagnostics for one audition."""
    from src.ui.loop_audition import seam_comparison_data

    recording, span = _preview_recording_with_span(db, project_id, recording_id)
    try:
        return await asyncio.to_thread(
            seam_comparison_data,
            recording,
            token,
            half_ms,
            source_path=span.source_path,
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=404, detail="Audition unavailable; render it again"
        )
    except (OSError, ValueError) as exc:
        if "Invalid audition id" in str(exc) or "Source changed" in str(exc):
            raise HTTPException(status_code=404, detail=str(exc))
        raise HTTPException(status_code=422, detail=str(exc))


@ui_router.post("/projects/{project_id}/recordings/{recording_id}/accept-loops")
def accept_recording_loops(
    project_id: int,
    recording_id: int,
    request: Request,
    tokens: list[str] = Form(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Create review samples from the exact audition artifacts without replanning."""
    from src.ui.loop_audition import accept_auditions

    recording = _preview_recording(db, project_id, recording_id)
    try:
        ids = accept_auditions(db, recording, tokens)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {
        "sample_ids": ids,
        "redirect_url": str(
            request.url_for(
                "view_recording",
                project_id=project_id,
                recording_id=recording_id,
            )
        ),
    }


@ui_router.get(
    "/projects/{project_id}/recordings/{recording_id}/process",
    response_class=HTMLResponse,
)
async def process_recording_ui(
    project_id: int,
    recording_id: int,
    request: Request,
    db: Session = Depends(get_db),
):
    """Renders the recording processing page with available workflows."""
    project = db.get(ProjectModel, project_id)
    recording = db.get(RecordingModel, recording_id)
    if not project or not recording or recording.project_id != project_id:
        raise HTTPException(status_code=404, detail="Recording not found")

    parent_recording = None
    prev_chunk = None
    next_chunk = None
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

    workflows = {
        key: cls(db) if _takes_session(cls) else cls()
        for key, cls in WORKFLOW_REGISTRY.items()
    }
    stages = {name: cls() for name, cls in STAGE_REGISTRY.items()}
    return templates.TemplateResponse(
        request=request,
        name="ui/process_recording.html",
        context={
            "project": project,
            "recording": recording,
            "parent_recording": parent_recording,
            "prev_chunk": prev_chunk,
            "next_chunk": next_chunk,
            "workflows": workflows,
            "workflow_configs": {
                key: _workflow_config(w) for key, w in workflows.items()
            },
            "stages": stages,
            "now": datetime.now(UTC),
        },
    )


def _takes_session(workflow_cls) -> bool:
    """Whether a workflow class accepts a db_session constructor argument."""
    import inspect

    init = workflow_cls.__init__
    return (
        init is not object.__init__
        and "db_session" in inspect.signature(init).parameters
    )


@ui_router.post("/projects/{project_id}/recordings/{recording_id}/process")
async def process_recording_submit(
    project_id: int,
    recording_id: int,
    request: Request,
    workflow_name: str = Form(...),
    instrument_name: str | None = Form(None),
    instrument_author: str | None = Form(None),
    db: Session = Depends(get_db),
):
    """Runs the selected workflow on the recording."""
    project = db.get(ProjectModel, project_id)
    recording = db.get(RecordingModel, recording_id)
    if not project or not recording or recording.project_id != project_id:
        raise HTTPException(status_code=404, detail="Recording not found")

    workflow_cls = WORKFLOW_REGISTRY.get(workflow_name)
    if workflow_cls is None:
        raise HTTPException(
            status_code=400, detail=f"Unknown workflow '{workflow_name}'"
        )
    workflow = workflow_cls(db) if _takes_session(workflow_cls) else workflow_cls()

    form = await request.form()
    if (
        workflow_name == "sample_pack_workflow"
        and form.get("processing_mode") == "guided"
    ):
        raise HTTPException(
            status_code=422,
            detail="Find loops, then create the selected rendered auditions. Guided loops are never replanned during export.",
        )
    param_overrides = _parse_param_overrides(form, workflow)

    output_dir = f"data/samples/project_{project_id}/recording_{recording_id}"
    context = {
        "db_session": db,
        "recording_id": recording_id,
        "project_id": project_id,
        "output_sample_dir": output_dir,
        "file_path": recording.file_path,
        "project_type": project.project_type,
        "instrument_name": instrument_name,
        "instrument_author": instrument_author,
        "stage_param_overrides": param_overrides,
    }
    workflow.run(recording.file_path, "file_path", context)

    return RedirectResponse(
        url=str(
            request.url_for(
                "view_recording", project_id=project_id, recording_id=recording_id
            )
        ),
        status_code=status.HTTP_303_SEE_OTHER,
    )
