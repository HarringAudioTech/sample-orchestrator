"""Render loop auditions once and promote those exact WAV artifacts to samples."""

import json
import math
import shutil
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from sqlmodel import Session, select

from src.core.stages.slicing_stage import SlicingStage
from src.database.models import RecordingModel, SampleModel, SampleStatus

AUDITION_ROOT = Path("data/loop_auditions")
SAMPLE_ROOT = Path("data/samples")


def _source_version(file_path: str) -> dict[str, Any]:
    """Identify the source revision so stale auditions cannot be exported."""
    path = Path(file_path)
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime": stat.st_mtime_ns,
    }


def _asset_path(project_id: int, recording_id: int, token: str) -> Path:
    """Resolve only a canonical, recording-scoped server-generated artifact id."""
    if UUID(token).hex != token:
        raise ValueError("Invalid audition id")
    return AUDITION_ROOT / str(project_id) / str(recording_id) / f"{token}.wav"


def store_plan(
    recording: RecordingModel,
    slices: list[dict[str, Any]],
    excluded_start_zones: list[list[float]] | None = None,
) -> str:
    """Retain server-owned candidate provenance for unedited and edited loops."""
    token = uuid4().hex
    path = _asset_path(recording.project_id, recording.id, token).with_suffix(
        ".plan.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "source_version": _source_version(recording.file_path),
                "slices": slices,
                "excluded_start_zones": excluded_start_zones or [],
            }
        )
    )
    return token


def load_plan(recording: RecordingModel, plan_token: str) -> dict[str, Any]:
    """Read a stored plan only when it belongs to this recording and source revision."""
    path = _asset_path(recording.project_id, recording.id, plan_token).with_suffix(
        ".plan.json"
    )
    plan = json.loads(path.read_text())
    if plan["source_version"] != _source_version(recording.file_path):
        raise ValueError("Source changed; find loops again")
    return plan


def _candidate_metadata(
    file_path: str,
    project_id: int,
    recording_id: int,
    plan_token: str | None,
    candidate_index: int,
    start: float,
    end: float,
) -> dict[str, Any]:
    """Use only stored analysis metadata, never scores supplied by the browser."""
    if not plan_token:
        return {"boundary_edited": True}
    path = _asset_path(project_id, recording_id, plan_token).with_suffix(".plan.json")
    plan = json.loads(path.read_text())
    if plan["source_version"] != _source_version(file_path):
        raise ValueError("Source changed; find loops again")
    if not 0 <= candidate_index < len(plan["slices"]):
        raise ValueError("Unknown loop candidate")
    candidate = plan["slices"][candidate_index]
    metadata = candidate.get("metadata", {})
    if math.isclose(
        start, candidate["start_time"], rel_tol=0.0, abs_tol=1e-6
    ) and math.isclose(end, candidate["end_time"], rel_tol=0.0, abs_tol=1e-6):
        return metadata
    return {"boundary_edited": True, "planned_candidate": metadata}


def render_audition(
    file_path: str,
    project_id: int,
    recording_id: int,
    start: float,
    end: float,
    settings: dict[str, Any],
    plan_token: str | None = None,
    candidate_index: int = 0,
) -> dict[str, Any]:
    """Render the production loop file without writing any sample database rows."""
    if not all(math.isfinite(value) for value in (start, end)) or not (
        0 <= start < end and 0.02 <= end - start <= 120
    ):
        raise ValueError("Choose a loop between 20 milliseconds and 120 seconds")
    for key, limit in (("seam_search_ms", 100), ("loop_crossfade_ms", 1000)):
        value = settings.get(key, 10.0)
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not (0 <= value <= limit)
        ):
            raise ValueError(f"{key} must be between 0 and {limit}")
    if settings.get("output_format", "wav").lower() != "wav":
        raise ValueError("Processed loop audition and creation use WAV output")
    if settings.get("bit_depth", 24) not in (16, 24, 32):
        raise ValueError("Choose 16, 24 or 32 bit WAV audio")
    provenance = _candidate_metadata(
        file_path, project_id, recording_id, plan_token, candidate_index, start, end
    )
    render_settings = dict(settings)
    if provenance.get("boundary_edited"):
        planned = provenance.get("planned_candidate") or {}
        if "target_duration" in planned:
            render_settings["target_duration"] = planned["target_duration"]
    else:
        for key in ("target_duration", "stretch_factor", "seam_slide_source_end"):
            if key in provenance and provenance[key] is not None:
                render_settings[key] = provenance[key]
    if "target_duration" in render_settings:
        td = render_settings["target_duration"]
        if (
            not isinstance(td, (int, float))
            or not math.isfinite(td)
            or not (0.02 <= td <= 120)
        ):
            raise ValueError("target_duration must be between 0.02 and 120 seconds")
    if "stretch_factor" in render_settings:
        sf_val = render_settings["stretch_factor"]
        if (
            not isinstance(sf_val, (int, float))
            or not math.isfinite(sf_val)
            or not (0.85 <= sf_val <= 1.18)
        ):
            raise ValueError("stretch_factor must be between 0.85 and 1.18")
    token = uuid4().hex
    path = _asset_path(project_id, recording_id, token)
    version = _source_version(file_path)
    metadata = {
        **provenance,
        **SlicingStage().render_loop_file(
            file_path, str(path), start, end, render_settings
        ),
    }
    if _source_version(file_path) != version:
        raise ValueError("Source changed during rendering; reload the recording")
    manifest = {
        "token": token,
        "source_version": version,
        "metadata": metadata,
        "requested_start": start,
        "requested_end": end,
    }
    path.with_suffix(".json").write_text(json.dumps(manifest))
    return manifest


def audition_asset(
    recording: RecordingModel, token: str
) -> tuple[Path, dict[str, Any]]:
    """Read a completed audition only when it still matches this recording."""
    path = _asset_path(recording.project_id, recording.id, token)
    manifest = json.loads(path.with_suffix(".json").read_text())
    if manifest["source_version"] != _source_version(recording.file_path):
        raise ValueError("Source changed; plan and audition the recording again")
    if not path.is_file():
        raise FileNotFoundError("Audition audio is missing; render it again")
    return path, manifest


def accept_auditions(
    db: Session, recording: RecordingModel, tokens: list[str]
) -> list[int]:
    """Create review samples by copying the auditioned files, never re-rendering."""
    if not tokens or len(tokens) > 50 or len(set(tokens)) != len(tokens):
        raise ValueError("Select between 1 and 50 distinct rendered loops")
    assets = [audition_asset(recording, token) for token in tokens]
    destination = (
        SAMPLE_ROOT / f"project_{recording.project_id}" / f"recording_{recording.id}"
    )
    destination.mkdir(parents=True, exist_ok=True)
    ids = []
    for path, manifest in assets:
        target = destination / f"loop_{manifest['token']}.wav"
        existing = db.exec(
            select(SampleModel).where(
                SampleModel.recording_id == recording.id,
                SampleModel.file_path == str(target),
            )
        ).first()
        if existing:
            ids.append(existing.id)
            continue
        shutil.copyfile(path, target)
        metadata = {**manifest["metadata"], "audition_token": manifest["token"]}
        sample = SampleModel(
            recording_id=recording.id,
            name=f"{recording.name} loop {len(ids) + 1}",
            file_path=str(target),
            start_time=metadata["source_start_time"],
            duration=metadata["duration"],
            sample_type="loop",
            status=SampleStatus.PROCESSED.value,
            metadata_json=json.dumps(metadata),
        )
        db.add(sample)
        db.flush()
        ids.append(sample.id)
    db.commit()
    return ids
