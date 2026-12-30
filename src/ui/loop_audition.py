"""Render loop auditions once and promote those exact WAV artifacts to samples."""

import json
import math
import shutil
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import soundfile as sf
from sqlmodel import Session, select

from src.core.stages.slicing_stage import (
    VALID_CROSSFADE_CURVES,
    VALID_CROSSFADE_MODES,
    VALID_SEAM_NUDGE_MODES,
    VALID_SEAM_STRATEGIES,
    SlicingStage,
)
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
    source_path: str | None = None,
    span_offset_sec: float = 0.0,
    span_end_sec: float | None = None,
) -> str:
    """Retain server-owned candidate provenance for unedited and edited loops."""
    resolved_source = source_path or recording.file_path
    token = uuid4().hex
    path = _asset_path(recording.project_id, recording.id, token).with_suffix(
        ".plan.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "source_version": _source_version(resolved_source),
                "source_path": resolved_source,
                "span_offset_sec": float(span_offset_sec),
                "span_end_sec": (
                    float(span_end_sec) if span_end_sec is not None else None
                ),
                "slices": slices,
                "excluded_start_zones": excluded_start_zones or [],
            }
        )
    )
    return token


def load_plan(
    recording: RecordingModel,
    plan_token: str,
    source_path: str | None = None,
) -> dict[str, Any]:
    """Read a stored plan only when it belongs to this recording and source revision."""
    path = _asset_path(recording.project_id, recording.id, plan_token).with_suffix(
        ".plan.json"
    )
    plan = json.loads(path.read_text())
    resolved_source = source_path or plan.get("source_path") or recording.file_path
    if plan["source_version"] != _source_version(resolved_source):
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
    span_offset_sec: float = 0.0,
    span_end_sec: float | None = None,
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
    if "crossfade_curve" in settings and settings["crossfade_curve"] not in (
        VALID_CROSSFADE_CURVES
    ):
        raise ValueError(
            f"crossfade_curve must be one of {', '.join(VALID_CROSSFADE_CURVES)}"
        )
    if "crossfade_mode" in settings and settings["crossfade_mode"] not in (
        VALID_CROSSFADE_MODES
    ):
        raise ValueError(
            f"crossfade_mode must be one of {', '.join(VALID_CROSSFADE_MODES)}"
        )
    if "seam_nudge_mode" in settings and settings["seam_nudge_mode"] not in (
        VALID_SEAM_NUDGE_MODES
    ):
        raise ValueError(
            f"seam_nudge_mode must be one of {', '.join(VALID_SEAM_NUDGE_MODES)}"
        )
    if "seam_strategy" in settings and settings["seam_strategy"] not in (
        VALID_SEAM_STRATEGIES
    ):
        raise ValueError(
            f"seam_strategy must be one of {', '.join(VALID_SEAM_STRATEGIES)}"
        )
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
            file_path,
            str(path),
            start,
            end,
            render_settings,
            span_offset_sec=span_offset_sec,
            span_end_sec=span_end_sec,
        ),
    }
    if _source_version(file_path) != version:
        raise ValueError("Source changed during rendering; reload the recording")
    manifest = {
        "token": token,
        "source_version": version,
        "source_path": file_path,
        "span_offset_sec": float(span_offset_sec),
        "span_end_sec": float(span_end_sec) if span_end_sec is not None else None,
        "metadata": metadata,
        "requested_start": start,
        "requested_end": end,
    }
    path.with_suffix(".json").write_text(json.dumps(manifest))
    return manifest


def audition_asset(
    recording: RecordingModel,
    token: str,
    source_path: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Read a completed audition only when it still matches this recording."""
    path = _asset_path(recording.project_id, recording.id, token)
    manifest = json.loads(path.with_suffix(".json").read_text())
    resolved_source = source_path or manifest.get("source_path") or recording.file_path
    if manifest["source_version"] != _source_version(resolved_source):
        raise ValueError("Source changed; plan and audition the recording again")
    if not path.is_file():
        raise FileNotFoundError("Audition audio is missing; render it again")
    return path, manifest


def _pack_seam_segment(seg: np.ndarray, max_bins: int) -> dict[str, Any]:
    """Return exact samples when short enough, or min/max envelope bins otherwise."""
    if len(seg) <= max_bins:
        return {"mode": "samples", "values": [float(v) for v in seg]}
    return {
        "mode": "envelope",
        "bins": [
            [float(np.min(chunk)), float(np.max(chunk))]
            for chunk in np.array_split(seg, max_bins)
        ],
    }


def seam_comparison_data(
    recording: RecordingModel,
    token: str,
    half_ms: float = 25.0,
    max_bins: int = 1200,
    source_path: str | None = None,
) -> dict[str, Any]:
    """Compare rendered seam audio against un-crossfaded, un-nudged raw source."""
    if not math.isfinite(half_ms) or not (1.0 <= half_ms <= 500.0):
        raise ValueError("half_ms must be between 1 and 500")
    path, manifest = audition_asset(recording, token, source_path=source_path)
    rendered, sr = sf.read(str(path), dtype="float32")
    if rendered.ndim > 1:
        rendered = rendered.mean(axis=1)
    sr = int(sr)
    stage = SlicingStage()
    resolved_source = source_path or manifest.get("source_path") or recording.file_path
    span_offset = float(manifest.get("span_offset_sec") or 0.0)
    span_end = manifest.get("span_end_sec")
    if span_offset > 0.0 or span_end is not None:
        from src.core.audio_span import read_audio_span

        y, _ = read_audio_span(
            resolved_source,
            start_sec=span_offset,
            end_sec=float(span_end) if span_end is not None else None,
            target_sr=sr,
            mono=True,
        )
    else:
        y, _ = stage._load_audio_file(resolved_source, target_sr=sr)
    req_start = max(round(float(manifest["requested_start"]) * sr), 0)
    req_end = min(
        req_start
        + round(
            (float(manifest["requested_end"]) - float(manifest["requested_start"])) * sr
        ),
        len(y),
    )
    render_settings = manifest["metadata"].get("render_settings") or {}
    target_duration = render_settings.get("target_duration")
    if (
        isinstance(target_duration, (int, float))
        and math.isfinite(target_duration)
        and target_duration > 0
    ):
        raw_params = {
            **render_settings,
            "apply_fades": False,
        }
        raw_slice, _, _, _, _ = stage.render_tiled_loop_audio(
            y,
            sr,
            req_start,
            req_end,
            max(2, round(float(target_duration) * sr)),
            raw_params,
        )
    else:
        meta = manifest.get("metadata") or {}
        actual_start_sec = float(
            meta.get("source_start_time", manifest["requested_start"])
        )
        actual_end_sec = float(meta.get("source_end_time", manifest["requested_end"]))
        act_start = max(round(actual_start_sec * sr), 0)
        act_end = min(
            act_start + round((actual_end_sec - actual_start_sec) * sr),
            len(y),
        )
        raw_slice = y[act_start:act_end].copy()
    if render_settings.get("normalize", True) and len(raw_slice) > 0:
        peak = float(np.max(np.abs(raw_slice)))
        if peak > 1e-12:
            raw_slice = raw_slice * (0.98 / peak)
    half_samples = min(
        max(int(round(half_ms * sr / 1000.0)), 4),
        len(rendered) // 2,
        len(raw_slice) // 2,
    )
    if half_samples < 2:
        raise ValueError("Rendered loop is too short for seam comparison")
    return {
        "sample_rate": sr,
        "half_ms": half_samples / sr * 1000.0,
        "half_samples": half_samples,
        "rendered_tail": _pack_seam_segment(rendered[-half_samples:], max_bins),
        "rendered_head": _pack_seam_segment(rendered[:half_samples], max_bins),
        "raw_tail": _pack_seam_segment(raw_slice[-half_samples:], max_bins),
        "raw_head": _pack_seam_segment(raw_slice[:half_samples], max_bins),
        "seam_diagnostics": manifest["metadata"].get("seam_diagnostics") or {},
    }


def accept_auditions(
    db: Session, recording: RecordingModel, tokens: list[str]
) -> list[int]:
    """Create review samples by copying the auditioned files, never re-rendering."""
    if not tokens or len(set(tokens)) != len(tokens):
        raise ValueError("Select at least one distinct rendered loop")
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
