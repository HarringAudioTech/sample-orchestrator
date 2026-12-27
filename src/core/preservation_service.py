"""Preservation guards and destructive-action preflight impact analysis."""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
from typing import Any

from sqlmodel import Session, select

from src.database.models import LoopCandidateModel, RecordingModel, SampleModel


@dataclasses.dataclass(frozen=True)
class PreservationImpact:
    """Itemized impact report describing user-curated work at risk on a destructive action."""

    scope: str
    protected_passage_count: int
    protected_passage_indices: list[int]
    starred_count: int
    kept_count: int
    customized_seam_count: int
    boundary_edited_count: int
    annotated_count: int
    exported_sample_count: int
    unexported_protected_count: int
    has_at_risk_work: bool
    summary_message: str
    confirmation_token: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this impact report to a JSON-friendly dictionary."""
        return dataclasses.asdict(self)


class PreservationConflictError(Exception):
    """Raised when a destructive action lacks a valid confirmation token for at-risk work."""

    def __init__(self, impact: PreservationImpact) -> None:
        super().__init__(impact.summary_message)
        self.impact = impact


def is_candidate_protected(candidate: LoopCandidateModel) -> bool:
    """Return True when a candidate carries user curation, edits, notes, or an export."""
    return candidate.is_protected


def is_passage_protected(db: Session, passage_id: int) -> bool:
    """Return True when a passage owns exported samples or any protected loop candidate."""
    has_sample = (
        db.exec(
            select(SampleModel.id).where(SampleModel.recording_id == passage_id)
        ).first()
        is not None
    )
    if has_sample:
        return True
    candidates = db.exec(
        select(LoopCandidateModel).where(
            LoopCandidateModel.passage_recording_id == passage_id
        )
    ).all()
    return any(is_candidate_protected(cand) for cand in candidates)


def _compute_token(
    scope: str,
    target_id: int,
    passage_ids: list[int],
    candidate_stamps: list[tuple[int, str]],
) -> str:
    """Build a deterministic SHA-256 confirmation token bound to exact at-risk state."""
    payload = {
        "scope": scope,
        "target_id": target_id,
        "passage_ids": sorted(passage_ids),
        "candidates": sorted(candidate_stamps),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return digest


def _format_passage_label(indices: list[int]) -> str:
    """Format passage indices compactly for confirmation warnings."""
    if not indices:
        return ""
    sorted_idx = sorted(set(indices))
    shown = [f"#{i}" for i in sorted_idx[:6]]
    if len(sorted_idx) > 6:
        shown.append(f"+{len(sorted_idx) - 6} more")
    noun = "Passage" if len(sorted_idx) == 1 else "Passages"
    return f" ({noun} {', '.join(shown)})"


def _build_impact(
    scope: str,
    target_id: int,
    protected_passages: list[RecordingModel],
    candidates: list[LoopCandidateModel],
    exported_sample_count: int,
    force_replace_all: bool,
) -> PreservationImpact:
    """Aggregate exact counts, message, and confirmation token for protected work."""
    unexported_protected = [
        c
        for c in candidates
        if is_candidate_protected(c)
        and c.triage_status != "exported"
        and c.sample_id is None
    ]
    starred_count = sum(1 for c in unexported_protected if c.triage_status == "starred")
    kept_count = sum(1 for c in unexported_protected if c.triage_status == "kept")
    customized_seam_count = sum(1 for c in unexported_protected if c.seam_customized)
    boundary_edited_count = sum(1 for c in unexported_protected if c.boundary_edited)
    annotated_count = sum(
        1 for c in unexported_protected if bool((c.user_notes or "").strip())
    )
    passage_indices = sorted(
        {p.chunk_index for p in protected_passages if p.chunk_index is not None}
    )
    passage_ids = [p.id for p in protected_passages if p.id is not None]
    candidate_stamps = [
        (c.id, str(c.updated_at or ""))
        for c in unexported_protected
        if c.id is not None
    ]
    has_at_risk_work = force_replace_all and len(unexported_protected) > 0

    if not unexported_protected and exported_sample_count == 0:
        summary = "No preserved loops or exported samples will be affected."
    elif not force_replace_all:
        summary = (
            f"Safe re-run: {len(unexported_protected)} preserved unexported loop(s)"
            f"{_format_passage_label(passage_indices)} and {exported_sample_count} "
            "exported sample(s) will be kept."
        )
    else:
        parts: list[str] = []
        if starred_count:
            parts.append(f"{starred_count} starred loop(s)")
        if kept_count:
            parts.append(f"{kept_count} kept loop(s)")
        if customized_seam_count:
            parts.append(f"{customized_seam_count} with custom seam settings")
        if boundary_edited_count:
            parts.append(f"{boundary_edited_count} with custom boundaries")
        if annotated_count:
            parts.append(f"{annotated_count} with notes")
        if not parts:
            parts.append(f"{len(unexported_protected)} preserved loop(s)")
        detail = ", ".join(parts)
        safe_note = (
            f" {exported_sample_count} already-exported sample(s) will remain in Samples."
            if exported_sample_count
            else ""
        )
        summary = (
            f"Proceeding without exporting first will permanently discard: {detail}"
            f"{_format_passage_label(passage_indices)}.{safe_note}"
        )

    token = _compute_token(scope, target_id, passage_ids, candidate_stamps)
    return PreservationImpact(
        scope=scope,
        protected_passage_count=len(protected_passages),
        protected_passage_indices=passage_indices,
        starred_count=starred_count,
        kept_count=kept_count,
        customized_seam_count=customized_seam_count,
        boundary_edited_count=boundary_edited_count,
        annotated_count=annotated_count,
        exported_sample_count=exported_sample_count,
        unexported_protected_count=len(unexported_protected),
        has_at_risk_work=has_at_risk_work,
        summary_message=summary,
        confirmation_token=token,
    )


def analyze_upload_rechunk_impact(
    db: Session, upload_id: int, force_replace_all: bool = False
) -> PreservationImpact:
    """Assess protected passages/candidates that an upload re-chunk would affect."""
    chunks = list(
        db.exec(
            select(RecordingModel).where(
                RecordingModel.parent_recording_id == upload_id
            )
        ).all()
    )
    chunk_ids = [c.id for c in chunks if c.id is not None]
    candidates = list(
        db.exec(
            select(LoopCandidateModel).where(
                LoopCandidateModel.upload_recording_id == upload_id
            )
        ).all()
    )
    sample_count = 0
    protected_passages: list[RecordingModel] = []
    for chunk in chunks:
        if chunk.id is None:
            continue
        chunk_samples = db.exec(
            select(SampleModel.id).where(SampleModel.recording_id == chunk.id)
        ).all()
        sample_count += len(chunk_samples)
        chunk_cands = [c for c in candidates if c.passage_recording_id == chunk.id]
        if chunk_samples or any(is_candidate_protected(c) for c in chunk_cands):
            protected_passages.append(chunk)
    # Also include upload-level samples if any exist directly on the upload
    if not chunk_ids:
        sample_count += len(
            db.exec(
                select(SampleModel.id).where(SampleModel.recording_id == upload_id)
            ).all()
        )
    return _build_impact(
        scope="upload_rechunk",
        target_id=upload_id,
        protected_passages=protected_passages,
        candidates=candidates,
        exported_sample_count=sample_count,
        force_replace_all=force_replace_all,
    )


def analyze_passage_reextract_impact(
    db: Session, passage_id: int, force_replace_all: bool = False
) -> PreservationImpact:
    """Assess protected candidates/samples on a single passage before re-extraction."""
    passage = db.get(RecordingModel, passage_id)
    candidates = list(
        db.exec(
            select(LoopCandidateModel).where(
                LoopCandidateModel.passage_recording_id == passage_id
            )
        ).all()
    )
    sample_count = len(
        db.exec(
            select(SampleModel.id).where(SampleModel.recording_id == passage_id)
        ).all()
    )
    protected_passages = (
        [passage]
        if passage is not None
        and (sample_count > 0 or any(is_candidate_protected(c) for c in candidates))
        else []
    )
    return _build_impact(
        scope="passage_reextract",
        target_id=passage_id,
        protected_passages=protected_passages,
        candidates=candidates,
        exported_sample_count=sample_count,
        force_replace_all=force_replace_all,
    )


def verify_confirmation_token(impact: PreservationImpact, token: str | None) -> bool:
    """Validate a preflight confirmation token in constant time."""
    if not token:
        return False
    return hmac.compare_digest(impact.confirmation_token, token.strip())
