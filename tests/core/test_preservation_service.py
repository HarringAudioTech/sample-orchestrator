"""Tests for preservation guards and destructive-action preflight impact reports."""

from sqlmodel import Session

from src.core.preservation_service import (
    analyze_passage_reextract_impact,
    analyze_upload_rechunk_impact,
    is_passage_protected,
    verify_confirmation_token,
)
from src.database.models import (
    LoopCandidateModel,
    ProjectModel,
    RecordingModel,
    SampleModel,
)


def _seed_upload_with_passages(session: Session):
    project = ProjectModel(name="Pres", project_type="sample_pack")
    session.add(project)
    session.flush()
    upload = RecordingModel(
        project_id=project.id, name="Main", file_path="/tmp/main.wav"
    )
    session.add(upload)
    session.flush()
    p1 = RecordingModel(
        project_id=project.id,
        parent_recording_id=upload.id,
        chunk_index=1,
        source_start_time=0.0,
        source_end_time=4.0,
        recording_role="passage_chunk",
        is_materialized=False,
        file_path="",
        name="P1",
    )
    p2 = RecordingModel(
        project_id=project.id,
        parent_recording_id=upload.id,
        chunk_index=2,
        source_start_time=6.0,
        source_end_time=10.0,
        recording_role="passage_chunk",
        is_materialized=False,
        file_path="",
        name="P2",
    )
    session.add_all([p1, p2])
    session.flush()
    return project, upload, p1, p2


def test_preservation_impact_counts_and_token_validation(session: Session) -> None:
    """Impact report itemizes protected work and invalidates tokens when state changes."""
    project, upload, p1, p2 = _seed_upload_with_passages(session)
    c_starred = LoopCandidateModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        passage_recording_id=p1.id,
        start_time=0.0,
        end_time=2.0,
        source_start_time=0.0,
        source_end_time=2.0,
        duration=2.0,
        duration_bars=1.0,
        bpm=120.0,
        triage_status="starred",
        seam_customized=True,
    )
    c_kept = LoopCandidateModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        passage_recording_id=p2.id,
        start_time=0.0,
        end_time=2.0,
        source_start_time=6.0,
        source_end_time=8.0,
        duration=2.0,
        duration_bars=1.0,
        bpm=120.0,
        triage_status="kept",
        boundary_edited=True,
        user_notes="great bassline",
    )
    c_unreviewed = LoopCandidateModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        passage_recording_id=p2.id,
        start_time=2.0,
        end_time=4.0,
        source_start_time=8.0,
        source_end_time=10.0,
        duration=2.0,
        duration_bars=1.0,
        bpm=120.0,
    )
    sample = SampleModel(
        recording_id=p1.id, name="Exported 1", file_path="/tmp/exp1.wav"
    )
    session.add_all([c_starred, c_kept, c_unreviewed, sample])
    session.commit()

    assert is_passage_protected(session, p1.id) is True
    assert is_passage_protected(session, p2.id) is True

    safe = analyze_upload_rechunk_impact(session, upload.id, force_replace_all=False)
    assert safe.has_at_risk_work is False
    assert "Safe re-run" in safe.summary_message
    assert safe.unexported_protected_count == 2
    assert safe.exported_sample_count == 1

    forced = analyze_upload_rechunk_impact(session, upload.id, force_replace_all=True)
    assert forced.has_at_risk_work is True
    assert forced.starred_count == 1
    assert forced.kept_count == 1
    assert forced.customized_seam_count == 1
    assert forced.boundary_edited_count == 1
    assert forced.annotated_count == 1
    assert forced.protected_passage_indices == [1, 2]
    assert "1 starred loop(s)" in forced.summary_message
    assert "1 kept loop(s)" in forced.summary_message
    assert (
        "1 already-exported sample(s) will remain in Samples." in forced.summary_message
    )
    assert verify_confirmation_token(forced, forced.confirmation_token) is True
    assert verify_confirmation_token(forced, "wrong-token") is False

    # Mutating protected state changes the confirmation token
    c_new = LoopCandidateModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        passage_recording_id=p2.id,
        start_time=1.0,
        end_time=3.0,
        source_start_time=7.0,
        source_end_time=9.0,
        duration=2.0,
        duration_bars=1.0,
        bpm=120.0,
        triage_status="starred",
    )
    session.add(c_new)
    session.commit()
    forced_after = analyze_upload_rechunk_impact(
        session, upload.id, force_replace_all=True
    )
    assert verify_confirmation_token(forced_after, forced.confirmation_token) is False

    # Single-passage impact check
    p1_impact = analyze_passage_reextract_impact(session, p1.id, force_replace_all=True)
    assert p1_impact.starred_count == 1
    assert p1_impact.exported_sample_count == 1
    assert p1_impact.has_at_risk_work is True
