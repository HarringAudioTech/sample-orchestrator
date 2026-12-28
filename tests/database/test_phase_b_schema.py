"""Tests for Phase B SQLModel schema, cascades, protection flags, and migrations."""

from pathlib import Path

from sqlalchemy import text
from sqlmodel import Session, SQLModel, create_engine, select

from src.database import models
from src.database.utils import (
    _ensure_default_pipeline_profile,
    _ensure_phase_b_columns,
    _ensure_recording_provenance_columns,
)


def test_phase_b_tables_and_project_cascades(session: Session) -> None:
    """New Phase B tables persist cleanly and cascade-delete with parent project."""
    project = models.ProjectModel(name="Phase B", project_type="sample_pack")
    session.add(project)
    session.flush()

    upload = models.RecordingModel(
        project_id=project.id,
        name="Upload",
        file_path="/tmp/upload.wav",
        recording_role="upload",
        is_materialized=True,
    )
    session.add(upload)
    session.flush()

    passage = models.RecordingModel(
        project_id=project.id,
        parent_recording_id=upload.id,
        chunk_index=1,
        source_start_time=2.0,
        source_end_time=6.0,
        padded_start_time=1.75,
        padded_end_time=6.25,
        recording_role="passage_chunk",
        is_materialized=False,
        file_path="",
        bpm_confidence=0.85,
        needs_bpm_review=False,
        name="Upload — Passage 01",
    )
    session.add(passage)
    session.flush()
    assert passage.is_virtual_span is True
    assert passage.effective_span_start == 1.75
    assert passage.effective_span_end == 6.25

    c1 = models.LoopCandidateModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        passage_recording_id=passage.id,
        extraction_pass=1,
        start_time=0.25,
        end_time=2.25,
        source_start_time=2.0,
        source_end_time=4.0,
        duration=2.0,
        duration_bars=1.0,
        bpm=120.0,
        scores_json='{"seam": 0.9}',
        fingerprint_json='{"chroma": [0.1, 0.2]}',
        seam_settings_json='{"crossfade_curve": "smoothstep"}',
    )
    c2 = models.LoopCandidateModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        passage_recording_id=passage.id,
        extraction_pass=2,
        start_time=2.25,
        end_time=3.25,
        source_start_time=4.0,
        source_end_time=5.0,
        duration=1.0,
        duration_bars=0.5,
        bpm=120.0,
        triage_status="starred",
    )
    session.add_all([c1, c2])
    session.flush()

    assert c1.is_protected is False
    assert c2.is_protected is True
    assert c1.scores == {"seam": 0.9}
    assert c1.fingerprint == {"chroma": [0.1, 0.2]}
    assert c1.seam_settings == {"crossfade_curve": "smoothstep"}

    cluster = models.LoopClusterModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        representative_candidate_id=c1.id,
        cluster_size=2,
        has_pass2_members=True,
        cross_passage=False,
        metadata_json='{"family": "a"}',
    )
    session.add(cluster)
    session.flush()

    member = models.LoopClusterMemberModel(
        cluster_id=cluster.id,
        candidate_id=c2.id,
        role="variant",
        primary_relation="scale_containment",
    )
    edge = models.LoopRelationEdgeModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        source_candidate_id=c1.id,
        target_candidate_id=c2.id,
        relation_type="scale_containment",
        confidence=0.92,
        detector_name="scale_containment",
        metadata_json='{"ratio": 2.0}',
    )
    session.add_all([member, edge])
    session.commit()

    assert cluster.meta_data == {"family": "a"}
    assert edge.meta_data == {"ratio": 2.0}

    # Cascade delete from ProjectModel cleans up candidates, clusters, members, and edges
    project_id = project.id
    cluster_id = cluster.id
    session.delete(project)
    session.commit()
    assert (
        session.exec(
            select(models.LoopCandidateModel).where(
                models.LoopCandidateModel.project_id == project_id
            )
        ).all()
        == []
    )
    assert (
        session.exec(
            select(models.LoopClusterModel).where(
                models.LoopClusterModel.project_id == project_id
            )
        ).all()
        == []
    )
    assert (
        session.exec(
            select(models.LoopClusterMemberModel).where(
                models.LoopClusterMemberModel.cluster_id == cluster_id
            )
        ).all()
        == []
    )
    assert (
        session.exec(
            select(models.LoopRelationEdgeModel).where(
                models.LoopRelationEdgeModel.project_id == project_id
            )
        ).all()
        == []
    )


def test_loop_candidate_protection_triggers() -> None:
    """Every curation/edit marker marks a candidate as protected."""
    base = dict(
        project_id=1,
        upload_recording_id=1,
        start_time=0.0,
        end_time=2.0,
        source_start_time=0.0,
        source_end_time=2.0,
        duration=2.0,
        duration_bars=1.0,
        bpm=120.0,
    )
    assert models.LoopCandidateModel(**base).is_protected is False
    assert (
        models.LoopCandidateModel(**base, triage_status="rejected").is_protected
        is False
    )
    assert models.LoopCandidateModel(**base, triage_status="kept").is_protected is True
    assert (
        models.LoopCandidateModel(**base, triage_status="starred").is_protected is True
    )
    assert (
        models.LoopCandidateModel(**base, triage_status="exported").is_protected is True
    )
    assert models.LoopCandidateModel(**base, seam_customized=True).is_protected is True
    assert models.LoopCandidateModel(**base, boundary_edited=True).is_protected is True
    assert (
        models.LoopCandidateModel(**base, user_notes="  punchy  ").is_protected is True
    )
    assert models.LoopCandidateModel(**base, user_notes="   ").is_protected is False
    assert models.LoopCandidateModel(**base, sample_id=42).is_protected is True


def test_phase_b_legacy_migration_and_default_profile_seed(tmp_path: Path) -> None:
    """Migrations upgrade legacy SQLite tables idempotently and seed Default profile once."""
    db_file = tmp_path / "phase_b_legacy.db"
    engine = create_engine(f"sqlite:///{db_file}")
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE recordings ("
                "id INTEGER PRIMARY KEY, project_id INTEGER NOT NULL, "
                "name VARCHAR(255) NOT NULL, file_path VARCHAR(512) NOT NULL)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO recordings (id, project_id, name, file_path) "
                "VALUES (1, 1, 'Legacy Upload', '/tmp/legacy.wav')"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE processing_jobs ("
                "id INTEGER PRIMARY KEY, project_id INTEGER NOT NULL, "
                "job_type VARCHAR(64) NOT NULL)"
            )
        )

    SQLModel.metadata.create_all(engine)
    _ensure_recording_provenance_columns(engine)
    _ensure_phase_b_columns(engine)
    _ensure_phase_b_columns(engine)  # idempotent
    _ensure_default_pipeline_profile(engine)
    _ensure_default_pipeline_profile(engine)  # idempotent

    with engine.begin() as conn:
        rec_cols = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(recordings)")).fetchall()
        }
        assert {
            "is_materialized",
            "padded_start_time",
            "padded_end_time",
            "bpm_confidence",
            "bpm_override",
            "needs_bpm_review",
        }.issubset(rec_cols)
        job_cols = {
            row[1]
            for row in conn.execute(
                text("PRAGMA table_info(processing_jobs)")
            ).fetchall()
        }
        assert {
            "parent_job_id",
            "stage_name",
            "profile_id",
            "worker_pid",
        }.issubset(job_cols)
        row = conn.execute(
            text(
                "SELECT name, is_materialized, needs_bpm_review "
                "FROM recordings WHERE id = 1"
            )
        ).fetchone()
        assert row == ("Legacy Upload", 1, 0)

    with Session(engine) as session:
        profiles = session.exec(select(models.PipelineProfileModel)).all()
        assert len(profiles) == 1
        assert profiles[0].name == "Default"
        assert profiles[0].is_default is True
        assert profiles[0].chunking_config["materialize_wavs"] is False
        assert profiles[0].grouping_config["scope"] == "upload"
    engine.dispose()
