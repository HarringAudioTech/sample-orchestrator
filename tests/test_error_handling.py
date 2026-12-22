"""
Error-handling and state-integrity tests.

These tests assert that failures never leave the database or filesystem in
a partially-updated state: orphaned upload files, dangling foreign keys,
half-committed slicing runs, or misleading statuses.
"""
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from src.core.project import Project as CoreProject
from src.database.models import (
    ProjectModel,
    ProjectType,
    RecordingModel,
    SampleMappingItemModel,
    SampleModel,
    VelocityGroupModel,
    VirtualInstrumentModel,
)

# --- Upload route integrity ---


def test_upload_to_missing_project_creates_no_file(client: TestClient):
    """A 404 on upload must not write anything to the uploads dir."""
    upload_dir = Path("data/uploads/project_9999")
    assert not upload_dir.exists()

    response = client.post(
        "/api/projects/9999/recordings",
        data={"name": "nope"},
        files={"file": ("a.wav", BytesIO(b"RIFFxxxx"), "audio/wav")},
    )
    assert response.status_code == 404
    assert not upload_dir.exists()


def test_failed_upload_removes_written_file(
    client: TestClient, session: Session
):
    """If add_recording rejects the file, the bytes already written to
    disk must be removed — no orphaned uploads."""
    project = ProjectModel(name="P", project_type=ProjectType.SAMPLE_PACK.value)
    session.add(project)
    session.commit()

    upload_dir = Path(f"data/uploads/project_{project.id}")
    target = upload_dir / "bad.wav"

    with patch(
        "src.core.project.Project.add_recording",
        side_effect=ValueError("unreadable audio"),
    ):
        response = client.post(
            f"/api/projects/{project.id}/recordings",
            data={"name": "bad"},
            files={"file": ("bad.wav", BytesIO(b"not audio"), "audio/wav")},
        )

    assert response.status_code == 400
    assert not target.exists()


def test_unexpected_upload_failure_removes_file(
    client: TestClient, session: Session
):
    """Non-ValueError failures (e.g. DB errors) also clean up the file."""
    project = ProjectModel(name="P", project_type=ProjectType.SAMPLE_PACK.value)
    session.add(project)
    session.commit()

    upload_dir = Path(f"data/uploads/project_{project.id}")
    target = upload_dir / "x.wav"

    with patch(
        "src.core.project.Project.add_recording",
        side_effect=RuntimeError("db exploded"),
    ):
        # TestClient re-raises server-side exceptions; in production this is a 500
        with pytest.raises(RuntimeError, match="db exploded"):
            client.post(
                f"/api/projects/{project.id}/recordings",
                data={"name": "x"},
                files={"file": ("x.wav", BytesIO(b"data"), "audio/wav")},
            )

    assert not target.exists()


# --- DSPreset submit integrity ---


def _vi_project(session: Session) -> VirtualInstrumentModel:
    project = VirtualInstrumentModel(
        name="VI", project_type=ProjectType.VIRTUAL_INSTRUMENT.value
    )
    session.add(project)
    session.commit()
    return project


def _sample(session: Session, project: ProjectModel) -> SampleModel:
    recording = RecordingModel(
        project_id=project.id, name="r", file_path="/tmp/r.wav"
    )
    session.add(recording)
    session.commit()
    sample = SampleModel(
        recording_id=recording.id, name="s.wav", file_path="/tmp/s.wav"
    )
    session.add(sample)
    session.commit()
    return sample


def test_deleting_used_velocity_group_nulls_mapping(
    client: TestClient, session: Session
):
    """Deleting a group that a sample mapping references must not leave a
    dangling velocity_group_id."""
    project = _vi_project(session)
    sample = _sample(session, project)
    group = VelocityGroupModel(project_id=project.id, name="g", low_vel=0, high_vel=127)
    session.add(group)
    session.commit()
    session.add(
        SampleMappingItemModel(
            sample_id=sample.id, root_note=60, velocity_group_id=group.id
        )
    )
    session.commit()
    group_id = group.id

    response = client.post(
        f"/projects/{project.id}/dspreset_settings",
        data={
            "project_name": project.name,
            "layer_id": [str(group.id)],
            "deleted_layers": [str(group.id)],
            "selected_samples": [str(sample.id)],
            f"sample_root_note_{sample.id}": "60",
            f"sample_lo_key_{sample.id}": "0",
            f"sample_hi_key_{sample.id}": "127",
            f"sample_velocity_group_{sample.id}": str(group.id),
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    session.expire_all()

    # Query (not session.get): the identity map still holds the deleted
    # instance, and refreshing it would raise ObjectDeletedError.
    assert (
        session.exec(
            select(VelocityGroupModel).where(VelocityGroupModel.id == group_id)
        ).first()
        is None
    )
    mapping = session.get(SampleModel, sample.id).sample_mapping_items[0]
    # The mapping exists but must not reference the deleted group
    assert mapping.velocity_group_id is None


def test_dspreset_invalid_input_leaves_db_unchanged(
    client: TestClient, session: Session
):
    """A malformed form value must fail the request without committing
    any of the other updates from the same form."""
    project = _vi_project(session)
    sample = _sample(session, project)
    group = VelocityGroupModel(project_id=project.id, name="orig", low_vel=1, high_vel=10)
    session.add(group)
    session.commit()

    response = client.post(
        f"/projects/{project.id}/dspreset_settings",
        data={
            "project_name": "SHOULD NOT PERSIST",
            "layer_id": [str(group.id)],
            f"layer_name_{group.id}": "renamed",
            f"layer_low_vel_{group.id}": "not-a-number",
            f"layer_high_vel_{group.id}": "127",
            "selected_samples": [str(sample.id)],
            f"sample_root_note_{sample.id}": "48",
            f"sample_lo_key_{sample.id}": "0",
            f"sample_hi_key_{sample.id}": "127",
        },
    )
    assert response.status_code >= 400
    session.expire_all()

    # Nothing from the failed form may be persisted
    assert session.get(ProjectModel, project.id).name == "VI"
    g = session.get(VelocityGroupModel, group.id)
    assert g.name == "orig" and g.low_vel == 1 and g.high_vel == 10
    assert session.get(SampleModel, sample.id).sample_mapping_items == []


# --- process_recording integrity ---


def _recording_with_sample(session: Session) -> tuple[VirtualInstrumentModel, RecordingModel, SampleModel]:
    project = VirtualInstrumentModel(
        name="VI", project_type=ProjectType.VIRTUAL_INSTRUMENT.value
    )
    session.add(project)
    session.commit()
    recording = RecordingModel(
        project_id=project.id,
        name="r",
        file_path="/tmp/r.wav",
        status="uploaded",
    )
    session.add(recording)
    session.commit()
    old_sample = SampleModel(
        recording_id=recording.id, name="old.wav", file_path="/tmp/old.wav"
    )
    session.add(old_sample)
    session.commit()
    return project, recording, old_sample


def test_failed_processing_marks_recording_and_keeps_prior_state(
    session: Session,
):
    """On processing failure: recording.status -> 'failed', pre-existing
    samples survive, no new sample rows leak into a committed session."""
    project, recording, old_sample = _recording_with_sample(session)

    def chain_that_flushes_then_fails(*, initial_data, initial_data_type, chain_definition, context):
        # Simulate a stage that flushed a sample row before a later stage blew up
        partial = SampleModel(
            recording_id=recording.id,
            name="partial.wav",
            file_path="/tmp/partial.wav",
        )
        context["db_session"].add(partial)
        context["db_session"].flush()
        raise RuntimeError("stage exploded")

    core = CoreProject(project_id=project.id, db_session=session)
    with patch(
        "src.core.project.execute_stage_chain",
        side_effect=chain_that_flushes_then_fails,
    ):
        with pytest.raises(RuntimeError, match="stage exploded"):
            core.process_recording(recording.id, "/tmp/out")

    # Caller commits — only the pre-existing sample may be present
    session.commit()
    session.expire_all()

    samples = session.exec(
        select(SampleModel).where(SampleModel.recording_id == recording.id)
    ).all()
    assert [s.id for s in samples] == [old_sample.id]
    assert session.get(RecordingModel, recording.id).status == "failed"


def test_failed_processing_removes_unflushed_pending_rows(
    session: Session,
):
    """Pending (added but not yet flushed) sample rows from the aborted
    chain must also not survive into the caller's session."""
    project, recording, old_sample = _recording_with_sample(session)

    def chain_that_adds_without_flush(*, initial_data, initial_data_type, chain_definition, context):
        context["db_session"].add(
            SampleModel(
                recording_id=recording.id,
                name="pending.wav",
                file_path="/tmp/pending.wav",
            )
        )
        raise RuntimeError("exploded before flush")

    core = CoreProject(project_id=project.id, db_session=session)
    with patch(
        "src.core.project.execute_stage_chain",
        side_effect=chain_that_adds_without_flush,
    ):
        with pytest.raises(RuntimeError):
            core.process_recording(recording.id, "/tmp/out")

    session.commit()
    session.expire_all()

    samples = session.exec(
        select(SampleModel).where(SampleModel.recording_id == recording.id)
    ).all()
    assert [s.id for s in samples] == [old_sample.id]
    assert session.get(RecordingModel, recording.id).status == "failed"


def test_process_recording_missing_recording_raises_value_error(
    session: Session,
):
    """A recording id that doesn't belong to the project is rejected."""
    project, _, _ = _recording_with_sample(session)
    core = CoreProject(project_id=project.id, db_session=session)
    with pytest.raises(ValueError, match="not found"):
        core.process_recording(999999, "/tmp/out")
