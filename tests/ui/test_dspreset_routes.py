"""
Integration tests for DSPreset settings UI routes.
Migrated to FastAPI and SQLModel.
"""
from fastapi.testclient import TestClient
from sqlmodel import Session

from src.database.models import (
    ProjectModel,
    ProjectType,
    RecordingModel,
    SampleMappingItemModel,
    SampleModel,
    VelocityGroupModel,
    VirtualInstrumentModel,
)


# --- Helper functions ---
def create_virtual_instrument_project(session: Session, name: str = "Test VI Project") -> VirtualInstrumentModel:
    """Creates a virtual instrument project for testing."""
    project = VirtualInstrumentModel(
        name=name,
        project_type=ProjectType.VIRTUAL_INSTRUMENT.value,
        base_note=60,
        round_robins=1
    )
    session.add(project)
    session.commit()
    return project


def create_sample(session: Session, project: ProjectModel, name: str = "kick.wav") -> SampleModel:
    """Creates a recording with one sample attached to the project."""
    recording = RecordingModel(
        project_id=project.id, name="rec1", file_path="/tmp/rec1.wav"
    )
    session.add(recording)
    session.commit()
    sample = SampleModel(
        recording_id=recording.id, name=name, file_path=f"/tmp/{name}"
    )
    session.add(sample)
    session.commit()
    return sample

# --- Tests ---

def test_dspreset_settings_page_loads(client: TestClient, session: Session):
    """Test that the DSPreset settings page loads correctly for a virtual instrument project."""
    project = create_virtual_instrument_project(session)
    response = client.get(f"/projects/{project.id}/dspreset_settings")
    assert response.status_code == 200
    assert "DSPreset Settings" in response.text
    assert "Project Name" in response.text

def test_dspreset_settings_page_not_for_sample_pack(client: TestClient, session: Session):
    """Test that the DSPreset settings page returns 403 for a sample pack project."""
    project = ProjectModel(name="Test Sample Pack", project_type=ProjectType.SAMPLE_PACK.value)
    session.add(project)
    session.commit()
    response = client.get(f"/projects/{project.id}/dspreset_settings")
    assert response.status_code == 403

def test_update_dspreset_settings(client: TestClient, session: Session):
    """Test that the DSPreset settings are persisted to the project."""
    project = create_virtual_instrument_project(session)

    response = client.post(
        f"/projects/{project.id}/dspreset_settings",
        data={
            "project_name": "Updated VI Project",
            "author": "Test Author",
            "base_note": "61",
            "round_robins": "3",
        },
        follow_redirects=False,
    )

    assert response.status_code == 303
    updated_project = session.get(ProjectModel, project.id)
    assert updated_project.name == "Updated VI Project"
    assert updated_project.base_note == 61
    assert updated_project.round_robins == 3
    assert updated_project.meta_data["author"] == "Test Author"


def test_dspreset_submit_persists_velocity_groups_and_mappings(
    client: TestClient, session: Session
):
    """Full round-trip: update a group, create a new one, delete one, map a sample."""
    project = create_virtual_instrument_project(session)
    sample = create_sample(session, project)

    keep = VelocityGroupModel(project_id=project.id, name="soft", low_vel=0, high_vel=63)
    delete_me = VelocityGroupModel(project_id=project.id, name="loud", low_vel=64, high_vel=127)
    session.add_all([keep, delete_me])
    session.commit()

    response = client.post(
        f"/projects/{project.id}/dspreset_settings",
        data={
            "project_name": project.name,
            "author": "A",
            "base_note": "60",
            "round_robins": "1",
            "layer_id": [str(keep.id), str(delete_me.id), "new_1"],
            f"layer_name_{keep.id}": "soft-renamed",
            f"layer_low_vel_{keep.id}": "0",
            f"layer_high_vel_{keep.id}": "70",
            "layer_name_new_1": "hard",
            "layer_low_vel_new_1": "71",
            "layer_high_vel_new_1": "127",
            "deleted_layers": [str(delete_me.id)],
            "selected_samples": [str(sample.id)],
            f"sample_root_note_{sample.id}": "48",
            f"sample_lo_key_{sample.id}": "0",
            f"sample_hi_key_{sample.id}": "96",
            f"sample_velocity_group_{sample.id}": str(keep.id),
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    session.expire_all()

    groups = {
        g.name: g
        for g in session.get(ProjectModel, project.id).velocity_groups
    }
    assert set(groups) == {"soft-renamed", "hard"}
    assert groups["soft-renamed"].high_vel == 70
    assert groups["hard"].low_vel == 71

    mappings = session.get(SampleModel, sample.id).sample_mapping_items
    assert len(mappings) == 1
    mapping = mappings[0]
    assert mapping.root_note == 48
    assert mapping.key_range_start == 0
    assert mapping.key_range_end == 96
    assert mapping.velocity_group_id == keep.id


def test_dspreset_submit_deselected_sample_mapping_removed(
    client: TestClient, session: Session
):
    """Unchecking a sample removes its existing mapping item."""
    project = create_virtual_instrument_project(session)
    sample = create_sample(session, project)
    session.add(
        SampleMappingItemModel(sample_id=sample.id, root_note=60)
    )
    session.commit()

    response = client.post(
        f"/projects/{project.id}/dspreset_settings",
        data={
            "project_name": project.name,
            "base_note": "60",
            "round_robins": "1",
            # selected_samples omitted -> sample deselected
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    session.expire_all()
    assert session.get(SampleModel, sample.id).sample_mapping_items == []


def test_dspreset_submit_rejects_sample_pack(client: TestClient, session: Session):
    """POST on a sample pack project is rejected."""
    project = ProjectModel(name="SP", project_type=ProjectType.SAMPLE_PACK.value)
    session.add(project)
    session.commit()
    response = client.post(
        f"/projects/{project.id}/dspreset_settings",
        data={"project_name": "SP"},
    )
    assert response.status_code == 403
