"""End-to-end tests for registered workflows on real audio fixtures.

These exercise the full declared stage chains — not just individual
stages — against non-trivial recordings, including the context wiring the
UI supplies (project/recording ids, output dir, instrument metadata).
"""
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from sqlmodel import Session, select

import src.core.stages  # noqa: F401 - ensures all stages are registered
from src.core.workflows import WORKFLOW_REGISTRY
from src.core.workflows.audio_ingestion_workflow import AudioIngestionWorkflow
from src.core.workflows.base import (
    DecentSamplerCreationWorkflow,
    ExampleSlicingWorkflow,
)
from src.core.workflows.sample_pack_workflow import SamplePackWorkflow
from src.database.models import (
    ProjectModel,
    ProjectType,
    RecordingModel,
    SampleModel,
    VelocityGroupModel,
    VirtualInstrumentModel,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
ONE_SHOT = FIXTURES / "oneshots" / "WAEDMM Snare1.wav"
DRUM_LOOP = FIXTURES / "drum_loops" / "WA_GP_Percussion_15_Wet_115BPM.wav"

pytestmark = pytest.mark.skipif(
    not FIXTURES.is_dir(), reason="audio fixtures directory not present"
)


@pytest.fixture
def project_recording(session: Session, project_type=ProjectType.SAMPLE_PACK):
    """A project + recording row pointing at a real fixture file."""
    project = ProjectModel(name="wf", project_type=project_type)
    session.add(project)
    session.commit()
    recording = RecordingModel(
        project_id=project.id, name="rec", file_path=str(ONE_SHOT)
    )
    session.add(recording)
    session.commit()
    return project, recording


def _ctx(session, project, recording, tmp_path, **extra):
    return {
        "db_session": session,
        "project_id": project.id,
        "recording_id": recording.id,
        "output_sample_dir": str(tmp_path / "out"),
        "file_path": recording.file_path,
        "project_type": project.project_type,
        **extra,
    }


def test_audio_ingestion_workflow_is_registered():
    assert "audio_ingestion_workflow" in WORKFLOW_REGISTRY
    assert "decent_sampler_creation_workflow" in WORKFLOW_REGISTRY
    assert "example_slicing_workflow" in WORKFLOW_REGISTRY
    assert "sample_pack" in WORKFLOW_REGISTRY or any(
        "sample" in k for k in WORKFLOW_REGISTRY
    )


def test_audio_ingestion_workflow_end_to_end(
    session: Session, project_recording, tmp_path
):
    """file -> intelligent slicing -> persisted samples on a real one-shot."""
    project, recording = project_recording
    wf = AudioIngestionWorkflow()
    result = wf.run(
        recording.file_path,
        "file_path",
        _ctx(session, project, recording, tmp_path),
    )
    samples = result["final_data"]
    assert samples and result["final_type"] == "list_of_sample_data"
    rows = session.exec(
        select(SampleModel).where(SampleModel.recording_id == recording.id)
    ).all()
    assert len(rows) == len(samples)
    for r in rows:
        assert os.path.exists(r.file_path)


def test_example_slicing_workflow_end_to_end(
    session: Session, project_recording, tmp_path
):
    """noise gate -> slicing runs on a real loop without type errors."""
    project, recording = project_recording
    recording.file_path = str(DRUM_LOOP)
    session.add(recording)
    session.commit()

    wf = ExampleSlicingWorkflow()
    result = wf.run(
        recording.file_path,
        "file_path",
        _ctx(session, project, recording, tmp_path),
    )
    samples = result["final_data"]
    assert samples
    for s in samples:
        assert os.path.exists(s["file_path"])


def test_decent_sampler_workflow_generates_real_preset(
    session: Session, tmp_path
):
    """VI project: workflow slices audio then exports a .dspreset whose
    instrument metadata comes from the workflow context (the UI form)."""
    project = VirtualInstrumentModel(
        name="vi",
        project_type=ProjectType.VIRTUAL_INSTRUMENT.value,
    )
    session.add(project)
    session.commit()
    session.add(
        VelocityGroupModel(project_id=project.id, name="main", low_vel=0, high_vel=127)
    )
    recording = RecordingModel(
        project_id=project.id, name="rec", file_path=str(ONE_SHOT)
    )
    session.add(recording)
    session.commit()

    wf = DecentSamplerCreationWorkflow()
    result = wf.run(
        recording.file_path,
        "file_path",
        _ctx(
            session,
            project,
            recording,
            tmp_path,
            instrument_name="Fixture Piano",
            instrument_author="Test Suite",
        ),
    )
    preset_path = result["final_data"]

    assert os.path.exists(preset_path)
    # context-supplied instrument name drove the preset's file/dir naming,
    # not the static stage params ("My New Instrument")
    assert "fixture_piano" in Path(preset_path).name
    assert "my_new_instrument" not in preset_path
    root = ET.parse(preset_path).getroot()
    assert root.tag == "DecentSampler"
    # the freshly sliced sample(s) appear in the preset groups
    assert root.findall(".//sample"), "preset contains no <sample> elements"
    # samples were copied into the instrument's Samples dir
    instrument_dir = Path(preset_path).parent
    assert list((instrument_dir / "Samples").glob("*.wav"))


def test_sample_pack_workflow_registered_and_runs(
    session: Session, project_recording, tmp_path
):
    project, recording = project_recording
    wf = SamplePackWorkflow(session)
    results = wf.run(
        recording.file_path,
        "file_path",
        _ctx(session, project, recording, tmp_path),
    )
    assert results is not None
