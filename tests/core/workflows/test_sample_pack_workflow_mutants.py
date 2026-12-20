"""Mutation-killing tests for SamplePackWorkflow metadata, chain and run()."""

import logging

import pytest
from sqlalchemy.orm import Session

from src.core.workflows.sample_pack_workflow import SamplePackWorkflow
from src.database.models import RecordingModel

MOD = "src.core.workflows.sample_pack_workflow"

FIXTURES = __import__("pathlib").Path(__file__).resolve().parents[3] / "fixtures"
ONE_SHOT = FIXTURES / "oneshots" / "WAEDMM Snare1.wav"


@pytest.fixture
def project_recording(session: Session):
    from src.database.models import ProjectModel, ProjectType

    project = ProjectModel(name="spw", project_type=ProjectType.SAMPLE_PACK)
    session.add(project)
    session.commit()
    recording = RecordingModel(
        project_id=project.id, name="rec", file_path=str(ONE_SHOT)
    )
    session.add(recording)
    session.commit()
    return project, recording


class TestMetadata:
    def test_name_exact(self, session):
        assert SamplePackWorkflow(session).name == "sample_pack_workflow"

    def test_description_exact(self, session):
        assert SamplePackWorkflow(session).description == (
            "Complete pipeline: noise reduction -> onset detection -> "
            "classification -> slicing."
        )

    def test_properties_are_properties(self, session):
        wf = SamplePackWorkflow(session)
        assert isinstance(wf.name, str)
        assert isinstance(wf.description, str)
        assert isinstance(wf.stages_definition, list)

    def test_stages_definition_exact(self, session):
        assert SamplePackWorkflow(session).stages_definition == [
            {
                "stage_name": "noise_reduction",
                "params": {"amount": 0.1, "aggressiveness": 1},
            },
            {"stage_name": "onset_detection", "params": {"backtrack": True}},
            {"stage_name": "slice_planning", "params": {}},
            {
                "stage_name": "segment_classification",
                "params": {"min_confidence": 0.5},
            },
            {
                "stage_name": "slicing",
                "params": {"output_format": "wav", "bit_depth": 24},
            },
            {"stage_name": "quality_control", "params": {}},
        ]


class TestRun:
    def test_filter_matches_recording_id(self, session, project_recording, tmp_path):
        _, recording = project_recording
        wf = SamplePackWorkflow(session)
        captured = {}

        orig_filter = session.query(RecordingModel).filter

        class Q:
            def filter(self, clause):
                captured["clause"] = clause
                return orig_filter(clause)

        import unittest.mock as mock

        with (
            mock.patch.object(Session, "query", return_value=Q()),
            mock.patch(
                "src.core.stage_runner.execute_stage_chain",
                return_value={"ok": 1},
            ),
        ):
            wf.run(
                recording.file_path, "file_path",
                {"recording_id": recording.id},
            )
        assert captured["clause"].compare(RecordingModel.id == recording.id)

    def test_missing_recording_raises_and_logs(self, session, caplog):
        wf = SamplePackWorkflow(session)
        with (
            caplog.at_level(logging.ERROR, logger=MOD),
            pytest.raises(ValueError, match="^Recording not found$"),
        ):
            wf.run("x.wav", "file_path", {"recording_id": 424242})
        assert any(
            r.getMessage() == "Recording ID 424242 not found"
            for r in caplog.records
        )

    def test_success_logs(self, session, project_recording, tmp_path, mocker, caplog):
        _project, recording = project_recording
        mocker.patch(
            "src.core.stage_runner.execute_stage_chain", return_value={"ok": 1}
        )
        wf = SamplePackWorkflow(session)
        with caplog_at(caplog):
            wf.run(
                recording.file_path, "file_path",
                {"recording_id": recording.id},
            )
        msgs = [r.getMessage() for r in caplog.records]
        assert (
            f"Starting Sample Pack Workflow for recording: {recording.name}"
            in msgs
        )
        assert f"Sample Pack Workflow completed for {recording.name}" in msgs


def caplog_at(caplog):
    return caplog.at_level(logging.INFO, logger=MOD)


class TestRegistration:
    def test_registered(self):
        from src.core.workflows.base import WORKFLOW_REGISTRY

        assert any(
            getattr(c, "__name__", "") == "SamplePackWorkflow"
            for c in WORKFLOW_REGISTRY.values()
        )

    def test_registration_failure_logged(self, mocker, caplog):
        import importlib

        import src.core.workflows.sample_pack_workflow as m
        from src.core.workflows import base

        mocker.patch.object(
            base, "register_workflow", side_effect=ValueError("boom")
        )
        with caplog.at_level(logging.ERROR):
            importlib.reload(m)
        assert any(
            r.getMessage() == "Failed to register SamplePackWorkflow: boom"
            for r in caplog.records
        )
        mocker.stopall()
        importlib.reload(m)
