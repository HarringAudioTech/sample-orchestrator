"""
Integration tests for workflow parameter configuration and loop metadata UI.
"""

import json

from fastapi.testclient import TestClient
from sqlmodel import Session

from src.core.workflows.base import WORKFLOW_REGISTRY, BaseWorkflow
from src.database.models import (
    ProjectModel,
    ProjectType,
    RecordingModel,
    SampleModel,
)


def _make_recording(
    session: Session, project_type: str = ProjectType.SAMPLE_PACK.value
) -> RecordingModel:
    project = ProjectModel(name="Cfg Project", project_type=project_type)
    session.add(project)
    session.commit()
    recording = RecordingModel(name="rec", project_id=project.id, file_path="/r.wav")
    session.add(recording)
    session.commit()
    return recording


class TestWorkflowConfigUI:
    def test_process_page_renders_stage_params(
        self, client: TestClient, session: Session
    ):
        """Each workflow exposes typed widgets for every stage parameter."""
        recording = _make_recording(session)
        response = client.get(
            f"/projects/{recording.project_id}/recordings/{recording.id}/process"
        )
        assert response.status_code == 200
        html = response.text
        # Typed widgets: int/float/str/bool/json all appear somewhere
        assert 'name="param_0_amount"' in html  # noise_reduction float
        assert 'name="param_0_aggressiveness"' in html  # int
        assert 'name="param_3_normalize"' in html  # slicing bool checkbox
        assert 'name="param_2_loop_detection"' in html  # nested JSON textarea
        # One config section per registered workflow
        assert html.count("workflow-config") >= len(WORKFLOW_REGISTRY)

    def test_process_submit_passes_param_overrides(
        self, client: TestClient, session: Session, monkeypatch
    ):
        """Posted stage params reach the workflow via stage_param_overrides."""
        captured = {}

        class DummyWorkflow(BaseWorkflow):
            @property
            def name(self):
                return "dummy_workflow"

            @property
            def description(self):
                return "dummy"

            @property
            def stages_definition(self):
                return [
                    {
                        "stage_name": "unregistered_stage",
                        "params": {"amount": 0.5, "flag": True, "label": "x"},
                    }
                ]

            def run(self, initial_data, initial_data_type, context=None):
                captured["context"] = context
                captured["chain"] = self._merged_stages_definition(context)

        monkeypatch.setitem(WORKFLOW_REGISTRY, "dummy_workflow", DummyWorkflow)
        recording = _make_recording(session)

        response = client.post(
            f"/projects/{recording.project_id}/recordings/{recording.id}/process",
            data={
                "workflow_name": "dummy_workflow",
                "param_0_amount": "2.5",
                "param_0_label": "hello",
                # checkbox intentionally unchecked -> False
            },
            follow_redirects=False,
        )
        assert response.status_code == 303
        overrides = captured["context"]["stage_param_overrides"]
        assert overrides == {"0": {"amount": 2.5, "flag": False, "label": "hello"}}
        assert captured["chain"][0]["params"] == {
            "amount": 2.5,
            "flag": False,
            "label": "hello",
        }

    def test_process_submit_rejects_bad_json_param(
        self, client: TestClient, session: Session, monkeypatch
    ):
        """Invalid JSON in a dict/list param yields 422."""

        class DummyWorkflow(BaseWorkflow):
            @property
            def name(self):
                return "dummy_json"

            @property
            def description(self):
                return "dummy"

            @property
            def stages_definition(self):
                return [{"stage_name": "x", "params": {"options": {"a": 1}}}]

            def run(self, initial_data, initial_data_type, context=None):
                raise AssertionError("should not run")

        monkeypatch.setitem(WORKFLOW_REGISTRY, "dummy_json", DummyWorkflow)
        recording = _make_recording(session)
        response = client.post(
            f"/projects/{recording.project_id}/recordings/{recording.id}/process",
            data={"workflow_name": "dummy_json", "param_0_options": "{not json"},
        )
        assert response.status_code == 422


_LOOP_META = {
    "confidence": 0.87,
    "source": "loop_detection",
    "rank": 2,
    "duration_bars": 4.0,
    "bpm": 120.0,
    "loop_start": 0,
    "loop_end": 176399,
    "source_start_time": 1.0,
    "source_end_time": 5.0,
    "issues": ["low rms consistency"],
    "loop_scores": {
        "beat_alignment": 0.9,
        "spectral_similarity": 0.8,
        "zero_crossing_cleanliness": 0.5,
        "rms_energy_consistency": 0.4,
    },
    "loop_relationships": {
        "schema_version": 1,
        "scope": "retained_candidates",
        "interval_basis": "analysis_source",
        "sample_rate": 44100,
        "candidate_id": "loop:44100:220500",
        "family_id": "fam-1",
        "family": {
            "family_id": "fam-1",
            "anchor_candidate_id": "loop:44100:220500",
            "representative_candidate_id": "loop:44100:220500",
            "member_candidate_ids": ["loop:44100:220500", "loop:264600:441000"],
        },
        "occurrences": [
            {
                "candidate_id": "loop:44100:220500",
                "family_id": "fam-1",
                "start_time": 1.0,
                "end_time": 5.0,
                "confidence": 0.87,
                "similarity_to_anchor": 1.0,
            },
            {
                "candidate_id": "loop:264600:441000",
                "family_id": "fam-1",
                "start_time": 6.0,
                "end_time": 10.0,
                "confidence": 0.7,
                "similarity_to_anchor": 0.98,
            },
        ],
        "parent": {
            "candidate_id": "loop:0:882000",
            "family_id": None,
            "start_time": 0.0,
            "end_time": 20.0,
            "confidence": 0.5,
            "similarity_to_anchor": None,
            "offset_seconds": 1.0,
            "duration_ratio": 0.2,
        },
        "children": [
            {
                "candidate_id": "loop:44100:88200",
                "family_id": None,
                "start_time": 1.0,
                "end_time": 2.0,
                "confidence": 0.6,
                "similarity_to_anchor": None,
                "offset_seconds": 0.0,
                "duration_ratio": 0.25,
            }
        ],
    },
}


def _make_loop_sample(session: Session, meta: dict | None = None) -> SampleModel:
    recording = _make_recording(session)
    sample = SampleModel(
        name="loop_sample",
        recording_id=recording.id,
        file_path="/tmp/loop_sample.wav",
        start_time=1.0,
        duration=4.0,
        sample_type="loop",
        metadata_json=json.dumps(meta if meta is not None else _LOOP_META),
    )
    session.add(sample)
    session.commit()
    return sample


class TestLoopMetadataUI:
    def test_view_sample_renders_loop_scores(
        self, client: TestClient, session: Session
    ):
        sample = _make_loop_sample(session)
        html = client.get(
            f"/ui/projects/{sample.recording.project_id}/samples/{sample.id}"
        ).text
        assert "Loop Scores" in html
        assert "Beat Alignment" in html
        assert "90%" in html
        assert "Rms Energy Consistency" in html

    def test_view_sample_renders_relationships(
        self, client: TestClient, session: Session
    ):
        sample = _make_loop_sample(session)
        html = client.get(
            f"/ui/projects/{sample.recording.project_id}/samples/{sample.id}"
        ).text
        assert "Loop Relationships" in html
        assert "fam-1" in html
        assert "Family Occurrences" in html
        assert "loop:264600:441000" in html
        assert "Contained By" in html
        assert "loop:0:882000" in html
        assert "Contained Loops" in html
        assert "loop:44100:88200" in html
        assert "low rms consistency" in html

    def test_view_sample_without_loop_meta(self, client: TestClient, session: Session):
        sample = _make_loop_sample(session, meta={"confidence": 0.5})
        response = client.get(
            f"/ui/projects/{sample.recording.project_id}/samples/{sample.id}"
        )
        assert response.status_code == 200
        assert "Loop Scores" not in response.text

    def test_view_recording_loop_analysis_card(
        self, client: TestClient, session: Session
    ):
        sample = _make_loop_sample(session)
        recording = sample.recording
        recording.metadata_json = json.dumps(
            {
                "loop_analysis": {
                    "detected_bpm": 120.0,
                    "duration": 20.0,
                    "sample_rate": 44100,
                    "candidate_count": 9,
                    "selected_count": 3,
                    "issues": ["few candidates"],
                    "families": [
                        {
                            "family_id": "fam-1",
                            "anchor_candidate_id": "loop:44100:220500",
                            "representative_candidate_id": "loop:44100:220500",
                            "member_candidate_ids": [
                                "loop:44100:220500",
                                "loop:264600:441000",
                            ],
                        }
                    ],
                    "containments": [
                        {
                            "parent_candidate_id": "loop:0:882000",
                            "child_candidate_id": "loop:44100:220500",
                            "offset_seconds": 1.0,
                            "duration_ratio": 0.2,
                        }
                    ],
                }
            }
        )
        session.add(recording)
        session.commit()

        html = client.get(
            f"/ui/projects/{recording.project_id}/recordings/{recording.id}"
        ).text
        assert "Loop Analysis" in html
        assert "Recurrence Families" in html
        assert "fam-1" in html
        assert "Loop Containments" in html
        assert "loop:0:882000" in html
        assert "few candidates" in html
        # Sample row exposes loop badges
        assert ">#2</span>" in html
        assert "120 BPM" in html

    def test_sample_audio_streams_file(
        self, client: TestClient, session: Session, tmp_path
    ):
        audio = tmp_path / "loop.wav"
        audio.write_bytes(b"RIFF" + b"\x00" * 64)
        sample = _make_loop_sample(session)
        sample.file_path = str(audio)
        session.add(sample)
        session.commit()

        resp = client.get(
            f"/ui/projects/{sample.recording.project_id}/samples/{sample.id}/audio"
        )
        assert resp.status_code == 200
        assert resp.content.startswith(b"RIFF")

        resp_dl = client.get(
            f"/ui/projects/{sample.recording.project_id}/samples/{sample.id}/audio?download=1"
        )
        assert resp_dl.status_code == 200
        assert "attachment" in resp_dl.headers.get("content-disposition", "")

    def test_sample_audio_missing_file_404(self, client: TestClient, session: Session):
        sample = _make_loop_sample(session)
        resp = client.get(
            f"/ui/projects/{sample.recording.project_id}/samples/{sample.id}/audio"
        )
        assert resp.status_code == 404


class TestLoopAnalysisPersistence:
    def test_slicing_stage_persists_loop_analysis(
        self, session: Session, tmp_path, monkeypatch
    ):
        """SlicingStage writes loop_detection_result into recording metadata."""
        import numpy as np

        from src.core.loop_evaluator import (
            LoopContainment,
            LoopDetectionResult,
            LoopFamily,
        )
        from src.core.stages.slicing_stage import SlicingStage

        recording = _make_recording(session)
        audio = tmp_path / "src.wav"
        import soundfile as sf

        sf.write(str(audio), np.zeros(44100, dtype=np.float32), 44100)
        recording.file_path = str(audio)
        session.add(recording)
        session.commit()

        result = LoopDetectionResult(
            audio_path=str(audio),
            sample_rate=44100,
            duration=1.0,
            detected_bpm=120.0,
            issues=["i1"],
            families=[
                LoopFamily(
                    family_id="f1",
                    anchor_candidate_id="a",
                    representative_candidate_id="a",
                    member_candidate_ids=["a"],
                )
            ],
            containments=[
                LoopContainment(
                    parent_candidate_id="a",
                    child_candidate_id="b",
                    offset_seconds=0.1,
                    duration_ratio=0.5,
                )
            ],
        )
        context = {
            "db_session": session,
            "recording_id": recording.id,
            "project_id": recording.project_id,
            "output_sample_dir": str(tmp_path / "out"),
            "file_path": str(audio),
            "loop_detection_result": result,
        }
        SlicingStage().process(
            [{"start_time": 0.0, "end_time": 0.5, "type": "one_shot"}],
            {},
            context,
        )
        session.refresh(recording)
        analysis = recording.meta_data["loop_analysis"]
        assert analysis["detected_bpm"] == 120.0
        assert analysis["families"][0]["family_id"] == "f1"
        assert analysis["containments"][0]["child_candidate_id"] == "b"
        assert analysis["issues"] == ["i1"]
