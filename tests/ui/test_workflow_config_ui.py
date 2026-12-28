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


class TestGuidedLoopPlanning:
    def test_guided_controls_render(self, client: TestClient, session: Session):
        """Sample packs offer musical controls before advanced parameters."""
        recording = _make_recording(session)
        html = client.get(
            f"/projects/{recording.project_id}/recordings/{recording.id}/process"
        ).text
        assert "Find loops for review" in html
        assert 'id="source-waveform"' in html
        assert "Advanced stage parameters" in html
        assert 'name="loop_max_bars"' in html

    def test_preview_missing_recording(self, client: TestClient):
        """Preview cannot access a recording outside its project."""
        assert client.post("/projects/999/recordings/999/plan").status_code == 404

    def test_source_and_plan(
        self, client: TestClient, session: Session, tmp_path, monkeypatch
    ):
        """Preview uses source-owned paths and never creates sample records."""
        import numpy as np
        import soundfile as sf

        from src.ui import routes

        recording = _make_recording(session)
        path = tmp_path / "source.wav"
        sf.write(path, np.sin(np.arange(22050) * 0.1) * 0.3, 22050)
        recording.file_path = str(path)
        session.add(recording)
        session.commit()
        base = f"/projects/{recording.project_id}/recordings/{recording.id}"
        monkeypatch.setattr(
            "src.core.loop_evaluator.LoopEvaluator._detect_bpm",
            lambda audio, sr: 120.0,
        )
        overview = client.get(f"{base}/overview")
        assert overview.status_code == 200
        data = overview.json()
        assert data["duration"] == 1.0
        assert data["bpm"] == 120.0
        assert "bpm_confidence" in data
        assert "needs_bpm_review" in data
        assert isinstance(data["tempo_candidates"], list)
        assert len(data["peaks"]) == 1200
        assert data["rms_reference"] > 0
        assert client.get(f"{base}/source").content.startswith(b"RIFF")
        captured = {}

        def planner(file_path: str, params: dict) -> list:
            """Capture planning inputs without rendering samples."""
            captured.update(path=file_path, params=params)
            return []

        monkeypatch.setattr(routes, "_preview_loop_plan", planner)
        response = client.post(f"{base}/plan", data={"loop_selectivity": "strict"})
        assert response.status_code == 200
        assert response.json()["slices"] == []
        assert captured["path"] == str(path)
        assert captured["params"]["loop_detection"]["min_score"] == 0.74
        assert captured["params"]["loop_detection"]["seam_policy"] == "strict"
        assert captured["params"]["loop_detection"]["exclude_drones"] is True
        assert captured["params"]["loop_detection"]["max_same_scale_overlap"] == 0.50
        assert (
            session.query(SampleModel)
            .filter(SampleModel.recording_id == recording.id)
            .count()
            == 0
        )
        assert (
            client.get(f"/projects/999/recordings/{recording.id}/source").status_code
            == 404
        )
        assert captured["params"]["loop_detection"]["exhaustive"] is True
        assert captured["params"]["loop_detection"]["reject_unclean_seams"] is True
        assert "max_candidates" not in captured["params"]["loop_detection"]

    def test_source_errors_and_fallback(
        self, client: TestClient, session: Session, tmp_path, monkeypatch
    ):
        """Missing, unreadable and silent sources have explicit preview behavior."""
        import librosa
        import numpy as np
        import pytest
        from fastapi import HTTPException

        from src.ui.routes import _source_overview

        recording = _make_recording(session)
        base = f"/projects/{recording.project_id}/recordings/{recording.id}"
        assert client.get(f"{base}/overview").status_code == 404
        monkeypatch.setattr(librosa, "load", lambda *a, **kw: (np.zeros(1024), 22050))
        monkeypatch.setattr(
            "src.core.loop_evaluator.LoopEvaluator._detect_bpm", lambda *a: 0.0
        )
        result = _source_overview("unused.wav")
        assert result["tempo_fallback"] is True
        assert result["bpm"] == 120.0
        assert result["peak"] == 0.0
        for audio in (np.array([]), np.array([float("nan")])):
            monkeypatch.setattr(librosa, "load", lambda *a, **kw: (audio, 22050))
            with pytest.raises(HTTPException) as error:
                _source_overview("unused.wav")
            assert error.value.status_code == 422

    def test_advanced_preview_and_fallback_filter(
        self, client: TestClient, session: Session, tmp_path, monkeypatch
    ):
        """Advanced previews use typed overrides and never invent fallback loops."""
        from src.core.stages.slice_planning_stage import SlicePlanningStage
        from src.ui import routes

        recording = _make_recording(session)
        path = tmp_path / "source.wav"
        path.write_bytes(b"source")
        recording.file_path = str(path)
        session.add(recording)
        session.commit()
        monkeypatch.setattr(routes, "_source_overview", lambda path: {"bpm": 120.0})
        captured = {}
        segment = {"metadata": {"source": "loop_detection"}}

        def process(self, data, params, context):
            """Stand in for expensive scoring, preserving planner input checks."""
            captured.update(params=params, context=context)
            return [segment, {"metadata": {"source": "full_audio_fallback"}}]

        monkeypatch.setattr(SlicePlanningStage, "process", process)
        response = client.post(
            f"/projects/{recording.project_id}/recordings/{recording.id}/plan",
            data={
                "processing_mode": "advanced",
                "param_2_loop_detection.min_score": "0.7",
                "param_2_loop_detection.enabled": "on",
            },
        )
        assert response.status_code == 200
        assert response.json()["slices"] == [segment]
        assert captured["params"]["loop_detection"]["min_score"] == 0.7
        assert captured["context"] == {"file_path": str(path)}

    def test_guided_submit_cannot_replan_instead_of_exporting_auditions(
        self, client: TestClient, session: Session, monkeypatch
    ):
        """Guided creation must promote rendered artifacts, never run a second plan."""
        captured = {}
        workflow_cls = WORKFLOW_REGISTRY["sample_pack_workflow"]

        def run(self, initial_data, initial_data_type, context=None):
            """Capture the workflow context without rendering audio."""
            captured.update(context)

        monkeypatch.setattr(workflow_cls, "run", run)
        recording = _make_recording(session)
        response = client.post(
            f"/projects/{recording.project_id}/recordings/{recording.id}/process",
            data={
                "workflow_name": "sample_pack_workflow",
                "processing_mode": "guided",
                "loop_selectivity": "strict",
                "param_2_loop_detection.min_score": "0.01",
            },
            follow_redirects=False,
        )
        assert response.status_code == 422
        assert "never replanned" in response.json()["detail"]
        assert captured == {}

    def test_guided_settings_validation(self):
        """Guided choices translate bars and reject unsupported values."""
        import pytest
        from fastapi import HTTPException

        from src.ui.routes import _guided_loop_params

        params = _guided_loop_params({}, 120.0)
        assert params["one_shot_detection"] == {"enabled": False}
        assert params["loop_detection"]["exhaustive"] is True
        assert params["loop_detection"]["bar_counts"] == (1, 2, 4)
        assert params["loop_detection"]["min_score"] == 0.65
        assert params["loop_detection"]["seam_policy"] == "clean"
        assert params["loop_detection"]["reject_unclean_seams"] is True
        assert params["loop_detection"]["exclude_drones"] is True
        assert params["loop_detection"]["max_same_scale_overlap"] == 0.75
        assert params["loop_detection"]["min_loop_length"] == 2.0
        assert params["loop_detection"]["max_loop_length"] == 8.0
        assert params["loop_detection"]["silence_top_db"] is None
        assert "max_candidates" not in params["loop_detection"]
        explore = _guided_loop_params({"loop_selectivity": "explore"}, 120.0)
        assert explore["loop_detection"]["min_score"] == 0.48
        assert explore["loop_detection"]["seam_policy"] == "permissive"
        assert explore["loop_detection"]["reject_unclean_seams"] is False
        assert explore["loop_detection"]["exclude_drones"] is False
        assert explore["loop_detection"]["max_same_scale_overlap"] is None
        eight_bar = _guided_loop_params(
            {"loop_min_bars": "1", "loop_max_bars": "8"}, 120.0
        )
        assert eight_bar["loop_detection"]["bar_counts"] == (1, 2, 4, 8)
        assert eight_bar["loop_detection"]["max_loop_length"] == 16.0
        for form in (
            {"loop_min_bars": "4", "loop_max_bars": "1"},
            {"loop_min_bars": "8", "loop_max_bars": "4"},
            {"loop_max_bars": "3"},
            {"loop_max_bars": "16"},
            {"loop_max_bars": "nan"},
            {"loop_selectivity": "unknown"},
        ):
            with pytest.raises(HTTPException) as error:
                _guided_loop_params(form, 120.0)
            assert error.value.status_code == 422

    def test_guided_preview_is_uncapped_and_responds_to_settings(self, tmp_path):
        """Guided exhaustive preview returns > 12 candidates and reacts to bar/selectivity."""
        import numpy as np
        import soundfile as sf

        from src.ui.routes import _guided_loop_params, _preview_loop_plan

        sr = 22050
        beat = int(0.5 * sr)
        bar = 4 * beat
        one_bar = np.zeros(bar, dtype=np.float32)
        t_hit = np.arange(int(0.18 * sr), dtype=np.float32) / sr
        kick = (
            0.7
            * np.sin(2 * np.pi * (55 + 90 * np.exp(-25 * t_hit)) * t_hit)
            * np.exp(-12 * t_hit)
        )
        for b in range(4):
            one_bar[b * beat : b * beat + len(kick)] += kick.astype(np.float32)
        audio = np.tile(one_bar, 6)  # 6 bars = 12 s @ 120 BPM
        path = tmp_path / "groove.wav"
        sf.write(path, audio, sr)

        one_to_four = _preview_loop_plan(
            str(path),
            _guided_loop_params(
                {
                    "loop_min_bars": "1",
                    "loop_max_bars": "4",
                    "loop_selectivity": "explore",
                    "loop_bpm": "120",
                },
                120.0,
            ),
        )
        one_only = _preview_loop_plan(
            str(path),
            _guided_loop_params(
                {
                    "loop_min_bars": "1",
                    "loop_max_bars": "1",
                    "loop_selectivity": "explore",
                    "loop_bpm": "120",
                },
                120.0,
            ),
        )
        assert len(one_to_four) > 12
        assert len(one_to_four) > len(one_only)
        assert all(s["metadata"]["source"] == "loop_detection" for s in one_to_four)
        assert all(
            s["metadata"]["cluster_role"] in ("lead", "variant")
            and "cluster_id" in s["metadata"]
            and "lead_index" in s["metadata"]
            and "relation_summary" in s["metadata"]
            for s in one_to_four
        )
        assert getattr(one_to_four, "cluster_count", 0) >= 1

        # Selectivity presets produce monotonic candidate counts
        strict_plan = _preview_loop_plan(
            str(path),
            _guided_loop_params(
                {
                    "loop_min_bars": "1",
                    "loop_max_bars": "4",
                    "loop_selectivity": "strict",
                    "loop_bpm": "120",
                },
                120.0,
            ),
        )
        balanced_plan = _preview_loop_plan(
            str(path),
            _guided_loop_params(
                {
                    "loop_min_bars": "1",
                    "loop_max_bars": "4",
                    "loop_selectivity": "balanced",
                    "loop_bpm": "120",
                },
                120.0,
            ),
        )
        assert len(strict_plan) <= len(balanced_plan) <= len(one_to_four)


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
        assert 'id="loop_silence"' not in response.text
        assert 'id="loop_count"' not in response.text
        assert 'id="loop-seam-nudge-mode"' not in response.text
        html = response.text
        # Typed widgets: int/float/str/bool/json all appear somewhere
        assert 'name="param_0_amount"' in html  # noise_reduction float
        assert 'name="param_0_aggressiveness"' in html  # int
        assert 'name="param_3_normalize"' in html  # slicing bool checkbox
        # Nested dict params render as typed leaf inputs, not a JSON blob
        assert 'name="param_2_loop_detection.min_score"' in html
        assert 'name="param_2_loop_detection.enabled"' in html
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

    def test_process_submit_passes_nested_param_overrides(
        self, client: TestClient, session: Session, monkeypatch
    ):
        """Dotted nested fields rebuild dict params with typed values."""
        captured = {}

        class DummyWorkflow(BaseWorkflow):
            @property
            def name(self):
                return "dummy_nested"

            @property
            def description(self):
                return "dummy"

            @property
            def stages_definition(self):
                return [
                    {
                        "stage_name": "x",
                        "params": {
                            "options": {
                                "a": 1,
                                "b": True,
                                "c": "x",
                                "deep": {"d": 0.5},
                            }
                        },
                    }
                ]

            def run(self, initial_data, initial_data_type, context=None):
                captured["context"] = context

        monkeypatch.setitem(WORKFLOW_REGISTRY, "dummy_nested", DummyWorkflow)
        recording = _make_recording(session)
        response = client.post(
            f"/projects/{recording.project_id}/recordings/{recording.id}/process",
            data={
                "workflow_name": "dummy_nested",
                "param_0_options.a": "5",
                "param_0_options.c": "y",
                "param_0_options.deep.d": "1.5",
                # b checkbox intentionally unchecked -> False
            },
            follow_redirects=False,
        )
        assert response.status_code == 303
        overrides = captured["context"]["stage_param_overrides"]
        assert overrides == {
            "0": {"options": {"a": 5, "b": False, "c": "y", "deep": {"d": 1.5}}}
        }

    def test_process_submit_rejects_bad_json_param(
        self, client: TestClient, session: Session, monkeypatch
    ):
        """A value that fails coercion for a nested leaf yields 422."""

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
            data={"workflow_name": "dummy_json", "param_0_options.a": "{not int"},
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
