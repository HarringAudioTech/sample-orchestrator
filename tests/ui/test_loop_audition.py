"""Verify real audition audio, export identity and source-aware loop editing APIs."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from src.core.stages.slicing_stage import SlicingStage
from src.database.models import ProjectModel, RecordingModel, SampleModel
from src.ui import loop_audition
from src.ui.routes import _source_overview


@pytest.fixture
def loop_recording(
    session: Session, tmp_path: Path, monkeypatch: Any
) -> RecordingModel:
    """Create a non-aligned stereo source and isolate both artifact directories."""
    monkeypatch.setattr(loop_audition, "AUDITION_ROOT", tmp_path / "auditions")
    monkeypatch.setattr(loop_audition, "SAMPLE_ROOT", tmp_path / "samples")
    sr = 48000
    time = np.arange(sr * 3) / sr
    signal = np.column_stack(
        (0.3 * np.sin(2 * np.pi * 137.7 * time), 0.2 * np.cos(2 * np.pi * 213.3 * time))
    )
    source = tmp_path / "source.wav"
    sf.write(source, signal, sr, subtype="PCM_24")
    project = ProjectModel(name="Audition", project_type="sample_pack")
    session.add(project)
    session.flush()
    recording = RecordingModel(
        project_id=project.id, name="Audio", file_path=str(source)
    )
    session.add(recording)
    session.commit()
    return recording


def _base(recording: RecordingModel) -> str:
    """Return the recording-scoped route prefix."""
    return f"/projects/{recording.project_id}/recordings/{recording.id}"


@pytest.mark.parametrize(
    "depth,normalize,crossfade", [(16, True, 0), (24, True, 10), (32, False, 30)]
)
def test_audition_is_production_output_and_export_is_identical(
    client: TestClient,
    session: Session,
    loop_recording: RecordingModel,
    tmp_path: Path,
    depth: int,
    normalize: bool,
    crossfade: int,
) -> None:
    """Compare real WAV bytes against the pipeline, then promote the same artifact."""
    recording = loop_recording
    settings = {
        "bit_depth": depth,
        "normalize": normalize,
        "loop_crossfade_ms": crossfade,
    }
    form = {
        "processing_mode": "advanced",
        "start": "0.131",
        "end": "1.739",
        "param_4_bit_depth": str(depth),
        "param_4_loop_crossfade_ms": str(crossfade),
        "param_4_seam_search_ms": "10",
        "param_4_min_sample_length_ms": "20",
        "param_4_apply_fades": "on",
        "param_4_preserve_loop_length": "on",
        "param_4_write_smpl_metadata": "on",
    }
    if normalize:
        form["param_4_normalize"] = "on"
    response = client.post(f"{_base(recording)}/audition", data=form)
    assert response.status_code == 200, response.text
    result = response.json()
    audio = client.get(result["audio_url"])
    assert audio.status_code == 200
    assert b"smpl" in audio.content
    before = session.exec(
        select(SampleModel).where(SampleModel.recording_id == recording.id)
    ).all()
    assert before == []
    production = SlicingStage().process(
        [{"start_time": 0.131, "end_time": 1.739, "type": "loop"}],
        settings,
        {
            "db_session": session,
            "recording_id": recording.id,
            "project_id": recording.project_id,
            "output_sample_dir": str(tmp_path / "pipeline"),
            "file_path": recording.file_path,
        },
    )
    assert Path(production[0]["file_path"]).read_bytes() == audio.content
    metadata = result["metadata"]
    assert metadata["overlap_samples"] == 0
    assert metadata["crossfade_samples"] == (
        int(crossfade * 44100 / 1000) if crossfade else 0
    )
    assert metadata["duration"] == pytest.approx(
        metadata["source_end_time"] - metadata["source_start_time"]
    )
    assert metadata["loop_end"] + 1 == round(metadata["duration"] * 44100)
    accepted = client.post(
        f"{_base(recording)}/accept-loops", data={"tokens": [result["token"]]}
    )
    assert accepted.status_code == 200, accepted.text
    sample_id = accepted.json()["sample_ids"][0]
    sample = session.get(SampleModel, sample_id)
    assert sample.sample_type == "loop"
    assert Path(sample.file_path).read_bytes() == audio.content
    assert sample.meta_data["render_settings"]["loop_crossfade_ms"] == crossfade
    served = client.get(
        f"/ui/projects/{recording.project_id}/samples/{sample_id}/audio"
    )
    assert served.content == audio.content
    repeated = client.post(
        f"{_base(recording)}/accept-loops", data={"tokens": [result["token"]]}
    )
    assert repeated.json()["sample_ids"] == [sample_id]


@pytest.mark.parametrize(
    "start,end",
    [("nan", "1"), ("0", "inf"), ("-1", "1"), ("1", "0"), ("0", "999"), ("0", "0.001")],
)
def test_invalid_boundaries_are_rejected(
    client: TestClient,
    loop_recording: RecordingModel,
    start: str,
    end: str,
) -> None:
    """Reject invalid or out-of-source intervals instead of silently clamping edits."""
    response = client.post(
        f"{_base(loop_recording)}/audition", data={"start": start, "end": end}
    )
    assert response.status_code == 422


def test_recording_ownership_and_stale_source(
    client: TestClient,
    session: Session,
    loop_recording: RecordingModel,
) -> None:
    """Tokens cannot cross recording boundaries or hide a changed source revision."""
    recording = loop_recording
    response = client.post(
        f"{_base(recording)}/audition", data={"start": "0.1", "end": "1.1"}
    )
    result = response.json()
    other = RecordingModel(
        project_id=recording.project_id, name="Other", file_path=recording.file_path
    )
    session.add(other)
    session.commit()
    assert client.get(f"{_base(other)}/audition/{result['token']}").status_code == 404
    assert (
        client.post(
            f"{_base(other)}/accept-loops", data={"tokens": [result["token"]]}
        ).status_code
        == 422
    )
    assert client.get(f"{_base(recording)}/audition/not-a-token").status_code == 404
    assert (
        client.post(
            f"{_base(recording)}/accept-loops",
            data={"tokens": [result["token"], result["token"]]},
        ).status_code
        == 422
    )
    Path(recording.file_path).touch()
    assert client.get(result["audio_url"]).status_code == 404
    assert (
        client.post(
            f"{_base(recording)}/accept-loops", data={"tokens": [result["token"]]}
        ).status_code
        == 422
    )


def test_plan_provenance_survives_export_without_stale_edit_scores(
    client: TestClient,
    loop_recording: RecordingModel,
    monkeypatch: Any,
) -> None:
    """Preserve server-owned relationship JSON, but never present old scores as edited scores."""
    from src.ui import routes

    analysis = {
        "confidence": 0.8,
        "bpm": 120.0,
        "loop_relationships": {
            "schema_version": 1,
            "candidate_id": "loop:123:456",
            "interval_basis": "analysis_source",
        },
    }
    monkeypatch.setattr(routes, "_source_overview", lambda path: {"bpm": 120.0})
    monkeypatch.setattr(
        routes,
        "_preview_loop_plan",
        lambda *args: [{"start_time": 0.131, "end_time": 1.739, "metadata": analysis}],
    )
    plan = client.post(f"{_base(loop_recording)}/plan").json()
    body = {"start": "0.131", "end": "1.739", "plan_token": plan["plan_token"]}
    unedited = client.post(f"{_base(loop_recording)}/audition", data=body)
    assert unedited.status_code == 200
    assert (
        unedited.json()["metadata"]["loop_relationships"]
        == analysis["loop_relationships"]
    )
    # Sub-microsecond rounding noise preserves candidate metadata/scores.
    body["start"] = str(0.131 + 4e-7)
    rounded = client.post(f"{_base(loop_recording)}/audition", data=body)
    assert rounded.status_code == 200
    assert "boundary_edited" not in rounded.json()["metadata"]
    assert rounded.json()["metadata"]["confidence"] == analysis["confidence"]
    assert (
        rounded.json()["metadata"]["loop_relationships"]
        == analysis["loop_relationships"]
    )
    # A real single-sample shift (~2.27e-5 s at 44.1 kHz) invalidates scores.
    body["start"] = str(0.131 + 1 / 44100)
    one_sample = client.post(f"{_base(loop_recording)}/audition", data=body)
    assert one_sample.status_code == 200
    one_sample_meta = one_sample.json()["metadata"]
    assert one_sample_meta["boundary_edited"] is True
    assert "confidence" not in one_sample_meta
    assert one_sample_meta["planned_candidate"] == analysis
    body["start"] = "0.132"
    edited = client.post(f"{_base(loop_recording)}/audition", data=body)
    assert edited.status_code == 200
    metadata = edited.json()["metadata"]
    assert metadata["boundary_edited"] is True
    assert "confidence" not in metadata
    assert "loop_relationships" not in metadata
    assert metadata["planned_candidate"] == analysis
    body["candidate_index"] = "99"
    assert (
        client.post(f"{_base(loop_recording)}/audition", data=body).status_code == 422
    )


def test_zoom_returns_new_source_detail(
    client: TestClient,
    loop_recording: RecordingModel,
) -> None:
    """Zoomed waveforms read the requested audio instead of magnifying overview bins."""
    response = client.get(f"{_base(loop_recording)}/waveform?start=0.131&end=0.141")
    assert response.status_code == 200
    data = response.json()
    assert data["start"] == 0.131
    assert data["end"] == pytest.approx(0.141, abs=1 / 48000)
    assert len(data["waveform"]) < 500
    source, sr = sf.read(loop_recording.file_path)
    values = source[int(0.131 * sr) : int(0.141 * sr)].mean(axis=1)
    np.testing.assert_allclose(
        [pair[0] for pair in data["waveform"]], values, atol=1e-6
    )
    assert (
        client.get(f"{_base(loop_recording)}/waveform?start=nan&end=1").status_code
        == 422
    )


def test_automatic_silence_regions_use_planner_detection(
    loop_recording: RecordingModel,
) -> None:
    """Excluded gaps are actual planner intervals, not an amplitude-line simulation."""
    from src.core.loop_evaluator import LoopEvaluator

    sr = 22050
    signal = np.concatenate(
        (np.zeros(sr), np.sin(np.arange(sr) * 0.1) * 0.4, np.zeros(sr))
    )
    sf.write(loop_recording.file_path, signal, sr)
    overview = _source_overview(loop_recording.file_path)
    source, _ = sf.read(loop_recording.file_path, dtype="float32")
    assert not overview["silent"]
    for name, threshold in (("keep", 60), ("balanced", 40), ("strong", 25)):
        expected = LoopEvaluator(silence_top_db=threshold)._active_regions(source)
        assert overview["regions"][name] == [
            [start / sr, end / sr] for start, end in expected
        ]
        assert overview["regions"][name][0][0] > 0.9
        assert overview["regions"][name][-1][1] < 2.1
    sf.write(loop_recording.file_path, np.zeros(sr), sr)
    assert _source_overview(loop_recording.file_path)["regions"]["balanced"] == []


def test_plan_attaches_preview_waveform_without_polluting_stored_plan(
    client: TestClient,
    loop_recording: RecordingModel,
    monkeypatch: Any,
) -> None:
    """/plan returns downsampled preview bins while .plan.json keeps clean metadata."""
    import json

    from src.ui import routes

    analysis = {"confidence": 0.82, "bpm": 120.0}
    monkeypatch.setattr(routes, "_source_overview", lambda path: {"bpm": 120.0})
    monkeypatch.setattr(
        routes,
        "_preview_loop_plan",
        lambda *args: [{"start_time": 0.25, "end_time": 1.25, "metadata": analysis}],
    )
    response = client.post(f"{_base(loop_recording)}/plan")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert len(payload["slices"]) == 1
    preview = payload["slices"][0]["preview_waveform"]
    assert 1 <= len(preview) <= 240
    source, sr = sf.read(loop_recording.file_path)
    segment = source[int(0.25 * sr) : int(1.25 * sr)].mean(axis=1)
    assert min(pair[0] for pair in preview) == pytest.approx(
        float(segment.min()), abs=1e-5
    )
    assert max(pair[1] for pair in preview) == pytest.approx(
        float(segment.max()), abs=1e-5
    )
    plan_path = loop_audition._asset_path(
        loop_recording.project_id, loop_recording.id, payload["plan_token"]
    ).with_suffix(".plan.json")
    stored = json.loads(plan_path.read_text())
    assert "preview_waveform" not in stored["slices"][0]
    assert stored["slices"][0]["metadata"] == analysis


def test_plan_fragments_excludes_pass1_and_exports_tiled_audio(
    client: TestClient,
    session: Session,
    loop_recording: RecordingModel,
    monkeypatch: Any,
) -> None:
    """Second-pass /plan-fragments honors pass-1 exclusions, appends slices, and tiles WAV."""
    from src.core.fragment_finder import (
        FragmentLoopCandidate,
        FragmentLoopFinder,
        FragmentLoopScores,
        ScoredFragmentCandidate,
    )
    from src.ui import routes

    pass1_slice = {
        "start_time": 0.0,
        "end_time": 2.0,
        "type": "loop",
        "metadata": {"confidence": 0.9, "source": "loop_detection", "bpm": 120.0},
    }
    monkeypatch.setattr(routes, "_source_overview", lambda path: {"bpm": 120.0})
    monkeypatch.setattr(
        routes,
        "_preview_loop_plan",
        lambda *args: routes._PlannedSlices([pass1_slice], [[0.0, 1.8]]),
    )
    plan_resp = client.post(
        f"{_base(loop_recording)}/plan",
        data={"loop_min_bars": "1", "loop_max_bars": "8"},
    )
    assert plan_resp.status_code == 200, plan_resp.text
    plan_token = plan_resp.json()["plan_token"]

    captured: dict[str, Any] = {}

    def fake_evaluate(self, audio_path, bpm=None, excluded_zones=()):
        captured["excluded_zones"] = list(excluded_zones)
        captured["max_bars"] = self.max_bars
        captured["allow_marginal_stretch"] = self.allow_marginal_stretch
        cand = FragmentLoopCandidate(
            start_sample=int(1.8 * 48000),
            end_sample=int(2.9 * 48000),
            start_time=1.8,
            end_time=2.9,
            fragment_duration=1.1,
            target_bars=1,
            target_duration=2.0,
            repeat_count=2.0 / 1.1,
            bpm=120.0,
            stretch_factor=1.0,
        )
        return (
            [
                ScoredFragmentCandidate(
                    candidate=cand,
                    scores=FragmentLoopScores(internal_seam_continuity=0.8),
                    overall_score=0.72,
                    rank=1,
                )
            ],
            120.0,
        )

    monkeypatch.setattr(FragmentLoopFinder, "evaluate_file", fake_evaluate)
    frag_resp = client.post(
        f"{_base(loop_recording)}/plan-fragments",
        data={
            "plan_token": plan_token,
            "loop_min_bars": "1",
            "loop_max_bars": "8",
            "allow_marginal_stretch": "on",
        },
    )
    assert frag_resp.status_code == 200, frag_resp.text
    frag_payload = frag_resp.json()
    assert captured["excluded_zones"] == [(0.0, 1.8)]
    assert captured["max_bars"] == 8
    assert captured["allow_marginal_stretch"] is True
    assert len(frag_payload["fragments"]) == 1
    frag = frag_payload["fragments"][0]
    assert frag["metadata"]["source"] == "fractional_repeat"
    assert len(frag["preview_waveform"]) == 240

    # Combined plan preserves pass-1 index 0 and places fragment at index 1.
    audition_resp = client.post(
        f"{_base(loop_recording)}/audition",
        data={
            "start": str(frag["start_time"]),
            "end": str(frag["end_time"]),
            "plan_token": frag_payload["plan_token"],
            "candidate_index": "1",
        },
    )
    assert audition_resp.status_code == 200, audition_resp.text
    aud = audition_resp.json()
    assert aud["metadata"]["duration"] == pytest.approx(2.0, abs=1 / 44100)
    wav_bytes = client.get(aud["audio_url"]).content

    accepted = client.post(
        f"{_base(loop_recording)}/accept-loops", data={"tokens": [aud["token"]]}
    )
    assert accepted.status_code == 200, accepted.text
    sample = session.get(SampleModel, accepted.json()["sample_ids"][0])
    assert Path(sample.file_path).read_bytes() == wav_bytes
    assert sample.duration == pytest.approx(2.0, abs=1 / 44100)


def test_granular_seam_audition_parity_and_seam_data_endpoint(
    client: TestClient,
    session: Session,
    loop_recording: RecordingModel,
    tmp_path: Path,
) -> None:
    """Granular seam controls match SlicingStage byte-for-byte and expose seam-data."""
    recording = loop_recording
    form = {
        "processing_mode": "guided",
        "start": "0.25",
        "end": "1.25",
        "loop_seam": "custom",
        "loop_crossfade_ms": "15",
        "loop_crossfade_curve": "equal_power",
        "loop_crossfade_mode": "centered",
        "loop_seam_nudge_mode": "off",
        "loop_seam_search_ms": "0",
    }
    resp = client.post(f"{_base(recording)}/audition", data=form)
    assert resp.status_code == 200, resp.text
    result = resp.json()
    audio_bytes = client.get(result["audio_url"]).content
    diag = result["metadata"]["seam_diagnostics"]
    assert diag["crossfade_mode_used"] == "centered"
    assert diag["nudge_delta_start_ms"] == 0.0
    assert diag["nudge_delta_end_ms"] == 0.0
    assert diag["pre_overlap_samples"] > 0
    assert diag["post_overlap_samples"] > 0

    pipeline = SlicingStage().process(
        [{"start_time": 0.25, "end_time": 1.25, "type": "loop"}],
        {
            "loop_crossfade_ms": 15.0,
            "crossfade_curve": "equal_power",
            "crossfade_mode": "centered",
            "seam_nudge_mode": "off",
            "seam_search_ms": 0.0,
        },
        {
            "db_session": session,
            "recording_id": recording.id,
            "project_id": recording.project_id,
            "output_sample_dir": str(tmp_path / "pipeline_granular"),
            "file_path": recording.file_path,
        },
    )
    assert Path(pipeline[0]["file_path"]).read_bytes() == audio_bytes

    # Sample-accurate mode at ±5 ms (220 samples) and ±25 ms (1102 samples <= 1200).
    small = client.get(f"{result['audio_url']}/seam-data?half_ms=5")
    assert small.status_code == 200, small.text
    small_data = small.json()
    assert small_data["rendered_tail"]["mode"] == "samples"
    assert small_data["raw_head"]["mode"] == "samples"
    assert small_data["half_samples"] == len(small_data["rendered_tail"]["values"])

    default_zoom = client.get(f"{result['audio_url']}/seam-data?half_ms=25")
    assert default_zoom.status_code == 200, default_zoom.text
    assert default_zoom.json()["rendered_tail"]["mode"] == "samples"

    # Envelope mode at ±100 ms (4410 samples > 1200).
    large = client.get(f"{result['audio_url']}/seam-data?half_ms=100")
    assert large.status_code == 200, large.text
    large_data = large.json()
    assert large_data["rendered_tail"]["mode"] == "envelope"
    assert len(large_data["rendered_tail"]["bins"]) == 1200

    # Validation & ownership.
    assert client.get(f"{result['audio_url']}/seam-data?half_ms=999").status_code == 422
    other = RecordingModel(
        project_id=recording.project_id, name="Other", file_path=recording.file_path
    )
    session.add(other)
    session.commit()
    assert (
        client.get(
            f"{_base(other)}/audition/{result['token']}/seam-data?half_ms=5"
        ).status_code
        == 404
    )
    Path(recording.file_path).touch()
    assert client.get(f"{result['audio_url']}/seam-data?half_ms=5").status_code == 404


def test_overview_bpm_snap_and_plan_bpm_override(
    client: TestClient,
    loop_recording: RecordingModel,
    monkeypatch: Any,
) -> None:
    """Overview reports raw/snapped BPM and /plan forwards loop_bpm override."""
    from src.ui import routes

    overview = _source_overview(loop_recording.file_path)
    assert "raw_bpm" in overview
    assert "bpm_snapped" in overview

    captured: dict[str, Any] = {}

    def fake_preview(file_path, params):
        captured["bpm_override"] = params["loop_detection"]["bpm_override"]
        return []

    monkeypatch.setattr(routes, "_source_overview", lambda path: {"bpm": 120.0})
    monkeypatch.setattr(routes, "_preview_loop_plan", fake_preview)
    resp = client.post(
        f"{_base(loop_recording)}/plan",
        data={"loop_bpm": "140", "loop_min_bars": "1", "loop_max_bars": "4"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["bpm"] == 140.0
    assert captured["bpm_override"] == 140.0

    bad = client.post(f"{_base(loop_recording)}/plan", data={"loop_bpm": "5"})
    assert bad.status_code == 422


def test_audition_defaults_to_natural_seam_settings(session: Session) -> None:
    """Omitting loop_seam defaults to Auto waterfall; explicit natural stays 0 ms; raw is gone."""
    from fastapi import HTTPException

    from src.ui.routes import _audition_settings

    settings = _audition_settings({}, session)
    assert settings["seam_strategy"] == "auto"
    assert settings["loop_crossfade_ms"] == 0.0
    assert settings["seam_nudge_mode"] == "zero_crossing"
    assert settings["seam_search_ms"] == 15.0

    # Stale slider values must not clobber auto mode.
    auto_with_stale = _audition_settings(
        {"loop_seam": "auto", "loop_crossfade_ms": "40", "loop_crossfade_mode": "pre"},
        session,
    )
    assert auto_with_stale["seam_strategy"] == "auto"
    assert auto_with_stale["loop_crossfade_ms"] == 0.0

    natural = _audition_settings({"loop_seam": "natural"}, session)
    assert natural["seam_strategy"] == "manual"
    assert natural["loop_crossfade_ms"] == 0.0
    assert natural["seam_nudge_mode"] == "zero_crossing"

    with pytest.raises(HTTPException) as exc:
        _audition_settings({"loop_seam": "raw"}, session)
    assert exc.value.status_code == 422


def test_natural_seam_comparison_matches_rendered_identically(
    client: TestClient, loop_recording: RecordingModel
) -> None:
    """Under Natural (0 ms crossfade), rendered and un-crossfaded overlay waveforms are identical."""
    resp = client.post(
        f"{_base(loop_recording)}/audition",
        data={
            "processing_mode": "guided",
            "loop_seam": "natural",
            "start": "0.25",
            "end": "1.25",
        },
    )
    assert resp.status_code == 200, resp.text
    aud = resp.json()
    seam = client.get(f"{aud['audio_url']}/seam-data?half_ms=15")
    assert seam.status_code == 200, seam.text
    data = seam.json()
    assert data["rendered_head"]["mode"] == "samples"
    assert data["raw_head"]["mode"] == "samples"
    np.testing.assert_allclose(
        data["rendered_head"]["values"], data["raw_head"]["values"], atol=1e-4
    )
    np.testing.assert_allclose(
        data["rendered_tail"]["values"], data["raw_tail"]["values"], atol=1e-4
    )
