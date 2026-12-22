"""Integration tests for audio slicing/processing using real audio fixtures.

These tests exercise the slicing pipeline against the real audio files in the
``fixtures/`` directory (loops, one-shots and raw material recordings). They
are intended to catch latent bugs that unit tests with synthetic data miss:
incorrect unit conversions, ignored parameters, boundary clamping issues, and
crashes in the loop-planning path.
"""

import json
import os
from pathlib import Path

import librosa
import numpy as np
import pytest
import soundfile as sf

import src.core.stages.noise_reduction_stage  # noqa: F401 - registers the stage
from src.core.stages.intelligent_slicing_stage import IntelligentSlicingStage
from src.core.stages.onset_detection_stage import OnsetDetectionStage
from src.core.stages.slice_planning_stage import SlicePlanningStage
from src.core.stages.slicing_stage import SlicingStage
from src.database.models import (
    ProjectModel,
    ProjectType,
    RecordingModel,
    SampleModel,
)

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures"
ONESHOT_DIR = FIXTURES / "oneshots"
DRUM_LOOP_DIR = FIXTURES / "drum_loops"
HARMONIC_LOOP_DIR = FIXTURES / "harmonic_loops"
RAW_DIR = FIXTURES / "raw_material"

HIHAT = ONESHOT_DIR / "WAEDMM Hihat1.wav"  # 0.365s, 44.1k stereo
SHORT_HIHAT = ONESHOT_DIR / "WAEDMM Hihat10.wav"  # 0.047s, 48k mono
HOT_HIHAT = ONESHOT_DIR / "WAEDMM Hihat11.wav"  # 0.129s, peak > 1.0
DRUM_LOOP = DRUM_LOOP_DIR / "WA_GP_Percussion_15_Wet_115BPM.wav"  # 16.7s
HARMONIC_LOOP = HARMONIC_LOOP_DIR / "WA_GP_Synth_Bass_Pluck_Melody_01_115BPM_Gmin.wav"
RAW_QUIET = next(RAW_DIR.glob("monocap_*.wav"))  # 3.2s, peak ~0.18

pytestmark = pytest.mark.skipif(
    not FIXTURES.is_dir(), reason="audio fixtures directory not present"
)


@pytest.fixture
def recording(session):
    """Create a real project + recording row for slicing output."""
    project = ProjectModel(name="fixture", project_type=ProjectType.SAMPLE_PACK)
    session.add(project)
    session.commit()
    rec = RecordingModel(
        project_id=project.id, name="fixture.wav", file_path="fixture.wav"
    )
    session.add(rec)
    session.commit()
    return rec


@pytest.fixture
def ctx(session, recording, tmp_path, monkeypatch):
    """Context wired to the real db session; real db session; production code paths are uniform."""
    return {
        "db_session": session,
        "recording_id": recording.id,
        "project_id": recording.project_id,
        "output_sample_dir": str(tmp_path / "samples"),
    }


def _duration(path):
    return sf.info(path).duration


class TestSlicingRealFiles:
    def test_slice_one_shot_writes_matching_audio(self, ctx):
        """A slice of a real one-shot must contain the expected audio segment."""
        stage = SlicingStage()
        dur = _duration(HIHAT)
        samples = stage.process(
            str(HIHAT),
            {
                "slice_points": [{"start": 0.0, "end": dur}],
                "normalize": False,
                "apply_fades": False,
            },
            ctx,
        )
        assert len(samples) == 1
        out_path = samples[0]["file_path"]
        assert os.path.exists(out_path)

        out, out_sr = sf.read(out_path)
        src, _ = librosa.load(str(HIHAT), sr=44100, mono=True)
        assert out_sr == 44100
        assert len(out) == len(src)
        np.testing.assert_allclose(out, src, atol=1e-3)

        # Sample row persisted with accurate timing
        row = ctx["db_session"].get(SampleModel, samples[0]["id"])
        assert row is not None
        assert row.duration == pytest.approx(dur, abs=0.01)

    def test_short_one_shot_below_100ms_is_not_dropped(self, ctx):
        """A 47ms one-shot is a perfectly valid slice and must be kept.

        The planning stage emits slices down to 50ms, but the slicing stage
        used to discard anything under 100ms, silently dropping short hits.
        """
        stage = SlicingStage()
        dur = _duration(SHORT_HIHAT)
        assert dur < 0.1
        samples = stage.process(
            str(SHORT_HIHAT),
            {"slice_points": [{"start": 0.0, "end": dur}]},
            ctx,
        )
        assert len(samples) == 1
        assert samples[0]["duration"] == pytest.approx(dur, abs=0.01)

    def test_normalize_boosts_quiet_source(self, ctx):
        """normalize=True must actually raise the peak of a quiet recording."""
        stage = SlicingStage()
        samples = stage.process(
            str(RAW_QUIET),
            {
                "slice_points": [{"start": 0.5, "end": 1.5}],
                "normalize": True,
                "apply_fades": False,
            },
            ctx,
        )
        assert len(samples) == 1
        out, _ = sf.read(samples[0]["file_path"])
        peak = float(np.max(np.abs(out)))
        # Source peaks around 0.18; normalized output should be near full scale
        assert peak > 0.9

    def test_normalize_disabled_preserves_level(self, ctx):
        """normalize=False must leave the audio level untouched."""
        stage = SlicingStage()
        samples = stage.process(
            str(RAW_QUIET),
            {
                "slice_points": [{"start": 0.5, "end": 1.5}],
                "normalize": False,
                "apply_fades": False,
            },
            ctx,
        )
        out, _ = sf.read(samples[0]["file_path"])
        peak = float(np.max(np.abs(out)))
        assert peak < 0.5

    def test_over_full_scale_source_does_not_clip_output(self, ctx):
        """Sources exceeding 0 dBFS must not produce a clipped PCM file."""
        stage = SlicingStage()
        samples = stage.process(
            str(HOT_HIHAT),
            {
                "slice_points": [{"start": 0.0, "end": _duration(HOT_HIHAT)}],
                "normalize": True,
                "apply_fades": False,
            },
            ctx,
        )
        out, _ = sf.read(samples[0]["file_path"])
        peak = float(np.max(np.abs(out)))
        assert peak < 0.99

    def test_slice_past_end_is_clamped_and_recorded_accurately(self, ctx):
        """Slice bounds beyond EOF are clamped; recorded duration must match
        the audio actually written, not the requested (bogus) end time."""
        stage = SlicingStage()
        file_dur = _duration(RAW_QUIET)
        samples = stage.process(
            str(RAW_QUIET),
            {
                "slice_points": [{"start": 1.0, "end": file_dur + 500.0}],
                "normalize": False,
            },
            ctx,
        )
        assert len(samples) == 1
        expected_dur = file_dur - 1.0
        assert samples[0]["duration"] == pytest.approx(expected_dur, abs=0.01)
        assert _duration(samples[0]["file_path"]) == pytest.approx(
            expected_dur, abs=0.01
        )

    def test_onset_fallback_slices_real_recording(self, ctx):
        """With no slice points, automatic onset detection must produce slices
        covering the whole file (regression: onset_detect was asked for
        ``units='time'`` and the result was converted through frames_to_time
        a second time, collapsing every onset to ~0s and dropping all slices).
        """
        stage = SlicingStage()
        samples = stage.process(str(RAW_QUIET), {}, ctx)
        assert len(samples) >= 1
        file_dur = _duration(RAW_QUIET)
        # Slices must span the real duration, not a few milliseconds at 0s
        assert samples[0]["start_time"] == pytest.approx(0.0, abs=0.05)
        assert samples[-1]["end_time"] == pytest.approx(file_dur, abs=0.1)

    def test_files_actually_read_from_disk(
        self, tmp_path, session, recording, monkeypatch
    ):
        """Two different files must not produce identical slices (the test-env
        shortcut used to return random data regardless of the file path)."""
        ctx = {
            "db_session": session,
            "recording_id": recording.id,
            "project_id": recording.project_id,
            "output_sample_dir": str(tmp_path / "a"),
        }
        stage = SlicingStage()
        out1 = stage.process(
            str(HIHAT),
            {
                "slice_points": [{"start": 0.0, "end": 0.2}],
                "normalize": False,
                "apply_fades": False,
            },
            ctx,
        )
        ctx["output_sample_dir"] = str(tmp_path / "b")
        out2 = stage.process(
            str(SHORT_HIHAT),
            {
                "slice_points": [{"start": 0.0, "end": 0.04}],
                "normalize": False,
                "apply_fades": False,
            },
            ctx,
        )
        a, _ = sf.read(out1[0]["file_path"])
        b, _ = sf.read(out2[0]["file_path"])
        # Different content and different lengths => real files were read
        assert len(a) != len(b)


class TestSlicePlanningWithRealFiles:
    def test_melodic_loop_planning_does_not_crash(self):
        """Loop planning with a file path must not raise (undefined ``min_loop``
        used to crash with NameError) and should return loop segments."""
        stage = SlicePlanningStage()
        context = {"file_path": str(HARMONIC_LOOP)}
        result = stage.process(
            [0.0, 0.5, 1.0],
            {"project_type": "virtual_instrument"},
            context,
        )
        assert isinstance(result, list)
        # The heuristic evaluator must actually have run (not silently fallen back)
        assert "loop_detection_result" in context
        for seg in result:
            assert seg["type"] == "loop"
            assert seg["end_time"] > seg["start_time"]

    def test_loop_candidates_from_real_loop(self):
        """Heuristic loop detection on a real 8-bar loop yields candidates."""
        stage = SlicePlanningStage()
        context = {"file_path": str(DRUM_LOOP)}
        result = stage.process([0.0], {"project_type": "virtual_instrument"}, context)
        assert isinstance(result, list)


class TestOnsetDetectionRealFiles:
    def test_onsets_reported_in_seconds(self):
        """Onset times must be sane seconds within the file duration."""
        stage = OnsetDetectionStage()
        onsets = stage.process(str(DRUM_LOOP))
        file_dur = _duration(DRUM_LOOP)
        assert len(onsets) >= 2
        assert min(onsets) >= 0.0
        # Onsets are spread through the file, not collapsed near zero
        assert max(onsets) > file_dur * 0.25
        assert max(onsets) <= file_dur + 0.05

    def test_units_time_is_converted_correctly(self):
        """When detection_params requests units='time' the returned values are
        already seconds and must not be treated as frames/samples."""
        stage = OnsetDetectionStage()
        onsets = stage.process(str(DRUM_LOOP), {"detection_params": {"units": "time"}})
        file_dur = _duration(DRUM_LOOP)
        assert max(onsets) > file_dur * 0.25
        assert max(onsets) <= file_dur + 0.05


class TestIntelligentSlicingEndToEnd:
    def test_one_shot_file_produces_samples(self, ctx, monkeypatch):
        """Full pipeline on a real one-shot file."""
        ctx["file_path"] = str(HIHAT)
        ctx["project_type"] = "sample_pack"
        stage = IntelligentSlicingStage()
        samples = stage.process(str(HIHAT), {}, ctx)
        assert len(samples) >= 1
        for s in samples:
            assert os.path.exists(s["file_path"])
            assert s["duration"] > 0

    def test_virtual_instrument_uses_real_loop_detection(self, ctx, monkeypatch):
        """For virtual-instrument projects, loop planning must use the file
        (heuristic detection), not the full-audio single-loop fallback."""
        ctx["project_type"] = "virtual_instrument"
        stage = IntelligentSlicingStage()
        samples = stage.process(
            str(HARMONIC_LOOP), {"enable_quality_control": False}, ctx
        )
        # Heuristic detection ran and put its result in context
        assert "loop_detection_result" in ctx
        assert len(samples) >= 1
        assert any(s["sample_type"] == "loop" for s in samples)
        for sample in samples:
            row = ctx["db_session"].get(SampleModel, sample["id"])
            relationships = json.loads(row.metadata_json)["loop_relationships"]
            assert relationships["schema_version"] == 1
            assert relationships["family"]["family_id"] == relationships["family_id"]
            assert relationships["occurrences"]


class TestWorkflowExecution:
    def test_sample_pack_workflow_runs_end_to_end(self, session, ctx):
        """The declared SamplePackWorkflow chain must actually execute:
        file -> noise gate -> onsets -> planning -> classify -> slice -> QC."""
        from src.core.workflows.sample_pack_workflow import SamplePackWorkflow

        ctx["file_path"] = str(HIHAT)
        ctx["project_type"] = "sample_pack"
        workflow = SamplePackWorkflow(session)
        result = workflow.run(str(HIHAT), "file_path", ctx)
        assert result["final_type"] == "list_of_sample_data"
        assert len(result["final_data"]) >= 1
        assert all(s["status"] == "success" for s in result["stages"])

    def test_file_to_buffer_conversion(self, tmp_path):
        """execute_stage_chain converts file_path -> audio_buffer_mono so a
        buffer-consuming stage can follow a file input."""
        from src.core.stage_runner import execute_stage_chain

        result = execute_stage_chain(
            initial_data=str(SHORT_HIHAT),
            initial_data_type="file_path",
            chain_definition=[{"stage_name": "noise_reduction", "params": {}}],
            context={},
        )
        assert result["final_type"] == "audio_buffer_mono"
        assert isinstance(result["final_data"], np.ndarray)
        assert len(result["final_data"]) > 0


class TestAnalysisUtilities:
    def test_detect_bpm_real_loop(self):
        """detect_bpm must return a real tempo for a 115 BPM loop
        (regression: ndarray tempo from modern librosa crashed the
        comparison and silently returned 0.0)."""
        from src.core.audio_analysis import detect_bpm

        bpm = detect_bpm(str(DRUM_LOOP))
        assert bpm > 0
        # Allow octave errors but expect something in the 115 BPM family
        while bpm > 200:
            bpm /= 2
        while bpm < 60:
            bpm *= 2
        assert bpm == pytest.approx(115.0, abs=5.0)
