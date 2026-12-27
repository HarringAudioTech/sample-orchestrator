"""Tests for LoopDetectionStage."""

import os
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from src.core.loop_evaluator import (
    LoopCandidate,
    LoopDetectionResult,
    LoopHeuristicScores,
    ScoredLoopCandidate,
)
from src.core.stages.loop_detection_stage import LoopDetectionStage

SR = 22050


@pytest.fixture
def stage():
    return LoopDetectionStage()


@pytest.fixture
def click_wav(tmp_path):
    """Write an 8-second click track at 120 BPM."""
    beat_interval = 0.5  # 120 BPM
    duration = 8.0
    n_samples = int(SR * duration)
    y = np.zeros(n_samples, dtype=np.float32)
    click_len = min(int(0.005 * SR), 110)
    t = 0.0
    while t < duration:
        idx = int(t * SR)
        end = min(idx + click_len, n_samples)
        y[idx:end] = 0.8 * np.sin(2 * np.pi * 1000 * np.arange(end - idx) / SR)
        t += beat_interval
    path = str(tmp_path / "click.wav")
    sf.write(path, y, SR)
    return path


# ---------------------------------------------------------------------------
# Stage property tests
# ---------------------------------------------------------------------------


class TestStageProperties:
    def test_name(self, stage):
        assert stage.name == "loop_detection"

    def test_description(self, stage):
        assert "loop" in stage.description.lower()

    def test_input_type(self, stage):
        assert stage.input_type == "file_path"

    def test_output_type(self, stage):
        assert stage.output_type == "slice_points"

    def test_default_params(self, stage):
        params = stage.default_params
        assert "max_candidates" in params
        assert "min_loop_duration" in params
        assert "max_loop_duration" in params
        assert "min_score" in params


# ---------------------------------------------------------------------------
# Registration test
# ---------------------------------------------------------------------------


class TestRegistration:
    def test_stage_is_registered(self):
        from src.core.stage_runner import STAGE_REGISTRY

        # The import of the module triggers registration.
        assert LoopDetectionStage in STAGE_REGISTRY.values()


# ---------------------------------------------------------------------------
# Process output format tests
# ---------------------------------------------------------------------------


class TestProcess:
    def test_returns_list_of_dicts(self, stage, click_wav):
        result = stage.process(click_wav)
        assert isinstance(result, list)
        # May be empty if min_score filters everything, but should be a list
        for item in result:
            assert isinstance(item, dict)

    def test_slice_point_format(self, stage, click_wav):
        result = stage.process(click_wav, params={"min_score": 0.0})
        if not result:
            pytest.skip("No candidates returned")
        item = result[0]
        assert "start_time" in item
        assert "end_time" in item
        assert item["type"] == "loop"
        assert "metadata" in item
        meta = item["metadata"]
        assert "confidence" in meta
        assert meta["source"] == "loop_detection"
        assert "loop_scores" in meta
        assert "rank" in meta

    def test_context_receives_result(self, stage, click_wav):
        context = {}
        stage.process(click_wav, context=context)
        assert "loop_detection_result" in context
        assert isinstance(context["loop_detection_result"], LoopDetectionResult)

    def test_relationship_metadata_is_resolvable(
        self, stage: LoopDetectionStage, click_wav: str
    ) -> None:
        """Selected slices carry family and nested alternatives from the full result."""
        context = {}
        # Click tracks are mostly silence; disable region chunking so the
        # sparse-clicks fixture still exercises the full-file search.
        slices = stage.process(
            click_wav,
            {"min_score": 0.0, "max_raw_candidates": 12, "silence_top_db": None},
            context,
        )
        result = context["loop_detection_result"]
        assert len(result.all_candidates) <= 12
        assert result.families
        for item in slices:
            metadata = item["metadata"]["loop_relationships"]
            assert metadata["schema_version"] == 1
            assert metadata["candidate_id"] in {
                scored.candidate.candidate_id for scored in result.all_candidates
            }
            assert metadata["family"]["family_id"] == metadata["family_id"]

    def test_max_candidates_param(self, stage, click_wav):
        result = stage.process(
            click_wav, params={"max_candidates": 2, "min_score": 0.0}
        )
        assert len(result) <= 2

    def test_nonexistent_file_returns_empty(self, stage):
        result = stage.process("/nonexistent/audio.wav")
        assert result == []


# ---------------------------------------------------------------------------
# Mocked evaluator tests (fast, no librosa)
# ---------------------------------------------------------------------------


class TestWithMockedEvaluator:
    def test_process_with_mock(self, stage):
        mock_result = LoopDetectionResult(
            audio_path="/test.wav",
            sample_rate=SR,
            duration=8.0,
            detected_bpm=120.0,
            selected_candidates=[
                ScoredLoopCandidate(
                    candidate=LoopCandidate(
                        start_sample=0,
                        end_sample=2 * SR,
                        start_time=0.0,
                        end_time=2.0,
                        duration=2.0,
                        duration_bars=1.0,
                        bpm=120.0,
                    ),
                    scores=LoopHeuristicScores(
                        beat_alignment=0.9,
                        spectral_similarity=0.8,
                        duration_quantization=1.0,
                        zero_crossing_cleanliness=1.0,
                        rms_energy_consistency=0.7,
                        onset_regularity=0.6,
                        spectral_stability=0.5,
                    ),
                    overall_score=0.82,
                    rank=1,
                ),
            ],
        )

        with patch("src.core.stages.loop_detection_stage.LoopEvaluator") as MockEval:
            mock_instance = MockEval.return_value
            mock_instance.evaluate.return_value = mock_result
            result = stage.process("/test.wav")

        assert len(result) == 1
        assert result[0]["start_time"] == 0.0
        assert result[0]["end_time"] == 2.0
        assert result[0]["type"] == "loop"
        assert result[0]["metadata"]["confidence"] == pytest.approx(0.82)
        assert result[0]["metadata"]["rank"] == 1
        assert result[0]["metadata"]["loop_scores"]["beat_alignment"] == 0.9


class TestRealFixtures:
    """Loop detection stage against a real drum loop recording."""

    FIXTURES = os.path.join(os.path.dirname(__file__), "..", "..", "..", "fixtures")
    DRUM_LOOP = os.path.join(
        FIXTURES, "drum_loops", "WA_GP_Percussion_15_Wet_115BPM.wav"
    )

    def test_process_real_drum_loop(self, stage):
        context = {}
        result = stage.process(self.DRUM_LOOP, context=context)
        assert isinstance(result, list)
        assert len(result) > 0
        for item in result:
            assert item["type"] == "loop"
            assert item["end_time"] > item["start_time"]
            assert item["metadata"]["source"] == "loop_detection"
        assert isinstance(context["loop_detection_result"], LoopDetectionResult)
        assert context["loop_detection_result"].detected_bpm > 0


class TestExactParamsAndMetadata:
    def test_description_exact(self, stage):
        assert (
            stage.description
            == "Detects and scores multiple candidate loops from audio"
        )

    def test_default_params_exact(self, stage):
        assert stage.default_params == {
            "max_candidates": 5,
            "min_loop_duration": 0.5,
            "max_loop_duration": 32.0,
            "min_score": 0.3,
            "overlap_threshold": 0.5,
            "weights": None,
            "max_raw_candidates": 200,
            "recurrence_similarity": 0.97,
            "silence_top_db": 40.0,
            "clamp_to_bars": True,
            "bpm_override": None,
        }

    def test_weights_forwarded_to_evaluator(self, stage):
        w = {"beat_alignment": 2.0}
        with patch("src.core.stages.loop_detection_stage.LoopEvaluator") as MockEval:
            MockEval.return_value.evaluate.return_value = LoopDetectionResult(
                audio_path="/t.wav",
                sample_rate=SR,
                duration=1.0,
                detected_bpm=120.0,
                selected_candidates=[],
            )
            stage.process(
                "/t.wav",
                params={
                    "weights": w,
                    "max_raw_candidates": 37,
                    "recurrence_similarity": 0.99,
                },
            )
        assert MockEval.call_args.kwargs["weights"] is w
        assert MockEval.call_args.kwargs["max_raw_candidates"] == 37
        assert MockEval.call_args.kwargs["recurrence_similarity"] == 0.99

    def test_evaluator_ctor_params_exact(self, stage):
        with patch("src.core.stages.loop_detection_stage.LoopEvaluator") as MockEval:
            MockEval.return_value.evaluate.return_value = LoopDetectionResult(
                audio_path="/t.wav",
                sample_rate=SR,
                duration=1.0,
                detected_bpm=120.0,
                selected_candidates=[],
            )
            stage.process("/t.wav")
        kw = MockEval.call_args.kwargs
        assert kw["min_loop_duration"] == 0.5
        assert kw["max_loop_duration"] == 32.0
        assert kw["max_raw_candidates"] == 200
        assert kw["recurrence_similarity"] == 0.97
        ek = MockEval.return_value.evaluate.call_args.kwargs
        assert ek["n"] == 5 and ek["min_score"] == 0.3
        assert ek["overlap_threshold"] == 0.5

    def test_issues_logged(self, stage, caplog):
        import logging

        with patch("src.core.stages.loop_detection_stage.LoopEvaluator") as MockEval:
            MockEval.return_value.evaluate.return_value = LoopDetectionResult(
                audio_path="/t.wav",
                sample_rate=SR,
                duration=1.0,
                detected_bpm=120.0,
                selected_candidates=[],
                issues=["too short", "noisy"],
            )
            with caplog.at_level(
                logging.INFO, logger="src.core.stages.loop_detection_stage"
            ):
                stage.process("/t.wav")
        msgs = [r.getMessage() for r in caplog.records]
        assert "Loop detection: too short" in msgs
        assert "Loop detection: noisy" in msgs

    def test_metadata_duration_bars_and_bpm(self, stage):
        mock_result = LoopDetectionResult(
            audio_path="/t.wav",
            sample_rate=SR,
            duration=8.0,
            detected_bpm=120.0,
            selected_candidates=[
                ScoredLoopCandidate(
                    candidate=LoopCandidate(
                        start_sample=0,
                        end_sample=2 * SR,
                        start_time=0.0,
                        end_time=2.0,
                        duration=2.0,
                        duration_bars=4.0,
                        bpm=120.0,
                    ),
                    scores=LoopHeuristicScores(
                        beat_alignment=0.9,
                        spectral_similarity=0.8,
                        duration_quantization=1.0,
                        zero_crossing_cleanliness=1.0,
                        rms_energy_consistency=0.7,
                        onset_regularity=0.6,
                        spectral_stability=0.5,
                    ),
                    overall_score=0.82,
                    rank=1,
                ),
            ],
        )
        with patch("src.core.stages.loop_detection_stage.LoopEvaluator") as MockEval:
            MockEval.return_value.evaluate.return_value = mock_result
            result = stage.process("/t.wav")
        meta = result[0]["metadata"]
        assert meta["duration_bars"] == 4.0
        assert meta["bpm"] == 120.0
