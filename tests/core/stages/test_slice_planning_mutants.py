"""Mutation-hardening tests for SlicePlanningStage.

Pins exact slice arithmetic (end_time = min(next onset, start + max)),
boundary comparisons, fallback loop construction, and the
LoopEvaluator-driven path.
"""

import dataclasses
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.core.stages.slice_planning_stage import SlicePlanningStage


@pytest.fixture
def stage():
    return SlicePlanningStage()


class TestExactSliceArithmetic:
    def test_end_time_is_next_onset(self, stage):
        result = stage.process([0.0, 0.5, 1.0], {"project_type": "sample_pack"})
        assert [s["start_time"] for s in result] == [0.0, 0.5, 1.0]
        assert result[0]["end_time"] == 0.5
        assert result[1]["end_time"] == 1.0
        # Last slice has no next onset -> start + max_duration (default 10.0).
        assert result[2]["end_time"] == 11.0

    def test_max_duration_caps_end(self, stage):
        # Next onset is 0.5 away but max_slice_duration = 0.3 -> cap wins.
        result = stage.process(
            [0.0, 0.5],
            {
                "project_type": "sample_pack",
                "max_slice_duration": 0.3,
                "min_slice_duration": 0.01,
            },
        )
        assert result[0]["end_time"] == 0.3
        # Last slice: start + max.
        assert result[1]["end_time"] == 0.8

    def test_min_duration_extends_short_slice(self, stage):
        # Onsets 0.01 apart -> first slice would be 0.01s; min 0.05 extends it.
        result = stage.process(
            [0.0, 0.01],
            {"project_type": "sample_pack", "min_slice_duration": 0.05},
        )
        assert result[0]["start_time"] == 0.0
        assert result[0]["end_time"] == pytest.approx(0.05)

    def test_min_duration_boundary_kept(self, stage):
        # Duration exactly == min_duration -> NOT extended (uses < not <=).
        result = stage.process(
            [0.0, 0.05],
            {
                "project_type": "sample_pack",
                "min_slice_duration": 0.05,
                "max_slice_duration": 5.0,
            },
        )
        assert result[0]["end_time"] == 0.05

    def test_unsorted_onsets_sorted(self, stage):
        result = stage.process([1.0, 0.0, 0.5], {"project_type": "sample_pack"})
        assert [s["start_time"] for s in result] == [0.0, 0.5, 1.0]

    def test_segment_fields(self, stage):
        result = stage.process([0.25], {"project_type": "sample_pack"})
        seg = result[0]
        assert seg["type"] == "one_shot"
        assert seg["metadata"] == {
            "confidence": 1.0,
            "source": "onset_detection",
        }


class TestInputHandling:
    def test_non_numeric_entries_filtered(self, stage):
        result = stage.process(
            [0.0, "bogus", None, 0.5], {"project_type": "sample_pack"}
        )
        assert [s["start_time"] for s in result] == [0.0, 0.5]

    def test_numpy_input_converted(self, stage):
        result = stage.process(np.array([0.1, 0.2]), {"project_type": "sample_pack"})
        assert len(result) == 2
        assert result[0]["start_time"] == pytest.approx(0.1)

    def test_params_none_uses_defaults(self, stage):
        result = stage.process([0.0], None)
        assert result[0]["end_time"] == 10.0  # default max_slice_duration


class TestLoopPlanning:
    def test_fallback_loop_exact_shape(self, stage):
        result = stage.process([0.5, 1.5], {"project_type": "virtual_instrument"})
        assert result == [
            {
                "start_time": 0.0,
                "end_time": 2.5,  # max(onset_times) + 1.0
                "type": "loop",
                "metadata": {"confidence": 0.5, "source": "full_audio_fallback"},
            }
        ]

    def test_fallback_empty_onsets(self, stage):
        result = stage.process([], {"project_type": "virtual_instrument"})
        assert result == []

    def test_evaluator_candidates_returned(self, stage):
        from src.core.loop_evaluator import LoopHeuristicScores

        candidate = MagicMock(start_time=1.0, end_time=3.0, duration_bars=4, bpm=120.0)
        scores = LoopHeuristicScores(beat_alignment=0.9)
        scored = MagicMock(
            candidate=candidate,
            overall_score=0.9,
            rank=1,
            scores=scores,
            musical_scores={"seam_interval_resolution": 0.85},
            issues=["wobble"],
        )
        result_mock = MagicMock(selected_candidates=[scored])
        relationships = {"schema_version": 1, "scope": "retained_candidates"}
        result_mock.relationship_metadata.return_value = relationships
        context = {"project_type": "virtual_instrument", "file_path": "/f.wav"}
        with patch("src.core.loop_evaluator.LoopEvaluator") as mock_eval_cls:
            mock_eval_cls.return_value.evaluate.return_value = result_mock
            result = stage.process([0.5], {}, context)
        assert len(result) == 1
        seg = result[0]
        assert seg["start_time"] == 1.0
        assert seg["end_time"] == 3.0
        assert seg["type"] == "loop"
        assert seg["metadata"] == {
            "confidence": 0.9,
            "source": "loop_detection",
            "rank": 1,
            "duration_bars": 4,
            "bpm": 120.0,
            "loop_scores": dataclasses.asdict(scores),
            "musical_scores": {"seam_interval_resolution": 0.85},
            "issues": ["wobble"],
            "loop_relationships": relationships,
        }
        result_mock.relationship_metadata.assert_called_once_with(candidate)
        # Result is stashed in context for downstream stages.
        assert context["loop_detection_result"] is result_mock

    def test_evaluator_failure_falls_back(self, stage):
        context = {"project_type": "virtual_instrument", "file_path": "/f.wav"}
        with patch("src.core.loop_evaluator.LoopEvaluator") as mock_eval_cls:
            mock_eval_cls.return_value.evaluate.side_effect = OSError("bad")
            result = stage.process([0.5, 1.5], {}, context)
        assert result[0]["metadata"]["source"] == "full_audio_fallback"


class TestProjectTypeRouting:
    def test_sample_pack_routes_to_one_shots(self, stage):
        result = stage.process([0.0], {"project_type": "sample_pack"})
        assert result[0]["type"] == "one_shot"

    def test_unknown_project_type_defaults_to_one_shots(self, stage):
        result = stage.process([0.0], {"project_type": "bogus"})
        assert result[0]["type"] == "one_shot"

    def test_context_overrides_params(self, stage):
        result = stage.process(
            [0.0],
            {"project_type": "sample_pack"},
            {"project_type": "virtual_instrument"},
        )
        assert result[0]["type"] == "loop"

    def test_enum_value_normalized(self, stage):
        from src.database.models import ProjectType

        result = stage.process([0.0], {"project_type": ProjectType.VIRTUAL_INSTRUMENT})
        assert result[0]["type"] == "loop"


class TestParamsAndProperties:
    def test_properties(self, stage):
        assert isinstance(stage.description, str)
        assert stage.description == (
            "Plans slice points based on onsets and project rules"
        )
        assert stage.input_type == "onset_times"
        assert stage.output_type == "audio_segments"

    def test_default_params_exact(self, stage):
        assert stage.default_params == {
            "project_type": "sample_pack",
            "min_slice_duration": 0.05,
            "max_slice_duration": 10.0,
            "one_shot_detection": {
                "enabled": True,
            },
            "loop_detection": {
                "enabled": True,
                "min_loop_length": 1.0,
                "max_loop_length": 32.0,
                "max_candidates": 5,
                "min_score": 0.3,
                "max_raw_candidates": 200,
                "recurrence_similarity": 0.97,
                "silence_top_db": 40.0,
                "clamp_to_bars": True,
                "bpm_override": None,
            },
        }

    def test_min_duration_extension_with_nonzero_start(self, stage):
        # Onset at 0.3 with next at 0.31: diff 0.01 < min 0.05 -> extend to
        # 0.35. A + mutant would compute 0.61 and skip the extension.
        result = stage.process(
            [0.3, 0.31],
            {"project_type": "sample_pack", "min_slice_duration": 0.05},
        )
        assert result[0]["end_time"] == pytest.approx(0.35)

    def test_numpy_array_input(self, stage):
        result = stage.process(np.array([0.0, 0.5]), {"project_type": "sample_pack"})
        assert [s["start_time"] for s in result] == [0.0, 0.5]

    def test_enum_project_type_normalized(self, stage):
        from src.database.models import ProjectType

        evaluator = MagicMock()
        evaluator.evaluate.return_value = MagicMock(selected_candidates=[])
        with patch("src.core.loop_evaluator.LoopEvaluator", return_value=evaluator):
            result = stage.process(
                [0.0, 0.5],
                None,
                {
                    "project_type": ProjectType.VIRTUAL_INSTRUMENT,
                    "file_path": "/tmp/x.wav",
                },
            )
        # Enum normalized -> melodic-loop path -> evaluator was used.
        evaluator.evaluate.assert_called_once()
        assert result[0]["type"] == "loop"

    def test_audio_file_context_key(self, stage):
        evaluator = MagicMock()
        evaluator.evaluate.return_value = MagicMock(selected_candidates=[])
        with patch("src.core.loop_evaluator.LoopEvaluator", return_value=evaluator):
            stage.process(
                [0.0, 0.5],
                {"project_type": "virtual_instrument"},
                {"audio_file": "/tmp/x.wav"},
            )
        evaluator.evaluate.assert_called_once()

    def test_loop_detection_enabled_false_skips_evaluator(self, stage):
        with patch("src.core.loop_evaluator.LoopEvaluator") as cls:
            result = stage.process(
                [0.0, 0.5],
                {
                    "project_type": "virtual_instrument",
                    "loop_detection": {"enabled": False},
                },
                {"file_path": "/tmp/x.wav"},
            )
        cls.assert_not_called()
        # Falls back to the full-audio loop.
        assert result == [
            {
                "start_time": 0.0,
                "end_time": 1.5,
                "type": "loop",
                "metadata": {"confidence": 0.5, "source": "full_audio_fallback"},
            }
        ]

    def test_custom_loop_detection_values_reach_evaluator(self, stage):
        evaluator = MagicMock()
        evaluator.evaluate.return_value = MagicMock(selected_candidates=[])
        with patch(
            "src.core.loop_evaluator.LoopEvaluator", return_value=evaluator
        ) as cls:
            stage.process(
                [0.0, 0.5],
                {
                    "project_type": "virtual_instrument",
                    "loop_detection": {
                        "min_loop_length": 7.0,
                        "max_candidates": 3,
                        "min_score": 0.9,
                        "max_raw_candidates": 37,
                        "recurrence_similarity": 0.99,
                    },
                },
                {"file_path": "/tmp/x.wav"},
            )
        assert cls.call_args.kwargs["min_loop_duration"] == 7.0
        assert cls.call_args.kwargs["max_loop_duration"] == 32.0
        assert cls.call_args.kwargs["max_raw_candidates"] == 37
        assert cls.call_args.kwargs["recurrence_similarity"] == 0.99
        assert evaluator.evaluate.call_args.kwargs["n"] == 3
        assert evaluator.evaluate.call_args.kwargs["min_score"] == 0.9

    def test_evaluator_failure_warning_text(self, stage, caplog):
        import logging

        with (
            caplog.at_level(logging.WARNING),
            patch(
                "src.core.loop_evaluator.LoopEvaluator",
                side_effect=OSError("no file"),
            ),
        ):
            result = stage.process(
                [0.0, 0.5],
                {"project_type": "virtual_instrument"},
                {"file_path": "/tmp/x.wav"},
            )
        msgs = [r.getMessage() for r in caplog.records]
        assert "Heuristic loop detection failed, falling back: no file" in msgs
        assert result[0]["type"] == "loop"

    def test_no_file_path_skips_evaluator_even_when_enabled(self, stage):
        # `and` -> `or` mutant would call the evaluator with file_path=None.
        with patch("src.core.loop_evaluator.LoopEvaluator") as cls:
            stage.process(
                [0.0, 0.5],
                {"project_type": "virtual_instrument"},
                None,
            )
        cls.assert_not_called()


class TestNameAndRegistration:
    def test_name_exact(self, stage):
        assert stage.name == "slice_planning"
        assert isinstance(stage.name, str)

    def test_registered(self):
        from src.core.stage_runner import STAGE_REGISTRY

        assert "slice_planning" in STAGE_REGISTRY

    def test_no_file_path_no_evaluator(self, stage):
        # `or` mutant would call the evaluator even without a file path
        with patch("src.core.loop_evaluator.LoopEvaluator") as cls:
            stage.process(
                [0.0, 0.5],
                {"project_type": "virtual_instrument"},
                {},  # context present but no file_path/audio_file
            )
        cls.assert_not_called()
