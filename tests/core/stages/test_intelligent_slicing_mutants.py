"""Mutation-hardening tests for IntelligentSlicingStage.

Sub-stages are mocked so the tests pin the orchestration contract: param
routing, slice-point conversion, QC gating, context mutation, and log text.
"""

import logging
from unittest.mock import patch

import pytest

from src.core.stages.intelligent_slicing_stage import IntelligentSlicingStage

MOD = "src.core.stages.intelligent_slicing_stage"


@pytest.fixture
def substages():
    """Patch all five sub-stage classes; returns their mock instances."""
    with (
        patch(f"{MOD}.OnsetDetectionStage") as onset,
        patch(f"{MOD}.SlicePlanningStage") as planning,
        patch(f"{MOD}.SegmentClassificationStage") as classify,
        patch(f"{MOD}.SlicingStage") as slicing,
        patch(f"{MOD}.QualityControlStage") as qc,
    ):
        onset.return_value.process.return_value = [0.5, 1.0]
        planning.return_value.process.return_value = [
            {"start_time": 0.5, "end_time": 1.0, "type": "loop",
             "metadata": {"k": 1}},
            {"start_time": 1.0, "end_time": 1.5},  # no type/metadata
        ]
        classify.return_value.process.return_value = (
            planning.return_value.process.return_value
        )
        slicing.return_value.process.return_value = [{"id": 1}]
        qc.return_value.process.return_value = [{"id": 1, "qc": True}]
        yield {
            "onset": onset.return_value,
            "planning": planning.return_value,
            "classify": classify.return_value,
            "slicing": slicing.return_value,
            "qc": qc.return_value,
        }


def _msgs(caplog):
    return [r.getMessage() for r in caplog.records]


class TestProperties:
    def test_identity_and_types(self):
        s = IntelligentSlicingStage()
        assert s.name == "intelligent_slicing"
        assert s.description == (
            "Intelligent audio slicing: detects onsets, plans slices, "
            "classifies segments, and extracts samples."
        )
        assert s.input_type == "file_path"
        assert s.output_type == "list_of_sample_data"

    def test_default_params(self):
        assert IntelligentSlicingStage().default_params == {
            "onset_detection": {},
            "slice_planning": {},
            "segment_classification": {},
            "slicing": {},
            "quality_control": {},
            "enable_quality_control": True,
        }


class TestProcess:
    def test_full_pipeline_and_slice_conversion(self, substages, caplog):
        stage = IntelligentSlicingStage()
        with caplog.at_level(logging.INFO):
            out = stage.process("/audio.wav")
        assert out == [{"id": 1, "qc": True}]

        substages["onset"].process.assert_called_once_with(
            "/audio.wav", {}, None
        )
        substages["planning"].process.assert_called_once_with(
            [0.5, 1.0], {}, None
        )
        substages["classify"].process.assert_called_once_with(
            substages["planning"].process.return_value, {}, None
        )
        slicing_call = substages["slicing"].process.call_args
        assert slicing_call.args[0] == "/audio.wav"
        sp = slicing_call.args[1]["slice_points"]
        assert sp[0] == {
            "start": 0.5, "end": 1.0, "type": "loop", "metadata": {"k": 1}
        }
        # Missing "type" defaults to one_shot, missing "metadata" to {}
        assert sp[1] == {
            "start": 1.0, "end": 1.5, "type": "one_shot", "metadata": {}
        }

        msgs = _msgs(caplog)
        assert "IntelligentSlicing: detecting onsets" in msgs
        assert "IntelligentSlicing: found 2 onsets" in msgs
        assert "IntelligentSlicing: planning slices" in msgs
        assert "IntelligentSlicing: planned 2 segments" in msgs
        assert "IntelligentSlicing: classifying segments" in msgs
        assert "IntelligentSlicing: slicing 2 segments" in msgs
        assert "IntelligentSlicing: created 1 samples" in msgs
        assert "IntelligentSlicing: running quality control" in msgs
        assert "IntelligentSlicing: 1 samples passed QC" in msgs

    def test_substage_params_routed(self, substages):
        stage = IntelligentSlicingStage()
        stage.process(
            "/a.wav",
            params={
                "onset_detection": {"delta": 0.1},
                "slice_planning": {"min_s": 0.2},
                "segment_classification": {"mode": "spectral"},
                "slicing": {"bit_depth": 24},
                "quality_control": {"min_score": 50},
            },
        )
        assert substages["onset"].process.call_args.args[1] == {"delta": 0.1}
        assert substages["planning"].process.call_args.args[1] == {"min_s": 0.2}
        assert substages["classify"].process.call_args.args[1] == {
            "mode": "spectral"
        }
        slicing_params = substages["slicing"].process.call_args.args[1]
        assert slicing_params["bit_depth"] == 24
        assert "slice_points" in slicing_params
        assert substages["qc"].process.call_args.args[1] == {"min_score": 50}

    def test_user_slicing_params_not_mutated(self, substages):
        params = {"slicing": {"bit_depth": 16}}
        IntelligentSlicingStage().process("/a.wav", params=params)
        # .copy() guards against writing slice_points into the caller's dict
        assert params == {"slicing": {"bit_depth": 16}}

    def test_quality_control_disabled(self, substages):
        stage = IntelligentSlicingStage()
        out = stage.process(
            "/a.wav", params={"enable_quality_control": False}
        )
        substages["qc"].process.assert_not_called()
        assert out == [{"id": 1}]  # raw slicing output, unfiltered

    def test_context_file_path_setdefault(self, substages):
        stage = IntelligentSlicingStage()
        ctx = {"db_session": object()}
        stage.process("/src.wav", context=ctx)
        assert ctx["file_path"] == "/src.wav"

        # Preexisting file_path must not be overwritten
        ctx2 = {"file_path": "/keep.wav"}
        stage.process("/src.wav", context=ctx2)
        assert ctx2["file_path"] == "/keep.wav"

    def test_none_params_works(self, substages):
        # Explicit params=None must hit the `params = {}` branch, not crash.
        assert IntelligentSlicingStage().process("/a.wav", params=None) == [
            {"id": 1, "qc": True}
        ]
