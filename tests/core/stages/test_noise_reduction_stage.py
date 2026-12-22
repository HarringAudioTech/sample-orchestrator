"""
Unit tests for the NoiseReductionStage.
"""

import logging
from typing import Any, cast

import numpy as np
import pytest
from _pytest.logging import LogCaptureFixture  # For caplog fixture type

from src.core.stage_runner import DATA_TYPE_AUDIO_BUFFER_MONO
from src.core.stages.noise_reduction_stage import NoiseReductionStage

logger = logging.getLogger(__name__)

# --- NoiseReductionStage Tests ---


def test_noise_reduction_stage_properties() -> None:
    """Test the basic properties of NoiseReductionStage."""
    stage = NoiseReductionStage()
    assert stage.name == "noise_reduction"
    assert stage.description is not None and stage.description != ""
    assert stage.input_type == DATA_TYPE_AUDIO_BUFFER_MONO
    assert stage.output_type == DATA_TYPE_AUDIO_BUFFER_MONO
    default_params: dict[str, Any] = stage.default_params
    assert "amount" in default_params
    assert "threshold_db" in default_params


def test_noise_reduction_stage_process_success() -> None:
    """Test successful processing with default and overridden parameters."""
    stage = NoiseReductionStage()
    # Create a dummy NumPy array for input (0.1 is above default -60dB gate)
    dummy_input_data: np.ndarray = np.array([0.1, -0.2, 0.3, -0.4, 0.5], dtype=np.float32)

    # Test with default parameters (should pass through if above threshold)
    params_default: dict[str, Any] = {"auto_threshold": False, "threshold_db": -100.0}
    context_default: dict[str, Any] = {"project_id": 1, "recording_id": 10}

    output_data_default: np.ndarray = stage.process(
        np.copy(dummy_input_data), params_default, context_default
    )

    assert isinstance(output_data_default, np.ndarray)
    assert output_data_default.shape == dummy_input_data.shape
    np.testing.assert_array_almost_equal(
        output_data_default, dummy_input_data, decimal=5
    )

    # Test with gating (threshold at -10dB is ~0.316 linear)
    # Samples 0.1, -0.2 are below, 0.3 is below, -0.4 is above, 0.5 is above
    params_gated: dict[str, Any] = {"auto_threshold": False, "threshold_db": -10.0, "amount": 1.0}
    output_data_gated: np.ndarray = stage.process(
        np.copy(dummy_input_data), params_gated, context_default
    )
    
    # Linear threshold is ~0.316
    expected_gated = np.array([0.0, 0.0, 0.0, -0.4, 0.5], dtype=np.float32)
    np.testing.assert_array_almost_equal(output_data_gated, expected_gated, decimal=5)


def test_noise_reduction_stage_process_logs_parameters(caplog: LogCaptureFixture) -> None:
    """Test that processing logs the parameters used.

    Args:
        caplog: Pytest fixture to capture log output.
    """
    stage = NoiseReductionStage()
    dummy_input_data: np.ndarray = np.array([0.1, 0.2], dtype=np.float32)
    params: dict[str, Any] = {"amount": 0.7, "threshold_db": -50.0}
    context: dict[str, Any] = {}  # Empty context for this test

    with caplog.at_level(logging.INFO):
        stage.process(dummy_input_data, params, context)

    assert f"[{stage.name}] Applying noise gate with threshold -50.0 dB" in caplog.text


def test_noise_reduction_stage_invalid_input_type() -> None:
    """Test processing with an invalid input data type raises TypeError."""
    stage = NoiseReductionStage()
    invalid_data: list[float] = [0.1, 0.2, 0.3]  # Not a NumPy array
    params: dict[str, Any] = stage.default_params
    context: dict[str, Any] = {}

    with pytest.raises(TypeError, match=f"Input data for {stage.name} must be a NumPy array."):
        # We use cast here because the type checker would normally catch this,
        # but we are specifically testing the runtime check within the process method.
        stage.process(cast(np.ndarray, invalid_data), params, context)


def test_noise_reduction_stage_empty_input_array() -> None:
    """Test processing with an empty NumPy array."""
    stage = NoiseReductionStage()
    empty_input_data: np.ndarray = np.array([], dtype=np.float32)
    params: dict[str, Any] = stage.default_params
    context: dict[str, Any] = {}

    output_data: np.ndarray = stage.process(empty_input_data, params, context)
    assert isinstance(output_data, np.ndarray)
    assert output_data.shape == (0,)  # Expect an empty array of the same shape


class TestExactSpec:
    def test_description_exact(self):
        assert NoiseReductionStage().description == (
            "Basic noise gate: zeroes out audio below a certain threshold."
        )

    def test_default_params_exact(self):
        assert NoiseReductionStage().default_params == {
            "amount": 1.0,
            "threshold_db": -60.0,
            "auto_threshold": True,
            "attack_ms": 5.0,
            "release_ms": 20.0,
        }

    def test_typeerror_exact(self, caplog):
        stage = NoiseReductionStage()
        with caplog.at_level(
            logging.ERROR, logger="src.core.stages.noise_reduction_stage"
        ), pytest.raises(TypeError) as ei:
            stage.process([0.1], {}, {})
        assert str(ei.value) == "Input data for noise_reduction must be a NumPy array."
        assert any(
            r.getMessage() == "[noise_reduction] Input data is not a NumPy array, but type: <class 'list'>"
            for r in caplog.records
        )

    def test_gate_log_exact(self, caplog):
        stage = NoiseReductionStage()
        data = np.array([0.1, 0.2], dtype=np.float32)
        with caplog.at_level(
            logging.INFO, logger="src.core.stages.noise_reduction_stage"
        ):
            stage.process(data, {"auto_threshold": False, "threshold_db": -50.0})
        assert any(
            r.getMessage() == "[noise_reduction] Applying noise gate with threshold -50.0 dB"
            for r in caplog.records
        )


class TestGatingSemantics:
    def test_single_element_processed(self):
        # len==0 early-return must not swallow len==1
        stage = NoiseReductionStage()
        data = np.array([0.2], dtype=np.float32)  # below -10dB (0.316) → gated
        out = stage.process(data, {"auto_threshold": False, "threshold_db": -10.0})
        assert out[0] == pytest.approx(0.0)

    def test_exact_threshold_boundary(self):
        # -20 dB → linear 0.1; a sample of exactly 0.1 is NOT gated (< vs <=)
        stage = NoiseReductionStage()
        data = np.array([0.1, 0.0999], dtype=np.float32)
        out = stage.process(data, {"auto_threshold": False, "threshold_db": -20.0})
        assert out[0] == pytest.approx(0.1)
        assert out[1] == pytest.approx(0.0)

    def test_threshold_linear_base(self):
        # 10**(db/20): -20dB → 0.1 (an 11-base or /21 mutant shifts it)
        stage = NoiseReductionStage()
        data = np.array([0.095, 0.105], dtype=np.float32)
        out = stage.process(data, {"auto_threshold": False, "threshold_db": -20.0})
        assert out[0] == pytest.approx(0.0)   # below 0.1 → gated
        assert out[1] == pytest.approx(0.105)  # above → passes

    def test_partial_amount_multiplies(self):
        # *= (1-amount): 0.05 * 0.5 = 0.025, not 0.5
        stage = NoiseReductionStage()
        data = np.array([0.05], dtype=np.float32)
        out = stage.process(
            data, {"auto_threshold": False, "threshold_db": -10.0, "amount": 0.5}
        )
        assert out[0] == pytest.approx(0.025)


class TestAutoThreshold:
    def _stage(self):
        return NoiseReductionStage()

    def test_none_context_uses_default_sr(self):
        # `context and "sample_rate" in context` — None context must not crash
        data = np.full(3000, 0.5, dtype=np.float32)
        out = self._stage().process(
            data, {"auto_threshold": True, "threshold_db": -60.0}, None
        )
        # noise floor 0.5 → auto threshold ≈ -0.02dB → 0.5 gated
        assert np.all(out == 0)

    def test_context_sample_rate_used(self):
        # sr=8000 → noise len 400; len 2000 > 400 → auto applies
        data = np.full(2000, 0.5, dtype=np.float32)
        out = self._stage().process(
            data,
            {"auto_threshold": True, "threshold_db": -60.0},
            {"sample_rate": 8000},
        )
        assert np.all(out == 0)
        # with default 44100 the segment check would fail (2000 < 2205)

    def test_noise_segment_boundary(self):
        # len == noise_sample_len exactly → `>` (not `>=`) skips auto
        data = np.full(2205, 0.5, dtype=np.float32)
        out = self._stage().process(
            data, {"auto_threshold": True, "threshold_db": -60.0}
        )
        np.testing.assert_array_equal(out, data)  # manual -60dB → all pass

    def test_auto_threshold_exact_gating(self):
        # rms=0.5 → auto_db = 20*log10(0.5)+6 ≈ -0.0206 → lin ≈ 0.9976
        data = np.concatenate(
            [
                np.full(2206, 0.5, dtype=np.float32),  # noise region
                np.array([0.8, 0.98, 1.05], dtype=np.float32),
            ]
        )
        out = self._stage().process(
            data, {"auto_threshold": True, "threshold_db": -60.0}
        )
        assert out[-3] == pytest.approx(0.0)   # 0.8 < 0.9976 gated
        # 0.98: gated by real (lin 0.9976), passes under 21* mutant (lin 0.9637)
        assert out[-2] == pytest.approx(0.0)
        assert out[-1] == pytest.approx(1.05)  # 1.05 passes
        assert out[0] == pytest.approx(0.0)

    def test_rms_below_one_still_raises(self):
        # `>0` vs `>1`: rms 0.5 ∈ (0,1] must compute auto threshold
        data = np.concatenate(
            [np.full(2206, 0.5, dtype=np.float32), np.array([0.9], dtype=np.float32)]
        )
        out = self._stage().process(
            data, {"auto_threshold": True, "threshold_db": -60.0}
        )
        assert out[-1] == pytest.approx(0.0)  # 0.9 < 0.9976 → gated
