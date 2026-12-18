from unittest.mock import MagicMock

import numpy as np
import soundfile as sf

from src.core.stages.slicing_stage import SlicingStage


def test_slicing_stage_applies_fades(tmp_path):
    """
    Test that SlicingStage applies fades to audio slices.
    """
    stage = SlicingStage()

    # Mock context
    context = {
        "db_session": MagicMock(),
        "recording_id": 1,
        "project_id": 1,
        "output_sample_dir": str(tmp_path / "test_output"),
        "file_path": "test_audio.wav"
    }

    # Mock recording
    mock_recording = MagicMock()
    context["db_session"].get.return_value = mock_recording

    # Real audio file (constant 1.0) on disk
    sr = 44100
    y = np.ones(sr * 2, dtype=np.float32)
    input_path = tmp_path / "input.wav"
    sf.write(str(input_path), y, sr)
    context["file_path"] = str(input_path)

    params = {
        "slice_points": [{"start": 0.0, "end": 1.0}],
        "apply_fades": True,
        "fade_in_ms": 100,
        "fade_out_ms": 100,
        "normalize": False # Disable normalization for easier checking
    }

    # Process
    samples = stage.process(str(input_path), params, context)

    assert len(samples) >= 1, "Should create at least one sample"

    # Check the saved file
    output_path = samples[0]["file_path"]
    y_slice, _ = sf.read(output_path)

    # Check fade in: first samples should be increasing
    assert y_slice[0] < 0.1, f"First sample should be close to zero due to fade in. Value: {y_slice[0]}"
    assert y_slice[10] > y_slice[0], "Samples should increase during fade in"

    # Check fade out: last samples should be decreasing
    assert y_slice[-1] < 0.1, f"Last sample should be close to zero due to fade out. Value: {y_slice[-1]}"
    assert y_slice[-11] > y_slice[-1], "Samples should decrease during fade out"
