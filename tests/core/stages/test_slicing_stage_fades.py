from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

from src.core.stages.slicing_stage import SlicingStage


@pytest.mark.parametrize("length", [0, 1, 2, 100, 1000])
def test_circular_crossfade_preserves_constant_level(length: int) -> None:
    """Complementary overlap must not introduce a periodic attenuation notch."""
    y = np.full(length, 0.5)
    result = SlicingStage()._apply_loop_crossfade(y, 1000, 10)
    np.testing.assert_allclose(result, 0.5)
    np.testing.assert_array_equal(y, np.full(length, 0.5))
    expected_length = length - min(10, length // 2) if length >= 4 else length
    assert len(result) == expected_length


@pytest.mark.parametrize("crossfade_ms", [0, -10, 0.5, 1])
def test_circular_crossfade_disabled_or_subsample(crossfade_ms: float) -> None:
    """Unusable overlap lengths leave the audio unchanged."""
    y = np.linspace(-0.8, 0.8, 100)
    result = SlicingStage()._apply_loop_crossfade(y, 1000, crossfade_ms)
    np.testing.assert_array_equal(result, y)
    assert result is not y


def test_circular_crossfade_stereo_and_long_overlap() -> None:
    """Long overlaps are bounded and use identical gains for both channels."""
    y = np.column_stack([np.full(100, 0.5), np.full(100, -0.25)])
    result = SlicingStage()._apply_loop_crossfade(y, 1000, 1000)
    assert result.shape == (50, 2)
    np.testing.assert_allclose(result[:, 0], 0.5)
    np.testing.assert_allclose(result[:, 1], -0.25)


def test_circular_crossfade_reduces_join_jump() -> None:
    """The wrap should continue the head after the overlapped transition."""
    y = np.linspace(-0.8, 0.8, 1000)
    result = SlicingStage()._apply_loop_crossfade(y, 1000, 20)
    assert abs(result[-1] - result[0]) < 0.01
    assert len(result) == 980


def test_loop_export_uses_overlap_and_rendered_duration(tmp_path) -> None:
    """Loop export uses overlap while retaining the original source bounds."""
    stage = SlicingStage()
    context = {
        "db_session": MagicMock(),
        "recording_id": 1,
        "project_id": 1,
        "output_sample_dir": str(tmp_path),
    }
    with patch.object(
        stage, "_load_audio_file", return_value=(np.full(1000, 0.5), 1000)
    ):
        samples = stage.process(
            "input.wav",
            {
                "slice_points": [{"start": 0, "end": 1, "type": "loop"}],
                "normalize": False,
                "loop_crossfade_ms": 20,
            },
            context,
        )
    audio, sr = sf.read(samples[0]["file_path"])
    np.testing.assert_allclose(audio, 0.5)
    assert len(audio) == 980
    assert samples[0]["duration"] == len(audio) / sr
    assert samples[0]["end_time"] == 1.0
    sample = context["db_session"].add.call_args.args[0]
    assert sample.duration == samples[0]["duration"]


def _loop_context(tmp_path):
    context = {
        "db_session": MagicMock(),
        "recording_id": 1,
        "project_id": 1,
        "output_sample_dir": str(tmp_path),
    }
    context["db_session"].get.return_value = MagicMock()
    return context


def test_nudge_loop_seam_finds_phase_aligned_bounds() -> None:
    """A sine at a non-integer period: nudging repairs the wraparound."""
    sr = 44100
    t = np.arange(sr) / sr
    y = 0.5 * np.sin(2 * np.pi * 437.3 * t).astype(np.float32)
    evaluator = __import__("src.core.loop_evaluator", fromlist=["x"]).LoopEvaluator()
    start, end = 1234, 43000
    before = evaluator._score_zero_crossings(y, start, end, sr)
    new_s, new_e = SlicingStage._nudge_loop_seam(y, start, end, 10.0, sr)
    after = evaluator._score_zero_crossings(y, new_s, new_e, sr)
    assert after >= before
    assert abs(new_s - start) <= int(0.010 * sr)
    assert abs(new_e - end) <= int(0.010 * sr)


def test_nudge_loop_seam_zero_radius_is_noop() -> None:
    y = np.zeros(1000)
    assert SlicingStage._nudge_loop_seam(y, 10, 900, 0.0, 44100) == (10, 900)


def test_loop_export_writes_smpl_chunk(tmp_path) -> None:
    """Loop slices carry an embedded smpl chunk matching the rendered file."""
    import struct

    stage = SlicingStage()
    sr = 44100
    y = 0.5 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32)
    input_path = tmp_path / "input.wav"
    sf.write(str(input_path), y, sr)
    context = _loop_context(tmp_path)
    with patch.object(stage, "_load_audio_file", return_value=(y, sr)):
        samples = stage.process(
            str(input_path),
            {
                "slice_points": [{"start": 0.0, "end": 1.0, "type": "loop"}],
                "normalize": False,
            },
            context,
        )
    data = open(samples[0]["file_path"], "rb").read()
    idx = data.find(b"smpl")
    assert idx != -1
    (size,) = struct.unpack("<I", data[idx + 4 : idx + 8])
    assert size == 60
    # First (and only) sample loop: start=0, end=frames-1
    (n_loops,) = struct.unpack("<I", data[idx + 8 + 28 : idx + 8 + 32])
    assert n_loops == 1
    loop_start, loop_end = struct.unpack(
        "<II", data[idx + 8 + 36 + 8 : idx + 8 + 36 + 16]
    )
    audio, _ = sf.read(samples[0]["file_path"])
    assert loop_start == 0
    assert loop_end == len(audio) - 1


def test_loop_export_records_loop_points_in_metadata(tmp_path) -> None:
    """SampleModel.metadata_json carries file-relative loop_start/loop_end."""
    import json

    stage = SlicingStage()
    sr = 44100
    y = 0.5 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32)
    context = _loop_context(tmp_path)
    with patch.object(stage, "_load_audio_file", return_value=(y, sr)):
        samples = stage.process(
            "input.wav",
            {
                "slice_points": [{"start": 0.0, "end": 1.0, "type": "loop"}],
                "normalize": False,
            },
            context,
        )
    assert samples
    sample = context["db_session"].add.call_args.args[0]
    meta = json.loads(sample.metadata_json)
    assert meta["loop_start"] == 0
    assert meta["loop_end"] == int(samples[0]["duration"] * sr) - 1


def test_smpl_chunk_skipped_for_one_shot_and_when_disabled(tmp_path) -> None:
    stage = SlicingStage()
    sr = 44100
    y = 0.5 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32)
    context = _loop_context(tmp_path)
    with patch.object(stage, "_load_audio_file", return_value=(y, sr)):
        one_shot = stage.process(
            "in.wav",
            {
                "slice_points": [{"start": 0.0, "end": 0.5, "type": "one_shot"}],
                "normalize": False,
            },
            context,
        )
        disabled = stage.process(
            "in.wav",
            {
                "slice_points": [{"start": 0.0, "end": 0.5, "type": "loop"}],
                "normalize": False,
                "write_smpl_metadata": False,
            },
            context,
        )
    for result in (one_shot, disabled):
        assert result
        assert b"smpl" not in open(result[0]["file_path"], "rb").read()


def test_loop_export_with_tail_preserves_decay_past_loop_end(tmp_path) -> None:
    """An imbricate tail: file extends past loop_end with the natural decay."""
    import json
    import struct

    stage = SlicingStage()
    sr = 44100
    t = np.arange(sr) / sr
    y = (0.5 * np.sin(2 * np.pi * 440 * t) * np.exp(-t)).astype(np.float32)
    context = _loop_context(tmp_path)
    with patch.object(stage, "_load_audio_file", return_value=(y, sr)):
        samples = stage.process(
            "in.wav",
            {
                "slice_points": [
                    {
                        "start": 0.0,
                        "end": 0.5,
                        "tail_end_time": 0.9,
                        "type": "loop",
                    }
                ],
                "normalize": False,
                "loop_crossfade_ms": 10,
                "seam_search_ms": 0.0,
            },
            context,
        )
    audio, _ = sf.read(samples[0]["file_path"])
    # Post-end source audio is available, so the loop region keeps its exact
    # 0.5s length plus the 0.4s tail.
    assert len(audio) == int(0.5 * sr) + int(0.4 * sr)

    sample = context["db_session"].add.call_args.args[0]
    meta = json.loads(sample.metadata_json)
    assert meta["loop_start"] == 0
    assert meta["loop_end"] == int(0.5 * sr) - 1
    assert meta["musical_end_time"] == pytest.approx(0.5, abs=0.001)
    assert meta["tail_seconds"] == pytest.approx(0.4, abs=0.001)

    data = open(samples[0]["file_path"], "rb").read()
    idx = data.find(b"smpl")
    assert idx != -1
    loop_end = struct.unpack("<I", data[idx + 8 + 36 + 12 : idx + 8 + 36 + 16])[0]
    assert loop_end == meta["loop_end"]


def test_one_shot_with_tail_extends_file(tmp_path) -> None:
    stage = SlicingStage()
    sr = 44100
    y = 0.5 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32)
    context = _loop_context(tmp_path)
    with patch.object(stage, "_load_audio_file", return_value=(y, sr)):
        samples = stage.process(
            "in.wav",
            {
                "slice_points": [
                    {
                        "start": 0.0,
                        "end": 0.5,
                        "tail_end_time": 0.8,
                        "type": "one_shot",
                    }
                ],
                "normalize": False,
            },
            context,
        )
    audio, _ = sf.read(samples[0]["file_path"])
    assert len(audio) == int(0.8 * sr)


def test_snap_start_to_silence_backs_off_onset() -> None:
    """A start placed on an attack should snap back into the noise floor."""
    sr = 44100
    y = np.full(sr, 0.001, dtype=np.float32)  # quiet noise floor
    onset = int(0.5 * sr)
    t = np.arange(sr - onset) / sr
    y[onset:] += 0.8 * np.sin(2 * np.pi * 440 * t)  # loud attack
    snapped = SlicingStage._snap_start_to_silence(y, onset, sr, 10.0)
    assert onset - int(0.010 * sr) <= snapped < onset


def test_snap_start_to_silence_disabled_and_bounded() -> None:
    sr = 44100
    y = np.ones(1000, dtype=np.float32)
    assert SlicingStage._snap_start_to_silence(y, 500, sr, 0.0) == 500
    assert SlicingStage._snap_start_to_silence(y, 5, sr, 10.0) >= 0


def test_one_shot_slice_start_snaps_before_onset(tmp_path) -> None:
    """Auto-detected slices snap their start back into pre-onset silence."""
    import librosa

    stage = SlicingStage()
    sr = 44100
    y = np.full(sr, 0.001, dtype=np.float32)
    onset = int(0.5 * sr)
    t = np.arange(sr - onset) / sr
    y[onset:] += 0.8 * np.sin(2 * np.pi * 440 * t)
    context = _loop_context(tmp_path)
    with (
        patch.object(stage, "_load_audio_file", return_value=(y, sr)),
        patch.object(librosa.onset, "onset_strength", return_value=np.ones(64)),
        patch.object(librosa.onset, "onset_detect", return_value=np.array([22])),
        patch.object(librosa, "frames_to_time", return_value=np.array([0.5, 1.0])),
    ):
        samples = stage.process("in.wav", {"normalize": False}, context)
    # Slice 0 is the prepended lead-in (0.0 → 0.5); slice 1 starts on the
    # detected onset and gets snapped back into the noise floor.
    assert samples[1]["start_time"] < 0.5
    assert samples[1]["start_time"] >= 0.5 - 0.010


def test_explicit_slice_bounds_not_snapped(tmp_path) -> None:
    """User-specified slice points keep their exact start boundary."""
    stage = SlicingStage()
    sr = 44100
    y = np.full(sr, 0.001, dtype=np.float32)
    onset = int(0.5 * sr)
    t = np.arange(sr - onset) / sr
    y[onset:] += 0.8 * np.sin(2 * np.pi * 440 * t)
    context = _loop_context(tmp_path)
    with patch.object(stage, "_load_audio_file", return_value=(y, sr)):
        samples = stage.process(
            "in.wav",
            {
                "slice_points": [{"start": 0.5, "end": 0.9, "type": "one_shot"}],
                "normalize": False,
            },
            context,
        )
    assert samples[0]["start_time"] == pytest.approx(0.5)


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
        "file_path": "test_audio.wav",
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
        "normalize": False,  # Disable normalization for easier checking
    }

    # Process
    samples = stage.process(str(input_path), params, context)

    assert len(samples) >= 1, "Should create at least one sample"

    # Check the saved file
    output_path = samples[0]["file_path"]
    y_slice, _ = sf.read(output_path)

    # Check fade in: first samples should be increasing
    assert (
        y_slice[0] < 0.1
    ), f"First sample should be close to zero due to fade in. Value: {y_slice[0]}"
    assert y_slice[10] > y_slice[0], "Samples should increase during fade in"

    # Check fade out: last samples should be decreasing
    assert (
        y_slice[-1] < 0.1
    ), f"Last sample should be close to zero due to fade out. Value: {y_slice[-1]}"
    assert y_slice[-11] > y_slice[-1], "Samples should decrease during fade out"


def test_source_backed_crossfade_pre_start_preserves_length_and_downbeat() -> None:
    """Pre-start pull keeps exact loop length, sample 0 intact, and smooth wraparound."""
    stage = SlicingStage()
    sr = 1000
    y = np.linspace(-0.8, 0.8, 2000)
    start, end = 500, 1500
    out, ov = stage._apply_source_backed_crossfade(y, start, end, sr, 20.0)
    assert ov == 20
    assert len(out) == end - start
    # Beat-1 downbeat at sample 0 is preserved untouched.
    assert out[0] == pytest.approx(y[start])
    # Continuity at internal splice (L - ov - 1 -> L - ov) and wraparound (L - 1 -> 0).
    assert abs(out[-ov] - out[-ov - 1]) < 0.01
    assert abs(out[-1] - out[0]) < 0.01
    # Constant level stays flat.
    flat = np.full(2000, 0.5)
    flat_out, _ = stage._apply_source_backed_crossfade(flat, start, end, sr, 20.0)
    np.testing.assert_allclose(flat_out, 0.5)


def test_source_backed_crossfade_post_end_and_internal_fallback() -> None:
    """Post-end fallback preserves exact length; full-file slice falls back internally."""
    stage = SlicingStage()
    sr = 1000
    y = np.linspace(-0.8, 0.8, 1200)
    post_out, post_ov = stage._apply_source_backed_crossfade(y, 0, 1000, sr, 20.0)
    assert post_ov == 20
    assert len(post_out) == 1000
    assert abs(post_out[-1] - post_out[0]) < 0.01
    assert abs(post_out[post_ov] - post_out[post_ov - 1]) < 0.01

    full_out, full_ov = stage._apply_source_backed_crossfade(y, 0, len(y), sr, 20.0)
    assert full_ov == 20
    assert len(full_out) == len(y) - 20


def test_source_backed_crossfade_stereo_preserves_shape() -> None:
    """Stereo source-backed crossfade keeps exact (L, 2) shape and levels."""
    stage = SlicingStage()
    y = np.column_stack([np.full(2000, 0.5), np.full(2000, -0.25)])
    out, ov = stage._apply_source_backed_crossfade(y, 500, 1500, 1000, 20.0)
    assert ov == 20
    assert out.shape == (1000, 2)
    np.testing.assert_allclose(out[:, 0], 0.5)
    np.testing.assert_allclose(out[:, 1], -0.25)


def test_nudge_loop_seam_preserve_length_vs_independent() -> None:
    """Rigid shift preserves exact length; preserve_length=False allows independent bounds."""
    sr = 44100
    t = np.arange(sr) / sr
    y = 0.5 * np.sin(2 * np.pi * 437.3 * t).astype(np.float32)
    evaluator = __import__("src.core.loop_evaluator", fromlist=["x"]).LoopEvaluator()
    start, end = 1234, 43000
    before = evaluator._score_zero_crossings(y, start, end, sr)
    rigid_s, rigid_e = SlicingStage._nudge_loop_seam(
        y, start, end, 10.0, sr, preserve_length=True
    )
    assert rigid_e - rigid_s == end - start
    assert evaluator._score_zero_crossings(y, rigid_s, rigid_e, sr) >= before

    ind_s, ind_e = SlicingStage._nudge_loop_seam(
        y, start, end, 10.0, sr, preserve_length=False
    )
    assert abs(ind_s - start) <= int(0.010 * sr)
    assert abs(ind_e - end) <= int(0.010 * sr)
    assert evaluator._score_zero_crossings(y, ind_s, ind_e, sr) >= before
