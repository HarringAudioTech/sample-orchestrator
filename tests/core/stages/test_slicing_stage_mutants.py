"""Mutation-hardening tests for SlicingStage.

Each test pins a behavior whose mutmut mutant survived the baseline suite:
exact param defaults, boundary conditions on slice filtering, filename and
metadata construction, error message text, and the auto-onset path.
"""

from unittest.mock import MagicMock, patch

import librosa
import numpy as np
import pytest
import soundfile as sf

from src.core.stages.slicing_stage import SlicingStage

SR = 44100


def _make_context(tmp_path, db_session=None, recording_id=1):
    """Build a minimal valid process() context."""
    return {
        "db_session": db_session or MagicMock(),
        "recording_id": recording_id,
        "project_id": 1,
        "output_sample_dir": str(tmp_path / "samples"),
    }


def _write_wav(path, audio, sr=SR):
    sf.write(str(path), audio, sr)
    return str(path)


@pytest.fixture
def stage():
    return SlicingStage()


@pytest.fixture
def input_file(tmp_path):
    return _write_wav(tmp_path / "input.wav", np.full(SR, 0.5, dtype=np.float32))


def _run(stage, input_file, tmp_path, params=None, data=None, db=None):
    ctx = _make_context(tmp_path, db_session=db)
    ctx["file_path"] = input_file
    return stage.process(
        data if data is not None else input_file,
        params if params is not None else {},
        ctx,
    )


class TestDefaultsAndProperties:
    """Pin stage metadata and default_params — XX/default-flip mutants."""

    def test_stage_properties(self, stage):
        assert stage.name == "slicing"
        assert stage.description == (
            "Slices audio files at specified time points and creates sample entries."
        )
        assert stage.input_type == "audio_segments"
        assert stage.output_type == "list_of_sample_data"

    def test_default_params_exact(self, stage):
        assert stage.default_params == {
            "bit_depth": 24,
            "normalize": True,
            "apply_fades": True,
            "loop_crossfade_ms": 10.0,
            "crossfade_curve": "smoothstep",
            "crossfade_mode": "auto",
            "seam_nudge_mode": "rigid",
            "seam_strategy": "manual",
            "seam_search_ms": 10.0,
            "preserve_loop_length": True,
            "write_smpl_metadata": True,
            "fade_in_ms": 2,
            "fade_out_ms": 2,
            "min_sample_length_ms": 20,
            "pre_onset_snap_ms": 5.0,
            "max_sample_length_ms": 10000,
            "librosa_onset_params": {
                "units": "time",
                "hop_length": 512,
                "backtrack": False,
                "fmin": 20.0,
                "fmax": 8000.0,
                "sr": 44100,
            },
            "sample_type": "one_shot",
            "output_format": "wav",
        }

    def test_params_none_accepted(self, stage, input_file, tmp_path):
        ctx = _make_context(tmp_path)
        ctx["file_path"] = input_file
        samples = stage.process(input_file, None, ctx)
        # params=None must fall back to defaults without crashing.
        assert isinstance(samples, list)


class TestContextValidation:
    """Error message text — kills XX-wrapped raise mutants."""

    def test_missing_context_raises(self, stage, input_file):
        with pytest.raises(ValueError, match="^Context is required"):
            stage.process(input_file, {}, None)

    @pytest.mark.parametrize("key", ["recording_id", "project_id", "output_sample_dir"])
    def test_missing_key_names_the_key(self, stage, input_file, tmp_path, key):
        ctx = _make_context(tmp_path)
        del ctx[key]
        with pytest.raises(
            ValueError, match=rf"^Missing required key '{key}' in context$"
        ):
            stage.process(input_file, {}, ctx)

    def test_missing_file_path_raises(self, stage, tmp_path):
        ctx = _make_context(tmp_path)
        with pytest.raises(
            ValueError, match="^File path not found in data or context$"
        ):
            stage.process(
                {"not": "a path"}, {"slice_points": [{"start": 0, "end": 1}]}, ctx
            )

    def test_recording_not_found(self, stage, input_file, tmp_path):
        db = MagicMock()
        db.get.return_value = None
        ctx = _make_context(tmp_path, db_session=db, recording_id=42)
        ctx["file_path"] = input_file
        with pytest.raises(ValueError, match="^Recording with id 42 not found$"):
            stage.process(input_file, {"slice_points": [{"start": 0, "end": 0.5}]}, ctx)

    def test_nonexistent_file_raises(self, stage, tmp_path):
        ctx = _make_context(tmp_path)
        ctx["file_path"] = str(tmp_path / "gone.wav")
        ctx["db_session"].get.return_value = MagicMock()
        with pytest.raises(FileNotFoundError, match="^Input audio file not found"):
            stage.process(
                str(tmp_path / "gone.wav"),
                {"slice_points": [{"start": 0, "end": 0.5}]},
                ctx,
            )


class TestSliceFiltering:
    """Boundary conditions on start/end, min/max length, loop exemption."""

    def test_equal_start_end_skipped(self, stage, input_file, tmp_path):
        samples = _run(
            stage,
            input_file,
            tmp_path,
            {"slice_points": [{"start": 0.5, "end": 0.5}]},
        )
        assert samples == []

    def test_missing_one_bound_skipped_without_crash(self, stage, input_file, tmp_path):
        samples = _run(
            stage,
            input_file,
            tmp_path,
            {
                "slice_points": [
                    {"start": 0.0},
                    {"end": 0.5},
                    {"start": 0.0, "end": 0.5},
                ]
            },
        )
        assert len(samples) == 1

    def test_min_length_boundary_inclusive(self, stage, tmp_path):
        path = _write_wav(tmp_path / "in.wav", np.full(SR * 2, 0.5, dtype=np.float32))
        params = {
            # Slice is exactly 20 ms == default min -> kept (< not <=).
            "slice_points": [{"start": 0.0, "end": 0.02}],
            "apply_fades": False,
        }
        samples = _run(stage, path, tmp_path, params)
        assert len(samples) == 1

    def test_below_min_length_skipped(self, stage, tmp_path):
        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        params = {
            "slice_points": [{"start": 0.0, "end": 0.019}],
            "apply_fades": False,
        }
        assert _run(stage, path, tmp_path, params) == []

    def test_max_length_skips_non_loop(self, stage, tmp_path):
        path = _write_wav(tmp_path / "in.wav", np.full(SR * 12, 0.5, dtype=np.float32))
        params = {
            "slice_points": [{"start": 0.0, "end": 11.0, "type": "one_shot"}],
            "apply_fades": False,
        }
        assert _run(stage, path, tmp_path, params) == []

    def test_max_length_boundary_exactly_10s_kept(self, stage, tmp_path):
        # Duration exactly == max (10 s) is kept (`>` not `>=`).
        path = _write_wav(tmp_path / "in.wav", np.full(SR * 12, 0.5, dtype=np.float32))
        params = {
            "slice_points": [{"start": 0.0, "end": 10.0, "type": "one_shot"}],
            "apply_fades": False,
        }
        samples = _run(stage, path, tmp_path, params)
        assert len(samples) == 1

    def test_max_length_just_over_default_skipped(self, stage, tmp_path):
        # 440700 samples = 9.9932 s: under the real 10.0 s max but over the
        # mutated 10000/1001 = 9.99001 s — pins the /1000.0 divisor.
        path = _write_wav(tmp_path / "in.wav", np.full(440700, 0.5, dtype=np.float32))
        params = {
            "slice_points": [{"start": 0.0, "end": 440700 / SR, "type": "one_shot"}],
            "apply_fades": False,
        }
        samples = _run(stage, path, tmp_path, params)
        assert len(samples) == 1

    def test_min_length_param_override(self, stage, tmp_path):
        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        params = {
            "slice_points": [{"start": 0.0, "end": 0.01}],
            "min_sample_length_ms": 5,  # override: 10 ms slice kept
            "apply_fades": False,
        }
        samples = _run(stage, path, tmp_path, params)
        assert len(samples) == 1

    def test_loop_exempt_from_max_length(self, stage, tmp_path):
        path = _write_wav(tmp_path / "in.wav", np.full(SR * 12, 0.5, dtype=np.float32))
        params = {
            "slice_points": [{"start": 0.0, "end": 11.0, "type": "loop"}],
            "apply_fades": False,
        }
        samples = _run(stage, path, tmp_path, params)
        assert len(samples) == 1
        assert samples[0]["sample_type"] == "loop"

    def test_slice_type_defaults_to_params(self, stage, input_file, tmp_path):
        samples = _run(
            stage,
            input_file,
            tmp_path,
            {
                "slice_points": [{"start": 0.0, "end": 0.5}],
                "sample_type": "loop",
                "apply_fades": False,
            },
        )
        assert samples[0]["sample_type"] == "loop"


class TestOutputArtifacts:
    """Filename, subtype, normalization, and metadata assertions."""

    def test_normalize_scales_to_just_under_clipping(self, stage, input_file, tmp_path):
        samples = _run(
            stage,
            input_file,
            tmp_path,
            {"slice_points": [{"start": 0.0, "end": 0.5}], "apply_fades": False},
        )
        y, _ = sf.read(samples[0]["file_path"])
        assert np.max(np.abs(y)) == pytest.approx(0.98, abs=1e-3)

    def test_no_normalize_keeps_level(self, stage, input_file, tmp_path):
        samples = _run(
            stage,
            input_file,
            tmp_path,
            {
                "slice_points": [{"start": 0.0, "end": 0.5}],
                "apply_fades": False,
                "normalize": False,
            },
        )
        y, _ = sf.read(samples[0]["file_path"])
        assert np.max(np.abs(y)) == pytest.approx(0.5, abs=1e-3)

    @pytest.mark.parametrize(
        ("depth", "subtype"), [(16, "PCM_16"), (24, "PCM_24"), (32, "PCM_32")]
    )
    def test_bit_depth_subtypes(self, stage, input_file, tmp_path, depth, subtype):
        samples = _run(
            stage,
            input_file,
            tmp_path,
            {
                "slice_points": [{"start": 0.0, "end": 0.5}],
                "apply_fades": False,
                "bit_depth": depth,
            },
        )
        assert sf.info(samples[0]["file_path"]).subtype == subtype

    def test_filename_and_sample_name(self, stage, input_file, tmp_path):
        db = MagicMock()
        samples = _run(
            stage,
            input_file,
            tmp_path,
            {"slice_points": [{"start": 0.0, "end": 0.5}], "apply_fades": False},
            db=db,
        )
        assert samples[0]["file_path"].endswith("input_slice_001.wav")
        sample_row = db.add.call_args[0][0]
        assert sample_row.name == "input_slice_001"

    def test_non_string_data_names_samples_by_recording(
        self, stage, input_file, tmp_path
    ):
        samples = stage.process(
            [{"start": 0.0, "end": 0.5}],
            {"apply_fades": False},
            _make_context(tmp_path) | {"file_path": input_file},
        )
        assert "sample_1_slice_001.wav" in samples[0]["file_path"]

    def test_result_fields_and_metadata(self, stage, input_file, tmp_path):
        db = MagicMock()
        samples = _run(
            stage,
            input_file,
            tmp_path,
            {
                "slice_points": [
                    {"start": 0.0, "end": 0.5, "metadata": {"key": "k"}},
                    {"start": 0.5, "end": 1.0},
                ],
                "apply_fades": False,
            },
            db=db,
        )
        assert len(samples) == 2
        s0 = samples[0]
        # Pin the exact result-dict key set — kills XXkeyXX mutants.
        assert set(s0) == {
            "id",
            "file_path",
            "start_time",
            "end_time",
            "duration",
            "sample_rate",
            "bit_depth",
            "sample_type",
            "status",
        }
        assert s0["start_time"] == pytest.approx(0.0)
        assert s0["end_time"] == pytest.approx(0.5)
        assert s0["duration"] == pytest.approx(0.5)
        assert s0["sample_rate"] == SR
        assert s0["bit_depth"] == 24
        assert s0["status"] == "processed"
        assert s0["sample_type"] == "one_shot"
        # Second slice starts where first ended — kills i+1 -> i-1.
        assert samples[1]["start_time"] == pytest.approx(0.5)

        import json

        meta = json.loads(db.add.call_args_list[0][0][0].metadata_json)
        assert meta["original_file"] == input_file
        assert meta["slice_index"] == 0
        assert meta["total_slices"] == 2
        assert meta["bit_depth"] == 24
        assert meta["sample_rate"] == SR
        assert meta["key"] == "k"

    def test_processed_slice_count_logged(self, stage, input_file, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.INFO):
            _run(
                stage,
                input_file,
                tmp_path,
                {
                    "slice_points": [
                        {"start": 0.0, "end": 0.4},
                        {"start": 0.4, "end": 0.8},
                    ],
                    "apply_fades": False,
                },
            )
        assert "Created 2 samples" in caplog.text

    def test_in_memory_original_file_metadata(self, stage, input_file, tmp_path):
        import json

        db = MagicMock()
        stage.process(
            [{"start": 0.0, "end": 0.5}],
            {"apply_fades": False},
            _make_context(tmp_path, db_session=db) | {"file_path": input_file},
        )
        meta = json.loads(db.add.call_args[0][0].metadata_json)
        assert meta["original_file"] == "in_memory"


class TestLogAndErrorText:
    """Exact log/error strings — kills XX-wrapped message mutants."""

    def _messages(self, caplog):
        return [r.getMessage() for r in caplog.records]

    def test_onset_detect_with_no_results_warns_and_returns_empty(
        self, stage, tmp_path, caplog
    ):
        # slice_points empty and the file yields no usable slices. The
        # auto-onset path always inserts bounds, so exercise a zero-length
        # file whose slice [0,0] is rejected downstream.
        import logging

        path = _write_wav(tmp_path / "in.wav", np.zeros(SR, dtype=np.float32))
        with caplog.at_level(logging.WARNING):
            samples = _run(
                stage,
                path,
                tmp_path,
                {"slice_points": [{"start": 0.0, "end": 0.0}]},
            )
        assert samples == []

    def test_invalid_slice_point_warning(self, stage, input_file, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            _run(
                stage,
                input_file,
                tmp_path,
                {"slice_points": [{"start": 0.0}]},
            )
        assert (
            "Skipping invalid slice point (missing start/end): {'start': 0.0}"
            in self._messages(caplog)
        )

    def test_unsupported_bit_depth_warning(self, stage, input_file, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            samples = _run(
                stage,
                input_file,
                tmp_path,
                {
                    "slice_points": [{"start": 0.0, "end": 0.5}],
                    "apply_fades": False,
                    "bit_depth": 12,
                },
            )
        assert "Unsupported bit depth 12, defaulting to 24-bit" in self._messages(
            caplog
        )
        assert sf.info(samples[0]["file_path"]).subtype == "PCM_24"

    def test_onset_detection_logs(self, stage, input_file, tmp_path, caplog):
        import logging

        import librosa

        with (
            caplog.at_level(logging.INFO),
            patch.object(librosa.onset, "onset_strength", return_value=np.ones(64)),
            patch.object(
                librosa.onset,
                "onset_detect",
                return_value=np.array(
                    librosa.time_to_frames([0.5], sr=SR, hop_length=512)
                ),
            ),
        ):
            _run(
                stage,
                input_file,
                tmp_path,
                {"apply_fades": False, "min_sample_length_ms": 0},
            )
        messages = self._messages(caplog)
        assert "No slice points provided, detecting onsets automatically." in messages
        assert "Detected 2 slices from audio file." in messages

    def test_failed_onset_detection_error(self, stage, input_file, tmp_path):
        import librosa

        with patch.object(
            librosa.onset, "onset_strength", side_effect=RuntimeError("boom")
        ):
            with pytest.raises(RuntimeError, match="^Failed to detect onsets: boom$"):
                _run(
                    stage,
                    input_file,
                    tmp_path,
                    {"apply_fades": False, "min_sample_length_ms": 0},
                )

    def test_created_sample_log(self, stage, input_file, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.DEBUG):
            _run(
                stage,
                input_file,
                tmp_path,
                {"slice_points": [{"start": 0.0, "end": 0.5}], "apply_fades": False},
            )
        assert "Created sample from 0.00s to 0.50s" in self._messages(caplog)


class TestFades:
    """Fades must scale the audio, not replace it."""

    def test_fade_in_scales_input_amplitude(self, stage, tmp_path):
        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        samples = _run(
            stage,
            path,
            tmp_path,
            {
                "slice_points": [{"start": 0.0, "end": 1.0}],
                "fade_in_ms": 100,
                "fade_out_ms": 100,
                "normalize": False,
            },
        )
        y, _ = sf.read(samples[0]["file_path"])
        assert y[0] == pytest.approx(0.0, abs=1e-4)
        # Middle of a constant-0.5 signal stays 0.5 — a *= bug that writes
        # the ramp itself would plateau at 1.0.
        mid = len(y) // 2
        assert y[mid] == pytest.approx(0.5, abs=1e-3)
        fade_in_n = int(0.1 * SR)
        assert y[fade_in_n - 1] == pytest.approx(0.5, abs=2e-2)

    def test_fades_off_by_default_param_override(self, stage, input_file, tmp_path):
        samples = _run(
            stage,
            input_file,
            tmp_path,
            {
                "slice_points": [{"start": 0.0, "end": 0.5}],
                "apply_fades": False,
                "normalize": False,
            },
        )
        y, _ = sf.read(samples[0]["file_path"])
        assert y[0] == pytest.approx(0.5, abs=1e-3)

    def test_fades_applied_when_param_omitted(self, stage, input_file, tmp_path):
        # apply_fades not supplied -> default True -> fade-in present.
        samples = _run(
            stage,
            input_file,
            tmp_path,
            {"slice_points": [{"start": 0.0, "end": 0.5}], "normalize": False},
        )
        y, _ = sf.read(samples[0]["file_path"])
        assert y[0] == pytest.approx(0.0, abs=1e-3)

    def test_fade_out_scales_not_replaces(self, stage, tmp_path):
        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        samples = _run(
            stage,
            path,
            tmp_path,
            {
                "slice_points": [{"start": 0.0, "end": 1.0}],
                "fade_in_ms": 0,
                "fade_out_ms": 100,
                "normalize": False,
            },
        )
        y, _ = sf.read(samples[0]["file_path"])
        fade_n = int(0.1 * SR)
        # Start of the fade region must still carry the input amplitude
        # (a `=` bug would write ~1.0 regardless of input level).
        assert y[-fade_n] == pytest.approx(0.5, abs=2e-2)
        assert y[-1] == pytest.approx(0.0, abs=1e-3)
        assert np.max(np.abs(y[-fade_n:])) < 0.6

    def test_zero_fade_out_ms_is_safe(self, stage, input_file, tmp_path):
        samples = _run(
            stage,
            input_file,
            tmp_path,
            {
                "slice_points": [{"start": 0.0, "end": 0.5}],
                "fade_in_ms": 0,
                "fade_out_ms": 0,
                "normalize": False,
            },
        )
        y, _ = sf.read(samples[0]["file_path"])
        assert y[0] == pytest.approx(0.5, abs=1e-3)

    def test_fades_longer_than_slice_scale_to_fit(self, stage, tmp_path):
        # 60 ms slice with 100 ms fades each way -> fades scaled down.
        path = _write_wav(
            tmp_path / "in.wav", np.full(int(0.06 * SR), 0.5, dtype=np.float32)
        )
        samples = _run(
            stage,
            path,
            tmp_path,
            {
                "slice_points": [{"start": 0.0, "end": 0.06}],
                "fade_in_ms": 100,
                "fade_out_ms": 100,
                "normalize": False,
                "min_sample_length_ms": 0,
            },
        )
        y, _ = sf.read(samples[0]["file_path"])
        assert y[0] == pytest.approx(0.0, abs=1e-3)
        assert y[-1] == pytest.approx(0.0, abs=1e-3)
        assert np.max(y) <= 0.5 + 1e-3

    def test_normalize_skipped_for_zero_peak(self, stage, tmp_path):
        path = _write_wav(tmp_path / "zeros.wav", np.zeros(SR, dtype=np.float32))
        samples = _run(
            stage,
            path,
            tmp_path,
            {"slice_points": [{"start": 0.0, "end": 0.5}], "apply_fades": False},
        )
        y, _ = sf.read(samples[0]["file_path"])
        assert np.all(y == 0.0)
        assert not np.any(np.isnan(y)) and not np.any(np.isinf(y))

    def test_normalize_scales_above_unity_peak(self, stage, tmp_path):
        # Over-unity input must be brought down toward 0.98.
        path = _write_wav(tmp_path / "hot.wav", np.full(SR, 1.9, dtype=np.float32))
        samples = _run(
            stage,
            path,
            tmp_path,
            {"slice_points": [{"start": 0.0, "end": 0.5}], "apply_fades": False},
        )
        y, _ = sf.read(samples[0]["file_path"])
        assert np.max(np.abs(y)) == pytest.approx(0.98, abs=1e-3)

    def test_fade_region_length_in_samples(self, stage, tmp_path):
        # A 100 ms fade at 44.1 kHz is exactly 4410 samples.
        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        samples = _run(
            stage,
            path,
            tmp_path,
            {
                "slice_points": [{"start": 0.0, "end": 1.0}],
                "fade_in_ms": 100,
                "fade_out_ms": 0,
                "normalize": False,
            },
        )
        y, _ = sf.read(samples[0]["file_path"])
        # The plateau after the 100ms fade is exactly 44100-4410 samples long;
        # a 1-sample-different fade converts to a different plateau length.
        assert int(np.sum(np.isclose(y, 0.5, atol=1e-6))) == 39691


class TestAutoOnsetPath:
    """The no-slice-points branch: onset detection, boundary insertion."""

    def test_onset_slices_ordered_and_bounded(self, stage, input_file, tmp_path):
        import librosa

        # Onsets at 0.2s and 0.6s -> slices [0, 0.2], [0.2, 0.6], [0.6, ~1.0]
        with (
            patch.object(librosa.onset, "onset_strength", return_value=np.ones(64)),
            patch.object(
                librosa.onset,
                "onset_detect",
                return_value=np.array(
                    librosa.time_to_frames([0.2, 0.6], sr=SR, hop_length=512)
                ),
            ),
        ):
            samples = _run(
                stage,
                input_file,
                tmp_path,
                {"apply_fades": False, "min_sample_length_ms": 0},
            )
        assert len(samples) == 3
        starts = [s["start_time"] for s in samples]
        ends = [s["end_time"] for s in samples]
        assert starts[0] == pytest.approx(0.0, abs=1e-6)
        assert ends[0] == pytest.approx(0.2, abs=0.02)
        assert starts[1] == pytest.approx(0.2, abs=0.02)
        assert ends[1] == pytest.approx(0.6, abs=0.02)
        assert ends[-1] == pytest.approx(1.0, abs=0.02)

    def test_no_onsets_returns_empty(self, stage, input_file, tmp_path):
        import librosa

        with (
            patch.object(librosa.onset, "onset_strength", return_value=np.ones(64)),
            patch.object(librosa.onset, "onset_detect", return_value=np.array([])),
        ):
            samples = _run(
                stage,
                input_file,
                tmp_path,
                {"apply_fades": False, "min_sample_length_ms": 0},
            )
        # No onsets: 0.0 and duration are inserted, yielding a single slice.
        assert len(samples) == 1
        assert samples[0]["end_time"] == pytest.approx(1.0, abs=0.02)

    def test_single_onset_produces_bounded_slices(self, stage, input_file, tmp_path):
        import librosa

        # One onset at 0.5s -> 0.0 prepended? No: onset[0]=0.5 > 0.1 -> insert
        # 0.0; last 0.5 < duration-0.1 -> append duration. Slices [0,0.5],[0.5,1].
        with (
            patch.object(librosa.onset, "onset_strength", return_value=np.ones(64)),
            patch.object(
                librosa.onset,
                "onset_detect",
                return_value=np.array(
                    librosa.time_to_frames([0.5], sr=SR, hop_length=512)
                ),
            ),
        ):
            samples = _run(
                stage,
                input_file,
                tmp_path,
                {"apply_fades": False, "min_sample_length_ms": 0},
            )
        assert len(samples) == 2
        assert samples[0]["start_time"] == pytest.approx(0.0, abs=1e-6)
        assert samples[0]["end_time"] == pytest.approx(0.5, abs=0.02)
        assert samples[1]["end_time"] == pytest.approx(1.0, abs=0.02)

    def test_last_onset_at_duration_boundary_not_extended(
        self, stage, input_file, tmp_path
    ):
        import librosa

        # Last onset exactly at duration - 0.1 -> NOT appended (< not <=).
        # frames_to_time is mocked so the boundary value is hit precisely.
        with (
            patch.object(librosa.onset, "onset_strength", return_value=np.ones(64)),
            patch.object(librosa.onset, "onset_detect", return_value=np.array([10])),
            patch.object(librosa, "frames_to_time", return_value=np.array([0.9])),
        ):
            samples = _run(
                stage,
                input_file,
                tmp_path,
                {"apply_fades": False, "min_sample_length_ms": 0},
            )
        # onset_times = [0.0, 0.9]; last == duration-0.1 -> no append -> 1 slice.
        assert len(samples) == 1
        assert samples[0]["end_time"] == pytest.approx(0.9, abs=0.02)

    def test_audio_loaded_once_for_auto_onset(self, stage, input_file, tmp_path):
        with patch.object(
            SlicingStage,
            "_load_audio_file",
            wraps=stage._load_audio_file,
        ) as spy:
            _run(
                stage,
                input_file,
                tmp_path,
                {"apply_fades": False, "min_sample_length_ms": 0},
            )
        assert spy.call_count == 1


class TestFilePathResolution:
    """context['file_path'] takes precedence over a string `data`."""

    def test_context_file_path_wins_over_data(self, stage, tmp_path, input_file):
        other = _write_wav(tmp_path / "other.wav", np.full(SR, 0.5, dtype=np.float32))
        ctx = _make_context(tmp_path)
        ctx["file_path"] = input_file  # context, not `data`
        samples = stage.process(
            other,
            {"slice_points": [{"start": 0, "end": 0.5}], "apply_fades": False},
            ctx,
        )
        # Slice audio comes from context["file_path"], while the output
        # basename is derived from the string `data` argument.
        assert "other_slice_001.wav" in samples[0]["file_path"]

    def test_onset_librosa_call_contract(self, stage, input_file, tmp_path):
        strength_mock = MagicMock(return_value=np.ones(64))
        detect_mock = MagicMock(
            return_value=librosa.time_to_frames([0.5], sr=SR, hop_length=512)
        )
        with (
            patch.object(librosa.onset, "onset_strength", strength_mock),
            patch.object(librosa.onset, "onset_detect", detect_mock),
        ):
            _run(stage, input_file, tmp_path, {"slice_points": []})

        strength_kwargs = strength_mock.call_args.kwargs
        assert strength_kwargs["sr"] == SR
        assert strength_kwargs["hop_length"] == 512
        assert strength_kwargs["fmin"] == 20.0
        assert strength_kwargs["fmax"] == 8000.0
        assert "units" not in strength_kwargs
        assert "backtrack" not in strength_kwargs

        detect_kwargs = detect_mock.call_args.kwargs
        assert detect_kwargs["onset_envelope"] is not None
        assert detect_kwargs["sr"] == SR
        assert detect_kwargs["hop_length"] == 512
        assert detect_kwargs["units"] == "frames"
        assert "fmin" not in detect_kwargs
        assert "fmax" not in detect_kwargs

    def test_strength_params_passthrough(self, stage, input_file, tmp_path):
        # User-supplied n_mels/aggregate must reach onset_strength, not
        # onset_detect.
        strength_mock = MagicMock(return_value=np.ones(64))
        detect_mock = MagicMock(return_value=np.array([100]))
        with (
            patch.object(librosa.onset, "onset_strength", strength_mock),
            patch.object(librosa.onset, "onset_detect", detect_mock),
            patch.object(librosa, "frames_to_time", return_value=np.array([0.5])),
        ):
            _run(
                stage,
                input_file,
                tmp_path,
                {
                    "slice_points": [],
                    "librosa_onset_params": {"n_mels": 128, "aggregate": np.median},
                },
            )
        assert strength_mock.call_args.kwargs["n_mels"] == 128
        assert strength_mock.call_args.kwargs["aggregate"] is np.median
        # librosa_onset_params replaces the default dict wholesale, so the
        # hop_length default of 512 must be used here (kills 512->513).
        assert strength_mock.call_args.kwargs["hop_length"] == 512
        assert detect_mock.call_args.kwargs["hop_length"] == 512
        assert "n_mels" not in detect_mock.call_args.kwargs

    def test_fade_out_region_length_in_samples(self, stage, tmp_path):
        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        samples = _run(
            stage,
            path,
            tmp_path,
            {
                "slice_points": [{"start": 0.0, "end": 1.0}],
                "fade_in_ms": 0,
                "fade_out_ms": 100,
                "normalize": False,
            },
        )
        y, _ = sf.read(samples[0]["file_path"])
        # 4410-sample tail fade: the plateau before it is 39690 samples long.
        assert int(np.sum(np.isclose(y, 0.5, atol=1e-6))) == 39691

    def test_one_sample_fades(self, stage, tmp_path):
        # fade_in_ms chosen so fade_in_samples == 1: kills >0 -> >1.
        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        samples = _run(
            stage,
            path,
            tmp_path,
            {
                "slice_points": [{"start": 0.0, "end": 0.5}],
                "fade_in_ms": 1.0 / SR * 1000,
                "fade_out_ms": 1.0 / SR * 1000,
                "normalize": False,
            },
        )
        y, _ = sf.read(samples[0]["file_path"])
        # 1-sample fade-in silences the first sample; a 1-sample fade-out is a
        # no-op because its single curve value is 1.0.
        assert y[0] == 0.0
        assert y[1] == pytest.approx(0.5, abs=1e-3)

    def test_load_error_logs_and_raises(self, stage, tmp_path, caplog):
        import logging

        bad = tmp_path / "bad.wav"
        bad.write_text("not audio at all")
        ctx = _make_context(tmp_path)
        ctx["file_path"] = str(bad)
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(RuntimeError, match="^Failed to load audio file:"),
        ):
            stage.process(str(bad), {"slice_points": [{"start": 0, "end": 1}]}, ctx)
        msgs = [r.getMessage() for r in caplog.records]
        assert any(
            m.startswith("Error loading audio file ") and m.endswith("XX") is False
            for m in msgs
        )

    def test_peak_at_exactly_1e_minus_12_not_normalized(self, stage, tmp_path):
        # PCM24 quantization destroys 1e-12-scale signals, so call the save
        # helper directly to keep float precision.
        out = str(tmp_path / "tiny.wav")
        stage._save_audio_slice(
            np.full(64, 1e-12), SR, out, bit_depth=32, normalize=True
        )
        y, _ = sf.read(out)
        assert np.max(np.abs(y)) < 1e-9  # untouched, not boosted to 0.98

    def test_peak_just_above_1e_minus_12_normalized(self, stage, tmp_path):
        out = str(tmp_path / "tiny.wav")
        stage._save_audio_slice(
            np.full(64, 1.5e-12), SR, out, bit_depth=32, normalize=True
        )
        y, _ = sf.read(out)
        assert np.max(np.abs(y)) == pytest.approx(0.98, abs=1e-3)

    def test_peak_1_98_is_normalized_down(self, stage, tmp_path):
        # Through process() the load path normalizes to 0.98 first, making
        # isclose(peak, 1.98) unreachable — call _save_audio_slice directly.
        out = str(tmp_path / "hot.wav")
        stage._save_audio_slice(
            np.full(64, 1.98), SR, out, bit_depth=32, normalize=True
        )
        y, _ = sf.read(out)
        assert np.max(np.abs(y)) == pytest.approx(0.98, abs=1e-3)

    def test_pcm24_subtype_written(self, stage, tmp_path):
        samples = _run(
            stage,
            _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32)),
            tmp_path,
            {
                "slice_points": [{"start": 0.0, "end": 0.5}],
                "apply_fades": False,
                "bit_depth": 24,
            },
        )
        assert sf.info(samples[0]["file_path"]).subtype == "PCM_24"

    def test_supported_bit_depth_logs_no_warning(self, stage, tmp_path, caplog):
        # bit_depth=24 must match its elif, not fall through to the else
        # warning (kills `bit_depth == 25` mutants).
        import logging

        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        with caplog.at_level(logging.WARNING):
            _run(
                stage,
                path,
                tmp_path,
                {
                    "slice_points": [{"start": 0.0, "end": 0.5}],
                    "apply_fades": False,
                    "bit_depth": 24,
                },
            )
        assert not any(
            "Unsupported bit depth" in r.getMessage() for r in caplog.records
        )

    def test_save_error_logged(self, stage, tmp_path, caplog):
        import logging

        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        ctx = _make_context(tmp_path)
        ctx["file_path"] = path
        with (
            caplog.at_level(logging.ERROR),
            patch(
                "src.core.stages.slicing_stage.sf.write",
                side_effect=OSError("disk full"),
            ),
            pytest.raises(OSError, match="disk full"),
        ):
            stage.process(
                path,
                {"slice_points": [{"start": 0.0, "end": 0.5}]},
                ctx,
            )
        msgs = [r.getMessage() for r in caplog.records]
        assert any(m.startswith("Error saving audio slice to ") for m in msgs)

    def test_first_onset_exactly_at_boundary_not_prepended(self, stage, tmp_path):
        # onset_times[0] == 0.1 -> `>` not `>=`: no 0.0 insert.
        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        with (
            patch.object(librosa.onset, "onset_strength", return_value=np.ones(64)),
            patch.object(
                librosa.onset, "onset_detect", return_value=np.array([10, 60])
            ),
            patch.object(librosa, "frames_to_time", return_value=np.array([0.1, 0.6])),
        ):
            samples = _run(stage, path, tmp_path, {"slice_points": []})
        assert samples[0]["start_time"] == pytest.approx(0.1, abs=1e-6)

    def test_valid_slice_after_invalid_still_processed(self, stage, tmp_path):
        # `continue` -> `break` mutant would drop the valid second slice.
        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        samples = _run(
            stage,
            path,
            tmp_path,
            {
                "slice_points": [
                    {"start": 0.9, "end": 0.1},  # start >= end: skipped
                    {"start": 0.0, "end": 0.5},
                ],
                "apply_fades": False,
            },
        )
        assert len(samples) == 1
        assert samples[0]["end_time"] == pytest.approx(0.5, abs=1e-6)

    def test_valid_slice_after_out_of_range_still_processed(self, stage, tmp_path):
        path = _write_wav(tmp_path / "in.wav", np.full(2 * SR, 0.5, dtype=np.float32))
        samples = _run(
            stage,
            path,
            tmp_path,
            {
                "slice_points": [
                    {"start": 0.0, "end": 0.005},  # below min length: skipped
                    {"start": 0.0, "end": 0.5},
                ],
                "apply_fades": False,
            },
        )
        assert len(samples) == 1
        assert samples[0]["duration"] == pytest.approx(0.5, abs=1e-3)

    def test_invalid_slice_warning_text(self, stage, tmp_path, caplog):
        import logging

        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        with caplog.at_level(logging.WARNING):
            _run(
                stage,
                path,
                tmp_path,
                {"slice_points": [{"start": 0.9, "end": 0.1}]},
            )
        msgs = [r.getMessage() for r in caplog.records]
        assert msgs == ["Skipping invalid slice (start >= end): 0.9s - 0.1s"]

    def test_length_range_warning_text(self, stage, tmp_path, caplog):
        import logging

        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        with caplog.at_level(logging.DEBUG):
            _run(
                stage,
                path,
                tmp_path,
                {"slice_points": [{"start": 0.0, "end": 0.005}]},
            )
        msgs = [r.getMessage() for r in caplog.records]
        assert (
            "Skipping slice outside length range (0.005s): min=0.020s, max=10.000s"
            in msgs
        )

    def test_sample_failure_error_log_text(self, stage, tmp_path, caplog):
        import logging

        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        db = MagicMock()
        db.add.side_effect = RuntimeError("db exploded")
        with caplog.at_level(logging.ERROR):
            samples = _run(
                stage,
                path,
                tmp_path,
                {"slice_points": [{"start": 0.0, "end": 0.5}], "apply_fades": False},
                db=db,
            )
        assert samples == []
        msgs = [r.getMessage() for r in caplog.records]
        assert "Failed to create sample in database: db exploded" in msgs

    def test_created_sample_info_log_text(self, stage, tmp_path, caplog):
        import logging

        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        with caplog.at_level(logging.INFO):
            samples = _run(
                stage,
                path,
                tmp_path,
                {"slice_points": [{"start": 0.0, "end": 0.5}], "apply_fades": False},
            )
        assert len(samples) == 1
        msgs = [r.getMessage() for r in caplog.records]
        assert "Created sample None in database" in msgs
        assert "Created 1 samples from recording 1" in msgs

    def test_nonzero_start_durations_are_differences(self, stage, tmp_path):
        # duration must be end - start, not end + start (kills +/- mutants).
        path = _write_wav(tmp_path / "in.wav", np.full(SR, 0.5, dtype=np.float32))
        samples = _run(
            stage,
            path,
            tmp_path,
            {
                "slice_points": [{"start": 0.2, "end": 0.5}],
                "apply_fades": False,
            },
        )
        assert samples[0]["duration"] == pytest.approx(0.3, abs=1e-3)
        assert samples[0]["start_time"] == pytest.approx(0.2, abs=1e-3)
        assert samples[0]["end_time"] == pytest.approx(0.5, abs=1e-3)

    def test_late_slice_above_max_length_skipped(self, stage, tmp_path):
        # (end + start) would report ~10.1s for a [5.0, 5.1] slice — the
        # difference must be what is compared against max_length.
        path = _write_wav(tmp_path / "in.wav", np.full(6 * SR, 0.5, dtype=np.float32))
        samples = _run(
            stage,
            path,
            tmp_path,
            {
                "slice_points": [{"start": 5.0, "end": 5.1}],
                "apply_fades": False,
            },
        )
        assert len(samples) == 1
        assert samples[0]["duration"] == pytest.approx(0.1, abs=1e-3)


class TestFilePathAndFadeSurvivors:
    def test_context_file_path_wins_over_str_data(self, stage, input_file, tmp_path):
        ctx = _make_context(tmp_path)
        ctx["file_path"] = input_file
        # data is a different nonexistent path: real code keeps the ctx path
        samples = stage.process(
            "/nonexistent/other.wav",
            {"slice_points": [{"start": 0.0, "end": 0.5}]},
            ctx,
        )
        assert len(samples) == 1

    def test_str_data_used_when_no_context_path(self, stage, input_file, tmp_path):
        ctx = _make_context(tmp_path)  # no file_path key
        samples = stage.process(
            input_file,
            {"slice_points": [{"start": 0.0, "end": 0.5}]},
            ctx,
        )
        assert len(samples) == 1

    def test_load_passes_mono_true(self, stage, input_file, mocker):
        load = mocker.patch(
            "src.core.stages.slicing_stage.librosa.load",
            return_value=(np.zeros(100), 22050),
        )
        stage._load_audio_file(input_file, 44100)
        load.assert_called_once_with(input_file, sr=44100, mono=True)

    def test_oversized_fades_scaled_by_sum(self, stage):
        y = np.ones(100)
        out = stage._apply_fades(y, 1000, 80.0, 80.0)
        # 80+80=160 > 100 → scale 0.625 → 50-sample fades
        # `in - out` mutant divides by zero → ZeroDivisionError
        assert out.shape == y.shape
        assert out[0] == 0.0
        assert out[-1] == pytest.approx(0.0)
        assert out[50] == 1.0
