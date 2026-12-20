"""Mutation-targeted tests for OnsetDetectionStage (librosa boundary mocked)."""

import numpy as np
import pytest

import src.core.stages.onset_detection_stage as mod
from src.core.stages.onset_detection_stage import OnsetDetectionStage

MOD = "src.core.stages.onset_detection_stage"


@pytest.fixture
def stage():
    return OnsetDetectionStage()


class TestStageMetadata:
    def test_identity(self, stage):
        assert stage.name == "onset_detection"
        assert stage.description == "Detects onsets/transients in an audio file"
        assert stage.input_type == "file_path"
        assert stage.output_type == "onset_times"

    def test_default_params_exact(self, stage):
        p = stage.default_params
        assert p["sr"] == 44100
        assert p["hop_length"] == 256
        assert p["n_fft"] == 2048
        assert p["snap_to_zero_crossing"] is True
        d = p["detection_params"]
        assert d["units"] == "samples"
        assert d["backtrack"] is True
        assert d["energy"] is None
        assert d["fmin"] == 20.0
        assert d["fmax"] == 20000.0
        assert d["aggregate"] is np.mean
        assert d["delta"] == 0.07
        assert d["wait"] == 5
        assert d["pre_max"] == 5
        assert d["post_max"] == 5
        assert d["pre_avg"] == 10
        assert d["post_avg"] == 10


class TestSnapToZeroCrossing:
    def test_picks_sample_closer_to_zero(self, stage):
        # single step crossing 2048|2049: |1.0| > |-0.1| → picks 2049
        y = np.ones(4096)
        y[2049:] = -0.1
        assert stage._snap_to_zero_crossing(y, 2048) == 2049

    def test_picks_left_sample_when_closer(self, stage):
        # single step crossing 2048|2049: |0.05| < |-0.8| → picks 2048
        y = np.ones(4096)
        y[2048] = 0.05
        y[2049:] = -0.8
        assert stage._snap_to_zero_crossing(y, 2050) == 2048

    def test_window_clamped_to_start(self, stage):
        y = np.ones(3000)
        y[5] = -1.0  # sign change at boundary region
        got = stage._snap_to_zero_crossing(y, 0)
        assert 0 <= got < len(y)

    def test_window_clamped_to_end(self, stage):
        y = np.ones(3000)
        y[-1] = -1.0
        got = stage._snap_to_zero_crossing(y, 2999)
        assert 0 <= got < len(y)

    def test_no_crossing_returns_min_abs(self, stage):
        y = np.ones(4096) * 5.0  # no sign changes anywhere
        y[2100] = 0.01           # min abs inside the window
        y[100] = 0.001           # min abs OUTSIDE the window (must not win)
        assert stage._snap_to_zero_crossing(y, 2048) == 2100

    def test_closest_crossing_wins(self, stage):
        # two step crossings: 2000|2001 and 3000|3001 → nearest to 2005 is 2001
        y = np.ones(4096)
        y[2001:3001] = -1.0
        got = stage._snap_to_zero_crossing(y, 2005)
        assert got == 2001

    def test_returns_int(self, stage):
        y = np.ones(256)
        y[10] = -1.0
        assert isinstance(stage._snap_to_zero_crossing(y, 5), int)


class TestProcess:
    def _mock_librosa(self, mocker, onsets=None):
        oenv = np.array([0.1, 0.9, 0.2])
        strength = mocker.patch.object(
            mod.librosa.onset, "onset_strength", return_value=oenv
        )
        detect = mocker.patch.object(
            mod.librosa.onset,
            "onset_detect",
            return_value=np.array(onsets if onsets is not None else [100, 500]),
        )
        return strength, detect

    def test_ndarray_input_full_chain(self, stage, mocker):
        y = np.zeros(44100)
        strength, detect = self._mock_librosa(mocker)
        mocker.patch.object(stage, "_snap_to_zero_crossing", side_effect=lambda _y, s: s)
        out = stage.process(y)
        strength.assert_called_once()
        skw = strength.call_args.kwargs
        assert skw["sr"] == 44100 and skw["hop_length"] == 256
        assert skw["n_fft"] == 2048
        # default strength keys forwarded
        assert skw["fmin"] == 20.0 and skw["fmax"] == 20000.0
        assert skw["aggregate"] is np.mean
        dkw = detect.call_args.kwargs
        assert dkw["units"] == "samples"
        assert dkw["backtrack"] is True
        assert dkw["delta"] == 0.07 and dkw["wait"] == 5
        assert dkw["pre_max"] == 5 and dkw["post_max"] == 5
        assert dkw["pre_avg"] == 10 and dkw["post_avg"] == 10
        # strength keys must NOT leak into onset_detect
        for k in ("fmin", "fmax", "n_mels", "aggregate"):
            assert k not in dkw
        assert out == pytest.approx([100 / 44100, 500 / 44100])
        assert all(isinstance(t, float) for t in out)

    def test_param_overrides_merge(self, stage, mocker):
        _, detect = self._mock_librosa(mocker)
        mocker.patch.object(stage, "_snap_to_zero_crossing", side_effect=lambda _y, s: s)
        y = np.zeros(1000)
        stage.process(
            y, {"sr": 22050, "detection_params": {"delta": 0.5, "fmin": 100.0}}
        )
        kw = detect.call_args.kwargs
        assert kw["delta"] == 0.5       # overridden
        assert kw["sr"] == 22050        # top-level override
        assert kw["backtrack"] is True  # default preserved

    def test_strength_override_forwarded(self, stage, mocker):
        strength, _ = self._mock_librosa(mocker)
        mocker.patch.object(stage, "_snap_to_zero_crossing", side_effect=lambda _y, s: s)
        stage.process(np.zeros(1000), {"detection_params": {"n_mels": 64}})
        assert strength.call_args.kwargs["n_mels"] == 64

    def test_caller_params_not_mutated(self, stage, mocker):
        self._mock_librosa(mocker)
        mocker.patch.object(stage, "_snap_to_zero_crossing", side_effect=lambda _y, s: s)
        params = {"detection_params": {"delta": 0.9}, "sr": 8000}
        stage.process(np.zeros(1000), params)
        assert params == {"detection_params": {"delta": 0.9}, "sr": 8000}

    def test_units_frames_converted(self, stage, mocker):
        self._mock_librosa(mocker, onsets=[10])
        mocker.patch.object(stage, "_snap_to_zero_crossing", side_effect=lambda _y, s: s)
        fts = mocker.patch.object(
            mod.librosa, "frames_to_samples", return_value=np.array([2560])
        )
        out = stage.process(
            np.zeros(1000), {"detection_params": {"units": "frames"}}
        )
        fts.assert_called_once()
        assert fts.call_args.kwargs["hop_length"] == 256
        assert out == pytest.approx([2560 / 44100])

    def test_units_time_scaled_by_sr(self, stage, mocker):
        self._mock_librosa(mocker, onsets=[0.5])
        mocker.patch.object(stage, "_snap_to_zero_crossing", side_effect=lambda _y, s: s)
        fts = mocker.patch.object(mod.librosa, "frames_to_samples")
        out = stage.process(
            np.zeros(1000), {"detection_params": {"units": "time"}}
        )
        fts.assert_not_called()
        assert out == pytest.approx([0.5])

    def test_no_snap_when_disabled(self, stage, mocker):
        self._mock_librosa(mocker, onsets=[4410])
        snap = mocker.patch.object(stage, "_snap_to_zero_crossing")
        out = stage.process(
            np.zeros(44100), {"snap_to_zero_crossing": False}
        )
        snap.assert_not_called()
        assert out == pytest.approx([0.1])

    def test_snap_called_per_onset(self, stage, mocker):
        self._mock_librosa(mocker, onsets=[1, 2, 3])
        snap = mocker.patch.object(
            stage, "_snap_to_zero_crossing", side_effect=lambda _y, s: s + 1
        )
        out = stage.process(np.zeros(1000))
        assert snap.call_count == 3
        assert out == pytest.approx([2 / 44100, 3 / 44100, 4 / 44100])

    def test_stereo_input_to_mono(self, stage, mocker):
        self._mock_librosa(mocker)
        mocker.patch.object(stage, "_snap_to_zero_crossing", side_effect=lambda _y, s: s)
        y = np.zeros((2, 1000))
        mono = mocker.patch.object(
            mod.librosa, "to_mono", return_value=np.zeros(1000)
        )
        stage.process(y)
        mono.assert_called_once_with(y)

    def test_mono_input_no_to_mono(self, stage, mocker):
        self._mock_librosa(mocker)
        mocker.patch.object(stage, "_snap_to_zero_crossing", side_effect=lambda _y, s: s)
        mono = mocker.patch.object(mod.librosa, "to_mono")
        stage.process(np.zeros(1000))
        mono.assert_not_called()

    def test_file_path_loads_with_sr(self, stage, mocker, tmp_path):
        wav = tmp_path / "a.wav"
        wav.write_bytes(b"RIFF")
        self._mock_librosa(mocker)
        mocker.patch.object(stage, "_snap_to_zero_crossing", side_effect=lambda _y, s: s)
        load = mocker.patch.object(
            mod.librosa, "load", return_value=(np.zeros(1000), 44100)
        )
        stage.process(str(wav), {"sr": 22050})
        load.assert_called_once_with(str(wav), sr=22050, mono=True)

    def test_bad_type_raises_typeerror(self, stage):
        with pytest.raises(TypeError, match="Unsupported data type"):
            stage.process(12345)

    def test_file_not_found_reraises(self, stage, mocker, caplog):
        import logging

        mocker.patch.object(
            mod.librosa, "load", side_effect=FileNotFoundError("gone")
        )
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            FileNotFoundError
        ):
            stage.process("missing.wav")
        assert "Audio file not found: missing.wav" in caplog.text

    def test_oserror_wrapped(self, stage, mocker):
        mocker.patch.object(
            mod.librosa, "load", side_effect=OSError("corrupt")
        )
        with pytest.raises(RuntimeError, match="Onset detection failed: corrupt"):
            stage.process("bad.wav")

    def test_parameter_error_wrapped(self, stage, mocker):
        import librosa

        self._mock_librosa(mocker)
        mocker.patch.object(stage, "_snap_to_zero_crossing", side_effect=lambda _y, s: s)
        mocker.patch.object(
            mod.librosa.onset,
            "onset_detect",
            side_effect=librosa.ParameterError("bad param"),
        )
        with pytest.raises(RuntimeError, match="Onset detection failed"):
            stage.process(np.zeros(1000))


class TestSnapBoundaries:
    def test_window_size_exact_1024(self, stage):
        # crossing at idx+1024 is OUTSIDE real window; window=1025 would see it
        y = np.ones(4096)
        y[3072:] = -1.0  # crossing pair (3071, 3072), 3072 == idx+1024
        # real: no crossing in [1024,3072) → min-abs → all ones → index 1024
        got = stage._snap_to_zero_crossing(y, 2048)
        assert got == 1024

    def test_start_clamps_to_zero(self, stage):
        # idx<1024 → start=0; crossing at pair (0,1) visible to real only
        y = np.ones(4096)
        y[0] = 0.5
        y[1:] = -0.9
        got = stage._snap_to_zero_crossing(y, 0)
        # real sees crossing at seg i=0: |0.5|<|-0.9| → picks 0
        # max(1,…) mutant: window starts at 1 → no crossing → min-abs → 1
        assert got == 0

    def test_end_clamps_to_len(self, stage):
        # crossing beyond end: real truncates → falls to min-abs
        y = np.ones(4096)
        y[2000:] = -1.0  # crossing at (1999,2000); window end=min(4096,100+1024)=1124
        got = stage._snap_to_zero_crossing(y, 100)
        # real: crossing 1999|2000 outside [0,1124) → min abs → index 0
        assert got == 0

    def test_exactly_one_crossing(self, stage):
        # `>0` vs `>1`: a single crossing must take the crossing branch
        y = np.ones(4096)
        y[2049:] = -0.5
        got = stage._snap_to_zero_crossing(y, 2048)
        assert got == 2049

    def test_side_pick_compares_next_not_prev(self, stage):
        # seg[i-1]=0.01, seg[i]=0.05, seg[i+1]=-0.8
        # real: |i|<|i+1| → picks i=2048
        # mutant (i-1): |0.05|<|0.01| false → picks i+1=2049
        y = np.full(4096, 0.01)
        y[2048] = 0.05
        y[2049:] = -0.8
        assert stage._snap_to_zero_crossing(y, 2048) == 2048

    def test_argmin_uses_subtraction(self, stage):
        # crossings 2001 and 2101; idx 2080 closer to 2101
        # `+` mutant argmins c+idx → picks leftmost (2001)
        y = np.ones(4096)
        y[2001:2101] = -1.0
        assert stage._snap_to_zero_crossing(y, 2080) == 2101


class TestExactErrorsAndLogs:
    def test_typeerror_exact_message(self, stage):
        with pytest.raises(TypeError) as ei:
            stage.process(12345)
        assert str(ei.value) == (
            "Unsupported data type for onset detection: <class 'int'>"
        )

    def test_file_not_found_exact_log(self, stage, mocker, caplog):
        import logging

        mocker.patch.object(
            mod.librosa, "load", side_effect=FileNotFoundError("gone")
        )
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            FileNotFoundError
        ):
            stage.process("missing.wav")
        assert any(
            r.getMessage() == "Audio file not found: missing.wav"
            for r in caplog.records
        )

    def test_oserror_exact_message_and_log(self, stage, mocker, caplog):
        import logging

        mocker.patch.object(
            mod.librosa, "load", side_effect=OSError("corrupt")
        )
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            RuntimeError
        ) as ei:
            stage.process("bad.wav")
        assert str(ei.value) == "Onset detection failed: corrupt"
        assert any(
            r.getMessage() == "Error detecting onsets: corrupt"
            for r in caplog.records
        )
