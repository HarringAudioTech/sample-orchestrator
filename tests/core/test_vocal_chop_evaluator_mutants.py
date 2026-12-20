"""Mutation-hardening tests for src/core/vocal_chop_evaluator.py.

librosa/soundfile boundaries are mocked where exact arithmetic, window
bounds, or error-path strings matter; real tiny WAVs exercise the full
evaluate() path end-to-end.
"""

from unittest.mock import patch

import numpy as np
import pytest
import soundfile

import src.core.vocal_chop_evaluator as vce
from src.core.vocal_chop_evaluator import (
    AnalyzedVocalStab,
    VocalChopEvaluationResult,
    VocalChopEvaluator,
    VocalChopIdealCharacteristics,
)

MOD = "src.core.vocal_chop_evaluator"
SR = 44100


def _ev(**kw):
    return VocalChopEvaluator(VocalChopIdealCharacteristics(**kw))


def _wav(tmp_path, y, sr=SR, name="t.wav"):
    p = tmp_path / name
    soundfile.write(str(p), np.asarray(y, dtype=np.float32), sr, format="WAV",
                    subtype="PCM_16")
    return str(p)


def _mock_load(y, sr=SR):
    """Patch librosa.load to return 1-D audio and the given sr."""
    return patch(f"{MOD}.librosa.load", return_value=(np.asarray(y), sr))


class TestClickPops:
    def test_too_short_returns_false(self):
        ev = _ev()
        assert ev._detect_clicks_pops(np.zeros(2), SR) is False
        assert ev._detect_clicks_pops(np.zeros(3), SR) in (True, False)

    def test_spike_above_threshold_detected(self):
        ev = _ev()
        y = np.zeros(200)
        y[100] = 0.0
        y[101] = 1.0   # discontinuity
        y[102] = 0.0
        assert ev._detect_clicks_pops(y, SR) is True

    def test_smooth_ramp_not_detected(self):
        ev = _ev()
        y = np.linspace(0, 0.5, 200)  # smooth, d2 ≈ 0
        assert ev._detect_clicks_pops(y, SR) is False

    def test_threshold_boundary(self):
        # impulse 0.04 → d2 spike 0.08 < 0.1 → not detected; `>` boundary
        ev = _ev()
        y = np.zeros(50)
        y[10] = 0.04
        assert ev._detect_clicks_pops(y, SR) is False

    def test_uniform_step_rejected_by_outlier_check(self):
        # A single big discontinuity where ALL neighbors are equally big
        # (local_mean*5 not exceeded) → not a click
        ev = _ev()
        # d2 nonzero only at the step — local mean small → spike detected.
        # Instead verify a ramp of equal d2 spikes is rejected:
        ramp = np.tile(np.array([0.0, 0.05, 0.0]), 40)
        # every d2 spike equal → max not > 5*mean → False
        assert ev._detect_clicks_pops(ramp, SR) is False


class TestEvaluateLoadPaths:
    def test_soundfile_error_issue(self):
        ev = _ev()
        with patch(
            f"{MOD}.soundfile.SoundFile",
            side_effect=soundfile.LibsndfileError(1, "fmt bad"),
        ):
            r = ev.evaluate("x.wav")
        assert r.issues[0].startswith(
            "Error loading audio file with soundfile:"
        )
        assert "fmt bad" in r.issues[0]
        assert r.sample_rate == 0
        assert r.channels == 0

    def test_oserror_issue(self):
        ev = _ev()
        with patch(
            f"{MOD}.soundfile.SoundFile", side_effect=OSError("gone")
        ):
            r = ev.evaluate("x.wav")
        assert r.issues == [
            "Unexpected error loading audio file info: gone"
        ]

    def test_missing_file_soundfile_error(self):
        # real path: nonexistent file → LibsndfileError branch
        ev = _ev()
        r = ev.evaluate("/nonexistent/nope.wav")
        assert len(r.issues) == 1
        assert r.issues[0].startswith(
            "Error loading audio file with soundfile:"
        )

    def test_librosa_error_issue(self, tmp_path):
        path = _wav(tmp_path, np.zeros(1000))
        ev = _ev()
        with patch(
            f"{MOD}.librosa.load", side_effect=RuntimeError("lb boom")
        ):
            r = ev.evaluate(path)
        assert r.issues == ["Error loading audio data with librosa: lb boom"]
        assert r.sample_rate == SR  # soundfile info was already captured

    def test_sr_mismatch_early_return(self, tmp_path):
        path = _wav(tmp_path, np.zeros(1000))
        ev = _ev()
        with patch(
            f"{MOD}.librosa.load", return_value=(np.zeros(1000), 8000)
        ):
            r = ev.evaluate(path)
        assert r.issues == [
            "Sample rate mismatch: soundfile (44100Hz), librosa (8000Hz)."
        ]

    def test_metadata_fields(self, tmp_path):
        path = _wav(tmp_path, np.zeros(44100))  # exactly 1s
        ev = _ev()
        with _mock_load(np.zeros(44100)), patch(
            f"{MOD}.librosa.onset.onset_detect", return_value=np.array([])
        ), patch(f"{MOD}.librosa.beat.beat_track",
                 return_value=(np.array([0.0]), None)), patch(
            f"{MOD}.librosa.feature.chroma_stft",
            return_value=np.ones((12, 4)),
        ), patch(f"{MOD}.librosa.midi_to_note", return_value="C"):
            r = ev.evaluate(path)
        assert r.sample_rate == SR
        assert r.channels == 1
        assert r.duration_ms == pytest.approx(1000.0)

    def test_stereo_to_mono(self, tmp_path):
        path = _wav(tmp_path, np.zeros(1000))
        stereo = np.stack([np.zeros(1000), np.zeros(1000)])
        ev = _ev()
        with patch(f"{MOD}.librosa.load", return_value=(stereo, SR)), patch(
            f"{MOD}.librosa.to_mono", return_value=np.zeros(1000)
        ) as tm, patch(
            f"{MOD}.librosa.onset.onset_detect", return_value=np.array([])
        ), patch(f"{MOD}.librosa.beat.beat_track",
                 return_value=(np.array([0.0]), None)), patch(
            f"{MOD}.librosa.feature.chroma_stft",
            return_value=np.ones((12, 4)),
        ), patch(f"{MOD}.librosa.midi_to_note", return_value="C"):
            ev.evaluate(path)
        tm.assert_called_once()
        assert np.array_equal(tm.call_args.args[0], stereo)


class TestOnsetStabs:
    def _eval_with_onsets(self, tmp_path, onsets, audio_len=44100):
        path = _wav(tmp_path, np.zeros(audio_len))
        ev = _ev()
        with _mock_load(np.zeros(audio_len)), patch(
            f"{MOD}.librosa.onset.onset_detect",
            return_value=np.asarray(onsets),
        ), patch(f"{MOD}.librosa.beat.beat_track",
                 return_value=(np.array([0.0]), None)), patch(
            f"{MOD}.librosa.feature.chroma_stft",
            return_value=np.ones((12, 4)),
        ), patch(f"{MOD}.librosa.midi_to_note", return_value="C"):
            return ev.evaluate(path)

    def test_stab_boundaries(self, tmp_path):
        r = self._eval_with_onsets(tmp_path, [0, 11025, 22050])
        assert len(r.stabs) == 3
        # each stab ends at the next onset; last ends at audio duration
        assert [(s.start_sample, s.end_sample) for s in r.stabs] == [
            (0, 11025), (11025, 22050), (22050, 44100),
        ]
        for s in r.stabs:
            assert s.issues[0] == (
                "Stab detected by onset analysis, not from cues."
            )

    @pytest.mark.parametrize("count", [2, 4, 8, 16, 32, 64])
    def test_power_of_2_counts(self, tmp_path, count):
        onsets = np.linspace(0, 40000, count, dtype=int)
        r = self._eval_with_onsets(tmp_path, onsets)
        assert r.stab_count_is_power_of_2 is True
        assert not any(
            "is not an ideal power of 2" in i for i in r.issues
        )

    def test_non_power_of_2_count(self, tmp_path):
        r = self._eval_with_onsets(tmp_path, [0, 10000, 20000])
        assert r.stab_count_is_power_of_2 is False
        assert (
            "Detected stab count (3) is not an ideal power of 2."
            in r.issues
        )

    def test_no_onsets_issues(self, tmp_path):
        r = self._eval_with_onsets(tmp_path, [])
        assert "No onsets detected for automatic stab creation." in r.issues
        assert (
            "No stabs derived from onset detection. "
            "Further analysis might be limited." in r.issues
        )
        assert (
            "No stabs found (neither from cues nor onset detection)."
            in r.issues
        )

    def test_onset_error_issue(self, tmp_path):
        path = _wav(tmp_path, np.zeros(1000))
        ev = _ev()
        with _mock_load(np.zeros(1000)), patch(
            f"{MOD}.librosa.onset.onset_detect",
            side_effect=ValueError("od bad"),
        ), patch(f"{MOD}.librosa.beat.beat_track",
                 return_value=(np.array([0.0]), None)), patch(
            f"{MOD}.librosa.feature.chroma_stft",
            return_value=np.ones((12, 4)),
        ), patch(f"{MOD}.librosa.midi_to_note", return_value="C"):
            r = ev.evaluate(path)
        assert "Error during onset detection: od bad" in r.issues

    def test_stab_duration_ms(self, tmp_path):
        r = self._eval_with_onsets(tmp_path, [0, 22050])
        assert r.stabs[0].duration_ms == pytest.approx(500.0)
        assert r.stabs[1].duration_ms == pytest.approx(500.0)


class TestZeroCrossingFlags:
    def test_flags_and_issues(self, tmp_path):
        # start at a non-crossing region, end at a crossing
        y = np.ones(44100) * 0.1
        y[11000:11100] = -0.1  # crossing near sample 11050
        path = _wav(tmp_path, y)
        ev = _ev()
        with _mock_load(y), patch(
            f"{MOD}.librosa.onset.onset_detect",
            return_value=np.array([500, 11025, 22050]),
        ), patch(f"{MOD}.librosa.beat.beat_track",
                 return_value=(np.array([0.0]), None)), patch(
            f"{MOD}.librosa.feature.chroma_stft",
            return_value=np.ones((12, 4)),
        ), patch(f"{MOD}.librosa.midi_to_note", return_value="C"):
            r = ev.evaluate(path)
        assert r.stabs[0].has_clean_start_zero_crossing is False
        assert "No clean start zero-crossing detected." in r.stabs[0].issues

    def test_zc_window_bounds(self, tmp_path):
        y = np.zeros(44100)
        path = _wav(tmp_path, y)
        ev = _ev()
        captured = []

        def fake_zc(seg, pad):
            captured.append((len(seg), pad))
            return np.array([False])

        with _mock_load(y), patch(
            f"{MOD}.librosa.onset.onset_detect",
            return_value=np.array([44100 // 2]),
        ), patch(f"{MOD}.librosa.zero_crossings", side_effect=fake_zc), patch(
            f"{MOD}.librosa.beat.beat_track",
            return_value=(np.array([0.0]), None)), patch(
            f"{MOD}.librosa.feature.chroma_stft",
            return_value=np.ones((12, 4)),
        ), patch(f"{MOD}.librosa.midi_to_note", return_value="C"):
            ev.evaluate(path)
        w = int(0.005 * SR)  # 220
        # start window: [22050-110, 22050+110) → 220 samples, pad=False
        assert captured[0] == (w, False)


class TestSilenceMetrics:
    def _eval(self, tmp_path, onsets, audio_len=44100, min_ms=75.0):
        path = _wav(tmp_path, np.zeros(audio_len))
        ev = _ev(min_silence_duration_ms=min_ms)
        with _mock_load(np.zeros(audio_len)), patch(
            f"{MOD}.librosa.onset.onset_detect",
            return_value=np.asarray(onsets),
        ), patch(f"{MOD}.librosa.beat.beat_track",
                 return_value=(np.array([0.0]), None)), patch(
            f"{MOD}.librosa.feature.chroma_stft",
            return_value=np.ones((12, 4)),
        ), patch(f"{MOD}.librosa.midi_to_note", return_value="C"):
            return ev.evaluate(path)

    def test_average_silence(self, tmp_path):
        # stabs are contiguous by construction (end = next onset): gaps are 0
        r = self._eval(tmp_path, [0, 11025, 22050])
        assert r.average_silence_between_stabs_ms == 0.0
        assert (
            "No silence or overlap between stab '1' and '2'." in r.issues
        )

    def test_single_stab_none(self, tmp_path):
        r = self._eval(tmp_path, [0])
        assert r.average_silence_between_stabs_ms is None


class TestTempoKeyEstimation:
    def _eval(self, tmp_path, tempo_ret, chroma=None, note_ret="C"):
        path = _wav(tmp_path, np.zeros(44100))
        ev = _ev()
        with _mock_load(np.zeros(44100)), patch(
            f"{MOD}.librosa.onset.onset_detect", return_value=np.array([])
        ), patch(f"{MOD}.librosa.beat.beat_track",
                 return_value=tempo_ret), patch(
            f"{MOD}.librosa.feature.chroma_stft",
            return_value=chroma if chroma is not None else np.ones((12, 4)),
        ), patch(f"{MOD}.librosa.midi_to_note", return_value=note_ret) as mn:
            r = ev.evaluate(path)
        return r, mn

    def test_tempo_estimated(self, tmp_path):
        r, _ = self._eval(tmp_path, (np.array([137.5]), None))
        assert r.tempo == pytest.approx(137.5)
        assert "Tempo estimated using librosa." in r.issues

    def test_tempo_zero_fails(self, tmp_path):
        r, _ = self._eval(tmp_path, (np.array([0.0]), None))
        assert r.tempo is None
        assert "Tempo estimation failed or returned zero." in r.issues

    def test_tempo_none_fails(self, tmp_path):
        r, _ = self._eval(tmp_path, (None, None))
        assert r.tempo is None
        assert "Tempo estimation failed or returned zero." in r.issues

    def test_tempo_error_issue(self, tmp_path):
        path = _wav(tmp_path, np.zeros(100))
        ev = _ev()
        with _mock_load(np.zeros(100)), patch(
            f"{MOD}.librosa.onset.onset_detect", return_value=np.array([])
        ), patch(f"{MOD}.librosa.beat.beat_track",
                 side_effect=RuntimeError("bt bad")), patch(
            f"{MOD}.librosa.feature.chroma_stft",
            return_value=np.ones((12, 4)),
        ), patch(f"{MOD}.librosa.midi_to_note", return_value="C"):
            r = ev.evaluate(path)
        assert "Error during tempo estimation: bt bad" in r.issues

    def test_key_argmax_and_midi_call(self, tmp_path):
        chroma = np.zeros((12, 4))
        chroma[9] = 5.0  # argmax → idx 9 → midi 69 → 'A'
        r, mn = self._eval(tmp_path, (np.array([120.0]), None), chroma=chroma)
        mn.assert_called_once_with(69, octave=False)
        assert r.key == "C"  # mocked return
        assert "Key estimated using librosa (basic chroma)." in r.issues

    def test_key_error_issue(self, tmp_path):
        path = _wav(tmp_path, np.zeros(100))
        ev = _ev()
        with _mock_load(np.zeros(100)), patch(
            f"{MOD}.librosa.onset.onset_detect", return_value=np.array([])
        ), patch(f"{MOD}.librosa.beat.beat_track",
                 return_value=(np.array([120.0]), None)), patch(
            f"{MOD}.librosa.feature.chroma_stft",
            side_effect=ValueError("ch bad"),
        ):
            r = ev.evaluate(path)
        assert "Error during key estimation: ch bad" in r.issues


class TestRequiredMetadataIssues:
    def _eval(self, tmp_path, tempo_ret=None,
              chroma_err=None, **evkw):
        path = _wav(tmp_path, np.zeros(1000))
        ev = _ev(**evkw)
        chroma_ctx = patch(
            f"{MOD}.librosa.feature.chroma_stft",
            side_effect=chroma_err,
        ) if chroma_err else patch(
            f"{MOD}.librosa.feature.chroma_stft",
            return_value=np.ones((12, 4)),
        )
        with _mock_load(np.zeros(1000)), patch(
            f"{MOD}.librosa.onset.onset_detect", return_value=np.array([])
        ), patch(f"{MOD}.librosa.beat.beat_track",
                 return_value=tempo_ret if tempo_ret is not None else (np.array([0.0]), None)), chroma_ctx, patch(
            f"{MOD}.librosa.midi_to_note", return_value="C",
        ):
            return ev.evaluate(path)

    def test_tempo_required_missing(self, tmp_path):
        r = self._eval(tmp_path)
        assert (
            "Tempo metadata missing and estimation failed, "
            "but required by ideal characteristics." in r.issues
        )

    def test_tempo_not_required_no_issue(self, tmp_path):
        r = self._eval(tmp_path, require_tempo_metadata=False)
        assert not any(
            "Tempo metadata missing" in i for i in r.issues
        )

    def test_tempo_estimated_no_issue(self, tmp_path):
        r = self._eval(tmp_path, tempo_ret=(np.array([128.0]), None))
        assert not any(
            "Tempo metadata missing" in i for i in r.issues
        )

    def test_key_required_missing(self, tmp_path):
        r = self._eval(tmp_path, chroma_err=ValueError("x"))
        assert (
            "Key metadata missing and estimation failed, "
            "but required by ideal characteristics." in r.issues
        )

    def test_key_not_required_no_issue(self, tmp_path):
        r = self._eval(tmp_path, chroma_err=ValueError("x"),
                       require_key_metadata=False)
        assert not any("Key metadata missing" in i for i in r.issues)


class TestDataclasses:
    def test_ideal_defaults(self):
        c = VocalChopIdealCharacteristics()
        assert c.min_silence_duration_ms == 75.0
        assert c.expected_stab_counts == [2, 4, 8, 16, 32, 64]
        assert c.require_tempo_metadata is True
        assert c.require_key_metadata is True
        assert c.require_cue_labels is True

    def test_stab_defaults(self):
        s = AnalyzedVocalStab(start_sample=1, end_sample=2)
        assert s.label is None
        assert s.duration_ms == 0.0
        assert s.has_clean_start_zero_crossing is False
        assert s.has_clean_end_zero_crossing is False
        assert s.issues == []

    def test_result_defaults(self):
        r = VocalChopEvaluationResult(file_path="x")
        assert r.issues == []
        assert r.stabs == []
        assert r.duration_ms == 0.0
        assert r.sample_rate == 0
        assert r.channels == 0
        assert r.tempo is None
        assert r.key is None
        assert r.metadata_tempo_present is False
        assert r.metadata_key_present is False
        assert r.cue_markers_present is False
        assert r.cue_labels_present is False
        assert r.stab_count_is_power_of_2 is False
        assert r.average_silence_between_stabs_ms is None
        assert r.denoising_recommended is False
        assert r.click_pop_detected is False


class TestDegenerateStab:
    def test_zero_duration_stab(self, tmp_path):
        # onset at 0 and a stab whose end <= start → duration 0 issue.
        # craft via direct onsets where consecutive onsets are equal.
        y = np.zeros(44100)
        path = _wav(tmp_path, y)
        ev = _ev()
        with _mock_load(y), patch(
            f"{MOD}.librosa.onset.onset_detect",
            return_value=np.array([100, 100]),
        ), patch(f"{MOD}.librosa.beat.beat_track",
                 return_value=(np.array([0.0]), None)), patch(
            f"{MOD}.librosa.feature.chroma_stft",
            return_value=np.ones((12, 4)),
        ), patch(f"{MOD}.librosa.midi_to_note", return_value="C"):
            r = ev.evaluate(path)
        assert r.stabs[0].duration_ms == 0.0
        assert (
            "End sample is not after start sample. Duration is 0."
            in r.stabs[0].issues
        )


class TestClickPopsRound2:
    """Kills for the surviving _detect_clicks_pops mutants."""

    def test_short_segments_always_false(self):
        # len<8 can never produce a verdict of True (max can't exceed
        # 5x a mean that includes it), and must not raise either.
        ev = _ev()
        for n in (0, 1, 2, 3, 4, 5):
            y = np.zeros(n)
            assert ev._detect_clicks_pops(y, SR) is False

    def test_mid_band_impulse_detected(self):
        # impulse 0.3 -> d2 max 0.6, inside (0.1, 1.1): kills threshold=1.1
        ev = _ev()
        y = np.zeros(200)
        y[100] = 0.3
        assert ev._detect_clicks_pops(y, SR) is True

    def test_exact_threshold_equality_not_detected(self):
        # impulse 0.05 -> d2 max exactly 0.1: `>` vs `>=` threshold
        ev = _ev()
        y = np.zeros(200)
        y[100] = 0.05
        assert ev._detect_clicks_pops(y, SR) is False

    def test_outlier_strict_boundary(self):
        # d2 max 1.0 with mocked local mean 0.2: 1.0 > 5*0.2 is exactly
        # the strict-vs-non-strict boundary.
        ev = _ev()
        y = np.zeros(200)
        y[100] = 0.5  # d2 max = 1.0
        with patch(f"{MOD}.np.mean", return_value=0.2):
            assert ev._detect_clicks_pops(y, SR) is False

    def test_outlier_multiplier_six(self):
        # mean such that 5*mean < max <= 6*mean kills *5 -> *6
        ev = _ev()
        y = np.zeros(200)
        y[100] = 0.5
        with patch(f"{MOD}.np.mean", return_value=0.18):
            # real: 1.0 > 0.9 True; mutant *6: 1.0 > 1.08 False
            assert ev._detect_clicks_pops(y, SR) is True

    def test_outlier_division_mutant(self):
        # uniform d2 > threshold (0.12 each): real False (max <= 5*mean),
        # `/5` mutant returns True.
        ev = _ev()
        ramp = np.tile(np.array([0.0, 0.06, 0.0]), 40)
        assert ev._detect_clicks_pops(ramp, SR) is False


class TestLoadAndOnsetCallContract:
    def _eval(self, tmp_path, load_ret, **patches):
        path = _wav(tmp_path, np.zeros(44100))
        ev = _ev()
        ctx = [
            patch(f"{MOD}.librosa.load", return_value=load_ret),
            patch(
                f"{MOD}.librosa.onset.onset_detect",
                return_value=np.array([]),
            ),
            patch(
                f"{MOD}.librosa.beat.beat_track",
                return_value=(np.array([0.0]), None),
            ),
            patch(
                f"{MOD}.librosa.feature.chroma_stft",
                return_value=np.ones((12, 4)),
            ),
            patch(f"{MOD}.librosa.midi_to_note", return_value="C"),
        ] + list(patches.values())
        import contextlib

        with contextlib.ExitStack() as stack:
            mocks = [stack.enter_context(c) for c in ctx]
            r = ev.evaluate(path)
        return r, mocks

    def test_load_mono_false_kwarg(self, tmp_path):
        _, mocks = self._eval(tmp_path, (np.zeros(44100), SR))
        load_mock = mocks[0]
        assert load_mock.call_args.kwargs["mono"] is False
        assert load_mock.call_args.kwargs["sr"] == SR

    def test_to_mono_not_called_for_1d(self, tmp_path):
        path = _wav(tmp_path, np.zeros(44100))
        ev = _ev()
        import contextlib

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.load",
                    return_value=(np.zeros(44100), SR),
                )
            )
            tm = stack.enter_context(patch(f"{MOD}.librosa.to_mono"))
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.onset.onset_detect",
                    return_value=np.array([]),
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.beat.beat_track",
                    return_value=(np.array([0.0]), None),
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.feature.chroma_stft",
                    return_value=np.ones((12, 4)),
                )
            )
            stack.enter_context(
                patch(f"{MOD}.librosa.midi_to_note", return_value="C")
            )
            ev.evaluate(path)
        tm.assert_not_called()

    def test_onset_detect_exact_kwargs(self, tmp_path):
        path = _wav(tmp_path, np.zeros(44100))
        ev = _ev()
        import contextlib

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                _mock_load(np.zeros(44100))
            )
            od = stack.enter_context(
                patch(
                    f"{MOD}.librosa.onset.onset_detect",
                    return_value=np.array([]),
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.beat.beat_track",
                    return_value=(np.array([0.0]), None),
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.feature.chroma_stft",
                    return_value=np.ones((12, 4)),
                )
            )
            stack.enter_context(
                patch(f"{MOD}.librosa.midi_to_note", return_value="C")
            )
            ev.evaluate(path)
        od.assert_called_once()
        assert od.call_args.kwargs == {
            "y": od.call_args.kwargs["y"],
            "sr": SR,
            "units": "samples",
            "backtrack": False,
        }

    def test_onset_detection_issue_text_exact(self, tmp_path):
        r, _ = self._eval(tmp_path, (np.zeros(44100), SR))
        assert (
            "Detailed cue marker metadata (e.g. from CUE chunks) is no "
            "longer read. Attempting onset detection for stab boundaries."
            in r.issues
        )


class TestZeroCrossingEdges:
    """Kills for the surviving zc-window bound and flag mutants."""

    def _eval_capture(self, tmp_path, onsets, audio_len, y=None):
        """Run evaluate, capturing each segment passed to zero_crossings."""
        y = np.zeros(audio_len) if y is None else y
        path = _wav(tmp_path, y)
        ev = _ev()
        captured = []
        real_zc = vce.librosa.zero_crossings

        def fake_zc(seg, pad):
            captured.append(np.asarray(seg).copy())
            return real_zc(seg, pad=pad)

        import contextlib

        with contextlib.ExitStack() as stack:
            stack.enter_context(_mock_load(y))
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.onset.onset_detect",
                    return_value=np.asarray(onsets),
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.zero_crossings", side_effect=fake_zc
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.beat.beat_track",
                    return_value=(np.array([0.0]), None),
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.feature.chroma_stft",
                    return_value=np.ones((12, 4)),
                )
            )
            stack.enter_context(
                patch(f"{MOD}.librosa.midi_to_note", return_value="C")
            )
            r = ev.evaluate(path)
        return r, captured

    def test_zc_window_size_48k(self, tmp_path):
        # at sr=48000, int(5/1000*48000)=240 vs mutant /1001 -> 239
        import contextlib

        sr = 48000
        y = np.zeros(sr)
        path = _wav(tmp_path, y, sr=sr)
        ev = _ev()
        captured = []
        real_zc = vce.librosa.zero_crossings

        def fake_zc(seg, pad):
            captured.append(len(seg))
            return real_zc(seg, pad=pad)

        with contextlib.ExitStack() as stack:
            stack.enter_context(_mock_load(y, sr=sr))
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.onset.onset_detect",
                    return_value=np.array([sr // 2]),
                )
            )
            stack.enter_context(
                patch(f"{MOD}.librosa.zero_crossings", side_effect=fake_zc)
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.beat.beat_track",
                    return_value=(np.array([0.0]), None),
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.feature.chroma_stft",
                    return_value=np.ones((12, 4)),
                )
            )
            stack.enter_context(
                patch(f"{MOD}.librosa.midi_to_note", return_value="C")
            )
            ev.evaluate(path)
        assert captured[0] == int(0.005 * sr)

    def test_start_window_near_zero_includes_sample_0(self, tmp_path):
        # stab start=50 < w//2=110: real slice starts at index 0
        _r, captured = self._eval_capture(
            tmp_path, [50], audio_len=44100
        )
        # captured[0] is the start_zc_segment for stab 0
        assert len(captured[0]) == 50 + 110

    def test_start_window_empty_segment_skips(self, tmp_path):
        # onset beyond audio end -> empty start_zc_segment -> no flag, no issue
        r, captured = self._eval_capture(
            tmp_path, [50000], audio_len=44100
        )
        stab = r.stabs[0]
        assert len(captured) == 0 or all(
            len(c) > 0 for c in captured
        )
        assert stab.has_clean_start_zero_crossing is False
        assert (
            "No clean start zero-crossing detected." not in stab.issues
        )

    def test_start_window_single_sample_still_checked(self, tmp_path):
        # 1-sample start_zc_segment: `> 1` mutant would skip the check and
        # leave the "No clean start" issue unappended.
        w = int(0.005 * SR)  # 220
        # s_hi - s_lo == 1 when start == audio_len - 1 + w//2
        audio_len = 44100
        onset = audio_len - 1 + w // 2
        r, captured = self._eval_capture(
            tmp_path, [onset], audio_len=audio_len
        )
        stab = r.stabs[0]
        assert len(captured[0]) == 1
        assert (
            "No clean start zero-crossing detected." in stab.issues
        )

    def test_single_crossing_is_clean(self, tmp_path):
        # exactly one zero crossing in the start window -> flag True
        # (negative up to the stab start, positive after: one transition).
        y = np.ones(44100) * 0.1
        y[:5000] = -0.1
        r, _ = self._eval_capture(tmp_path, [5000], audio_len=44100, y=y)
        stab = r.stabs[0]
        assert stab.has_clean_start_zero_crossing is True
        assert (
            "No clean start zero-crossing detected." not in stab.issues
        )

    def test_end_window_bounds(self, tmp_path):
        r, captured = self._eval_capture(
            tmp_path, [22050], audio_len=44100
        )
        # captured[1] is the end_zc_segment: [44100-110, min(len, 44100+110))
        assert len(captured[1]) == 110
        stab = r.stabs[0]
        assert stab.has_clean_end_zero_crossing is False
        assert (
            "No clean end zero-crossing detected." in stab.issues
        )

    def test_end_flag_true_with_crossing(self, tmp_path):
        y = np.ones(44100) * 0.1
        y[44095:] = -0.1  # crossing inside end window [43990, 44100)
        r, _ = self._eval_capture(tmp_path, [22050], audio_len=44100, y=y)
        stab = r.stabs[0]
        assert stab.has_clean_end_zero_crossing is True


class TestClickIssueText:
    def test_click_issues_exact(self, tmp_path):
        path = _wav(tmp_path, np.zeros(44100))
        ev = _ev()
        import contextlib

        with contextlib.ExitStack() as stack:
            stack.enter_context(_mock_load(np.zeros(44100)))
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.onset.onset_detect",
                    return_value=np.array([0, 22050]),
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.beat.beat_track",
                    return_value=(np.array([0.0]), None),
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.feature.chroma_stft",
                    return_value=np.ones((12, 4)),
                )
            )
            stack.enter_context(
                patch(f"{MOD}.librosa.midi_to_note", return_value="C")
            )
            stack.enter_context(
                patch.object(
                    VocalChopEvaluator,
                    "_detect_clicks_pops",
                    return_value=True,
                )
            )
            r = ev.evaluate(path)
        assert r.click_pop_detected is True
        assert (
            "Potential clicks/pops detected in this stab."
            in r.stabs[0].issues
        )
        assert "Potential clicks/pops detected in stabs" in r.issues

    def test_click_issue_not_duplicated(self, tmp_path):
        path = _wav(tmp_path, np.zeros(44100))
        ev = _ev()
        import contextlib

        with contextlib.ExitStack() as stack:
            stack.enter_context(_mock_load(np.zeros(44100)))
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.onset.onset_detect",
                    return_value=np.array([0, 22050]),
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.beat.beat_track",
                    return_value=(np.array([0.0]), None),
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.feature.chroma_stft",
                    return_value=np.ones((12, 4)),
                )
            )
            stack.enter_context(
                patch(f"{MOD}.librosa.midi_to_note", return_value="C")
            )
            stack.enter_context(
                patch.object(
                    VocalChopEvaluator,
                    "_detect_clicks_pops",
                    return_value=True,
                )
            )
            r = ev.evaluate(path)
        assert r.issues.count(
            "Potential clicks/pops detected in stabs"
        ) == 1


class TestTempoBoundaries:
    def test_sub_one_tempo_accepted(self, tmp_path):
        # 0 < tempo <= 1 must still count as a valid estimate
        # (kills `> 0` -> `> 1`).
        path = _wav(tmp_path, np.zeros(44100))
        ev = _ev()
        import contextlib

        with contextlib.ExitStack() as stack:
            stack.enter_context(_mock_load(np.zeros(44100)))
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.onset.onset_detect",
                    return_value=np.array([]),
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.beat.beat_track",
                    return_value=(np.array([0.5]), None),
                )
            )
            stack.enter_context(
                patch(
                    f"{MOD}.librosa.feature.chroma_stft",
                    return_value=np.ones((12, 4)),
                )
            )
            stack.enter_context(
                patch(f"{MOD}.librosa.midi_to_note", return_value="C")
            )
            r = ev.evaluate(path)
        assert r.tempo == pytest.approx(0.5)
        assert "Tempo estimated using librosa." in r.issues


class TestEndWindowEdges(TestZeroCrossingEdges):
    def test_end_window_near_zero_start(self, tmp_path):
        # stab ending at sample 50 (< w//2=110): real e_lo = 0, mutant
        # max(1, ...) gives a 159-sample segment.
        _r, captured = self._eval_capture(
            tmp_path, [0, 50], audio_len=44100
        )
        # captured[1] is stab0's end_zc_segment
        assert len(captured[1]) == 50 + 110

    def test_end_window_upper_bound_mid_audio(self, tmp_path):
        # end + w//2 < len: `//2` -> `//3` mutant changes e_hi
        _r, captured = self._eval_capture(
            tmp_path, [0, 22050], audio_len=44100
        )
        # stab0 end_zc_segment: [22050-110, 22050+110) -> 220 samples
        assert len(captured[1]) == 220
