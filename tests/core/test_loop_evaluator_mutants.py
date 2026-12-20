"""Mutation-hardening tests for src/core/loop_evaluator.py.

librosa boundaries are mocked where exact arithmetic/args matter; real
synthetic audio exercises end-to-end detection, scoring, and selection.
"""

from unittest.mock import patch

import numpy as np
import pytest

from src.core.loop_evaluator import (
    DEFAULT_WEIGHTS,
    LoopCandidate,
    LoopDetectionResult,
    LoopEvaluator,
    LoopHeuristicScores,
    ScoredLoopCandidate,
    _clamp,
    _cosine_similarity,
)

MOD = "src.core.loop_evaluator"
SR = 22050


def _cand(start, end, bpm=120.0, bars=None):
    return LoopCandidate(
        start_sample=int(start * SR),
        end_sample=int(end * SR),
        start_time=start,
        end_time=end,
        duration=end - start,
        duration_bars=bars if bars is not None else (end - start) / 2.0,
        bpm=bpm,
    )


def _sc(start, end, score):
    return ScoredLoopCandidate(
        candidate=_cand(start, end),
        scores=LoopHeuristicScores(),
        overall_score=score,
    )


class TestConstants:
    def test_default_weights_exact(self):
        assert DEFAULT_WEIGHTS == {
            "beat_alignment": 0.20,
            "spectral_similarity": 0.25,
            "duration_quantization": 0.20,
            "zero_crossing_cleanliness": 0.05,
            "rms_energy_consistency": 0.10,
            "onset_regularity": 0.10,
            "spectral_stability": 0.10,
        }

    def test_heuristic_scores_defaults_zero(self):
        s = LoopHeuristicScores()
        for v in s.__dict__.values():
            assert v == 0.0

    def test_scored_candidate_defaults(self):
        sc = ScoredLoopCandidate(
            candidate=_cand(0, 1), scores=LoopHeuristicScores()
        )
        assert sc.overall_score == 0.0
        assert sc.issues == []
        assert sc.rank == 0

    def test_result_defaults(self):
        r = LoopDetectionResult("x", 44100, 1.0, 120.0)
        assert r.all_candidates == []
        assert r.selected_candidates == []
        assert r.issues == []

    def test_init_defaults(self):
        ev = LoopEvaluator()
        assert ev.min_loop_duration == 0.5
        assert ev.max_loop_duration == 32.0
        assert ev.max_raw_candidates == 200

    def test_weights_update(self):
        ev = LoopEvaluator(weights={"beat_alignment": 0.99})
        assert ev.weights["beat_alignment"] == 0.99
        assert ev.weights["spectral_similarity"] == 0.25


class TestCosineSimilarity:
    def test_unit_norm_nonzero_dot(self):
        # norm_b == 1 must NOT take the zero-vector early return
        a = np.array([1.0, 0.0])
        assert _cosine_similarity(a, a.copy()) == pytest.approx(1.0)

    def test_negative_dot_clamps_to_zero(self):
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        assert _cosine_similarity(a, b) == 0.0


class TestDetectCandidates:
    def test_bar_duration_4_4(self):
        # 120 BPM → 2 s per bar; 4 beats → beat-grid path
        beats = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
        ev = LoopEvaluator()
        y = np.zeros(int(SR * 4))
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(y, SR, bpm=120.0)
        durs = {round(c.duration, 3) for c in cands}
        # 1-bar (2s) and 2-bar (4s) candidates must exist
        assert 2.0 in durs
        assert 4.0 in durs

    def test_exactly_4_beats_uses_grid(self):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.5, 1.0, 2.0])
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 4)), SR, 120.0)
        # grid path: only the (0→2.0) pair is 1 bar; the fallback grid would
        # also emit a 2.0→4.0 candidate, so the exact start set distinguishes
        starts = {c.start_time for c in cands}
        assert starts == {0.0}

    def test_3_beats_uses_fallback(self):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.5, 1.0])
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 6)), SR, 120.0)
        # fallback grid: starts at 0.0 stepping by bar_duration=2.0
        starts = sorted(c.start_time for c in cands if c.duration == 2.0)
        assert starts[:3] == [0.0, 2.0, 4.0]

    def test_fallback_first_candidate_starts_at_zero(self):
        ev = LoopEvaluator()
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 6)), SR, 120.0)
        assert min(c.start_time for c in cands) == 0.0

    def test_fallback_boundary_audio_exactly_target(self):
        # audio_duration == target_dur → `<=` includes it; `<` drops it
        ev = LoopEvaluator()
        y = np.zeros(int(SR * 2.0))  # exactly one bar @120bpm
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(y, SR, 120.0)
        assert any(round(c.duration, 3) == 2.0 for c in cands)

    def test_duration_bounds_skip_bar_counts(self):
        # min=2.5s → 1-bar (2s) skipped, 2-bar (4s) allowed; `or`→`and`
        # never skips, `continue`→`break` skips all later counts too
        ev = LoopEvaluator(min_loop_duration=2.5)
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 40)), SR, 120.0)
        durs = {round(c.duration, 3) for c in cands}
        assert 2.0 not in durs
        assert 4.0 in durs
        assert 8.0 in durs

    def test_max_duration_bound(self):
        ev = LoopEvaluator(max_loop_duration=3.0)
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 40)), SR, 120.0)
        durs = {round(c.duration, 3) for c in cands}
        assert 2.0 in durs
        assert 4.0 not in durs

    def test_exact_min_duration_included(self):
        # target_dur == min_loop_duration must be included (`<` not `<=`)
        ev = LoopEvaluator(min_loop_duration=2.0)
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 8)), SR, 120.0)
        assert any(round(c.duration, 3) == 2.0 for c in cands)

    def test_exact_max_duration_included(self):
        ev = LoopEvaluator(max_loop_duration=4.0)
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 20)), SR, 120.0)
        assert any(round(c.duration, 3) == 4.0 for c in cands)

    def test_bpm_zero_fallback_bar(self):
        ev = LoopEvaluator()
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 5)), SR, 0.0)
        # fallback bar_duration is 2.0
        assert any(round(c.duration, 3) == 2.0 for c in cands)

    def test_grid_tolerance_edge(self):
        # 120bpm bar=2s, tol=0.3. dur=1.7 (target-tol edge) included;
        # dur=1.6 rejected.
        beats = np.array([0.0, 0.5, 1.7, 2.2, 4.0])
        ev = LoopEvaluator()
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 6)), SR, 120.0)
        durs = [round(c.duration, 3) for c in cands]
        assert 1.7 in durs
        assert 1.6 not in durs

    def test_grid_stops_scanning_past_upper_tol(self):
        # break-on-exceed: j=4.0 for a 1-bar target must end the inner loop,
        # not continue scanning
        beats = np.array([0.0, 0.5, 1.0, 1.5, 10.0])
        ev = LoopEvaluator()
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 20)), SR, 120.0)
        # no 10s candidate for the 1-bar target
        assert not any(
            c.start_time == 0.0 and c.end_time == 10.0 for c in cands
        )

    def test_max_raw_candidates_boundary(self):
        ev = LoopEvaluator(max_raw_candidates=2)
        beats = np.arange(0.0, 5.0, 0.5)
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 10)), SR, 120.0)
        assert len(cands) <= 2

    def test_fallback_logs_message(self, caplog):
        ev = LoopEvaluator()
        import logging

        with (
            caplog.at_level(logging.INFO, logger=MOD),
            patch.object(ev, "_get_beat_times", return_value=np.array([])),
        ):
            ev.detect_candidates(np.zeros(int(SR * 6)), SR, 120.0)
        assert any(
            r.getMessage()
            == "Fewer than 4 beats detected; using fixed-interval grid"
            for r in caplog.records
        )


class TestScoreCandidate:
    def test_empty_audio_issue(self):
        ev = LoopEvaluator()
        y = np.zeros(100)
        c = _cand(0.0, 0.0001)  # 2 samples? force empty via direct candidate
        c.start_sample, c.end_sample = 5, 5  # empty slice
        out = ev.score_candidate(c, y, SR, np.array([]))
        assert out.issues == ["Empty loop audio"]
        assert out.overall_score == 0.0

    def test_one_sample_not_empty(self):
        ev = LoopEvaluator()
        y = np.zeros(100)
        c = _cand(0.0, 0.0001)
        c.start_sample, c.end_sample = 5, 6  # exactly 1 sample
        out = ev.score_candidate(c, y, SR, np.array([]))
        assert "Empty loop audio" not in out.issues


class TestSelectBest:
    def test_defaults_select_at_most_5(self):
        ev = LoopEvaluator()
        scored = [_sc(i * 4, i * 4 + 2, 0.8) for i in range(8)]
        selected = ev.select_best(scored)
        assert len(selected) == 5

    def test_min_score_boundary(self):
        ev = LoopEvaluator()
        scored = [_sc(0, 2, 0.3), _sc(4, 6, 0.29)]
        selected = ev.select_best(scored, min_score=0.3)
        assert len(selected) == 1
        assert selected[0].overall_score == 0.3

    def test_overlap_exactly_threshold_allowed(self):
        ev = LoopEvaluator()
        # overlap ratio exactly 0.5: `>` keeps, `>=` suppresses
        scored = [_sc(0, 4, 0.9), _sc(2, 6, 0.8)]
        selected = ev.select_best(scored, overlap_threshold=0.5)
        assert len(selected) == 2

    def test_overlap_above_threshold_suppresses_and_continues(self):
        ev = LoopEvaluator()
        # b overlaps a (suppressed), c is separate and must still be selected —
        # kills `continue`→`break`
        scored = [_sc(0, 4, 0.9), _sc(1, 5, 0.8), _sc(10, 12, 0.7)]
        selected = ev.select_best(scored, overlap_threshold=0.5)
        assert len(selected) == 2
        assert selected[1].overall_score == 0.7

    def test_partial_overlap_under_threshold_allowed(self):
        ev = LoopEvaluator()
        scored = [_sc(0, 4, 0.9), _sc(3, 7, 0.8)]  # 25% overlap
        selected = ev.select_best(scored, overlap_threshold=0.5)
        assert len(selected) == 2


class TestEvaluate:
    def test_load_failure_fields(self):
        ev = LoopEvaluator()
        r = ev.evaluate("/nonexistent/x.wav")
        assert r.sample_rate == 0
        assert r.duration == 0.0
        assert r.detected_bpm == 0.0
        assert r.issues == ["Failed to load audio: [Errno 2] No such file or directory: '/nonexistent/x.wav'"] or r.issues[0].startswith("Failed to load audio:")

    def test_load_failure_message_prefix(self):
        ev = LoopEvaluator()
        r = ev.evaluate("/nonexistent/x.wav")
        assert r.issues[0].startswith("Failed to load audio:")

    def test_bpm_failure_uses_120_fallback(self):
        ev = LoopEvaluator()
        y = np.zeros(int(SR * 4))
        with (
            patch(f"{MOD}.librosa.load", return_value=(y, SR)),
            patch.object(
                LoopEvaluator, "_detect_bpm", return_value=0.0
            ),
            patch.object(
                LoopEvaluator, "_get_beat_times", return_value=np.array([])
            ),
        ):
            r = ev.evaluate("x.wav")
        assert r.detected_bpm == 120.0
        assert "BPM detection failed; using 120 BPM fallback" in r.issues

    def test_no_candidates_issue(self):
        ev = LoopEvaluator()
        y = np.zeros(int(SR * 4))
        with (
            patch(f"{MOD}.librosa.load", return_value=(y, SR)),
            patch.object(
                LoopEvaluator, "detect_candidates", return_value=[]
            ),
            patch.object(LoopEvaluator, "_detect_bpm", return_value=120.0),
        ):
            r = ev.evaluate("x.wav")
        assert "No loop candidates detected" in r.issues
        assert r.all_candidates == []


class TestBeatAlignment:
    def test_no_beats_neutral(self):
        ev = LoopEvaluator()
        assert ev._score_beat_alignment(_cand(0, 2), np.array([])) == 0.3

    def test_single_beat_period(self):
        # len(beat_times)==1 → beat_period 0.5 default
        ev = LoopEvaluator()
        beats = np.array([0.0])
        score = ev._score_beat_alignment(_cand(0.0, 0.0), beats)
        # start_dist=0 → 1.0; end_dist=0 → 1.0 → 1.0
        assert score == pytest.approx(1.0)

    def test_two_beats_uses_median(self):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.4])  # period 0.4
        score = ev._score_beat_alignment(_cand(0.0, 0.4), beats)
        assert score == pytest.approx(1.0)

    def test_distance_math(self):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.5])
        # start 0.1 off → 1 - 0.1/0.5 = 0.8; end on beat → 1.0 → 0.9
        score = ev._score_beat_alignment(_cand(0.1, 0.5), beats)
        assert score == pytest.approx(0.9)


class TestSpectralSimilarity:
    def test_window_samples_floor_512(self):
        ev = LoopEvaluator()
        y = np.random.RandomState(0).rand(3000) * 0.01
        captured = {}

        def fake_mfcc(y=None, sr=None, n_mfcc=None):
            captured.setdefault("lens", []).append(len(y))
            return np.zeros((13, 1))

        with patch(f"{MOD}.librosa.feature.mfcc", side_effect=fake_mfcc):
            ev._score_spectral_similarity(y, SR)
        assert captured["lens"] == [1102, 1102]  # 50ms @22050 > 512

    def test_short_audio_returns_zero(self):
        ev = LoopEvaluator()
        # window = 1102; len < 2*1102 → 0.0 (2203 < 2204)
        assert ev._score_spectral_similarity(np.zeros(2203), SR) == 0.0

    def test_exactly_two_windows_computes(self):
        ev = LoopEvaluator()
        y = np.random.RandomState(0).rand(2204) * 0.01
        with patch(
            f"{MOD}.librosa.feature.mfcc",
            return_value=np.ones((13, 1)),
        ) as m:
            score = ev._score_spectral_similarity(y, SR)
        assert m.call_count == 2
        assert score == pytest.approx(1.0)

    def test_mfcc_failure_returns_zero(self):
        ev = LoopEvaluator()
        y = np.zeros(2204)
        with patch(
            f"{MOD}.librosa.feature.mfcc", side_effect=ValueError("bad")
        ):
            assert ev._score_spectral_similarity(y, SR) == 0.0

    def test_mfcc_call_params(self):
        ev = LoopEvaluator()
        y = np.zeros(2204)
        with patch(
            f"{MOD}.librosa.feature.mfcc",
            return_value=np.zeros((13, 1)),
        ) as m:
            ev._score_spectral_similarity(y, SR)
        for call in m.call_args_list:
            assert call.kwargs["n_mfcc"] == 13
            assert call.kwargs["sr"] == SR


class TestDurationQuantization:
    def test_exact_bars_score_one(self):
        ev = LoopEvaluator()
        assert ev._score_duration_quantization(
            _cand(0, 8.0, bpm=120.0)
        ) == pytest.approx(1.0)

    def test_zero_bpm_neutral(self):
        ev = LoopEvaluator()
        assert ev._score_duration_quantization(_cand(0, 2, bpm=0.0)) == 0.3

    def test_fractional_bars_value(self):
        # 3.5 bars @120: bars_float=3.5, best_dist=0.5 → 1 - 0.5/3.5
        ev = LoopEvaluator()
        score = ev._score_duration_quantization(_cand(0, 7.0, bpm=120.0))
        assert score == pytest.approx(1.0 - 0.5 / 3.5)

    def test_sub_bar_uses_max_bars_1(self):
        # 0.5 bars: best_dist=0.5 → 1 - 0.5/max(0.5,1)=0.5
        ev = LoopEvaluator()
        score = ev._score_duration_quantization(_cand(0, 1.0, bpm=120.0))
        assert score == pytest.approx(0.5)


class TestZeroCrossings:
    def test_window_and_slices(self):
        ev = LoopEvaluator()
        y = np.ones(1000)
        slices = []
        with patch(
            f"{MOD}.librosa.zero_crossings",
            side_effect=lambda seg, pad: slices.append((seg.copy(), pad))
            or np.array([True]),
        ):
            score = ev._score_zero_crossings(y, 200, 800, SR)
        assert score == 1.0
        w = int(0.005 * SR)  # 110
        s_lo, s_hi = 200 - w // 2, 200 + w // 2
        e_lo, e_hi = 800 - w // 2, 800 + w // 2
        assert len(slices[0][0]) == s_hi - s_lo
        assert len(slices[1][0]) == e_hi - e_lo
        assert slices[0][1] is False

    def test_clamps_to_audio_bounds(self):
        ev = LoopEvaluator()
        y = np.ones(100)
        slices = []
        with patch(
            f"{MOD}.librosa.zero_crossings",
            side_effect=lambda seg, pad: slices.append(seg.copy())
            or np.array([False]),
        ):
            ev._score_zero_crossings(y, 0, 100, SR)
        assert len(slices[0]) == 55  # start: [0, 55)
        assert len(slices[1]) == 55  # end: [45, 100)

    def test_no_crossing_scores_zero(self):
        ev = LoopEvaluator()
        y = np.ones(1000)
        assert ev._score_zero_crossings(y, 200, 800, SR) == 0.0

    def test_only_end_crossing_half(self):
        ev = LoopEvaluator()
        y = np.ones(1000)
        y[790:810] = -1.0  # crossing near end only
        score = ev._score_zero_crossings(y, 200, 800, SR)
        assert score == pytest.approx(0.5)


class TestRmsConsistency:
    def test_short_returns_neutral(self):
        ev = LoopEvaluator()
        assert ev._score_rms_consistency(np.zeros(15)) == 0.3

    def test_exactly_n_frames_computes(self):
        ev = LoopEvaluator()
        # len == n_frames → computes (frame_len=1)
        y = np.ones(16) * 0.5
        assert ev._score_rms_consistency(y) == pytest.approx(1.0)

    def test_silence_neutral(self):
        ev = LoopEvaluator()
        assert ev._score_rms_consistency(np.zeros(1000)) == 0.3

    def test_cv_math(self):
        ev = LoopEvaluator()
        # 16 frames of 100 samples: half 1.0, half 0.0
        y = np.concatenate([np.ones(800), np.zeros(800)])
        rms = np.array([1.0] * 8 + [0.0] * 8)
        cv = np.std(rms) / np.mean(rms)
        assert ev._score_rms_consistency(y) == pytest.approx(
            _clamp(1.0 - cv)
        )

    def test_frame_partition(self):
        # (i+1)*len → (i+2)*len overlap changes cv on varied signal
        ev = LoopEvaluator()
        rng = np.random.RandomState(1)
        y = rng.rand(1600)
        score = ev._score_rms_consistency(y)
        fl = 100
        rms = np.array(
            [np.sqrt(np.mean(y[i * fl:(i + 1) * fl] ** 2)) for i in range(16)]
        )
        assert score == pytest.approx(_clamp(1.0 - np.std(rms) / np.mean(rms)))


class TestOnsetRegularity:
    def test_backtrack_false(self):
        ev = LoopEvaluator()
        with patch(
            f"{MOD}.librosa.onset.onset_detect",
            return_value=np.array([0.1, 0.2]),
        ) as m:
            ev._score_onset_regularity(np.zeros(1000), SR)
        assert m.call_args.kwargs["backtrack"] is False
        assert m.call_args.kwargs["units"] == "time"

    def test_error_neutral(self):
        ev = LoopEvaluator()
        with patch(
            f"{MOD}.librosa.onset.onset_detect",
            side_effect=ValueError("bad"),
        ):
            assert ev._score_onset_regularity(np.zeros(100), SR) == 0.3

    def test_two_onsets_computed(self):
        ev = LoopEvaluator()
        with patch(
            f"{MOD}.librosa.onset.onset_detect",
            return_value=np.array([0.1, 0.3]),
        ):
            # iois=[0.2], mean=0.2, std=0 → cv=0 → 1.0
            assert ev._score_onset_regularity(np.zeros(100), SR) == 1.0

    def test_irregular_onsets_value(self):
        ev = LoopEvaluator()
        onsets = np.array([0.0, 0.1, 0.4])
        iois = np.diff(onsets)
        cv = np.std(iois) / np.mean(iois)
        with patch(
            f"{MOD}.librosa.onset.onset_detect", return_value=onsets
        ):
            assert ev._score_onset_regularity(
                np.zeros(100), SR
            ) == pytest.approx(_clamp(1.0 - cv))


class TestSpectralStability:
    def test_n_mels_64(self):
        ev = LoopEvaluator()
        with patch(
            f"{MOD}.librosa.feature.melspectrogram",
            return_value=np.ones((64, 4)),
        ) as m:
            ev._score_spectral_stability(np.zeros(100), SR)
        assert m.call_args.kwargs["n_mels"] == 64

    def test_error_neutral(self):
        ev = LoopEvaluator()
        with patch(
            f"{MOD}.librosa.feature.melspectrogram",
            side_effect=ValueError("bad"),
        ):
            assert ev._score_spectral_stability(np.zeros(100), SR) == 0.3

    def test_single_frame_neutral(self):
        ev = LoopEvaluator()
        with patch(
            f"{MOD}.librosa.feature.melspectrogram",
            return_value=np.ones((64, 1)),
        ):
            assert ev._score_spectral_stability(np.zeros(100), SR) == 0.3

    def test_two_frames_computed(self):
        ev = LoopEvaluator()
        S = np.ones((64, 2)) * 0.5
        # flux=0 → normalised_flux=0 → score 1.0
        with patch(
            f"{MOD}.librosa.feature.melspectrogram", return_value=S
        ):
            assert ev._score_spectral_stability(np.zeros(100), SR) == 1.0

    def test_flux_math(self):
        ev = LoopEvaluator()
        S = np.tile(np.array([[0.5], [1.0]]), (1, 4))
        S[:, 1::2] = 0.5  # alternate columns: 1.0-ish then 0.5
        flux = np.mean(np.abs(np.diff(S, axis=1)))
        mean_e = np.mean(S) + 1e-10
        expected = _clamp(1.0 - flux / mean_e)
        with patch(
            f"{MOD}.librosa.feature.melspectrogram", return_value=S
        ):
            assert ev._score_spectral_stability(
                np.zeros(100), SR
            ) == pytest.approx(expected)


class TestDetectBpm:
    @pytest.mark.parametrize(
        "reported,expected",
        [
            (120.0, 120.0),
            (40.0, 40.0),
            (39.9, 79.8),
            (200.0, 200.0),
            (200.1, 100.05),
        ],
    )
    def test_boundaries(self, reported, expected):
        with patch(
            f"{MOD}.librosa.beat.beat_track",
            return_value=(np.array([reported]), None),
        ):
            assert LoopEvaluator._detect_bpm(
                np.zeros(100), SR
            ) == pytest.approx(expected)

    def test_error_zero(self):
        with patch(
            f"{MOD}.librosa.beat.beat_track", side_effect=ValueError("x")
        ):
            assert LoopEvaluator._detect_bpm(np.zeros(100), SR) == 0.0


class TestGetBeatTimes:
    def test_returns_seconds(self):
        with (
            patch(
                f"{MOD}.librosa.beat.beat_track",
                return_value=(120.0, np.array([1, 2])),
            ),
            patch(
                f"{MOD}.librosa.frames_to_time",
                return_value=np.array([0.05, 0.1]),
            ) as f2t,
        ):
            out = LoopEvaluator()._get_beat_times(np.zeros(100), SR)
        f2t.assert_called_once()
        assert list(out) == [0.05, 0.1]

    def test_error_returns_empty(self):
        with patch(
            f"{MOD}.librosa.beat.beat_track", side_effect=RuntimeError("x")
        ):
            assert len(LoopEvaluator()._get_beat_times(np.zeros(10), SR)) == 0


class TestMakeCandidate:
    def test_fields(self):
        c = LoopEvaluator._make_candidate(1.0, 3.0, 44100, 120.0, 2.0)
        assert c.start_sample == 44100
        assert c.end_sample == 3 * 44100
        assert c.duration == pytest.approx(2.0)
        assert c.duration_bars == pytest.approx(1.0)
        assert c.bpm == 120.0

    def test_zero_bar_duration(self):
        c = LoopEvaluator._make_candidate(0.0, 2.0, 44100, 0.0, 0.0)
        assert c.duration_bars == 0.0


class TestOverlapRatio:
    def test_partial(self):
        a, b = _sc(0, 4, 0.9), _sc(2, 6, 0.8)
        assert LoopEvaluator._overlap_ratio(a, b) == pytest.approx(0.5)

    def test_zero_duration_candidate(self):
        a = ScoredLoopCandidate(
            candidate=LoopCandidate(0, 0, 0.0, 0.0, 0.0, 0.0, 120.0),
            scores=LoopHeuristicScores(),
        )
        assert LoopEvaluator._overlap_ratio(a, _sc(0, 2, 0.5)) == 0.0


class TestSurvivorKillsRound2:
    """Targeted kills for the 46-mutant survivor set."""

    # --- 689: `bpm > 0` → `> 1` in detect_candidates -----------------------
    def test_sub_one_bpm_uses_real_bar_duration(self):
        # bpm=0.5 → bar_duration=480s → every target exceeds max → no cands;
        # mutant `>1` falls back to 2.0 and generates candidates
        ev = LoopEvaluator()
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 5)), SR, 0.5)
        assert cands == []

    # --- 699/700: bar_counts 8→9, 16→17 ------------------------------------
    def test_eight_and_sixteen_bar_candidates_exist(self):
        ev = LoopEvaluator(max_raw_candidates=10000)
        beats = np.arange(0.0, 35.0, 0.5)
        y = np.zeros(int(SR * 34))
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(y, SR, 120.0)
        durs = {round(c.duration, 3) for c in cands}
        assert 16.0 in durs  # 8 bars @120bpm
        assert 32.0 in durs  # 16 bars @120bpm

    # --- 706-709: grid-path duration bounds --------------------------------
    def test_grid_min_bound_skips_only_under(self):
        # min=2.5: 1-bar (2s) skipped, 2-bar (4s) kept. `or`→`and` never
        # skips; `continue`→`break` drops everything after the skip.
        ev = LoopEvaluator(min_loop_duration=2.5)
        beats = np.arange(0.0, 6.0, 0.5)
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 8)), SR, 120.0)
        durs = {round(c.duration, 3) for c in cands}
        assert 2.0 not in durs
        assert 4.0 in durs

    def test_grid_exact_min_included(self):
        ev = LoopEvaluator(min_loop_duration=2.0)
        beats = np.arange(0.0, 4.0, 0.5)
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 6)), SR, 120.0)
        assert any(round(c.duration, 3) == 2.0 for c in cands)

    def test_grid_exact_max_included(self):
        ev = LoopEvaluator(max_loop_duration=4.0)
        beats = np.arange(0.0, 6.0, 0.5)
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 8)), SR, 120.0)
        assert any(round(c.duration, 3) == 4.0 for c in cands)

    # --- 713/714/715: inner-range and dur arithmetic ------------------------
    def test_grid_pair_arithmetic(self):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.5, 1.0, 2.0])
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 4)), SR, 120.0)
        pairs = {(c.start_time, c.end_time) for c in cands}
        assert pairs == {(0.0, 2.0)}  # only exact-1-bar pair within tol
        for c in cands:
            assert c.duration == pytest.approx(2.0)

    # --- 717/720: dur-vs-tol edges ------------------------------------------
    def test_upper_tol_edge_included(self):
        # dur = target + tol exactly (2.3) → included under `>`, dropped `>=`
        beats = np.array([0.0, 0.5, 1.0, 1.5, 2.3])
        ev = LoopEvaluator()
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 4)), SR, 120.0)
        assert any(
            c.start_time == 0.0 and c.end_time == pytest.approx(2.3)
            for c in cands
        )

    # --- 725: `n_bars * bar_duration` → `/` ----------------------------------
    def test_grid_targets_are_bar_multiples(self):
        ev = LoopEvaluator()
        beats = np.arange(0.0, 10.0, 0.25)
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 12)), SR, 120.0)
        for c in cands:
            # every candidate must be a 1/2/4/8/16-bar duration ±tol
            assert any(
                abs(c.duration - n * 2.0) <= 0.31
                for n in (1, 2, 4, 8, 16)
            ), c.duration
        # mutant `/` yields target 0.5 for n_bars=1 → 0.5s candidates appear
        assert not any(abs(c.duration - 0.5) < 0.2 for c in cands)

    # --- 761/776: overlap_threshold default ---------------------------------
    def test_select_best_default_overlap_threshold(self):
        ev = LoopEvaluator()
        # 75% overlap: suppressed under default 0.5, kept under mutant 1.5
        scored = [_sc(0, 4, 0.9), _sc(1, 5, 0.8)]
        assert len(ev.select_best(scored)) == 1

    def test_evaluate_forwards_default_overlap_threshold(self):
        ev = LoopEvaluator()
        y = np.zeros(int(SR * 4))
        fake_scored = [_sc(0, 2, 0.9)]
        with (
            patch(f"{MOD}.librosa.load", return_value=(y, SR)),
            patch.object(LoopEvaluator, "_detect_bpm", return_value=120.0),
            patch.object(
                LoopEvaluator, "detect_candidates", return_value=[_cand(0, 2)]
            ),
            patch.object(
                LoopEvaluator, "score_candidates", return_value=fake_scored
            ),
            patch.object(
                LoopEvaluator, "select_best", return_value=fake_scored
            ) as sb,
        ):
            ev.evaluate("x.wav")
        assert sb.call_args.kwargs["overlap_threshold"] == 0.5
        assert sb.call_args.kwargs["n"] == 5
        assert sb.call_args.kwargs["min_score"] == 0.3

    # --- 790: `bpm <= 0` → `<= 1` in evaluate --------------------------------
    def test_evaluate_low_positive_bpm_kept(self):
        ev = LoopEvaluator()
        y = np.zeros(int(SR * 4))
        with (
            patch(f"{MOD}.librosa.load", return_value=(y, SR)),
            patch.object(LoopEvaluator, "_detect_bpm", return_value=0.5),
            patch.object(
                LoopEvaluator, "detect_candidates", return_value=[]
            ),
        ):
            r = ev.evaluate("x.wav")
        assert r.detected_bpm == 0.5
        assert "BPM detection failed; using 120 BPM fallback" not in r.issues

    # --- 802-804: beat_period guard and fallback ----------------------------
    def test_two_beat_median_not_fallback(self):
        # len==2: median diff 0.4 used; `>2` mutant falls back to 0.5
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.4])
        score = ev._score_beat_alignment(_cand(0.1, 0.4), beats)
        # real: start 1-0.1/0.4=0.75, end 1.0 → 0.875
        assert score == pytest.approx(0.875)

    def test_single_beat_fallback_period_value(self):
        # len==1 → period 0.5; `>=1` yields median([])=nan; `1.5` shifts score
        ev = LoopEvaluator()
        beats = np.array([0.0])
        score = ev._score_beat_alignment(_cand(0.1, 0.0), beats)
        # start: 1-0.1/0.5=0.8; end 1.0 → 0.9
        assert score == pytest.approx(0.9)

    # --- 806: `beat_times - start` → `+` -------------------------------------
    def test_beat_alignment_nonzero_start(self):
        ev = LoopEvaluator()
        beats = np.array([1.0, 1.5])
        # start on beat → dist 0; `+` gives min|beats+1.0|=2.0
        score = ev._score_beat_alignment(_cand(1.0, 1.5), beats)
        assert score == pytest.approx(1.0)

    # --- 814-816: end_score arithmetic ----------------------------------------
    def test_end_score_partial_distance(self):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.5])
        # end 0.1 off the 0.5 beat → end_dist 0.1, period 0.5 → 0.8
        score = ev._score_beat_alignment(_cand(0.0, 0.6), beats)
        # start 1.0; end 0.8 → 0.9. Mutants: 2-0.2→1.0, 1+0.2→1.0, 1-0.05→0.975
        assert score == pytest.approx(0.9)

    # --- 825: window floor 512 ------------------------------------------------
    def test_window_floor_512_at_low_sr(self):
        # sr=8000: int(0.05*8000)=400 → floor 512; mutant 513 needs len≥1026
        ev = LoopEvaluator()
        y = np.random.RandomState(0).rand(1024) * 0.01
        with patch(
            f"{MOD}.librosa.feature.mfcc",
            return_value=np.ones((13, 1)),
        ) as m:
            score = ev._score_spectral_similarity(y, 8000)
        assert m.call_count == 2
        assert all(c.kwargs["y"].shape == (512,) for c in m.call_args_list)
        assert score == pytest.approx(1.0)

    # --- 842: `candidate.bpm <= 0` → `<= 1` ------------------------------------
    def test_duration_quantization_low_positive_bpm(self):
        ev = LoopEvaluator()
        # bpm=0.5: bar=480s, duration 1s → bars_float≈0.002 → score≈0.998
        score = ev._score_duration_quantization(_cand(0, 1.0, bpm=0.5))
        assert score != 0.3

    # --- 857/859/860: n_bars list in duration_quantization --------------------
    @pytest.mark.parametrize(
        "bars,seconds",
        [(2, 4.0), (8, 16.0), (16, 32.0)],
    )
    def test_exact_bar_counts_score_one(self, bars, seconds):
        ev = LoopEvaluator()
        assert ev._score_duration_quantization(
            _cand(0, seconds, bpm=120.0)
        ) == pytest.approx(1.0)

    # --- 870/872: zero-crossing window arithmetic ------------------------------
    def test_window_exact_boundary_arithmetic(self):
        # sr=400: int(0.005*400)=2 (mutant /1001 → int(1.998)=1)
        ev = LoopEvaluator()
        y = np.ones(100)
        slices = []
        with patch(
            f"{MOD}.librosa.zero_crossings",
            side_effect=lambda seg, pad: slices.append(len(seg))
            or np.array([False]),
        ):
            ev._score_zero_crossings(y, 50, 90, 400)
        assert slices[0] == 2  # window=2: [50-1, 50+1) → len 2

    def test_window_floor_one(self):
        # sr=200: int(1.0)=1 → window 1; mutant max(...,2) → window 2
        ev = LoopEvaluator()
        y = np.ones(100)
        slices = []
        with patch(
            f"{MOD}.librosa.zero_crossings",
            side_effect=lambda seg, pad: slices.append(len(seg))
            or np.array([False]),
        ):
            ev._score_zero_crossings(y, 50, 90, 200)
        assert slices[0] == 0  # [50, 50+0) — window//2 == 0
        assert slices[1] == 0

    # --- 888: `score += 0.5` → `score =` ---------------------------------------
    def test_both_crossings_sum_to_one(self):
        ev = LoopEvaluator()
        y = np.ones(1000)
        y[190:210] = -1.0  # crossing near start
        y[790:810] = -1.0  # crossing near end
        assert ev._score_zero_crossings(y, 200, 800, SR) == pytest.approx(1.0)

    # --- 891: `e_lo = max(0, …)` → `max(1, …)` ----------------------------------
    def test_end_lo_clamps_to_zero(self):
        ev = LoopEvaluator()
        y = np.ones(100)
        slices = []
        with patch(
            f"{MOD}.librosa.zero_crossings",
            side_effect=lambda seg, pad: slices.append(seg.copy())
            or np.array([False]),
        ):
            ev._score_zero_crossings(y, 50, 0, SR)
        # end_sample=0: e_lo=max(0, -55)=0 → slice y[0:55]
        assert len(slices[1]) == 55
        assert slices[1][0] == y[0]

    # --- 921/922: mean_rms boundary -------------------------------------------
    def test_mean_rms_exactly_threshold_computes(self):
        # mean_rms ≈ 1e-10 boundary band: computing (not 0.3) pins `<`
        ev = LoopEvaluator()
        y = np.ones(1600) * 1.1e-10
        assert ev._score_rms_consistency(y) == pytest.approx(1.0)

    def test_mean_rms_above_threshold_computes(self):
        # mean_rms = 1.5e-10 ∈ [1e-10, 2e-10): real computes; `<2e-10` → 0.3
        ev = LoopEvaluator()
        y = np.ones(1600) * 1.5e-10
        assert ev._score_rms_consistency(y) == pytest.approx(1.0)

    # --- 937/938/939: mean_ioi boundary + return ------------------------------
    def test_mean_ioi_exactly_threshold_computes(self):
        ev = LoopEvaluator()
        onsets = np.array([0.0, 1e-10])
        with patch(
            f"{MOD}.librosa.onset.onset_detect", return_value=onsets
        ):
            # mean_ioi=1e-10: real computes cv=0 → 1.0; `<=` → 0.3
            assert ev._score_onset_regularity(np.zeros(100), SR) == 1.0

    def test_mean_ioi_below_threshold_returns_neutral(self):
        ev = LoopEvaluator()
        onsets = np.array([0.0, 5e-11])
        with patch(
            f"{MOD}.librosa.onset.onset_detect", return_value=onsets
        ):
            assert ev._score_onset_regularity(np.zeros(100), SR) == 0.3

    def test_mean_ioi_in_boundary_band(self):
        ev = LoopEvaluator()
        onsets = np.array([0.0, 1.5e-10])
        with patch(
            f"{MOD}.librosa.onset.onset_detect", return_value=onsets
        ):
            # mean_ioi=1.5e-10 ≥1e-10 → computes; `<2e-10` mutant → 0.3
            assert ev._score_onset_regularity(np.zeros(100), SR) == 1.0

    # --- 942/943: `1.0 - cv` in onset_regularity -------------------------------
    def test_onset_cv_arithmetic(self):
        ev = LoopEvaluator()
        onsets = np.array([0.0, 1.0, 3.0])  # iois [1,2], cv = 0.5/1.5
        cv = np.std([1.0, 2.0]) / np.mean([1.0, 2.0])
        with patch(
            f"{MOD}.librosa.onset.onset_detect", return_value=onsets
        ):
            assert ev._score_onset_regularity(
                np.zeros(100), SR
            ) == pytest.approx(_clamp(1.0 - cv))

    # --- 953/954: `+ 1e-10` epsilon sign/magnitude ------------------------------
    def test_spectral_stability_epsilon_sign(self):
        # Near-zero energy with nonzero flux: `-1e-10` makes the denominator
        # negative → ratio flips sign → clamped score differs
        ev = LoopEvaluator()
        S = np.array([[1e-10, 0.0], [1e-10, 0.0]])
        with patch(
            f"{MOD}.librosa.feature.melspectrogram", return_value=S
        ):
            score = ev._score_spectral_stability(np.zeros(100), SR)
        # mean=5e-11 → mean_energy=1.5e-10; flux=5e-11 → ratio≈0.333
        flux = np.mean(np.abs(np.diff(S, axis=1)))
        expected = _clamp(1.0 - flux / (np.mean(S) + 1e-10))
        assert score == pytest.approx(expected)

    # --- 984: `bar_duration > 0` → `> 1` in _make_candidate --------------------
    def test_make_candidate_sub_one_bar_duration(self):
        c = LoopEvaluator._make_candidate(0.0, 0.8, SR, 300.0, 0.8)
        assert c.duration_bars == pytest.approx(1.0)

    # --- 995: `shorter <= 0` → `<= 1` -------------------------------------------
    def test_overlap_ratio_short_durations(self):
        # shorter=0.5 ∈ (0,1]: real computes ratio; `<=1` returns 0.0
        a, b = _sc(0, 0.5, 0.9), _sc(0, 0.5, 0.8)
        assert LoopEvaluator._overlap_ratio(a, b) == pytest.approx(1.0)


class TestSurvivorKillsRound3:
    def test_clamp_hi_default_is_one(self):
        assert _clamp(1.5) == 1.0
        assert _clamp(-0.5) == 0.0

    def test_cosine_zero_norm_a_returns_zero(self):
        a = np.zeros(4)
        b = np.array([1.0, 2.0, 3.0, 4.0])
        assert _cosine_similarity(a, b) == 0.0

    def test_cosine_zero_norm_b_returns_zero(self):
        a = np.array([1.0, 2.0])
        b = np.zeros(2)
        assert _cosine_similarity(a, b) == 0.0

    def test_cosine_non_unit_vectors(self):
        a2 = np.array([1.0, 1.0])
        b2 = np.array([2.0, 0.0])
        # dot=2, |a|=√2, |b|=2 → 2/(2√2)=0.7071
        assert _cosine_similarity(a2, b2) == pytest.approx(2 / (2 * 2 ** 0.5))
        # norm_a/norm_b mutant: 2/(√2/2)=2.828→clamp 1.0 — use orthogonal-ish pair
        a3 = np.array([3.0, 0.0])
        b3 = np.array([1.0, 4.0])
        # dot=3, |a|=3, |b|=√17 → 3/(3√17)=0.2425
        assert _cosine_similarity(a3, b3) == pytest.approx(3 / (3 * 17 ** 0.5))

    def test_detect_pairs_start_at_i_plus_1(self, mocker):
        ev = LoopEvaluator()
        # 8 beats 0.5s apart (120bpm): 1-bar=2s pairs are 4 beats apart
        beats = np.arange(16) * 0.5
        mocker.patch.object(ev, "_get_beat_times", return_value=beats)
        cands = ev.detect_candidates(np.zeros(1), SR, 120.0)
        # i+2 mutant drops all j=i+1 pairs; assert adjacent-beat durations exist
        durs = {round(c.duration, 3) for c in cands}
        assert 2.0 in durs  # 4-beat gap = 1 bar at 120bpm
        # no candidate should have j < i (i-1 mutant gives negative/zero dur)
        assert all(c.duration > 0 for c in cands)

    def test_detect_exact_lower_tol_boundary(self, mocker):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.5, 1.0, 1.5, 1.7, 2.0, 2.5, 3.0])
        # 120bpm → bar 2s; tol=0.3 → lower bound 1.7; pair (0.0,1.7) dur==1.7
        # real `dur < 1.7` skips → dur==1.7 kept; `<=` mutant drops it
        mocker.patch.object(ev, "_get_beat_times", return_value=beats)
        cands = ev.detect_candidates(np.zeros(1), SR, 120.0)
        assert any(
            c.start_time == 0.0 and c.end_time == 1.7 for c in cands
        )

    def test_detect_target_dur_is_bar_multiple(self, mocker):
        ev = LoopEvaluator()
        beats = np.arange(20) * 0.5
        mocker.patch.object(ev, "_get_beat_times", return_value=beats)
        cands = ev.detect_candidates(np.zeros(1), SR, 120.0)
        # 1-bar target is 2.0s; `n_bars / bar_duration` mutant = 0.5s pairs
        pairs = {(c.start_time, c.end_time) for c in cands}
        assert (0.0, 2.0) in pairs
        durs = {c.duration for c in cands}
        assert 0.5 not in durs and 1.0 not in durs  # `/` mutant targets

    def test_max_raw_candidates_boundary(self, mocker):
        ev = LoopEvaluator(max_raw_candidates=2)
        beats = np.arange(40) * 0.5
        mocker.patch.object(ev, "_get_beat_times", return_value=beats)
        cands = ev.detect_candidates(np.zeros(1), SR, 120.0)
        assert len(cands) == 2  # `>=` stops at exactly 2; `>` lets a third in

    def test_max_raw_candidates_boundary_fallback_grid(self, mocker):
        ev = LoopEvaluator(max_raw_candidates=2)
        mocker.patch.object(
            ev, "_get_beat_times", return_value=np.array([0.0, 0.5])
        )
        # <4 beats → fixed-grid path; 10s audio fits >2 two-second candidates
        cands = ev.detect_candidates(np.zeros(10 * SR), SR, 120.0)
        assert len(cands) == 2

    def test_fallback_grid_targets_are_bar_multiples(self, mocker):
        ev = LoopEvaluator()
        mocker.patch.object(
            ev, "_get_beat_times", return_value=np.array([0.0, 0.5])
        )
        cands = ev.detect_candidates(np.zeros(10 * SR), SR, 120.0)
        # 120bpm → bar 2s; targets 2/4/8 (16 exceeds 10s audio)
        # `n_bars / bar_duration` mutant → 0.5/1/2/4/8 targets
        assert {c.duration for c in cands} == {2.0, 4.0, 8.0}

    def test_select_best_ranks_one_based(self):
        ev = LoopEvaluator()
        def mk(score, start):
            return ScoredLoopCandidate(
                candidate=LoopCandidate(
                    start_sample=0, end_sample=1,
                    start_time=start, end_time=start + 1,
                    duration=1.0, duration_bars=1.0, bpm=120.0,
                ),
                scores=LoopHeuristicScores(),
                overall_score=score,
            )

        # non-overlapping candidates so NMS keeps all three
        sel = ev.select_best(
            [mk(0.9, 0), mk(0.8, 10), mk(0.7, 20)], n=3
        )
        assert [s.rank for s in sel] == [1, 2, 3]

    def test_evaluate_loads_mono(self, mocker):
        ev = LoopEvaluator()
        load = mocker.patch(
            "src.core.loop_evaluator.librosa.load",
            return_value=(np.zeros(100), 22050),
        )
        ev.evaluate("x.wav")
        load.assert_called_once_with("x.wav", sr=None, mono=True)

    def test_evaluate_duration_is_seconds(self, mocker):
        ev = LoopEvaluator()
        mocker.patch(
            "src.core.loop_evaluator.librosa.load",
            return_value=(np.zeros(44100), 22050),
        )
        r = ev.evaluate("x.wav")
        assert r.duration == pytest.approx(2.0)

    def test_onset_regularity_neutral_below_two_onsets(self, mocker):
        ev = LoopEvaluator()
        mocker.patch(
            "src.core.loop_evaluator.librosa.onset.onset_detect",
            return_value=np.array([0.5]),
        )
        assert ev._score_onset_regularity(np.zeros(44100), SR) == pytest.approx(0.3)

    def test_detect_bpm_callable_on_class(self, mocker):
        # @staticmethod removal → instance becomes `y` and crashes differently
        mocker.patch(
            "src.core.loop_evaluator.librosa.beat.beat_track",
            return_value=(np.array([120.0]), np.array([1])),
        )
        assert LoopEvaluator._detect_bpm(np.zeros(100), 22050) == 120.0
