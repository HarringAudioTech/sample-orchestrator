"""Tests for the LoopEvaluator loop detection and scoring module."""

import dataclasses
import json
import os
from unittest.mock import patch

import librosa
import numpy as np
import pytest
import soundfile as sf

from src.core.loop_evaluator import (
    LoopCandidate,
    LoopDetectionResult,
    LoopEvaluator,
    LoopHeuristicScores,
    ScoredLoopCandidate,
    _clamp,
    _cosine_similarity,
)

# ---------------------------------------------------------------------------
# Fixtures – synthetic audio generators
# ---------------------------------------------------------------------------

SR = 22050  # sample rate shared by test helpers


def _sine_wave(freq: float, duration: float, sr: int = SR) -> np.ndarray:
    """Generate a pure sine tone."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return 0.5 * np.sin(2 * np.pi * freq * t)


def _click_track(bpm: float, duration: float, sr: int = SR) -> np.ndarray:
    """Generate a click track at a given BPM (one click per beat)."""
    beat_interval = 60.0 / bpm
    n_samples = int(sr * duration)
    y = np.zeros(n_samples, dtype=np.float32)
    click_len = min(int(0.005 * sr), 110)  # 5 ms click
    t = 0.0
    while t < duration:
        idx = int(t * sr)
        end = min(idx + click_len, n_samples)
        y[idx:end] = 0.8 * np.sin(2 * np.pi * 1000 * np.arange(end - idx) / sr)
        t += beat_interval
    return y


@pytest.fixture
def sine_wav(tmp_path):
    """Write a 4-second 440 Hz sine wave and return the path."""
    path = str(tmp_path / "sine.wav")
    y = _sine_wave(440.0, 4.0)
    sf.write(path, y, SR)
    return path


@pytest.fixture
def click_wav(tmp_path):
    """Write an 8-second click track at 120 BPM and return the path."""
    path = str(tmp_path / "click.wav")
    y = _click_track(120.0, 8.0)
    sf.write(path, y, SR)
    return path


@pytest.fixture
def repeating_wav(tmp_path):
    """A 4-bar repeating pattern (2 s per bar @ 120 BPM → 8 s total)."""
    bar_dur = 2.0  # 120 BPM, 4/4
    pattern = _sine_wave(440.0, bar_dur) + 0.3 * _click_track(120.0, bar_dur)
    y = np.tile(pattern, 4)
    path = str(tmp_path / "repeating.wav")
    sf.write(path, y, SR)
    return path


@pytest.fixture
def short_wav(tmp_path):
    """A very short file (0.1 s) below minimum loop duration."""
    path = str(tmp_path / "short.wav")
    y = _sine_wave(440.0, 0.1)
    sf.write(path, y, SR)
    return path


@pytest.fixture
def evaluator():
    return LoopEvaluator()


# ---------------------------------------------------------------------------
# Utility tests
# ---------------------------------------------------------------------------


class TestUtilities:
    def test_clamp_within_range(self):
        assert _clamp(0.5) == 0.5

    def test_clamp_below_zero(self):
        assert _clamp(-0.3) == 0.0

    def test_clamp_above_one(self):
        assert _clamp(1.5) == 1.0

    def test_clamp_normalizes_numpy_scalar_for_json(self) -> None:
        """Scores must remain serializable when a heuristic returns float32."""
        value = _clamp(np.float32(0.625))
        assert type(value) is float
        assert json.loads(json.dumps({"confidence": value})) == {"confidence": 0.625}

    def test_cosine_similarity_identical(self):
        v = np.array([1.0, 2.0, 3.0])
        assert _cosine_similarity(v, v) == pytest.approx(1.0, abs=0.01)

    def test_cosine_similarity_orthogonal(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert _cosine_similarity(a, b) == pytest.approx(0.0, abs=0.01)

    def test_cosine_similarity_zero_vector(self):
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 2.0])
        assert _cosine_similarity(a, b) == 0.0


# ---------------------------------------------------------------------------
# Candidate detection tests
# ---------------------------------------------------------------------------


class TestCandidateDetection:
    def test_produces_candidates_from_click_track(self, evaluator):
        y = _click_track(120.0, 8.0)
        candidates = evaluator.detect_candidates(y, SR, bpm=120.0)
        assert len(candidates) > 0

    def test_candidates_within_duration_bounds(self, evaluator):
        y = _click_track(120.0, 8.0)
        candidates = evaluator.detect_candidates(y, SR, bpm=120.0)
        for c in candidates:
            assert c.duration >= evaluator.min_loop_duration - 0.5
            assert c.duration <= evaluator.max_loop_duration + 0.5

    def test_fallback_grid_with_silence(self, evaluator):
        """Silence has no beats → should use fallback grid."""
        y = np.zeros(int(SR * 4.0), dtype=np.float32)
        candidates = evaluator.detect_candidates(y, SR, bpm=120.0)
        # Should still produce candidates from the grid
        assert len(candidates) > 0

    def test_respects_max_raw_candidates(self):
        evaluator = LoopEvaluator(max_raw_candidates=5)
        y = _click_track(120.0, 16.0)
        candidates = evaluator.detect_candidates(y, SR, bpm=120.0)
        assert len(candidates) <= 5

    def test_candidate_fields_populated(self, evaluator):
        y = _click_track(120.0, 8.0)
        candidates = evaluator.detect_candidates(y, SR, bpm=120.0)
        c = candidates[0]
        assert c.bpm == 120.0
        assert c.start_time >= 0.0
        assert c.end_time > c.start_time
        assert c.start_sample >= 0
        assert c.end_sample > c.start_sample
        assert c.duration > 0
        assert c.duration_bars > 0


class TestActiveRegionChunking:
    """silence_top_db restricts candidate search to non-silent regions."""

    @staticmethod
    def _tone_gap_tone() -> np.ndarray:
        tone = _sine_wave(440.0, 4.0)
        gap = np.zeros(int(SR * 4.0), dtype=np.float32)
        return np.concatenate([tone, gap, tone])

    def test_regions_split_on_silence(self):
        evaluator = LoopEvaluator(silence_top_db=40.0)
        y = self._tone_gap_tone()
        regions = evaluator._active_regions(y)
        assert len(regions) == 2
        assert regions[0][1] <= int(4.5 * SR)
        assert regions[1][0] >= int(7.5 * SR)

    def test_no_candidate_spans_the_gap(self):
        evaluator = LoopEvaluator(silence_top_db=40.0)
        y = self._tone_gap_tone()
        regions = evaluator._active_regions(y)
        candidates = evaluator.detect_candidates(y, SR, bpm=120.0)
        assert candidates
        for c in candidates:
            assert any(
                c.start_sample >= start and c.end_sample <= end
                for start, end in regions
            )

    def test_chunking_disabled_searches_whole_file(self):
        evaluator = LoopEvaluator(silence_top_db=None)
        y = self._tone_gap_tone()
        assert evaluator._active_regions(y) == [(0, len(y))]

    def test_all_silent_falls_back_to_whole_file(self):
        evaluator = LoopEvaluator(silence_top_db=40.0)
        y = np.zeros(int(SR * 4.0), dtype=np.float32)
        assert evaluator._active_regions(y) == [(0, len(y))]


# ---------------------------------------------------------------------------
# Individual heuristic tests
# ---------------------------------------------------------------------------


class TestBoundedCandidateSearch:
    """Exercise full-recording coverage and recurrence-aware retention."""

    @pytest.mark.parametrize("beat_grid", [False, True])
    def test_budget_preserves_late_regions_and_all_bar_lengths(
        self, beat_grid: bool
    ) -> None:
        """The scoring cap must not truncate the search at early one-bar loops."""
        sr = 8000
        evaluator = LoopEvaluator(max_raw_candidates=24)
        beats = np.arange(0.0, 128.5, 0.5) if beat_grid else np.array([])
        with patch.object(evaluator, "_get_beat_times", return_value=beats):
            candidates = evaluator.detect_candidates(np.zeros(sr * 128), sr, 120.0)
        assert len(candidates) == 24
        assert {round(c.duration_bars) for c in candidates} == {1, 2, 4, 8, 16}
        assert max(c.start_time for c in candidates) > 100
        assert len({c.candidate_id for c in candidates}) == len(candidates)

    @pytest.mark.parametrize("budget", [0, -1])
    def test_rejects_nonpositive_budget(self, budget: int) -> None:
        """A zero-size heap must not accidentally admit a candidate."""
        with pytest.raises(ValueError, match="max_raw_candidates"):
            LoopEvaluator(max_raw_candidates=budget)

    def test_recurrences_match_gain_variants_but_not_reordered_content(self) -> None:
        """Families compare ordered content rather than an average spectrum."""
        sr = 8000
        motif = np.concatenate(
            [_sine_wave(frequency, 0.5, sr) for frequency in (220, 330, 440, 660)]
        )
        reversed_motif = np.concatenate(
            [_sine_wave(frequency, 0.5, sr) for frequency in (660, 440, 330, 220)]
        )
        noise = np.random.default_rng(7).normal(0, 0.0001, len(motif))
        audio = np.concatenate([motif, motif * 0.65 + noise, reversed_motif, motif])
        evaluator = LoopEvaluator()
        with patch.object(evaluator, "_get_beat_times", return_value=np.array([])):
            candidates = evaluator.detect_candidates(audio, sr, 120.0)
        by_bounds = {(c.start_time, c.end_time): c for c in candidates}
        first, variant = by_bounds[(0.0, 2.0)], by_bounds[(2.0, 4.0)]
        assert first.family_id == variant.family_id
        assert variant.family_similarity > 0.97
        assert by_bounds[(4.0, 6.0)].family_id != first.family_id
        assert by_bounds[(0.0, 4.0)].family_id != first.family_id

    @pytest.mark.parametrize("threshold", [0.0, -0.1, 1.01, float("nan")])
    def test_rejects_invalid_similarity(self, threshold: float) -> None:
        """Similarity configuration has a meaningful cosine range."""
        with pytest.raises(ValueError, match="recurrence_similarity"):
            LoopEvaluator(recurrence_similarity=threshold)

    def test_anchors_prevent_transitive_family_drift(self) -> None:
        """A matches B and B matches C must not imply A matches C."""
        from src.core.loop_evaluator import _LoopCandidatePool, _LoopProposal

        pool = _LoopCandidatePool(12, recurrence_similarity=0.97)
        for index, angle in enumerate((0.0, np.pi / 15, 2 * np.pi / 15)):
            pool.add(
                _LoopProposal(
                    candidate=LoopEvaluator._make_candidate(
                        index * 2, index * 2 + 2, 100, 120, 2
                    ),
                    descriptor=np.array([np.cos(angle), np.sin(angle)]),
                    coarse_score=1.0 - index * 0.01,
                    duration_tier=1,
                    region=0,
                )
            )
        retained = pool.retained()
        assert retained[0].family_id == retained[1].family_id
        assert retained[0].family_id != retained[2].family_id
        assert all(c.family_similarity >= 0.97 for c in retained)
        assert [c.candidate_id for c in pool.retained()] == [
            c.candidate_id for c in retained
        ]

    def test_silence_does_not_claim_acoustic_recurrence(self) -> None:
        """Zero descriptors do not provide similarity evidence."""
        evaluator = LoopEvaluator()
        with patch.object(evaluator, "_get_beat_times", return_value=np.array([])):
            candidates = evaluator.detect_candidates(np.zeros(8000 * 8), 8000, 120.0)
        assert len({c.family_id for c in candidates}) == len(candidates)
        assert all(c.family_similarity is None for c in candidates)

    @pytest.mark.parametrize("capacity", [0, 1, 3, 11])
    def test_heap_matches_sorted_oracle_in_both_orders(self, capacity: int) -> None:
        """Bounded heap retention is independent of insertion order, including ties."""
        from src.core.loop_evaluator import _BoundedLoopHeap, _LoopProposal

        proposals = [
            _LoopProposal(
                candidate=LoopEvaluator._make_candidate(i * 2, i * 2 + 2, 100, 120, 2),
                descriptor=np.ones(16),
                coarse_score=float(i % 7),
                duration_tier=1,
                region=i % 8,
            )
            for i in range(40)
        ]
        expected = sorted(
            proposals,
            key=lambda p: (
                -p.coarse_score,
                p.candidate.start_sample,
                p.candidate.end_sample,
            ),
        )[:capacity]
        for order in (proposals, list(reversed(proposals))):
            heap = _BoundedLoopHeap(capacity)
            for proposal in order:
                heap.add(proposal)
                assert len(heap.best()) <= capacity
            assert [p.candidate.candidate_id for p in heap.best()] == [
                p.candidate.candidate_id for p in expected
            ]

    def test_pool_bounds_family_storage_and_admits_late_better_candidate(self) -> None:
        """Every tier is bounded while later high-quality material can displace early material."""
        from src.core.loop_evaluator import _LoopCandidatePool, _LoopProposal

        pool = _LoopCandidatePool(12, recurrence_similarity=0.97)
        for i in range(100):
            descriptor = np.zeros(128)
            descriptor[i] = 1
            pool.add(
                _LoopProposal(
                    candidate=LoopEvaluator._make_candidate(
                        i * 2, i * 2 + 2, 100, 120, 2
                    ),
                    descriptor=descriptor,
                    coarse_score=i / 100,
                    duration_tier=1,
                    region=min(7, i // 13),
                )
            )
            assert len(pool.families) <= 12
            assert all(len(group.occurrences.best()) <= 3 for group in pool.families)
            heaps = [pool.global_heap, *pool.durations.values(), *pool.regions.values()]
            heaps += [group.occurrences for group in pool.families]
            assert sum(len(heap.best()) for heap in heaps) <= 6 * pool.budget + 13
        retained = pool.retained()
        assert len(retained) == 12
        assert any(c.start_time == 198 for c in retained)

    def test_family_tier_preserves_a_variant_outside_global_top_k(self) -> None:
        """A flood of copies cannot crowd out a distinct musical idea."""
        from src.core.loop_evaluator import _LoopCandidatePool, _LoopProposal

        pool = _LoopCandidatePool(12, recurrence_similarity=0.97)
        for i in range(80):
            pool.add(
                _LoopProposal(
                    candidate=LoopEvaluator._make_candidate(
                        i * 2, i * 2 + 2, 100, 120, 2
                    ),
                    descriptor=np.array([1.0, 0.0]),
                    coarse_score=0.99,
                    duration_tier=1,
                    region=0,
                )
            )
        pool.add(
            _LoopProposal(
                candidate=LoopEvaluator._make_candidate(160, 162, 100, 120, 2),
                descriptor=np.array([0.0, 1.0]),
                coarse_score=0.9,
                duration_tier=1,
                region=0,
            )
        )
        retained = pool.retained()
        assert any(c.start_time == 160 for c in retained)
        assert len({c.family_id for c in retained}) == 2


class TestLoopRelationships:
    """Keep nested and recurring loop relationships available to product consumers."""

    @staticmethod
    def _scored(
        start: float, end: float, score: float, family: str
    ) -> ScoredLoopCandidate:
        """Build a scored occurrence with an explicit recurrence family."""
        candidate = LoopEvaluator._make_candidate(start, end, 100, 120, 2)
        candidate.family_id = family
        candidate.family_anchor_id = candidate.candidate_id
        candidate.family_similarity = 1.0
        return ScoredLoopCandidate(candidate, LoopHeuristicScores(), score)

    def test_nested_loops_are_not_suppressed_as_duplicates(self) -> None:
        """Different scales remain selectable even at the same source position."""
        scored = [
            self._scored(0, 2, 0.95, "short"),
            self._scored(0, 4, 0.94, "medium"),
            self._scored(0, 8, 0.93, "long"),
        ]
        selected = LoopEvaluator().select_best(scored, n=3)
        assert selected == scored

    @pytest.mark.parametrize(
        "alternative_score, expected", [(0.92, "other"), (0.5, "same")]
    )
    def test_family_diversity_does_not_force_large_quality_loss(
        self, alternative_score: float, expected: str
    ) -> None:
        """Promote an unseen family only within the quality window."""
        scored = [
            self._scored(0, 2, 0.95, "same"),
            self._scored(4, 6, 0.94, "same"),
            self._scored(8, 10, alternative_score, "other"),
        ]
        selected = LoopEvaluator().select_best(scored, n=2)
        assert selected[1].candidate.family_id == expected
        assert selected[0].overall_score >= selected[1].overall_score

    def test_result_keeps_unselected_occurrences_and_nearest_containers(self) -> None:
        """Versioned JSON metadata can resolve references to unexported alternatives."""
        evaluator = LoopEvaluator()
        scored = [
            self._scored(0, 2, 0.95, "family:loop:0:200"),
            self._scored(4, 6, 0.90, "family:loop:0:200"),
            self._scored(0, 4, 0.85, "family:loop:0:400"),
            self._scored(0, 8, 0.80, "family:loop:0:800"),
        ]
        scored[1].candidate.family_anchor_id = scored[0].candidate.candidate_id
        with (
            patch(
                "src.core.loop_evaluator.librosa.load",
                return_value=(np.zeros(800), 100),
            ),
            patch.object(evaluator, "_detect_bpm", return_value=120.0),
            patch.object(
                evaluator,
                "detect_candidates",
                return_value=[s.candidate for s in scored],
            ),
            patch.object(evaluator, "score_candidates", return_value=scored),
        ):
            result = evaluator.evaluate("source.wav", n=1)
        assert len(result.selected_candidates) == 1
        family = next(
            f for f in result.families if f.family_id == scored[0].candidate.family_id
        )
        assert family.member_candidate_ids == ["loop:0:200", "loop:400:600"]
        assert family.representative_candidate_id == "loop:0:200"
        parents = {
            edge.child_candidate_id: edge.parent_candidate_id
            for edge in result.containments
        }
        assert parents["loop:0:200"] == "loop:0:400"
        assert parents["loop:0:400"] == "loop:0:800"
        assert parents["loop:400:600"] == "loop:0:800"
        metadata = result.relationship_metadata(scored[0].candidate)
        assert metadata["schema_version"] == 1
        assert metadata["scope"] == "retained_candidates"
        assert metadata["parent"]["candidate_id"] == "loop:0:400"
        assert len(metadata["occurrences"]) == 2
        assert json.loads(json.dumps(metadata)) == metadata
        assert len(result.containments) < len(result.all_candidates)


class TestHeuristics:
    def test_beat_alignment_on_beat_scores_higher(self, evaluator):
        """A candidate aligned to beats should score higher than one off-beat."""
        y = _click_track(120.0, 8.0)
        beat_times = evaluator._get_beat_times(y, SR)
        if len(beat_times) < 4:
            pytest.skip("Not enough beats detected")

        # On-beat candidate
        on_beat = LoopCandidate(
            start_sample=int(beat_times[0] * SR),
            end_sample=int(beat_times[3] * SR),
            start_time=beat_times[0],
            end_time=beat_times[3],
            duration=beat_times[3] - beat_times[0],
            duration_bars=1.0,
            bpm=120.0,
        )
        # Off-beat candidate (shifted by half a beat)
        shift = 0.25  # 250 ms
        off_beat = LoopCandidate(
            start_sample=int((beat_times[0] + shift) * SR),
            end_sample=int((beat_times[3] + shift) * SR),
            start_time=beat_times[0] + shift,
            end_time=beat_times[3] + shift,
            duration=beat_times[3] - beat_times[0],
            duration_bars=1.0,
            bpm=120.0,
        )

        score_on = evaluator._score_beat_alignment(on_beat, beat_times)
        score_off = evaluator._score_beat_alignment(off_beat, beat_times)
        assert score_on > score_off

    def test_spectral_similarity_identical_boundaries(self, evaluator):
        """A repeating pattern should have high spectral similarity at boundaries."""
        bar = _sine_wave(440.0, 2.0)
        loop_audio = np.tile(bar, 2)
        score = evaluator._score_spectral_similarity(loop_audio, SR)
        assert score > 0.7

    def test_spectral_similarity_different_boundaries(self, evaluator):
        """Different tones at start and end should score lower than identical."""
        # Use widely separated frequencies so MFCCs diverge
        start = _sine_wave(200.0, 1.0)
        end = _sine_wave(4000.0, 1.0)
        loop_audio = np.concatenate([start, end])
        score_diff = evaluator._score_spectral_similarity(loop_audio, SR)
        # Identical boundaries for comparison
        identical = np.tile(_sine_wave(440.0, 1.0), 2)
        score_same = evaluator._score_spectral_similarity(identical, SR)
        assert score_diff < score_same

    def test_duration_quantization_exact_bars(self, evaluator):
        """Exactly 4 bars at 120 BPM → high score."""
        bar_dur = 2.0  # 120 BPM, 4/4
        c = LoopCandidate(
            start_sample=0,
            end_sample=int(4 * bar_dur * SR),
            start_time=0.0,
            end_time=4 * bar_dur,
            duration=4 * bar_dur,
            duration_bars=4.0,
            bpm=120.0,
        )
        score = evaluator._score_duration_quantization(c)
        assert score > 0.9

    def test_duration_quantization_fractional_bars(self, evaluator):
        """3.5 bars → lower score than whole bars."""
        bar_dur = 2.0
        c = LoopCandidate(
            start_sample=0,
            end_sample=int(3.5 * bar_dur * SR),
            start_time=0.0,
            end_time=3.5 * bar_dur,
            duration=3.5 * bar_dur,
            duration_bars=3.5,
            bpm=120.0,
        )
        score = evaluator._score_duration_quantization(c)
        assert score < 0.9

    def test_zero_crossings_sine_wave(self, evaluator):
        """A periodic sine should have a nearly continuous wraparound."""
        y = _sine_wave(440.0, 2.0)
        score = evaluator._score_zero_crossings(y, 0, len(y), SR)
        assert score > 0.99

    def test_nearby_crossings_do_not_hide_value_jump(self, evaluator):
        """Crossings near both ends must not conceal a discontinuous join."""
        y = _sine_wave(440.0, 2.0)
        y[0] = 0.5
        y[-1] = -0.5
        assert evaluator._score_zero_crossings(y, 0, len(y), SR) < 0.2

    def test_equal_values_with_opposite_slopes(self, evaluator):
        """Matching values alone do not make a slope reversal clean."""
        y = _sine_wave(440.0, 2.0)
        y[-100:] = y[:100][::-1]
        assert evaluator._score_zero_crossings(y, 0, len(y), SR) < 0.5

    def test_continuity_uses_only_selected_audio(self, evaluator):
        """Outside crossings cannot affect the selected join."""
        y = np.concatenate([np.ones(100), np.full(100, 0.4), -np.ones(100)])
        assert evaluator._score_zero_crossings(y, 100, 200, SR) == 1.0

    @pytest.mark.parametrize("length", [0, 1])
    def test_continuity_requires_two_samples(self, evaluator, length: int):
        """Insufficient audio cannot establish a slope."""
        y = np.zeros(length)
        assert evaluator._score_zero_crossings(y, 0, length, SR) == 0.0

    def test_rms_consistency_constant_tone(self, evaluator):
        """A constant-amplitude sine wave should have high RMS consistency."""
        loop = _sine_wave(440.0, 2.0)
        score = evaluator._score_rms_consistency(loop)
        assert score > 0.8

    def test_rms_consistency_with_spike(self, evaluator):
        """A loud spike should reduce RMS consistency."""
        loop = _sine_wave(440.0, 2.0)
        spike_start = len(loop) // 4
        loop[spike_start : spike_start + 500] = 5.0  # big spike
        score = evaluator._score_rms_consistency(loop)
        score_clean = evaluator._score_rms_consistency(_sine_wave(440.0, 2.0))
        assert score < score_clean

    def test_onset_regularity_click_track(self, evaluator):
        """Regular click track should score high for onset regularity."""
        loop = _click_track(120.0, 4.0)
        score = evaluator._score_onset_regularity(loop, SR)
        # Should be fairly high since onsets are regular
        assert score > 0.3

    def test_onset_regularity_silence(self, evaluator):
        """Silence (no onsets) → neutral score."""
        loop = np.zeros(int(SR * 2.0))
        score = evaluator._score_onset_regularity(loop, SR)
        assert score == pytest.approx(0.3)

    def test_spectral_stability_steady_tone(self, evaluator):
        """A steady sine tone should have high spectral stability."""
        loop = _sine_wave(440.0, 2.0)
        score = evaluator._score_spectral_stability(loop, SR)
        assert score > 0.5

    def test_boundary_masking_attack_start_decaying_end(self, evaluator):
        """Loop starting on an attack with a decaying tail should score high."""
        # Attack at the very start, exponential decay to the end
        n = int(SR * 1.0)
        t = np.arange(n) / SR
        loop = 0.8 * np.sin(2 * np.pi * 440 * t) * np.exp(-t * 4.0)
        score = evaluator._score_boundary_masking(loop, SR)
        assert score > 0.7

    def test_boundary_masking_truncated_attack_penalized(self, evaluator):
        """Loop ending mid-attack should score lower than one ending in decay."""
        n = int(SR * 1.0)
        t = np.arange(n) / SR
        decaying = 0.8 * np.sin(2 * np.pi * 440 * t) * np.exp(-t * 4.0)
        # Crescendo into the cut: the end lands mid-attack
        swelling = 0.8 * np.sin(2 * np.pi * 440 * t) * np.minimum(t * 8.0, 1.0)
        assert evaluator._score_boundary_masking(
            decaying, SR
        ) > evaluator._score_boundary_masking(swelling, SR)

    def test_boundary_masking_silence_is_neutral(self, evaluator):
        loop = np.zeros(int(SR * 2.0))
        assert evaluator._score_boundary_masking(loop, SR) == pytest.approx(0.3)

    def test_boundary_masking_tiny_audio_is_neutral(self, evaluator):
        loop = np.zeros(64)
        assert evaluator._score_boundary_masking(loop, SR) == pytest.approx(0.3)

    def test_repetition_support_saturates_at_three_occurrences(self, evaluator):
        """Three or more retained occurrences give full support, REPET-style."""
        c = LoopEvaluator._make_candidate(0, 2, SR, 120.0, 2.0)
        for count, expected in [(0, 0.0), (1, 1 / 3), (2, 2 / 3), (3, 1.0), (7, 1.0)]:
            c.recurrence_count = count
            assert evaluator._score_repetition_support(c) == pytest.approx(expected)

    def test_detected_family_members_report_recurrence_count(self, evaluator):
        """Retained occurrences of one motif share a count; singletons report 1."""
        sr = 8000
        motif = np.concatenate(
            [_sine_wave(frequency, 0.5, sr) for frequency in (220, 330, 440, 660)]
        )
        other = np.concatenate(
            [_sine_wave(frequency, 0.5, sr) for frequency in (660, 440, 330, 220)]
        )
        audio = np.concatenate([motif, motif, motif, other])
        with patch.object(evaluator, "_get_beat_times", return_value=np.array([])):
            candidates = evaluator.detect_candidates(audio, sr, 120.0)
        by_bounds = {(c.start_time, c.end_time): c for c in candidates}
        family_members = [
            by_bounds[key]
            for key in [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]
            if key in by_bounds
        ]
        assert len(family_members) >= 2
        assert all(c.recurrence_count == len(family_members) for c in family_members)
        if (6.0, 8.0) in by_bounds:
            assert by_bounds[(6.0, 8.0)].recurrence_count == 1

    def test_repetition_support_flows_into_overall_score(self, evaluator):
        """A recurring candidate outscores an identical non-recurring one."""
        y = _click_track(120.0, 8.0)
        candidates = evaluator.detect_candidates(y, SR, bpm=120.0)
        if not candidates:
            pytest.skip("No candidates produced")
        beat_times = evaluator._get_beat_times(y, SR)
        recurring = candidates[0]
        lone = dataclasses.replace(recurring, recurrence_count=1, family_id=None)
        recurring.recurrence_count = 3
        score_recurring = evaluator.score_candidate(recurring, y, SR, beat_times)
        score_lone = evaluator.score_candidate(lone, y, SR, beat_times)
        assert score_recurring.scores.repetition_support == 1.0
        assert score_lone.scores.repetition_support == pytest.approx(1 / 3)
        assert score_recurring.overall_score > score_lone.overall_score

    def test_periodic_recurrence_rewards_true_period(self, evaluator):
        """The actual repeating period should dominate a shifted lag."""
        from src.core.loop_evaluator import _BeatSpectrum

        sr = 8000
        motif = np.concatenate(
            [_sine_wave(frequency, 0.5, sr) for frequency in (220, 330, 440, 660)]
        )
        audio = np.tile(motif, 8)
        spectrum = _BeatSpectrum(audio, sr)
        true = LoopEvaluator._make_candidate(0, 2.0, sr, 120.0, 2.0)
        shifted = LoopEvaluator._make_candidate(0, 2.7, sr, 120.0, 2.0)
        score_true = evaluator._score_periodic_recurrence(true, spectrum)
        score_shifted = evaluator._score_periodic_recurrence(shifted, spectrum)
        assert score_true > 0.7
        assert score_true > score_shifted

    def test_periodic_recurrence_silence_is_neutral(self, evaluator):
        """A flat spectrum provides no periodicity evidence."""
        from src.core.loop_evaluator import _BeatSpectrum

        spectrum = _BeatSpectrum(np.zeros(8000 * 8), 8000)
        c = LoopEvaluator._make_candidate(0, 2.0, 8000, 120.0, 2.0)
        assert evaluator._score_periodic_recurrence(c, spectrum) == pytest.approx(0.3)

    def test_beat_spectrum_peaks_at_integer_multiples(self):
        """Integer multiples of the motif period accumulate peak energy."""
        from src.core.loop_evaluator import _BeatSpectrum

        sr = 8000
        motif = np.concatenate(
            [_sine_wave(frequency, 0.5, sr) for frequency in (220, 330, 440, 660)]
        )
        audio = np.tile(motif, 4)
        spectrum = _BeatSpectrum(audio, sr)
        period = int(round(2.0 * sr / spectrum.hop))
        assert spectrum.lag_excess(period) == pytest.approx(
            spectrum.reference_excess(), rel=0.3
        )
        assert spectrum.lag_excess(0) == 0.0
        assert spectrum.lag_excess(len(spectrum.lags)) == 0.0

    def test_median_template_ejects_nonconsensus_member(self, evaluator):
        """A family member far from the median model cannot claim the family."""
        from src.core.loop_evaluator import _LoopCandidatePool, _LoopProposal

        def proposal(index: int, descriptor: np.ndarray) -> _LoopProposal:
            return _LoopProposal(
                candidate=LoopEvaluator._make_candidate(
                    index * 2, index * 2 + 2, 100, 120, 2
                ),
                descriptor=descriptor,
                coarse_score=0.9,
                duration_tier=1,
                region=0,
            )

        group = [
            proposal(0, np.array([1.0, 0.0])),
            proposal(1, np.array([1.0, 0.0])),
            proposal(2, np.array([0.0, 1.0])),
        ]
        for item in group:
            item.candidate.family_anchor_id = group[0].candidate.candidate_id
            item.candidate.family_id = "family:anchor"
        pool = _LoopCandidatePool(12, recurrence_similarity=0.97)
        pool._apply_median_template(group)
        assert group[2].candidate.family_anchor_id == group[2].candidate.candidate_id
        assert group[2].candidate.recurrence_count == 1
        assert group[2].candidate.family_similarity == 1.0
        assert all(item.candidate.recurrence_count == 2 for item in group[:2])
        assert all(item.candidate.family_id == "family:anchor" for item in group[:2])
        assert all(item.candidate.family_similarity == 1.0 for item in group[:2])

    def test_median_template_ignores_small_and_degenerate_groups(self, evaluator):
        """Pairs keep anchor similarity; a zero template leaves members unchanged."""
        from src.core.loop_evaluator import _LoopCandidatePool, _LoopProposal

        def proposal(index: int, descriptor: np.ndarray) -> _LoopProposal:
            return _LoopProposal(
                candidate=LoopEvaluator._make_candidate(
                    index * 2, index * 2 + 2, 100, 120, 2
                ),
                descriptor=descriptor,
                coarse_score=0.9,
                duration_tier=1,
                region=0,
            )

        pool = _LoopCandidatePool(12, recurrence_similarity=0.97)
        pair = [proposal(0, np.array([1.0, 0.0])), proposal(1, np.array([0.0, 1.0]))]
        pool._apply_median_template(pair)
        assert pair[1].candidate.family_id is None
        zeros = [proposal(i, np.zeros(2)) for i in range(3)]
        pool._apply_median_template(zeros)
        assert all(item.candidate.family_similarity is None for item in zeros)

    def test_default_weights_sum_to_one(self):
        total = sum(LoopEvaluator().weights.values())
        assert total == pytest.approx(1.0)

    def test_weight_keys_match_heuristic_fields(self):
        assert set(LoopEvaluator().weights) == set(
            dataclasses.asdict(LoopHeuristicScores())
        )


# ---------------------------------------------------------------------------
# Overall scoring tests
# ---------------------------------------------------------------------------


class TestScoring:
    def test_overall_score_is_weighted_sum(self, evaluator):
        y = _click_track(120.0, 8.0)
        candidates = evaluator.detect_candidates(y, SR, bpm=120.0)
        if not candidates:
            pytest.skip("No candidates produced")

        beat_times = evaluator._get_beat_times(y, SR)
        scored = evaluator.score_candidate(candidates[0], y, SR, beat_times)

        # Manually compute expected
        expected = sum(
            evaluator.weights.get(name, 0.0) * getattr(scored.scores, name)
            for name in dataclasses.asdict(scored.scores)
        )
        assert scored.overall_score == pytest.approx(expected, abs=0.01)

    def test_score_candidates_returns_same_length(self, evaluator):
        y = _click_track(120.0, 8.0)
        candidates = evaluator.detect_candidates(y, SR, bpm=120.0)
        scored = evaluator.score_candidates(candidates, y, SR)
        assert len(scored) == len(candidates)


# ---------------------------------------------------------------------------
# Beat spectrum and median-template edge cases
# ---------------------------------------------------------------------------


class TestBeatSpectrumEdges:
    """Exercise failure and boundary paths in the REPET-style beat spectrum."""

    def test_mel_failure_yields_empty_spectrum(self) -> None:
        """A spectrogram failure must degrade to neutral scoring, not raise."""
        from src.core.loop_evaluator import _BeatSpectrum

        for error in (RuntimeError, ValueError, librosa.ParameterError):
            with patch(
                "src.core.loop_evaluator.librosa.feature.melspectrogram",
                side_effect=error("analysis failed"),
            ):
                spectrum = _BeatSpectrum(np.ones(8000), 8000)
            assert len(spectrum.lags) == 1
            assert spectrum.lag_excess(1) == 0.0
            assert spectrum.reference_excess() == 0.0

    @pytest.mark.parametrize("length", [0, 1, 100])
    def test_too_few_frames_yields_empty_spectrum(self, length: int) -> None:
        """Audio shorter than two spectrogram frames has no measurable lag."""
        from src.core.loop_evaluator import _BeatSpectrum

        spectrum = _BeatSpectrum(np.zeros(length), 8000)
        assert len(spectrum.lags) <= 1
        assert spectrum.lag_excess(1) == 0.0
        assert spectrum.reference_excess() == 0.0

    def test_silence_yields_zero_lags(self) -> None:
        """A silent recording normalizes to zeros instead of dividing by zero."""
        from src.core.loop_evaluator import _BeatSpectrum

        spectrum = _BeatSpectrum(np.zeros(8000 * 4), 8000)
        assert not np.any(spectrum.lags)
        assert spectrum.reference_excess() == 0.0

    def test_nan_lag_zero_normalizes_to_zeros(self) -> None:
        """NaN autocorrelation cannot propagate NaN into lag scores."""
        from src.core.loop_evaluator import _BeatSpectrum

        with patch(
            "src.core.loop_evaluator.librosa.feature.melspectrogram",
            return_value=np.full((32, 10), np.nan),
        ):
            spectrum = _BeatSpectrum(np.ones(8000), 8000)
        assert not np.any(spectrum.lags)
        assert spectrum.lag_excess(2) == 0.0
        assert spectrum.reference_excess() == 0.0

    def test_lag_excess_rejects_out_of_range_lags(self) -> None:
        """Lags below one frame or beyond the signal cannot accumulate energy."""
        from src.core.loop_evaluator import _BeatSpectrum

        spectrum = _BeatSpectrum(_click_track(120.0, 8.0, 8000), 8000)
        for lag in (0, -3, len(spectrum.lags), len(spectrum.lags) + 10):
            assert spectrum.lag_excess(lag) == 0.0

    def test_lag_excess_skips_multiple_beyond_signal_end(self) -> None:
        """A multiple landing exactly at the lag count is out of bounds."""
        from src.core.loop_evaluator import _BeatSpectrum

        spectrum = _BeatSpectrum(np.ones(8000), 8000)
        spectrum.lags = np.zeros(8)
        spectrum.lags[4] = 1.0
        # lag 4: k=1 centers on the peak, k=2 lands at index 8 and is skipped.
        # Window lags[1:8], half = 3: peak 1.0, mean 1/7, alignment 1.0.
        assert spectrum.lag_excess(4) == pytest.approx(1.0 - 1.0 / 7.0)

    def test_reference_excess_memoized(self) -> None:
        """The reference scan runs once even though scoring calls it per candidate."""
        from src.core.loop_evaluator import _BeatSpectrum

        spectrum = _BeatSpectrum(_click_track(120.0, 8.0, 8000), 8000)
        first = spectrum.reference_excess()
        spectrum.lags[:] = 0.0  # would change the result if recomputed
        assert spectrum.reference_excess() == first

    def test_score_periodic_recurrence_subframe_lag_is_neutral(self, evaluator) -> None:
        """A candidate shorter than one hop cannot be measured against lags."""
        from src.core.loop_evaluator import _BeatSpectrum

        spectrum = _BeatSpectrum(_click_track(120.0, 8.0, 8000), 8000)
        c = LoopEvaluator._make_candidate(0, 0.01, 8000, 120.0, 2.0)
        assert evaluator._score_periodic_recurrence(c, spectrum) == pytest.approx(0.3)

    def test_score_periodic_recurrence_beyond_signal_is_neutral(
        self, evaluator
    ) -> None:
        """A candidate longer than the recording has no measurable multiples."""
        from src.core.loop_evaluator import _BeatSpectrum

        spectrum = _BeatSpectrum(_click_track(120.0, 8.0, 8000), 8000)
        c = LoopEvaluator._make_candidate(0, 100.0, 8000, 120.0, 2.0)
        assert evaluator._score_periodic_recurrence(c, spectrum) == pytest.approx(0.3)

    def test_score_periodic_recurrence_flat_spectrum_is_neutral(
        self, evaluator
    ) -> None:
        """When no period achieves positive excess, scoring stays neutral."""
        from src.core.loop_evaluator import _BeatSpectrum

        spectrum = _BeatSpectrum(np.zeros(8000 * 4), 8000)
        c = LoopEvaluator._make_candidate(0, 2.0, 8000, 120.0, 2.0)
        assert evaluator._score_periodic_recurrence(c, spectrum) == pytest.approx(0.3)

    def test_score_candidates_builds_one_spectrum_for_all(self, evaluator) -> None:
        """The expensive beat spectrum is shared across a scoring batch."""
        from src.core.loop_evaluator import _BeatSpectrum

        y = _click_track(120.0, 8.0)
        candidates = evaluator.detect_candidates(y, SR, bpm=120.0)
        if not candidates:
            pytest.skip("No candidates produced")
        with patch(
            "src.core.loop_evaluator._BeatSpectrum", wraps=_BeatSpectrum
        ) as factory:
            evaluator.score_candidates(candidates, y, SR)
        assert factory.call_count == 1

    def test_score_candidate_builds_spectrum_when_not_provided(self, evaluator) -> None:
        """Single-candidate scoring still produces a valid periodic_recurrence."""
        y = _click_track(120.0, 8.0)
        candidates = evaluator.detect_candidates(y, SR, bpm=120.0)
        if not candidates:
            pytest.skip("No candidates produced")
        beat_times = evaluator._get_beat_times(y, SR)
        scored = evaluator.score_candidate(candidates[0], y, SR, beat_times)
        assert 0.0 <= scored.scores.periodic_recurrence <= 1.0


class TestMedianTemplateEdges:
    """Exercise eviction and degenerate paths in the median family model."""

    @staticmethod
    def _proposal(index: int, descriptor: np.ndarray):
        from src.core.loop_evaluator import _LoopProposal

        return _LoopProposal(
            candidate=LoopEvaluator._make_candidate(
                index * 2, index * 2 + 2, 100, 120, 2
            ),
            descriptor=descriptor,
            coarse_score=0.9,
            duration_tier=1,
            region=0,
        )

    def test_ejected_zero_descriptor_reports_no_similarity(self) -> None:
        """An ejected silent member cannot claim similarity to itself."""
        from src.core.loop_evaluator import _LoopCandidatePool

        group = [
            self._proposal(0, np.array([1.0, 0.0])),
            self._proposal(1, np.array([1.0, 0.0])),
            self._proposal(2, np.zeros(2)),
        ]
        pool = _LoopCandidatePool(12, recurrence_similarity=0.97)
        pool._apply_median_template(group)
        assert (
            group[2].candidate.family_id == f"family:{group[2].candidate.candidate_id}"
        )
        assert group[2].candidate.family_similarity is None
        assert group[2].candidate.recurrence_count == 1
        assert all(item.candidate.recurrence_count == 2 for item in group[:2])

    def test_partial_ejection_recounts_remaining_members(self) -> None:
        """A four-member family losing one outlier recounts three, not four."""
        from src.core.loop_evaluator import _LoopCandidatePool

        group = [
            self._proposal(0, np.array([1.0, 0.0])),
            self._proposal(1, np.array([1.0, 0.0])),
            self._proposal(2, np.array([1.0, 0.0])),
            self._proposal(3, np.array([0.0, 1.0])),
        ]
        pool = _LoopCandidatePool(12, recurrence_similarity=0.97)
        pool._apply_median_template(group)
        assert [item.candidate.recurrence_count for item in group] == [3, 3, 3, 1]
        assert all(
            item.candidate.family_similarity == pytest.approx(1.0) for item in group[:3]
        )

    def test_consensus_group_keeps_all_members(self) -> None:
        """Members consistent with the median template are all retained."""
        from src.core.loop_evaluator import _LoopCandidatePool

        group = [
            self._proposal(0, np.array([1.0, 0.0])),
            self._proposal(1, np.array([0.99, 0.1])),
            self._proposal(2, np.array([0.99, -0.1])),
        ]
        pool = _LoopCandidatePool(12, recurrence_similarity=0.97)
        pool._apply_median_template(group)
        assert all(item.candidate.recurrence_count == 3 for item in group)
        assert all(
            item.candidate.family_similarity is not None
            and item.candidate.family_similarity >= 0.97
            for item in group
        )

    def test_pair_groups_skip_median_pass(self) -> None:
        """Two members cannot form a median, so their fields stay untouched."""
        from src.core.loop_evaluator import _LoopCandidatePool

        group = [
            self._proposal(0, np.array([1.0, 0.0])),
            self._proposal(1, np.array([0.0, 1.0])),
        ]
        for item in group:
            item.candidate.family_similarity = 0.97
            item.candidate.recurrence_count = 2
        pool = _LoopCandidatePool(12, recurrence_similarity=0.97)
        pool._apply_median_template(group)
        assert all(item.candidate.family_similarity == 0.97 for item in group)
        assert all(item.candidate.recurrence_count == 2 for item in group)

    def test_empty_group_is_a_noop(self) -> None:
        """An empty member list cannot reach the median computation."""
        from src.core.loop_evaluator import _LoopCandidatePool

        pool = _LoopCandidatePool(12, recurrence_similarity=0.97)
        pool._apply_median_template([])


# ---------------------------------------------------------------------------
# Selection tests (pick best N)
# ---------------------------------------------------------------------------


class TestSelection:
    def _make_scored(self, start, end, score, bpm=120.0):
        c = LoopCandidate(
            start_sample=int(start * SR),
            end_sample=int(end * SR),
            start_time=start,
            end_time=end,
            duration=end - start,
            duration_bars=(end - start) / 2.0,
            bpm=bpm,
        )
        return ScoredLoopCandidate(
            candidate=c,
            scores=LoopHeuristicScores(),
            overall_score=score,
        )

    def test_select_best_returns_sorted(self, evaluator):
        scored = [
            self._make_scored(0, 2, 0.5),
            self._make_scored(4, 6, 0.9),
            self._make_scored(8, 10, 0.7),
        ]
        selected = evaluator.select_best(scored, n=3)
        assert [s.overall_score for s in selected] == [0.9, 0.7, 0.5]

    def test_select_best_respects_n(self, evaluator):
        scored = [self._make_scored(i * 4, i * 4 + 2, 0.8 - i * 0.1) for i in range(10)]
        selected = evaluator.select_best(scored, n=3)
        assert len(selected) <= 3

    def test_select_best_filters_min_score(self, evaluator):
        scored = [
            self._make_scored(0, 2, 0.1),
            self._make_scored(4, 6, 0.2),
            self._make_scored(8, 10, 0.8),
        ]
        selected = evaluator.select_best(scored, n=5, min_score=0.5)
        assert len(selected) == 1
        assert selected[0].overall_score == 0.8

    def test_select_best_suppresses_overlap(self, evaluator):
        """Two fully overlapping candidates → only the better one is selected."""
        scored = [
            self._make_scored(0, 4, 0.9),
            self._make_scored(0, 4, 0.7),  # exact overlap
        ]
        selected = evaluator.select_best(scored, n=5, overlap_threshold=0.5)
        assert len(selected) == 1
        assert selected[0].overall_score == 0.9

    def test_select_best_allows_non_overlapping(self, evaluator):
        """Non-overlapping candidates should both be selected."""
        scored = [
            self._make_scored(0, 2, 0.8),
            self._make_scored(4, 6, 0.7),
        ]
        selected = evaluator.select_best(scored, n=5, overlap_threshold=0.5)
        assert len(selected) == 2

    def test_ranks_are_assigned(self, evaluator):
        scored = [
            self._make_scored(0, 2, 0.6),
            self._make_scored(4, 6, 0.9),
        ]
        selected = evaluator.select_best(scored, n=5)
        assert selected[0].rank == 1
        assert selected[1].rank == 2


# ---------------------------------------------------------------------------
# Full evaluate() tests
# ---------------------------------------------------------------------------


class TestEvaluate:
    def test_evaluate_returns_result(self, evaluator, click_wav):
        result = evaluator.evaluate(click_wav)
        assert isinstance(result, LoopDetectionResult)
        assert result.sample_rate > 0
        assert result.duration > 0
        assert result.detected_bpm > 0

    def test_evaluate_with_repeating_pattern(self, evaluator, repeating_wav):
        result = evaluator.evaluate(repeating_wav, n=3)
        assert len(result.selected_candidates) > 0
        assert len(result.selected_candidates) <= 3
        # Best candidate should have a non-trivial score
        assert result.selected_candidates[0].overall_score > 0.0

    def test_evaluate_short_audio(self, evaluator, short_wav):
        """Very short audio may produce no valid candidates."""
        result = evaluator.evaluate(short_wav)
        # Either no candidates or they all have very low scores
        assert isinstance(result, LoopDetectionResult)

    def test_evaluate_nonexistent_file(self, evaluator):
        result = evaluator.evaluate("/nonexistent/file.wav")
        assert len(result.issues) > 0
        assert "Failed to load" in result.issues[0]

    def test_evaluate_n_greater_than_available(self, evaluator, sine_wav):
        """Requesting more candidates than available should not error."""
        result = evaluator.evaluate(sine_wav, n=100)
        assert len(result.selected_candidates) <= 100
        assert isinstance(result, LoopDetectionResult)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_zero_bpm(self, evaluator):
        """BPM of 0 should use fallback."""
        y = _sine_wave(440.0, 4.0)
        candidates = evaluator.detect_candidates(y, SR, bpm=0.0)
        # Uses fallback bar_duration of 2.0
        assert isinstance(candidates, list)

    def test_empty_audio(self, evaluator):
        y = np.array([], dtype=np.float32)
        candidates = evaluator.detect_candidates(y, SR, bpm=120.0)
        assert candidates == []

    def test_overlap_ratio_no_overlap(self, evaluator):
        a = ScoredLoopCandidate(
            candidate=LoopCandidate(0, SR, 0.0, 1.0, 1.0, 0.5, 120.0),
            scores=LoopHeuristicScores(),
        )
        b = ScoredLoopCandidate(
            candidate=LoopCandidate(3 * SR, 4 * SR, 3.0, 4.0, 1.0, 0.5, 120.0),
            scores=LoopHeuristicScores(),
        )
        assert LoopEvaluator._overlap_ratio(a, b) == 0.0

    def test_overlap_ratio_full_overlap(self, evaluator):
        a = ScoredLoopCandidate(
            candidate=LoopCandidate(0, 2 * SR, 0.0, 2.0, 2.0, 1.0, 120.0),
            scores=LoopHeuristicScores(),
        )
        b = ScoredLoopCandidate(
            candidate=LoopCandidate(0, 2 * SR, 0.0, 2.0, 2.0, 1.0, 120.0),
            scores=LoopHeuristicScores(),
        )
        assert LoopEvaluator._overlap_ratio(a, b) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Real-fixture tests
# ---------------------------------------------------------------------------

FIXTURES = os.path.join(os.path.dirname(__file__), "..", "..", "fixtures")
DRUM_LOOP = os.path.join(FIXTURES, "drum_loops", "WA_GP_Percussion_15_Wet_115BPM.wav")
HARMONIC_LOOP = os.path.join(
    FIXTURES, "harmonic_loops", "WA_GP_Synth_Bass_Pluck_Melody_01_115BPM_Gmin.wav"
)


class TestRealFixtures:
    """Evaluation against real loop recordings."""

    def test_evaluate_real_drum_loop(self, evaluator):
        result = evaluator.evaluate(DRUM_LOOP)
        assert result.duration == pytest.approx(16.7, abs=0.5)
        assert result.sample_rate == 44100
        assert not any("Failed to load" in i for i in result.issues)
        # Tempo detection on a 115 BPM percussion loop: allow octave errors
        bpm = result.detected_bpm
        assert bpm > 0
        while bpm > 200:
            bpm /= 2
        while bpm < 60:
            bpm *= 2
        assert bpm == pytest.approx(115.0, abs=6.0)
        assert len(result.selected_candidates) > 0
        top = result.selected_candidates[0]
        assert top.overall_score > 0.0

    def test_evaluate_real_harmonic_loop(self, evaluator):
        result = evaluator.evaluate(HARMONIC_LOOP)
        assert result.duration > 10.0
        assert not any("Failed to load" in i for i in result.issues)
        assert result.detected_bpm > 0

    def test_candidates_stay_inside_file_bounds(self, evaluator):
        result = evaluator.evaluate(DRUM_LOOP)
        for scored in result.selected_candidates:
            c = scored.candidate
            assert c.start_time >= 0.0
            assert c.end_time <= result.duration + 0.05
            assert c.start_time < c.end_time

    def test_clamp_to_bars_snaps_jittery_beats(self):
        sr = 8000
        # 120 BPM => 2.0s per bar; jitter beat times slightly off exact grid.
        beats = np.array([0.0, 0.51, 1.02, 1.49, 2.03, 2.51, 3.02, 3.48, 3.97])
        y = np.zeros(sr * 5, dtype=np.float32)

        ev_clamped = LoopEvaluator(clamp_to_bars=True)
        with patch.object(ev_clamped, "_get_beat_times", return_value=beats):
            clamped = ev_clamped.detect_candidates(y, sr, 120.0)
        assert clamped
        assert all(
            round(c.duration_bars, 6) in {1.0, 2.0, 4.0, 8.0, 16.0} for c in clamped
        )

        ev_raw = LoopEvaluator(clamp_to_bars=False)
        with patch.object(ev_raw, "_get_beat_times", return_value=beats):
            raw = ev_raw.detect_candidates(y, sr, 120.0)
        assert any(abs(c.duration_bars - 1.0) > 0.005 for c in raw)

    def test_real_harmonic_loop_exact_bar_length_after_render(self, tmp_path):
        from src.core.stages.slicing_stage import SlicingStage

        ev = LoopEvaluator(silence_top_db=40.0, clamp_to_bars=True)
        result = ev.evaluate(HARMONIC_LOOP, n=3)
        assert result.selected_candidates
        stage = SlicingStage()
        for scored in result.selected_candidates:
            c = scored.candidate
            n_bars = round(c.duration_bars)
            assert n_bars in {1, 2, 4, 8, 16}
            assert c.duration_bars == pytest.approx(n_bars, abs=1e-4)
            expected_samples = round(n_bars * 240.0 / result.detected_bpm * 44100)
            for crossfade_ms in (0.0, 10.0, 30.0):
                out_path = str(tmp_path / f"loop_{scored.rank}_{crossfade_ms}.wav")
                meta = stage.render_loop_file(
                    HARMONIC_LOOP,
                    out_path,
                    c.start_time,
                    c.end_time,
                    {"loop_crossfade_ms": crossfade_ms},
                )
                rendered_samples = sf.info(out_path).frames
                assert abs(rendered_samples - expected_samples) <= 1
                assert meta["overlap_samples"] == 0


class TestIntegerBpmSnappingAndOverride:
    @pytest.mark.parametrize("sr", [22050, 44100])
    @pytest.mark.parametrize("target_bpm", [120, 140])
    def test_detect_bpm_snaps_exact_integer_tempo(self, sr, target_bpm):
        y = _click_track(float(target_bpm), 12.0, sr=sr)
        info = LoopEvaluator._detect_bpm_info(y, sr)
        assert info["bpm"] == float(target_bpm)
        assert LoopEvaluator._detect_bpm(y, sr) == float(target_bpm)

    def test_detect_bpm_preserves_clearly_fractional_tempo(self):
        y = _click_track(123.5, 24.0, sr=22050)
        info = LoopEvaluator._detect_bpm_info(y, 22050)
        assert info["bpm"] == pytest.approx(123.5, abs=0.25)

    def test_evaluate_honors_bpm_override(self):
        ev = LoopEvaluator()
        y = _click_track(120.0, 8.0, sr=SR)
        with patch.object(ev, "_detect_bpm") as mock_detect:
            with patch("src.core.loop_evaluator.librosa.load", return_value=(y, SR)):
                result = ev.evaluate("dummy.wav", bpm_override=128.0)
        mock_detect.assert_not_called()
        assert result.detected_bpm == 128.0

    @pytest.mark.parametrize(
        "target_bpm",
        [82, 85, 95, 105, 115, 120, 125, 128, 135, 140, 141, 156, 160, 174, 185],
    )
    def test_global_comb_detects_wide_range_tempos(self, target_bpm):
        y = _click_track(float(target_bpm), 12.0, sr=22050)
        info = LoopEvaluator._detect_bpm_info(y, 22050)
        assert info["bpm"] == float(target_bpm)
        assert info["snapped"] is True
        assert info["confidence"] >= 0.5
        assert info["tempo_candidates"]
        assert info["tempo_candidates"][0]["bpm"] == float(target_bpm)
        assert info["grid_lock"] >= 0.6
        assert info["grid_error_ms"] is not None
        assert info["grid_drift_ms"] is not None
        assert info["grid_drift_ms"] < 6.0

    def test_verify_bpm_grid_alignment_distinguishes_locked_vs_wrong_tempo(self):
        sr = 22050
        y = _click_track(140.0, 12.0, sr=sr)
        hop = max(64, int(round(sr / 200.0)))
        env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
        env_sr = sr / hop
        good = LoopEvaluator._verify_bpm_grid_alignment(env, env_sr, 140.0)
        bad = LoopEvaluator._verify_bpm_grid_alignment(env, env_sr, 117.0)
        assert good["grid_lock"] > 0.7
        assert good["grid_drift_ms"] < 5.0
        assert bad["grid_lock"] < 0.3
        short = LoopEvaluator._verify_bpm_grid_alignment(np.zeros(10), env_sr, 120.0)
        assert short["grid_lock"] == 0.0
        assert short["grid_error_ms"] is None
        assert short["grid_drift_ms"] is None

    def test_global_comb_resists_dotted_eighth_94_alias_at_141(self):
        """A syncopated 141 BPM groove with strong 3/16 accents must resolve to 141, not 94 or 70.5."""
        sr = 22050
        bpm = 141.0
        step_sec = 60.0 / bpm / 4.0  # 16th-note grid
        dur = 16.0
        y = np.zeros(int(dur * sr), dtype=np.float32)
        n_hit = int(0.04 * sr)
        tt = np.arange(n_hit, dtype=np.float32) / sr
        kick = (
            0.8
            * np.sin(2.0 * np.pi * (55.0 + 70.0 * np.exp(-30.0 * tt)) * tt)
            * np.exp(-18.0 * tt)
        )
        accent = 0.65 * np.sin(2.0 * np.pi * 880.0 * tt) * np.exp(-35.0 * tt)
        step = 0
        while step * step_sec < dur - 0.05:
            idx = int(round(step * step_sec * sr))
            end = min(len(y), idx + n_hit)
            k = end - idx
            if step % 16 in (0, 6, 12):  # 3-step / dotted-eighth heavy pattern
                y[idx:end] += accent[:k]
            if step % 4 == 0:
                y[idx:end] += kick[:k]
            step += 1
        info = LoopEvaluator._detect_bpm_info(y, sr)
        assert info["bpm"] == 141.0
        assert info["confidence"] >= 0.45

    def test_get_beat_times_locks_to_explicit_bpm(self):
        ev = LoopEvaluator()
        with (
            patch(
                "src.core.loop_evaluator.librosa.beat.beat_track",
                return_value=(141.0, np.array([10, 20])),
            ) as mock_bt,
            patch(
                "src.core.loop_evaluator.librosa.frames_to_time",
                return_value=np.array([0.23, 0.66]),
            ),
        ):
            y = np.zeros(100, dtype=np.float32)
            out = ev._get_beat_times(y, SR, bpm=141.0)
        mock_bt.assert_called_once_with(y=y, sr=SR, bpm=141.0)
        assert list(out) == [0.23, 0.66]
