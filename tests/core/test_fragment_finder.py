"""Unit tests for the second-pass fractional-repeat fragment finder and tiled renderer."""

import struct
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from src.core.fragment_finder import (
    FragmentLoopFinder,
    is_excluded_start,
    perfect_loop_exclusion_zones,
)
from src.core.loop_evaluator import (
    LoopCandidate,
    LoopHeuristicScores,
    ScoredLoopCandidate,
)
from src.core.stages.slicing_stage import SlicingStage

SR = 22050


def _burst_motif(freqs: list[float], note_dur: float, sr: int = SR) -> np.ndarray:
    """Create a plucked tonal sequence with clear onsets."""
    chunks = []
    for f in freqs:
        n = int(round(note_dur * sr))
        t = np.arange(n) / sr
        env = np.exp(-3.0 * t / note_dur)
        chunks.append((0.5 * np.sin(2 * np.pi * f * t) * env).astype(np.float32))
    return np.concatenate(chunks)


def _scored_loop(start: float, end: float, score: float) -> ScoredLoopCandidate:
    dur = end - start
    cand = LoopCandidate(
        start_sample=round(start * SR),
        end_sample=round(end * SR),
        start_time=start,
        end_time=end,
        duration=dur,
        duration_bars=dur / 2.0,
        bpm=120.0,
    )
    return ScoredLoopCandidate(
        candidate=cand, scores=LoopHeuristicScores(), overall_score=score
    )


class TestExclusionZones:
    def test_first_90_percent_of_all_valid_perfect_loops_excluded(self):
        # Includes both a high-scoring loop and a lower valid (>= min_score) unchosen loop,
        # plus one below min_score which should NOT exclude fragments.
        candidates = [
            _scored_loop(0.0, 10.0, 0.85),
            _scored_loop(12.0, 16.0, 0.35),
            _scored_loop(18.0, 22.0, 0.20),
        ]
        zones = perfect_loop_exclusion_zones(candidates, min_score=0.30)
        assert zones == [(0.0, 9.0), (12.0, 15.6)]

        # Inside first 90% => excluded
        assert is_excluded_start(0.0, zones) is True
        assert is_excluded_start(8.999, zones) is True
        assert is_excluded_start(12.5, zones) is True
        assert is_excluded_start(15.59, zones) is True

        # At or past 90% => eligible
        assert is_excluded_start(9.0, zones) is False
        assert is_excluded_start(9.5, zones) is False
        assert is_excluded_start(15.6, zones) is False

        # Inside sub-threshold loop => eligible
        assert is_excluded_start(18.5, zones) is False

    def test_finder_skips_starts_inside_excluded_zones(self):
        # 120 BPM => beat=0.5s, bar=2.0s. Build two 3-beat (1.5s) motifs back to back.
        motif = _burst_motif([261.63, 329.63, 392.00], 0.5)
        y = np.tile(motif, 4)
        finder = FragmentLoopFinder(
            min_bars=1, max_bars=4, min_score=0.1, silence_top_db=None
        )
        # Exclude [0.0, 3.0) so all eligible starts must be >= 3.0s.
        found = finder.find_fragments(y, SR, 120.0, excluded_zones=[(0.0, 3.0)])
        assert found
        assert all(sc.candidate.start_time >= 3.0 for sc in found)


class TestFragmentDiscoveryAndStretch:
    def test_finds_fractional_repeat_for_3_beat_motif_into_2_or_4_bars(self):
        # 120 BPM => 0.5s/beat, 2.0s/bar. Three-beat (1.5s) motif tiles fractionally
        # into 2 bars (4.0s = 2.67x) and 4 bars (8.0s = 5.33x).
        motif = _burst_motif([261.63, 329.63, 392.00], 0.5)
        y = np.tile(motif, 3)
        finder = FragmentLoopFinder(
            min_bars=2,
            max_bars=8,
            min_score=0.2,
            max_candidates=8,
            allow_marginal_stretch=False,
            silence_top_db=None,
        )
        found = finder.find_fragments(y, SR, 120.0)
        assert found
        assert all(sc.candidate.target_bars in {2, 4, 8} for sc in found)
        assert all(sc.candidate.stretch_factor == pytest.approx(1.0) for sc in found)
        assert any(sc.candidate.repeat_count > 1.1 for sc in found)

    def test_marginal_stretch_and_seam_slide_gated_by_flag(self):
        # 120 BPM => 0.5s/beat, 2.0s/bar. Use a slightly off-grid 0.515s beat (+3% drift)
        # so onset-to-onset fragments need marginal micro-stretch or seam-note slide.
        motif = _burst_motif([261.63, 329.63, 392.00], 0.515)
        y = np.tile(motif, 3)
        fake_onsets = np.array([0.0, 0.515, 1.03, 1.545, 2.06, 2.575, 3.09])
        fake_frames = (fake_onsets * SR / 512).astype(int)
        fake_env = np.ones(int(fake_frames.max()) + 10, dtype=np.float32)

        finder_off = FragmentLoopFinder(
            min_bars=2,
            max_bars=4,
            min_score=0.0,
            max_candidates=12,
            allow_marginal_stretch=False,
            silence_top_db=None,
        )
        finder_on = FragmentLoopFinder(
            min_bars=2,
            max_bars=4,
            min_score=0.0,
            max_candidates=24,
            max_raw_candidates=200,
            allow_marginal_stretch=True,
            silence_top_db=None,
        )
        with patch.object(
            FragmentLoopFinder,
            "_detect_onsets",
            return_value=(fake_frames, fake_env, fake_onsets),
        ):
            off_results = finder_off.find_fragments(y, SR, 120.0)
            on_results = finder_on.find_fragments(y, SR, 120.0)

        assert all(
            sc.candidate.stretch_factor == pytest.approx(1.0)
            and sc.candidate.seam_slide_source_end is None
            for sc in off_results
        )
        assert any(
            abs(sc.candidate.stretch_factor - 1.0) > 0.003
            or sc.candidate.seam_slide_source_end is not None
            for sc in on_results
        )


class TestTiledAndStretchedRendering:
    def test_render_tiled_loop_exact_length_unstretched_stretched_and_slid(
        self, tmp_path
    ):
        stage = SlicingStage()
        sr = 44100
        y = _burst_motif([261.63, 329.63, 392.00, 440.00], 0.5, sr=sr)
        src_path = str(tmp_path / "src.wav")
        sf.write(src_path, y, sr)
        target_dur = 4.0  # 2 bars at 120 BPM
        target_samples = round(target_dur * sr)

        cases = [
            ("direct", {"target_duration": target_dur, "loop_crossfade_ms": 10.0}),
            (
                "stretched",
                {
                    "target_duration": target_dur,
                    "stretch_factor": 1.03,
                    "loop_crossfade_ms": 10.0,
                },
            ),
            (
                "slid",
                {
                    "target_duration": target_dur,
                    "stretch_factor": 1.0,
                    "seam_slide_source_end": 1.02,
                    "loop_crossfade_ms": 10.0,
                },
            ),
        ]
        for label, params in cases:
            out_path = str(tmp_path / f"{label}.wav")
            meta = stage.render_loop_file(src_path, out_path, 0.0, 1.5, params)
            info = sf.info(out_path)
            assert info.frames == target_samples, label
            assert meta["duration"] == pytest.approx(target_dur, abs=1 / sr)
            assert meta["overlap_samples"] == 0
            assert meta["loop_start"] == 0
            assert meta["loop_end"] == target_samples - 1
            raw = open(out_path, "rb").read()
            idx = raw.find(b"smpl")
            assert idx != -1
            loop_start, loop_end = struct.unpack(
                "<II", raw[idx + 8 + 36 + 8 : idx + 8 + 36 + 16]
            )
            assert (loop_start, loop_end) == (0, target_samples - 1)
