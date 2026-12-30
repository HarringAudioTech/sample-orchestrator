"""Second-pass onset-to-onset fractional-repeat fragment finder.

Rescues scrap material outside the first 90% of found perfect loops by tiling
arbitrary onset-to-onset fragments (optionally with marginal time-stretch or
localized seam-note sliding via librubberband / pedalboard) to exact {1, 2, 4, 8}
bar durations.
"""

from __future__ import annotations

import dataclasses
import heapq
import logging
from collections.abc import Sequence
from dataclasses import field
from itertools import count

import audioread
import librosa
import numpy as np

from src.core.loop_evaluator import (
    LoopEvaluator,
    ScoredLoopCandidate,
    _clamp,
    _LoopSearchFeatures,
)
from src.core.musical_heuristics import (
    HarmonicProfile,
    evaluate_musical_coherence,
    score_harmonic_similarity,
)

logger = logging.getLogger(__name__)

TARGET_BAR_COUNTS: tuple[int, ...] = (1, 2, 4, 8)
MUSICAL_BEAT_FRACTIONS: tuple[float, ...] = (2.0, 3.0, 3.5, 5.0, 6.0, 7.0, 12.0)

FRAGMENT_WEIGHTS: dict[str, float] = {
    "internal_seam_continuity": 0.12,
    "reset_seam_continuity": 0.18,
    "spectral_continuity": 0.14,
    "boundary_masking": 0.14,
    "rms_energy_consistency": 0.08,
    "harmonic_similarity": 0.14,
    "musical_coherence": 0.12,
    "stretch_cleanliness": 0.08,
}


@dataclasses.dataclass
class FragmentLoopCandidate:
    """A single onset-to-onset fragment tiled to a whole-bar target duration."""

    start_sample: int
    end_sample: int
    start_time: float
    end_time: float
    fragment_duration: float
    target_bars: int
    target_duration: float
    repeat_count: float
    bpm: float
    stretch_factor: float = 1.0
    seam_slide_source_end: float | None = None
    seam_slide_ratio: float = 1.0

    @property
    def candidate_id(self) -> str:
        """Return a deterministic ID scoped to source bounds, target bars, and stretch."""
        return (
            f"frag:{self.start_sample}:{self.end_sample}:"
            f"{self.target_bars}:{round(self.stretch_factor, 4)}"
        )


@dataclasses.dataclass
class FragmentLoopScores:
    """Individual heuristic scores for a fractional-repeat fragment (0.0–1.0)."""

    internal_seam_continuity: float = 0.0
    reset_seam_continuity: float = 0.0
    spectral_continuity: float = 0.0
    boundary_masking: float = 0.0
    rms_energy_consistency: float = 0.0
    harmonic_similarity: float = 0.0
    musical_coherence: float = 0.0
    stretch_cleanliness: float = 0.0


@dataclasses.dataclass
class ScoredFragmentCandidate:
    """A fragment candidate paired with its heuristic scores and rank."""

    candidate: FragmentLoopCandidate
    scores: FragmentLoopScores
    overall_score: float = 0.0
    issues: list[str] = field(default_factory=list)
    rank: int = 0
    musical_scores: dict[str, float] = field(default_factory=dict)


def perfect_loop_exclusion_zones(
    all_candidates: Sequence[ScoredLoopCandidate],
    min_score: float,
) -> list[tuple[float, float]]:
    """Return [start, start + 0.90 * duration) zones for all valid perfect loops."""
    return [
        (
            sc.candidate.start_time,
            sc.candidate.start_time + 0.90 * sc.candidate.duration,
        )
        for sc in all_candidates
        if sc.overall_score >= min_score and sc.candidate.duration > 0
    ]


def is_excluded_start(
    start_time: float,
    excluded_zones: Sequence[tuple[float, float]],
) -> bool:
    """Return True when a fragment start falls inside any excluded perfect-loop zone."""
    return any(lo <= start_time < hi for lo, hi in excluded_zones)


class _FragmentProposalHeap:
    """Bounded min-heap retaining the top-K cheap fragment proposals."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._entries: list[
            tuple[tuple[float, int, int], int, FragmentLoopCandidate]
        ] = []
        self._sequence = count()

    def add(self, coarse_score: float, candidate: FragmentLoopCandidate) -> None:
        priority = (coarse_score, -candidate.start_sample, -candidate.end_sample)
        entry = (priority, next(self._sequence), candidate)
        if len(self._entries) < self.capacity:
            heapq.heappush(self._entries, entry)
        elif self.capacity and priority > self._entries[0][0]:
            heapq.heapreplace(self._entries, entry)

    def best(self) -> list[FragmentLoopCandidate]:
        return [entry[2] for entry in sorted(self._entries, reverse=True)]


def _select_region_onsets(
    onset_frames: np.ndarray,
    onset_env: np.ndarray,
    onset_times: np.ndarray,
    reg_start: float,
    reg_end: float,
    min_spacing_s: float = 0.12,
    max_onsets: int = 120,
) -> np.ndarray:
    """Filter onsets in one active region by minimum spacing and envelope strength."""
    mask = (onset_times >= reg_start) & (onset_times <= reg_end)
    frames = onset_frames[mask]
    times = onset_times[mask]
    if len(times) == 0:
        return np.array([], dtype=np.float64)

    strengths = np.array(
        [float(onset_env[min(max(int(f), 0), len(onset_env) - 1)]) for f in frames],
        dtype=np.float64,
    )
    # Keep the strongest peak within each min_spacing_s window.
    order = np.argsort(-strengths)
    kept_indices: list[int] = []
    for idx in order:
        t = float(times[idx])
        if all(abs(t - float(times[k])) >= min_spacing_s for k in kept_indices):
            kept_indices.append(int(idx))
            if len(kept_indices) >= max_onsets:
                break
    kept_indices.sort(key=lambda idx: float(times[idx]))
    return times[kept_indices]


class FragmentLoopFinder:
    """Finds onset-to-onset fragments that tile cleanly into {1, 2, 4, 8} bars."""

    def __init__(
        self,
        min_bars: int = 1,
        max_bars: int = 4,
        max_candidates: int = 8,
        min_score: float = 0.3,
        max_raw_candidates: int = 120,
        max_stretch_ratio: float = 0.05,
        allow_marginal_stretch: bool = True,
        silence_top_db: float | None = 40.0,
        exhaustive: bool = False,
        micro_jitter_ms: float = 75.0,
    ) -> None:
        if max_raw_candidates < 1:
            raise ValueError("max_raw_candidates must be positive")
        if max_stretch_ratio < 0 or max_stretch_ratio > 0.2:
            raise ValueError("max_stretch_ratio must be in [0, 0.2]")
        self.min_bars = min_bars
        self.max_bars = max_bars
        self.max_candidates = max_candidates
        self.min_score = min_score
        self.max_raw_candidates = max_raw_candidates
        self.max_stretch_ratio = max_stretch_ratio
        self.allow_marginal_stretch = allow_marginal_stretch
        self.silence_top_db = silence_top_db
        self.exhaustive = exhaustive
        self.micro_jitter_ms = micro_jitter_ms

    def _detect_onsets(
        self, y: np.ndarray, sr: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Detect backtracked onset times and strength envelope once per recording."""
        if len(y) < 512:
            empty = np.array([], dtype=np.float64)
            return np.array([], dtype=int), empty, empty
        try:
            onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            onset_frames = librosa.onset.onset_detect(
                onset_envelope=onset_env, sr=sr, backtrack=True
            )
            onset_times = librosa.frames_to_time(onset_frames, sr=sr)
            return onset_frames, onset_env, onset_times
        except (RuntimeError, ValueError, librosa.ParameterError):
            empty = np.array([], dtype=np.float64)
            return np.array([], dtype=int), empty, empty

    def find_fragments(
        self,
        y: np.ndarray,
        sr: int,
        bpm: float,
        excluded_zones: Sequence[tuple[float, float]] = (),
    ) -> list[ScoredFragmentCandidate]:
        """Search active regions for scrap-material fragments outside excluded zones."""
        if sr <= 0:
            raise ValueError("sr must be positive")
        if len(y) == 0:
            return []
        if bpm <= 0:
            bpm = 120.0

        bar_duration = 240.0 / bpm
        beat_duration = bar_duration / 4.0
        target_bars_list = [
            b for b in TARGET_BAR_COUNTS if self.min_bars <= b <= self.max_bars
        ]
        if not target_bars_list:
            return []

        evaluator = LoopEvaluator(silence_top_db=self.silence_top_db)
        regions = evaluator._active_regions(y)
        onset_frames, onset_env, onset_times = self._detect_onsets(y, sr)
        if len(onset_times) < 2:
            return []

        features = _LoopSearchFeatures(y, sr)
        heap = _FragmentProposalHeap(self.max_raw_candidates)
        min_frag_dur = max(0.25, 0.5 * beat_duration)
        max_frag_dur = max(target_bars_list) * bar_duration / 1.05

        for reg_start_sample, reg_end_sample in regions:
            reg_start = reg_start_sample / sr
            reg_end = reg_end_sample / sr
            region_onsets = _select_region_onsets(
                onset_frames, onset_env, onset_times, reg_start, reg_end
            )
            if len(region_onsets) < 2:
                continue

            for i in range(len(region_onsets) - 1):
                start_t = float(region_onsets[i])
                if is_excluded_start(start_t, excluded_zones):
                    continue
                start_sample = max(0, min(round(start_t * sr), len(y) - 1))

                for j in range(i + 1, len(region_onsets)):
                    end_t = float(region_onsets[j])
                    frag_dur = end_t - start_t
                    if frag_dur < min_frag_dur:
                        continue
                    if frag_dur >= max_frag_dur:
                        break
                    end_sample = max(start_sample + 2, min(round(end_t * sr), len(y)))
                    if end_sample <= start_sample + 1:
                        continue

                    internal_onsets = region_onsets[i + 1 : j]
                    mock_cand = evaluator._make_candidate(
                        start_t, end_t, sr, bpm, bar_duration
                    )
                    mock_cand.end_sample = min(mock_cand.end_sample, len(y))
                    if mock_cand.end_sample <= mock_cand.start_sample:
                        continue
                    _, boundary_sim = features.describe(mock_cand)

                    for n_bars in target_bars_list:
                        target_dur = n_bars * bar_duration
                        if target_dur <= frag_dur * 1.05:
                            continue

                        # Case A: direct fractional repeat (stretch_factor = 1.0)
                        full_reps = int(target_dur // frag_dur)
                        rem = target_dur - full_reps * frag_dur
                        if rem < 0.005 or rem >= 0.12:
                            rem_bonus = 0.12 if rem < 0.005 else 0.04
                            coarse = 0.78 * boundary_sim + rem_bonus
                            cand = FragmentLoopCandidate(
                                start_sample=start_sample,
                                end_sample=end_sample,
                                start_time=start_t,
                                end_time=end_t,
                                fragment_duration=frag_dur,
                                target_bars=n_bars,
                                target_duration=target_dur,
                                repeat_count=target_dur / frag_dur,
                                bpm=bpm,
                                stretch_factor=1.0,
                            )
                            heap.add(coarse, cand)

                            # Optional localized seam-note slide variant.
                            if (
                                self.allow_marginal_stretch
                                and rem >= 0.12
                                and len(internal_onsets) > 0
                            ):
                                slide_cand = self._maybe_seam_slide_candidate(
                                    start_sample=start_sample,
                                    end_sample=end_sample,
                                    start_t=start_t,
                                    end_t=end_t,
                                    frag_dur=frag_dur,
                                    n_bars=n_bars,
                                    target_dur=target_dur,
                                    rem=rem,
                                    bpm=bpm,
                                    internal_onsets=internal_onsets,
                                )
                                if slide_cand is not None:
                                    slide_penalty = 0.3 * abs(
                                        slide_cand.seam_slide_ratio - 1.0
                                    )
                                    heap.add(
                                        0.78 * boundary_sim + 0.10 - slide_penalty,
                                        slide_cand,
                                    )

                        # Case B: marginal uniform micro-stretch to an ideal repeat grid
                        if self.allow_marginal_stretch and self.max_stretch_ratio > 0:
                            stretch_cand = self._maybe_micro_stretch_candidate(
                                start_sample=start_sample,
                                end_sample=end_sample,
                                start_t=start_t,
                                end_t=end_t,
                                frag_dur=frag_dur,
                                n_bars=n_bars,
                                target_dur=target_dur,
                                beat_duration=beat_duration,
                                bpm=bpm,
                            )
                            if stretch_cand is not None:
                                stretch_penalty = 0.5 * abs(
                                    stretch_cand.stretch_factor - 1.0
                                )
                                heap.add(
                                    0.78 * boundary_sim + 0.08 - stretch_penalty,
                                    stretch_cand,
                                )

        retained = heap.best()
        if not retained:
            return []

        harmonic_profile = HarmonicProfile(y, sr)
        scored = [
            self._score_fragment(c, y, sr, evaluator, harmonic_profile)
            for c in retained
        ]
        return self._select_best(scored, bpm=bpm)

    def _maybe_seam_slide_candidate(
        self,
        start_sample: int,
        end_sample: int,
        start_t: float,
        end_t: float,
        frag_dur: float,
        n_bars: int,
        target_dur: float,
        rem: float,
        bpm: float,
        internal_onsets: np.ndarray,
    ) -> FragmentLoopCandidate | None:
        """Snap the reset remainder onto a nearby internal onset with bounded slide."""
        target_reset = start_t + rem
        nearest_idx = int(np.argmin(np.abs(internal_onsets - target_reset)))
        onset_t = float(internal_onsets[nearest_idx])
        offset = abs(onset_t - target_reset)
        max_offset = min(0.08, self.max_stretch_ratio * rem)
        if offset < 0.002 or offset > max_offset or (onset_t - start_t) < 0.12:
            return None
        slide_ratio = (onset_t - start_t) / rem
        if abs(slide_ratio - 1.0) > self.max_stretch_ratio:
            return None
        return FragmentLoopCandidate(
            start_sample=start_sample,
            end_sample=end_sample,
            start_time=start_t,
            end_time=end_t,
            fragment_duration=frag_dur,
            target_bars=n_bars,
            target_duration=target_dur,
            repeat_count=target_dur / frag_dur,
            bpm=bpm,
            stretch_factor=1.0,
            seam_slide_source_end=onset_t,
            seam_slide_ratio=slide_ratio,
        )

    def _maybe_micro_stretch_candidate(
        self,
        start_sample: int,
        end_sample: int,
        start_t: float,
        end_t: float,
        frag_dur: float,
        n_bars: int,
        target_dur: float,
        beat_duration: float,
        bpm: float,
    ) -> FragmentLoopCandidate | None:
        """Find the nearest ideal repeat/beat fraction within ±max_stretch_ratio."""
        ideal_durs = [target_dur / m for m in range(2, 9)]
        ideal_durs.extend(
            b * beat_duration
            for b in MUSICAL_BEAT_FRACTIONS
            if b * beat_duration < target_dur / 1.05
        )
        best_ideal: float | None = None
        best_dist = float("inf")
        for ideal in ideal_durs:
            if ideal <= 0:
                continue
            ratio = frag_dur / ideal
            dist = abs(1.0 - ratio)
            if 0.003 < dist <= self.max_stretch_ratio and dist < best_dist:
                eff_rem = target_dur - int(target_dur // ideal) * ideal
                if eff_rem < 0.005 or eff_rem >= 0.12:
                    best_ideal = ideal
                    best_dist = dist
        if best_ideal is None:
            return None
        stretch_factor = frag_dur / best_ideal
        return FragmentLoopCandidate(
            start_sample=start_sample,
            end_sample=end_sample,
            start_time=start_t,
            end_time=end_t,
            fragment_duration=frag_dur,
            target_bars=n_bars,
            target_duration=target_dur,
            repeat_count=target_dur / best_ideal,
            bpm=bpm,
            stretch_factor=stretch_factor,
        )

    def _score_fragment(
        self,
        cand: FragmentLoopCandidate,
        y: np.ndarray,
        sr: int,
        evaluator: LoopEvaluator,
        harmonic_profile: HarmonicProfile,
    ) -> ScoredFragmentCandidate:
        """Score both the internal repeat seam and the outer bar-reset seam."""
        scores = FragmentLoopScores()
        issues: list[str] = []
        frag_audio = y[cand.start_sample : cand.end_sample]
        if len(frag_audio) < 2:
            issues.append("Empty fragment audio")
            return ScoredFragmentCandidate(candidate=cand, scores=scores, issues=issues)

        eff_frag_dur = cand.fragment_duration / cand.stretch_factor
        full_reps = int(cand.target_duration // eff_frag_dur)
        rem = cand.target_duration - full_reps * eff_frag_dur

        internal_zc = evaluator._score_zero_crossings(
            y, cand.start_sample, cand.end_sample, sr
        )
        internal_spec = evaluator._score_spectral_similarity(frag_audio, sr)
        internal_mask = evaluator._score_boundary_masking(frag_audio, sr)

        frag_bars = eff_frag_dur / (240.0 / cand.bpm) if cand.bpm > 0 else 1.0
        frag_ctx = harmonic_profile.build_context(
            cand.start_sample, cand.end_sample, frag_bars
        )
        frag_hsim = score_harmonic_similarity(frag_ctx)
        frag_mcoh, musical_scores, frag_issues = evaluate_musical_coherence(frag_ctx)

        if rem < 0.005:
            reset_zc = internal_zc
            reset_spec = internal_spec
            reset_mask = internal_mask
            reset_hsim = frag_hsim
            reset_mcoh = frag_mcoh
        else:
            if cand.seam_slide_source_end is not None:
                reset_sample = max(
                    cand.start_sample + 2,
                    min(round(cand.seam_slide_source_end * sr), cand.end_sample),
                )
            else:
                reset_sample = max(
                    cand.start_sample + 2,
                    min(
                        cand.start_sample + round(rem * cand.stretch_factor * sr),
                        cand.end_sample,
                    ),
                )
            reset_audio = y[cand.start_sample : reset_sample]
            reset_zc = evaluator._score_zero_crossings(
                y, cand.start_sample, reset_sample, sr
            )
            reset_spec = evaluator._score_spectral_similarity(reset_audio, sr)
            reset_mask = evaluator._score_boundary_masking(reset_audio, sr)
            rem_bars = rem / (240.0 / cand.bpm) if cand.bpm > 0 else 0.5
            reset_ctx = harmonic_profile.build_context(
                cand.start_sample, reset_sample, rem_bars
            )
            reset_hsim = score_harmonic_similarity(reset_ctx)
            reset_mcoh, reset_musical, reset_issues = evaluate_musical_coherence(
                reset_ctx
            )
            if "seam_interval_resolution" in reset_musical:
                musical_scores["reset_seam_interval_resolution"] = reset_musical[
                    "seam_interval_resolution"
                ]
            for issue in reset_issues:
                if issue not in frag_issues:
                    frag_issues.append(issue)

        scores.internal_seam_continuity = _clamp(internal_zc)
        scores.reset_seam_continuity = _clamp(reset_zc)
        scores.spectral_continuity = _clamp(
            0.4 * ((internal_spec + reset_spec) / 2.0)
            + 0.6 * min(internal_spec, reset_spec)
        )
        scores.boundary_masking = _clamp(
            0.4 * ((internal_mask + reset_mask) / 2.0)
            + 0.6 * min(internal_mask, reset_mask)
        )
        scores.rms_energy_consistency = evaluator._score_rms_consistency(frag_audio)
        scores.harmonic_similarity = _clamp(
            0.4 * ((frag_hsim + reset_hsim) / 2.0) + 0.6 * min(frag_hsim, reset_hsim)
        )
        scores.musical_coherence = _clamp(
            0.4 * ((frag_mcoh + reset_mcoh) / 2.0) + 0.6 * min(frag_mcoh, reset_mcoh)
        )
        max_stretch_delta = max(
            abs(cand.stretch_factor - 1.0), abs(cand.seam_slide_ratio - 1.0)
        )
        scores.stretch_cleanliness = _clamp(1.0 - 4.0 * max_stretch_delta)

        issues.extend(frag_issues)
        if abs(cand.stretch_factor - 1.0) > 0.003:
            pct = (cand.stretch_factor - 1.0) * 100.0
            issues.append(f"Micro-stretch applied ({pct:+.1f}%)")
        if cand.seam_slide_source_end is not None:
            pct = (cand.seam_slide_ratio - 1.0) * 100.0
            issues.append(f"Seam note slide applied ({pct:+.1f}%)")

        overall = _clamp(
            sum(
                FRAGMENT_WEIGHTS[name] * getattr(scores, name)
                for name in dataclasses.asdict(scores)
            )
        )
        return ScoredFragmentCandidate(
            candidate=cand,
            scores=scores,
            overall_score=overall,
            issues=issues,
            musical_scores=musical_scores,
        )

    def _select_best(
        self,
        scored: list[ScoredFragmentCandidate],
        overlap_threshold: float = 0.5,
        bpm: float | None = None,
    ) -> list[ScoredFragmentCandidate]:
        """Rank fragments descending and suppress duplicates or heavy overlaps.

        In exhaustive mode, bypasses max_candidates and collapses only same-bar
        micro-jittered starts within ``min(micro_jitter_ms, 0.25 * beat_period)``.
        """
        filtered = [sc for sc in scored if sc.overall_score >= self.min_score]
        filtered.sort(key=lambda sc: sc.overall_score, reverse=True)
        selected: list[ScoredFragmentCandidate] = []
        for sc in filtered:
            if not self.exhaustive and len(selected) >= self.max_candidates:
                break
            ca = sc.candidate
            eff_bpm = bpm or ca.bpm or 120.0
            beat_dur = 60.0 / eff_bpm if eff_bpm > 0 else 0.5
            jitter_sec = min(max(0.0, self.micro_jitter_ms) / 1000.0, 0.25 * beat_dur)
            overlaps = False
            for existing in selected:
                cb = existing.candidate
                if ca.target_bars != cb.target_bars:
                    continue
                if self.exhaustive:
                    if abs(ca.start_time - cb.start_time) <= jitter_sec:
                        overlaps = True
                        break
                    continue
                ov = max(
                    0.0,
                    min(ca.end_time, cb.end_time) - max(ca.start_time, cb.start_time),
                )
                shorter = min(ca.fragment_duration, cb.fragment_duration)
                if shorter > 0 and ov / shorter > overlap_threshold:
                    overlaps = True
                    break
            if not overlaps:
                selected.append(sc)
        for idx, sc in enumerate(selected, start=1):
            sc.rank = idx
        return selected

    def evaluate_file(
        self,
        audio_path: str,
        bpm: float | None = None,
        excluded_zones: Sequence[tuple[float, float]] = (),
    ) -> tuple[list[ScoredFragmentCandidate], float]:
        """Load an audio file and run second-pass fragment detection."""
        try:
            y, sr = librosa.load(audio_path, sr=None, mono=True)
        except (OSError, RuntimeError, ValueError, audioread.DecodeError) as exc:
            logger.warning(
                "Fragment loop detection failed to load %s: %s", audio_path, exc
            )
            return [], bpm or 120.0

        detected_bpm = (
            bpm
            if (bpm is not None and bpm > 0)
            else LoopEvaluator._detect_bpm(y, int(sr))
        )
        if detected_bpm <= 0:
            detected_bpm = 120.0
        candidates = self.find_fragments(
            y, int(sr), detected_bpm, excluded_zones=excluded_zones
        )
        return candidates, float(detected_bpm)
