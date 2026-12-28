"""
Loop detection and scoring module.

Detects multiple candidate loops from a larger audio segment, scores each
using a set of heuristics, and selects the best N candidates. Follows the
same evaluator pattern as vocal_chop_evaluator.py.
"""

import dataclasses
import heapq
import logging
from collections.abc import Sequence
from dataclasses import field
from itertools import count
from typing import Any, TypeVar

import audioread
import librosa
import numpy as np
from scipy.signal import find_peaks

from src.core.musical_heuristics import (
    DEFAULT_MUSICAL_HEURISTICS,
    HarmonicProfile,
    MusicalRule,
    evaluate_musical_coherence,
    score_harmonic_similarity,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS: dict[str, float] = {
    "beat_alignment": 0.12,
    "spectral_similarity": 0.08,
    "duration_quantization": 0.06,
    "zero_crossing_cleanliness": 0.05,
    "rms_energy_consistency": 0.08,
    "onset_regularity": 0.05,
    "spectral_stability": 0.08,
    "boundary_masking": 0.08,
    "repetition_support": 0.09,
    "periodic_recurrence": 0.09,
    "harmonic_similarity": 0.12,
    "musical_coherence": 0.10,
}


@dataclasses.dataclass
class LoopCandidate:
    """A single candidate loop region detected from audio."""

    start_sample: int
    end_sample: int
    start_time: float  # seconds
    end_time: float  # seconds
    duration: float  # seconds
    duration_bars: float  # estimated musical bars at detected BPM
    bpm: float  # BPM used for bar calculation
    family_id: str | None = None
    family_anchor_id: str | None = None
    family_similarity: float | None = None
    recurrence_count: int = 1  # retained occurrences sharing the family anchor

    @property
    def candidate_id(self) -> str:
        """Return a deterministic ID scoped to this source and analysis sample rate."""
        return f"loop:{self.start_sample}:{self.end_sample}"


@dataclasses.dataclass
class LoopFamily:
    """An anchor-matched acoustic family among retained, same-length occurrences.

    IDs are source-local, not cross-recording identities. Similarity is a heuristic,
    not proof of identical audio; the representative is the best fully scored member.
    """

    family_id: str
    anchor_candidate_id: str
    representative_candidate_id: str
    member_candidate_ids: list[str] = field(default_factory=list)


@dataclasses.dataclass
class LoopContainment:
    """A child's nearest retained temporal container, not a motif repetition claim."""

    parent_candidate_id: str
    child_candidate_id: str
    offset_seconds: float
    duration_ratio: float


@dataclasses.dataclass
class LoopHeuristicScores:
    """Individual heuristic scores for a loop candidate. All 0.0–1.0."""

    beat_alignment: float = 0.0
    spectral_similarity: float = 0.0
    duration_quantization: float = 0.0
    zero_crossing_cleanliness: float = 0.0
    rms_energy_consistency: float = 0.0
    onset_regularity: float = 0.0
    spectral_stability: float = 0.0
    boundary_masking: float = 0.0
    repetition_support: float = 0.0
    periodic_recurrence: float = 0.0
    harmonic_similarity: float = 0.0
    musical_coherence: float = 0.0


@dataclasses.dataclass
class ScoredLoopCandidate:
    """A loop candidate with its heuristic scores and overall score."""

    candidate: LoopCandidate
    scores: LoopHeuristicScores
    overall_score: float = 0.0  # weighted combination, 0.0–1.0
    issues: list[str] = field(default_factory=list)
    rank: int = 0  # 1-based rank after selection
    musical_scores: dict[str, float] = field(default_factory=dict)


@dataclasses.dataclass
class LoopDetectionResult:
    """Overall result of loop detection and scoring for an audio segment."""

    audio_path: str
    sample_rate: int
    duration: float  # seconds
    detected_bpm: float
    all_candidates: list[ScoredLoopCandidate] = field(default_factory=list)
    selected_candidates: list[ScoredLoopCandidate] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    families: list[LoopFamily] = field(default_factory=list)
    containments: list[LoopContainment] = field(default_factory=list)

    def relationship_metadata(self, candidate: LoopCandidate) -> dict[str, Any]:
        """Resolve versioned relationship metadata, including unselected occurrences.

        The inventory is bounded by the scoring budget; it is not an exhaustive
        count of repetitions in the recording. Source path and sample rate scope IDs.
        Intervals refer to analysis source bounds, before downstream seam rendering.
        """
        by_id = {s.candidate.candidate_id: s for s in self.all_candidates}

        def summary(candidate_id: str) -> dict[str, Any]:
            """Describe a retained occurrence without requiring another lookup."""
            scored = by_id[candidate_id]
            item = scored.candidate
            return {
                "candidate_id": candidate_id,
                "family_id": item.family_id,
                "start_time": item.start_time,
                "end_time": item.end_time,
                "confidence": scored.overall_score,
                "similarity_to_anchor": item.family_similarity,
            }

        family = next(
            (f for f in self.families if f.family_id == candidate.family_id), None
        )
        parent = next(
            (
                edge
                for edge in self.containments
                if edge.child_candidate_id == candidate.candidate_id
            ),
            None,
        )
        return {
            "schema_version": 1,
            "scope": "retained_candidates",
            "interval_basis": "analysis_source",
            "audio_path": self.audio_path,
            "sample_rate": self.sample_rate,
            "candidate_id": candidate.candidate_id,
            "family_id": candidate.family_id,
            "family": dataclasses.asdict(family) if family else None,
            "occurrences": (
                [summary(item) for item in family.member_candidate_ids]
                if family
                else []
            ),
            "parent": (
                {
                    **summary(parent.parent_candidate_id),
                    "offset_seconds": parent.offset_seconds,
                    "duration_ratio": parent.duration_ratio,
                }
                if parent
                else None
            ),
            "children": [
                {
                    **summary(edge.child_candidate_id),
                    "offset_seconds": edge.offset_seconds,
                    "duration_ratio": edge.duration_ratio,
                }
                for edge in self.containments
                if edge.parent_candidate_id == candidate.candidate_id
            ],
        }


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, value)))


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors, clipped to [0, 1]."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return _clamp(float(np.dot(a, b) / (norm_a * norm_b)))


@dataclasses.dataclass(eq=False)
class _LoopProposal:
    """A cheap search proposal with a gain-normalized, time-ordered descriptor."""

    candidate: LoopCandidate
    descriptor: np.ndarray
    coarse_score: float
    duration_tier: int
    region: int

    @property
    def priority(self) -> tuple[float, int, int]:
        """Order equal-quality proposals deterministically by source position."""
        return (
            self.coarse_score,
            -self.candidate.start_sample,
            -self.candidate.end_sample,
        )


class _BoundedLoopHeap:
    """Keep only the best proposals without retaining the full search space."""

    def __init__(self, capacity: int) -> None:
        """Set the maximum number of retained entries."""
        self.capacity = capacity
        self._entries: list[tuple[tuple[float, int, int], int, _LoopProposal]] = []
        self._sequence = count()

    def add(self, proposal: _LoopProposal) -> None:
        """Admit a proposal only when there is room or it beats the worst entry."""
        entry = (proposal.priority, next(self._sequence), proposal)
        if len(self._entries) < self.capacity:
            heapq.heappush(self._entries, entry)
        elif self.capacity and proposal.priority > self._entries[0][0]:
            heapq.heapreplace(self._entries, entry)

    def best(self) -> list[_LoopProposal]:
        """Return retained entries in descending priority order."""
        return [entry[2] for entry in sorted(self._entries, reverse=True)]


@dataclasses.dataclass(eq=False)
class _RecurrenceAnchor:
    """A fixed acoustic anchor independent of occurrence retention."""

    anchor: _LoopProposal


@dataclasses.dataclass(eq=False)
class _RecurrenceBucket(_RecurrenceAnchor):
    """A fixed anchor prevents transitive similarity chains from merging motifs."""

    occurrences: _BoundedLoopHeap


_AnchorT = TypeVar("_AnchorT", bound=_RecurrenceAnchor)


def _matching_family(
    proposal: _LoopProposal,
    families: Sequence[_AnchorT],
    threshold: float,
) -> tuple[_AnchorT | None, float | None]:
    """Find the closest same-scale anchor without equating silence to recurrence."""
    if not np.any(proposal.descriptor):
        return None, None
    best = None
    best_similarity = threshold
    for family in families:
        anchor = family.anchor
        anchor_samples = anchor.candidate.end_sample - anchor.candidate.start_sample
        proposal_samples = (
            proposal.candidate.end_sample - proposal.candidate.start_sample
        )
        if (
            anchor.duration_tier != proposal.duration_tier
            or abs(proposal_samples - anchor_samples) * 20 > anchor_samples
        ):
            continue
        similarity = _clamp(float(np.dot(proposal.descriptor, anchor.descriptor)))
        if similarity >= best_similarity:
            best, best_similarity = family, similarity
    return best, best_similarity if best is not None else None


class _LoopCandidatePool:
    """Tiered bounded heaps balance quality, duration, source coverage, and families.

    For budget B, heap slots total at most 6B + 13, with at most B immutable
    family anchors. Only B deduplicated candidates proceed to expensive scoring.
    Small budgets prioritize the global best, then duration and regional coverage.
    """

    def __init__(self, budget: int, recurrence_similarity: float) -> None:
        """Allocate bounded global, duration, regional, and recurrence tiers."""
        self.budget = budget
        self.recurrence_similarity = recurrence_similarity
        self.global_heap = _BoundedLoopHeap(budget)
        self.durations: dict[int, _BoundedLoopHeap] = {}
        self.regions: dict[int, _BoundedLoopHeap] = {}
        self.families: list[_RecurrenceBucket] = []

    def add(self, proposal: _LoopProposal) -> None:
        """Offer every candidate across the full recording to the bounded tiers."""
        self.global_heap.add(proposal)
        if proposal.duration_tier not in self.durations:
            self.durations[proposal.duration_tier] = _BoundedLoopHeap(
                (self.budget + 4) // 5
            )
        if proposal.region not in self.regions:
            self.regions[proposal.region] = _BoundedLoopHeap((self.budget + 7) // 8)
        self.durations[proposal.duration_tier].add(proposal)
        self.regions[proposal.region].add(proposal)
        family, _ = _matching_family(
            proposal, self.families, self.recurrence_similarity
        )
        if family is None:
            if len(self.families) >= self.budget:
                weakest = min(
                    self.families, key=lambda f: f.occurrences.best()[0].priority
                )
                if proposal.priority <= weakest.occurrences.best()[0].priority:
                    return
                self.families.remove(weakest)
            family = _RecurrenceBucket(proposal, _BoundedLoopHeap(3))
            self.families.append(family)
        family.occurrences.add(proposal)

    def retained(self) -> list[LoopCandidate]:
        """Merge tiers under the scoring cap and label final anchored families."""
        chosen: dict[str, _LoopProposal] = {}

        def take(proposal: _LoopProposal) -> None:
            """Deduplicate interval IDs while enforcing the single scoring budget."""
            if len(chosen) < self.budget:
                chosen[proposal.candidate.candidate_id] = proposal

        global_best = self.global_heap.best()
        if not global_best:
            return []
        take(global_best[0])
        coverage = [self.durations[key].best() for key in sorted(self.durations)]
        coverage += [self.regions[key].best() for key in sorted(self.regions)]
        for entries in coverage:
            take(entries[0])
        families = sorted(
            (family.occurrences.best() for family in self.families),
            key=lambda entries: entries[0].priority,
            reverse=True,
        )
        queues = coverage + families + [global_best]
        for depth in range(max(len(entries) for entries in queues)):
            if len(chosen) >= self.budget:
                break
            for entries in queues:
                if depth < len(entries):
                    take(entries[depth])
        anchors: list[_RecurrenceAnchor] = []
        retained = sorted(
            chosen.values(), key=lambda proposal: proposal.priority, reverse=True
        )
        members: dict[int, list[_LoopProposal]] = {}
        for proposal in retained:
            family, similarity = _matching_family(
                proposal, anchors, self.recurrence_similarity
            )
            if family is None:
                family = _RecurrenceAnchor(proposal)
                anchors.append(family)
                similarity = 1.0 if np.any(proposal.descriptor) else None
            candidate = proposal.candidate
            candidate.family_anchor_id = family.anchor.candidate.candidate_id
            candidate.family_id = f"family:{candidate.family_anchor_id}"
            candidate.family_similarity = similarity
            members.setdefault(id(family), []).append(proposal)
        for group in members.values():
            for proposal in group:
                proposal.candidate.recurrence_count = len(group)
            self._apply_median_template(group)
        return [proposal.candidate for proposal in retained]

    def _apply_median_template(self, group: list[_LoopProposal]) -> None:
        """Re-verify ≥3-member families against a REPET-style median model.

        The element-wise median of member descriptors is robust to a varying
        foreground, so it is a better consensus template than any single anchor.
        Members below the similarity threshold are ejected as singletons rather
        than allowed to claim a recurrence they do not share.
        """
        if len(group) < 3:
            return
        template = np.median(np.stack([p.descriptor for p in group]), axis=0)
        norm = float(np.linalg.norm(template))
        if norm <= 1e-8:
            return
        template /= norm
        kept: list[_LoopProposal] = []
        for proposal in group:
            similarity = _clamp(float(np.dot(proposal.descriptor, template)))
            if similarity >= self.recurrence_similarity:
                proposal.candidate.family_similarity = similarity
                kept.append(proposal)
            else:
                candidate = proposal.candidate
                candidate.family_anchor_id = candidate.candidate_id
                candidate.family_id = f"family:{candidate.candidate_id}"
                candidate.family_similarity = (
                    1.0 if np.any(proposal.descriptor) else None
                )
                candidate.recurrence_count = 1
        for proposal in kept:
            proposal.candidate.recurrence_count = len(kept)


class _LoopSearchFeatures:
    """Cache spectral prefix sums once instead of recomputing features per proposal."""

    def __init__(self, y: np.ndarray, sr: int) -> None:
        """Build 16-band magnitude sums at the existing 512-sample analysis hop."""
        self.hop = 512
        spectrum = np.sqrt(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=16))
        self.frame_count = spectrum.shape[1]
        self.prefix = np.zeros((16, self.frame_count + 1))
        self.prefix[:, 1:] = np.cumsum(spectrum, axis=1, dtype=np.float64)

    def describe(self, candidate: LoopCandidate) -> tuple[np.ndarray, float]:
        """Return a 16-phase spectral descriptor and a cheap boundary-timbre score."""
        offsets = (candidate.end_sample - candidate.start_sample) * np.arange(17) // 16
        boundaries = np.clip(
            (candidate.start_sample + offsets) // self.hop, 0, self.frame_count
        )
        left = np.minimum(boundaries[:-1], self.frame_count - 1)
        right = np.maximum(boundaries[1:], left + 1)
        bands = (self.prefix[:, right] - self.prefix[:, left]) / (right - left)
        boundary_score = _cosine_similarity(bands[:, 0], bands[:, -1])
        descriptor = bands.ravel()
        norm = float(np.linalg.norm(descriptor))
        if norm > 1e-8:
            descriptor = descriptor / norm
        else:
            descriptor = np.zeros_like(descriptor)
        return descriptor, boundary_score


class _BeatSpectrum:
    """REPET-style acoustic self-similarity over lag time (a beat spectrum).

    The per-band autocorrelation of the power spectrogram is averaged over
    bands and normalized at lag 0, so periodically repeating structure appears
    as peaks at the repeating lag and its integer multiples.
    """

    def __init__(self, y: np.ndarray, sr: int, hop: int = 512) -> None:
        """Compute the normalized beat spectrum once for a whole recording."""
        self.hop = hop
        self.sr = sr
        try:
            spectrum = librosa.feature.melspectrogram(
                y=y, sr=sr, n_mels=32, hop_length=hop
            )
        except (RuntimeError, ValueError, librosa.ParameterError):
            spectrum = np.zeros((1, 1))
        frames = spectrum.shape[1]
        if frames < 2:
            self.lags = np.zeros(1)
        else:
            size = 2 * frames
            fft = np.fft.rfft(spectrum, n=size, axis=1)
            autocorr = np.fft.irfft(fft * np.conj(fft), n=size, axis=1)[:, :frames]
            lags = autocorr.mean(axis=0)
            self.lags = lags / lags[0] if lags[0] > 0 else np.zeros(frames)
        self._reference: float | None = None

    def lag_excess(self, lag: int) -> float:
        """Return mean peak energy at integer multiples of ``lag`` in frames.

        Each multiple contributes its neighborhood peak minus the neighborhood
        mean, weighted by how close that peak lands to the exact multiple, so a
        lag that merely grazes a true period's peaks accumulates far less than
        the period itself. A flat spectrum or an out-of-range lag yields 0.0.
        The ±lag/4 + 2-frame window tolerates the small timing deviations REPET
        expects from tempo drift.
        """
        if lag < 1 or lag >= len(self.lags):
            return 0.0
        half = max(lag // 4, 1) + 2
        total = 0.0
        count = 0
        for k in range(1, len(self.lags) // lag + 1):
            center = k * lag
            if center >= len(self.lags):
                break  # pragma: no mutate — k*lag is monotonic, continue re-enters the same check
            lo = max(center - half, 0)
            hi = min(center + half + 1, len(self.lags))
            window = self.lags[lo:hi]
            offset = abs(int(np.argmax(window)) + lo - center)
            alignment = 1.0 - offset / (half + 1)
            total += max(0.0, float(window.max()) - float(window.mean())) * alignment
            count += 1
        return total / count if count else 0.0

    def reference_excess(self) -> float:
        """Return the strongest achievable lag excess across plausible periods.

        Like REPET, periods are limited to those allowing at least three cycles
        within the reliable first 3/4 of lags, avoiding both lower-order and
        higher-order period errors.
        """
        if self._reference is None:
            usable = len(self.lags) * 3 // 4
            self._reference = max(
                (self.lag_excess(p) for p in range(1, usable // 3 + 1)),
                default=0.0,
            )
        return self._reference


# ---------------------------------------------------------------------------
# LoopEvaluator
# ---------------------------------------------------------------------------


class LoopEvaluator:
    """Detects, scores and selects the best loop candidates from audio."""

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        min_loop_duration: float = 0.5,
        max_loop_duration: float = 32.0,
        max_raw_candidates: int = 200,
        recurrence_similarity: float = 0.97,
        silence_top_db: float | None = None,
        clamp_to_bars: bool = True,
        musical_heuristics: Sequence[MusicalRule] | None = None,
    ) -> None:
        """Configure scoring, bounded retention, and anchor similarity tolerance.

        ``silence_top_db`` enables active-region chunking: candidate search is
        restricted to non-silent regions (librosa.effects.split threshold), so
        recordings with long silent gaps don't spend the candidate budget
        enumerating loops that span dead air. ``None`` searches the whole file.
        ``clamp_to_bars`` snaps accepted beat-grid candidates to exact whole-bar
        durations rather than leaving slight beat-tracking drift.
        """
        if max_raw_candidates < 1:
            raise ValueError("max_raw_candidates must be positive")
        if not 0 < recurrence_similarity <= 1:
            raise ValueError("recurrence_similarity must be in (0, 1]")
        self.recurrence_similarity = recurrence_similarity
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)
        self.min_loop_duration = min_loop_duration
        self.max_loop_duration = max_loop_duration
        self.max_raw_candidates = max_raw_candidates
        self.silence_top_db = silence_top_db
        self.clamp_to_bars = clamp_to_bars
        self.musical_heuristics: tuple[MusicalRule, ...] = (
            tuple(musical_heuristics)
            if musical_heuristics is not None
            else DEFAULT_MUSICAL_HEURISTICS
        )

    # ------------------------------------------------------------------
    # Candidate detection
    # ------------------------------------------------------------------

    def detect_candidates(
        self,
        y: np.ndarray,
        sr: int,
        bpm: float,
    ) -> list[LoopCandidate]:
        """Generate candidate loops using a beat-grid search.

        For each pair of beats that are N bars apart (N in {1, 2, 4, 8, 16}),
        create a candidate if within duration bounds.  Falls back to a fixed-
        interval grid when fewer than 4 beats are detected. The full recording is
        searched; max_raw_candidates bounds expensive scoring, not enumeration.
        Quality, duration, regional, and family heaps share the final budget.

        When ``silence_top_db`` is configured, the search is restricted to
        non-silent regions so silent gaps can't produce candidates.
        """
        if sr <= 0:
            raise ValueError("sr must be positive")
        bar_duration = 240.0 / bpm if bpm > 0 else 2.0  # 4/4 time
        audio_duration = len(y) / sr

        # Get beat positions
        beat_times = self._get_beat_times(y, sr, bpm=bpm)
        regions = self._active_regions(y)

        pool = _LoopCandidatePool(self.max_raw_candidates, self.recurrence_similarity)
        features: _LoopSearchFeatures | None = None

        def offer(start: float, end: float, duration_tier: int) -> None:
            """Describe a proposal once and share it across bounded heap tiers."""
            nonlocal features
            if not (0 <= start and end <= audio_duration):
                return
            candidate = self._make_candidate(start, end, sr, bpm, bar_duration)
            candidate.end_sample = min(candidate.end_sample, len(y))
            if candidate.end_sample <= candidate.start_sample:
                return
            if features is None:
                features = _LoopSearchFeatures(y, sr)
            descriptor, boundary_score = features.describe(candidate)
            region = candidate.start_sample * 8 // len(y)
            pool.add(
                _LoopProposal(
                    candidate=candidate,
                    descriptor=descriptor,
                    coarse_score=0.7 * boundary_score
                    + 0.3 * self._score_duration_quantization(candidate),
                    duration_tier=duration_tier,
                    region=region,
                )
            )

        bar_counts = [1, 2, 4, 8, 16]

        if len(beat_times) >= 4:
            # Beat-grid search: pair beats that are N bars apart, with both
            # endpoints inside the same non-silent region.
            for n_bars in bar_counts:
                target_dur = n_bars * bar_duration
                if (
                    target_dur < self.min_loop_duration
                    or target_dur > self.max_loop_duration
                ):
                    continue
                # Tolerance: 15% of bar duration
                tol = 0.15 * bar_duration
                for region in regions:
                    region_beats = beat_times[
                        (beat_times >= region[0] / sr) & (beat_times <= region[1] / sr)
                    ]
                    for i, start_t in enumerate(region_beats):
                        for j in range(
                            i + 1, len(region_beats)
                        ):  # pragma: no mutate — j=i+1 is one beat period, always < target-tol (>=0.85 bars), so any start >= i+1 is skipped by the dur check
                            dur = region_beats[j] - start_t
                            if dur < target_dur - tol:
                                continue
                            if dur > target_dur + tol:
                                break  # pragma: no mutate — region_beats sorted, so continue re-enters the same check
                            if self.clamp_to_bars:
                                start_f = float(start_t)
                                end_f = float(region_beats[j])
                                reg_start = region[0] / sr
                                reg_end = region[1] / sr
                                if start_f + target_dur <= reg_end:
                                    offer(start_f, start_f + target_dur, n_bars)
                                    break
                                if end_f - target_dur >= reg_start:
                                    offer(end_f - target_dur, end_f, n_bars)
                                    break
                            else:
                                offer(float(start_t), float(region_beats[j]), n_bars)
        else:
            # Fallback: fixed-interval grid from BPM inside each region
            logger.info("Fewer than 4 beats detected; using fixed-interval grid")
            for n_bars in bar_counts:
                target_dur = n_bars * bar_duration
                if (
                    target_dur < self.min_loop_duration
                    or target_dur > self.max_loop_duration
                ):
                    continue
                step = bar_duration  # step by 1 bar
                for region in regions:
                    start_t = region[0] / sr
                    region_end = region[1] / sr
                    while start_t + target_dur <= region_end:
                        end_t = start_t + target_dur
                        offer(start_t, end_t, n_bars)
                        start_t += step

        return pool.retained()

    def _active_regions(self, y: np.ndarray) -> list[tuple[int, int]]:
        """Non-silent sample ranges to search, or the whole file when disabled.

        Falls back to the full file when no active region is found so a fully
        quiet input still behaves like an unchunked search.
        """
        if self.silence_top_db is None or len(y) == 0:
            return [(0, len(y))]
        try:
            intervals = librosa.effects.split(y, top_db=self.silence_top_db)
        except (RuntimeError, ValueError, librosa.ParameterError):
            return [(0, len(y))]
        regions = [(int(start), int(end)) for start, end in intervals if end > start]
        return regions or [(0, len(y))]

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score_candidate(
        self,
        candidate: LoopCandidate,
        y: np.ndarray,
        sr: int,
        beat_times: np.ndarray,
        beat_spectrum: _BeatSpectrum | None = None,
        harmonic_profile: HarmonicProfile | None = None,
    ) -> ScoredLoopCandidate:
        """Score a single candidate using all heuristics."""
        s = LoopHeuristicScores()
        issues: list[str] = []
        loop_audio = y[candidate.start_sample : candidate.end_sample]

        if len(loop_audio) == 0:
            issues.append("Empty loop audio")
            return ScoredLoopCandidate(candidate=candidate, scores=s, issues=issues)

        if beat_spectrum is None:
            beat_spectrum = _BeatSpectrum(y, sr)
        if harmonic_profile is None:
            harmonic_profile = HarmonicProfile(y, sr)

        s.beat_alignment = self._score_beat_alignment(candidate, beat_times)
        s.spectral_similarity = self._score_spectral_similarity(loop_audio, sr)
        s.duration_quantization = self._score_duration_quantization(candidate)
        s.zero_crossing_cleanliness = self._score_zero_crossings(
            y,
            candidate.start_sample,
            candidate.end_sample,
            sr,
        )
        s.rms_energy_consistency = self._score_rms_consistency(loop_audio)
        s.onset_regularity = self._score_onset_regularity(loop_audio, sr)
        s.spectral_stability = self._score_spectral_stability(loop_audio, sr)
        s.boundary_masking = self._score_boundary_masking(loop_audio, sr)
        s.repetition_support = self._score_repetition_support(candidate)
        s.periodic_recurrence = self._score_periodic_recurrence(
            candidate, beat_spectrum
        )
        musical_ctx = harmonic_profile.build_context(
            candidate.start_sample, candidate.end_sample, candidate.duration_bars
        )
        s.harmonic_similarity = score_harmonic_similarity(musical_ctx)
        s.musical_coherence, musical_scores, musical_issues = (
            evaluate_musical_coherence(musical_ctx, self.musical_heuristics)
        )
        issues.extend(musical_issues)

        overall = sum(
            self.weights[name] * getattr(s, name) for name in dataclasses.asdict(s)
        )
        overall = _clamp(overall)

        return ScoredLoopCandidate(
            candidate=candidate,
            scores=s,
            overall_score=overall,
            issues=issues,
            musical_scores=musical_scores,
        )

    def score_candidates(
        self,
        candidates: list[LoopCandidate],
        y: np.ndarray,
        sr: int,
    ) -> list[ScoredLoopCandidate]:
        """Score a list of candidates."""
        target_bpm = (
            float(candidates[0].bpm) if candidates and candidates[0].bpm > 0 else None
        )
        beat_times = self._get_beat_times(y, sr, bpm=target_bpm)
        beat_spectrum = _BeatSpectrum(y, sr)
        harmonic_profile = HarmonicProfile(y, sr)
        return [
            self.score_candidate(c, y, sr, beat_times, beat_spectrum, harmonic_profile)
            for c in candidates
        ]

    # ------------------------------------------------------------------
    # Selection (pick best N)
    # ------------------------------------------------------------------

    def select_best(
        self,
        scored: list[ScoredLoopCandidate],
        n: int = 5,
        min_score: float = 0.3,
        overlap_threshold: float = 0.5,
    ) -> list[ScoredLoopCandidate]:
        """Select quality-ranked alternatives while preserving nested loop scales.

        An unseen acoustic family is preferred only within 0.05 of the strongest
        eligible score. Same-scale overlap still uses NMS; strict larger-scale
        containers remain eligible. Recurring copies can fill remaining slots.
        """
        filtered = [s for s in scored if s.overall_score >= min_score]
        filtered.sort(key=lambda s: s.overall_score, reverse=True)
        for sc in scored:
            sc.rank = 0

        selected: list[ScoredLoopCandidate] = []
        seen_families: set[str] = set()
        for _ in range(len(filtered)):
            if len(selected) >= n:
                break  # pragma: no mutate — break→continue re-enters this check next iteration, same outcome
            eligible = [
                sc
                for sc in filtered
                if not any(
                    self._overlap_ratio(sc, existing) > overlap_threshold
                    and not self._contains(sc.candidate, existing.candidate)
                    and not self._contains(existing.candidate, sc.candidate)
                    for existing in selected
                )
            ]
            if not eligible:
                break
            best = eligible[0]
            sc = next(
                (
                    item
                    for item in eligible
                    if item.overall_score >= best.overall_score - 0.05
                    and (
                        item.candidate.family_id is None
                        or item.candidate.family_id not in seen_families
                    )
                ),
                best,
            )
            filtered.remove(sc)
            selected.append(sc)
            if sc.candidate.family_id:
                seen_families.add(sc.candidate.family_id)
        selected.sort(key=lambda s: s.overall_score, reverse=True)

        # Assign ranks
        for i, sc in enumerate(selected):
            sc.rank = i + 1

        return selected

    @staticmethod
    def _contains(parent: LoopCandidate, child: LoopCandidate) -> bool:
        """Identify strict temporal containment across distinct loop-length scales."""
        return (
            parent.start_time <= child.start_time
            and parent.end_time >= child.end_time
            and parent.duration >= child.duration * 1.5
            and child.duration > 0
        )

    def _relationships(
        self, scored: list[ScoredLoopCandidate]
    ) -> tuple[list[LoopFamily], list[LoopContainment]]:
        """Build families and a nearest-container forest over the bounded inventory."""
        groups: dict[str, list[ScoredLoopCandidate]] = {}
        for item in scored:
            if item.candidate.family_id:
                groups.setdefault(item.candidate.family_id, []).append(item)
        families: list[LoopFamily] = []
        for family_id, members in sorted(groups.items()):
            members.sort(
                key=lambda s: (s.candidate.start_sample, s.candidate.end_sample)
            )
            representative = max(
                members, key=lambda s: (s.overall_score, -s.candidate.start_sample)
            )
            families.append(
                LoopFamily(
                    family_id=family_id,
                    anchor_candidate_id=members[0].candidate.family_anchor_id
                    or members[0].candidate.candidate_id,
                    representative_candidate_id=representative.candidate.candidate_id,
                    member_candidate_ids=[s.candidate.candidate_id for s in members],
                )
            )
        containments: list[LoopContainment] = []
        candidates = [s.candidate for s in scored]
        for child in sorted(candidates, key=lambda c: (c.start_sample, c.end_sample)):
            parents = [parent for parent in candidates if self._contains(parent, child)]
            if parents:
                parent = min(
                    parents, key=lambda c: (c.duration, c.start_sample, c.end_sample)
                )
                containments.append(
                    LoopContainment(
                        parent_candidate_id=parent.candidate_id,
                        child_candidate_id=child.candidate_id,
                        offset_seconds=child.start_time - parent.start_time,
                        duration_ratio=parent.duration / child.duration,
                    )
                )
        return families, containments

    # ------------------------------------------------------------------
    # Full evaluation entry point
    # ------------------------------------------------------------------

    def evaluate(
        self,
        audio_path: str,
        sr: int | None = None,
        n: int = 5,
        min_score: float = 0.3,
        overlap_threshold: float = 0.5,
        bpm_override: float | None = None,
    ) -> LoopDetectionResult:
        """Full pipeline: load → detect → score → select."""
        issues: list[str] = []

        try:
            y, sr_loaded = librosa.load(audio_path, sr=sr, mono=True)
        except (OSError, RuntimeError, ValueError, audioread.DecodeError) as e:
            return LoopDetectionResult(
                audio_path=audio_path,
                sample_rate=sr or 0,
                duration=0.0,
                detected_bpm=0.0,
                issues=[f"Failed to load audio: {e}"],
            )

        sr = int(sr_loaded)
        audio_duration = len(y) / sr

        # Detect BPM (or honor explicit override)
        if bpm_override is not None and np.isfinite(bpm_override) and bpm_override > 0:
            bpm = float(bpm_override)
        else:
            bpm = self._detect_bpm(y, sr)
            if bpm <= 0:
                issues.append("BPM detection failed; using 120 BPM fallback")
                bpm = 120.0

        # Detect candidates
        candidates = self.detect_candidates(y, sr, bpm)
        if not candidates:
            issues.append("No loop candidates detected")
            return LoopDetectionResult(
                audio_path=audio_path,
                sample_rate=sr,
                duration=audio_duration,
                detected_bpm=bpm,
                issues=issues,
            )

        # Score candidates
        scored = self.score_candidates(candidates, y, sr)

        # Select best N
        selected = self.select_best(
            scored, n=n, min_score=min_score, overlap_threshold=overlap_threshold
        )

        families, containments = self._relationships(scored)
        return LoopDetectionResult(
            audio_path=audio_path,
            sample_rate=sr,
            duration=audio_duration,
            detected_bpm=bpm,
            all_candidates=scored,
            selected_candidates=selected,
            issues=issues,
            families=families,
            containments=containments,
        )

    # ------------------------------------------------------------------
    # Individual heuristics
    # ------------------------------------------------------------------

    def _score_beat_alignment(
        self,
        candidate: LoopCandidate,
        beat_times: np.ndarray,
    ) -> float:
        """Score how well loop boundaries align with detected beats."""
        if len(beat_times) == 0:
            return 0.3  # neutral when no beats

        beat_period = np.median(np.diff(beat_times)) if len(beat_times) > 1 else 0.5

        start_dist = float(np.min(np.abs(beat_times - candidate.start_time)))
        end_dist = float(np.min(np.abs(beat_times - candidate.end_time)))

        start_score = _clamp(1.0 - start_dist / beat_period)
        end_score = _clamp(1.0 - end_dist / beat_period)
        return (start_score + end_score) / 2.0

    def _score_spectral_similarity(
        self,
        loop_audio: np.ndarray,
        sr: int,
        window_ms: float = 50.0,
    ) -> float:
        """Compare boundary timbre using MFCCs, not waveform continuity.

        Wraparound continuity is measured separately by _score_zero_crossings.
        """
        window_samples = max(int((window_ms / 1000.0) * sr), 512)
        if len(loop_audio) < window_samples * 2:
            return 0.0

        start_window = loop_audio[:window_samples]
        end_window = loop_audio[-window_samples:]

        try:
            mfcc_start = np.mean(
                librosa.feature.mfcc(
                    y=start_window,
                    sr=sr,
                    n_mfcc=13,
                ),
                axis=1,
            )
            mfcc_end = np.mean(
                librosa.feature.mfcc(
                    y=end_window,
                    sr=sr,
                    n_mfcc=13,
                ),
                axis=1,
            )
        except (RuntimeError, ValueError, librosa.ParameterError):
            return 0.0

        return _cosine_similarity(mfcc_start, mfcc_end)

    def _score_duration_quantization(self, candidate: LoopCandidate) -> float:
        """Score how close the duration is to a whole number of bars."""
        if candidate.bpm <= 0:
            return 0.3

        bar_duration = (60.0 / candidate.bpm) * 4

        # Find nearest power-of-2 bar count
        bars_float = candidate.duration / bar_duration
        best_dist = float("inf")
        for n_bars in [1, 2, 4, 8, 16]:
            dist = abs(bars_float - n_bars)
            best_dist = min(best_dist, dist)

        return _clamp(1.0 - best_dist / max(bars_float, 1.0))

    def _score_zero_crossings(
        self,
        y: np.ndarray,
        start_sample: int,
        end_sample: int,
        sr: int,
        window_ms: float = 5.0,
    ) -> float:
        """Score actual wraparound value and slope continuity, without moving bounds."""
        if start_sample < 0 or end_sample > len(y):
            return 0.0
        audio = y[start_sample:end_sample]
        if len(audio) < 2:
            return 0.0
        window = min(max(int((window_ms / 1000.0) * sr), 2), len(audio))
        edges = np.concatenate([audio[:window], audio[-window:]])
        amplitude_scale = max(float(np.sqrt(np.mean(edges**2))), 1e-8)
        differences = np.concatenate(
            [
                np.diff(audio[:window]),
                np.diff(audio[-window:]),
            ]
        )
        slope_scale = max(float(np.sqrt(np.mean(differences**2))), 1e-8)
        start_slope = float(audio[1] - audio[0])
        end_slope = float(audio[-1] - audio[-2])
        join_step = float(audio[0] - audio[-1])
        value_error = (join_step - (start_slope + end_slope) / 2) / amplitude_scale
        slope_error = (start_slope - end_slope) / slope_scale
        macro_penalty = 0.0
        w = max(4, min(int(round(0.00012 * sr)), 6))
        if len(audio) >= 2 * w:
            t = np.arange(w, dtype=np.float64) - 0.5 * (w - 1)
            kernel = t / float(np.dot(t, t))
            head_macro = float(np.dot(audio[:w], kernel))
            tail_macro = float(np.dot(audio[-w:], kernel))
            macro_parts: list[np.ndarray] = []
            if window >= w:
                macro_parts.append(np.correlate(audio[:window], kernel, mode="valid"))
                macro_parts.append(np.correlate(audio[-window:], kernel, mode="valid"))
            if macro_parts:
                all_macro = np.concatenate(macro_parts)
                macro_scale = max(
                    float(np.sqrt(np.mean(all_macro**2))), slope_scale * 0.5, 1e-8
                )
            else:
                macro_scale = max(slope_scale * 0.5, 1e-8)
            macro_slope_error = (head_macro - tail_macro) / macro_scale
            if head_macro * tail_macro < 0.0:
                macro_penalty = 4.0 * macro_slope_error**2
            else:
                excess = max(0.0, abs(macro_slope_error) - 0.35)
                macro_penalty = 0.5 * excess**2
        return float(
            1.0 / (1.0 + 16.0 * value_error**2 + slope_error**2 + macro_penalty)
        )

    def _score_rms_consistency(
        self,
        loop_audio: np.ndarray,
        n_frames: int = 16,
    ) -> float:
        """Score energy consistency across the loop."""
        if len(loop_audio) < n_frames:
            return 0.3

        frame_len = len(loop_audio) // n_frames
        rms_values = []
        for i in range(n_frames):
            frame = loop_audio[i * frame_len : (i + 1) * frame_len]
            rms_values.append(float(np.sqrt(np.mean(frame**2))))

        rms_arr = np.array(rms_values)
        mean_rms = np.mean(rms_arr)
        if (
            mean_rms < 1e-10
        ):  # pragma: no mutate — `<`→`<=` differs only at exact equality, unreachable via sqrt/mean float math
            return 0.3  # silence

        cv = float(np.std(rms_arr) / mean_rms)
        return _clamp(1.0 - cv)

    def _score_onset_regularity(
        self,
        loop_audio: np.ndarray,
        sr: int,
    ) -> float:
        """Score regularity of detected onsets within the loop."""
        try:
            onsets = librosa.onset.onset_detect(
                y=loop_audio,
                sr=sr,
                units="time",
                backtrack=False,
            )
        except (RuntimeError, ValueError, librosa.ParameterError):
            return 0.3

        if len(onsets) < 2:
            return 0.3  # neutral – can't measure regularity

        iois = np.diff(onsets)
        mean_ioi = np.mean(iois)
        if mean_ioi < 1e-10:
            return 0.3

        cv = float(np.std(iois) / mean_ioi)
        return _clamp(1.0 - cv)

    def _score_spectral_stability(
        self,
        loop_audio: np.ndarray,
        sr: int,
    ) -> float:
        """Score spectral stability (low flux = stable content)."""
        try:
            S = librosa.feature.melspectrogram(y=loop_audio, sr=sr, n_mels=64)
        except (RuntimeError, ValueError, librosa.ParameterError):
            return 0.3

        if S.shape[1] < 2:
            return 0.3

        # Frame-to-frame flux
        flux = np.mean(np.abs(np.diff(S, axis=1)))
        mean_energy = np.mean(S) + 1e-10
        normalised_flux = flux / mean_energy

        return _clamp(float(1.0 - normalised_flux))

    def _score_boundary_masking(
        self,
        loop_audio: np.ndarray,
        sr: int,
        boundary_ms: float = 100.0,
        hop_length: int = 512,
    ) -> float:
        """Score how well the loop's own content masks the wraparound seam.

        A strong attack just after the loop start perceptually masks the
        join (the listener hears a new note, not an edit).  High spectral
        flux at the loop end means a note was truncated mid-attack, which
        no crossfade can disguise.

        Returns a neutral 0.3 when the onset envelope cannot be measured.
        """
        try:
            env = librosa.onset.onset_strength(
                y=loop_audio, sr=sr, hop_length=hop_length
            )
        except (RuntimeError, ValueError, librosa.ParameterError):
            return 0.3

        if env.size < 4:
            return 0.3

        peak = float(env.max())
        if peak < 1e-8:
            return 0.3  # silence or steady tone – nothing masks or leaks

        env = env / peak
        n_edge = max(int(round((boundary_ms / 1000.0) * sr / hop_length)), 1)
        attack = float(env[:n_edge].max())
        truncation = float(env[-n_edge:].max())
        return _clamp(0.2 + 0.8 * attack - 0.4 * truncation)

    @staticmethod
    def _score_repetition_support(candidate: LoopCandidate) -> float:
        """Score confidence from retained same-scale recurrences.

        Like REPET's requirement of at least three cycles before trusting a
        repeating model, support saturates at three retained occurrences. A
        unique candidate still scores 1/3 because the bounded inventory is not
        an exhaustive count of repetitions in the recording.
        """
        return _clamp(min(candidate.recurrence_count, 3) / 3.0)

    @staticmethod
    def _score_periodic_recurrence(
        candidate: LoopCandidate,
        beat_spectrum: _BeatSpectrum,
    ) -> float:
        """Score the candidate's lag against the beat spectrum's strongest period.

        Following REPET's Algorithm 1, the mean peak energy at integer multiples
        of the candidate's lag is normalized by the strongest periodicity found,
        so the dominant repeating period scores 1.0 and unrelated lags near 0.
        An unmeasurable spectrum (silence, too few frames) stays neutral.
        """
        lag = int(round(candidate.duration * beat_spectrum.sr / beat_spectrum.hop))
        if lag < 1 or lag >= len(beat_spectrum.lags):
            return 0.3
        reference = beat_spectrum.reference_excess()
        if reference <= 0:
            return 0.3
        return _clamp(beat_spectrum.lag_excess(lag) / reference)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _get_beat_times(
        self, y: np.ndarray, sr: int, bpm: float | None = None
    ) -> np.ndarray:
        """Return beat positions in seconds, optionally locked to ``bpm``."""
        try:
            if bpm is not None and np.isfinite(bpm) and bpm > 0:
                _, beat_frames = librosa.beat.beat_track(y=y, sr=sr, bpm=float(bpm))
                beat_times = librosa.frames_to_time(beat_frames, sr=sr)
                # librosa's DP beat tracker interpolates phantom beats across
                # long silent gaps when given an explicit bpm; drop them.
                if self.silence_top_db is not None and len(beat_times) > 0:
                    regions = self._active_regions(y)
                    keep = np.zeros(len(beat_times), dtype=bool)
                    for r0, r1 in regions:
                        keep |= (beat_times >= r0 / sr) & (beat_times <= r1 / sr)
                    beat_times = beat_times[keep]
                return beat_times
            _, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
            return librosa.frames_to_time(beat_frames, sr=sr)
        except (RuntimeError, ValueError, librosa.ParameterError):
            return np.array([])

    @staticmethod
    def _verify_bpm_grid_alignment(
        env: np.ndarray, env_sr: float, bpm: float
    ) -> dict[str, Any]:
        """Verify circular 8th/16th-note transient grid alignment and half-to-half drift."""
        if len(env) < 16 or not np.isfinite(bpm) or bpm <= 0 or env_sr <= 0:
            return {
                "grid_lock": 0.0,
                "r8": 0.0,
                "r16": 0.0,
                "grid_error_ms": None,
                "grid_drift_ms": None,
                "onset_count": 0,
            }
        env_arr = np.asarray(env, dtype=np.float64)
        peak_max = float(np.max(env_arr))
        if peak_max <= 1e-12:
            return {
                "grid_lock": 0.0,
                "r8": 0.0,
                "r16": 0.0,
                "grid_error_ms": None,
                "grid_drift_ms": None,
                "onset_count": 0,
            }
        thr = max(float(np.percentile(env_arr, 80)), peak_max * 0.12)
        peaks, _ = find_peaks(
            env_arr, height=thr, distance=max(1, int(round(0.055 * env_sr)))
        )
        n_onsets = int(len(peaks))
        if n_onsets < 4:
            return {
                "grid_lock": 0.0,
                "r8": 0.0,
                "r16": 0.0,
                "grid_error_ms": None,
                "grid_drift_ms": None,
                "onset_count": n_onsets,
            }
        ts = peaks.astype(np.float64) / float(env_sr)
        ws = np.maximum(env_arr[peaks], 0.0)
        w_sum = float(np.sum(ws))
        if w_sum <= 1e-12:
            return {
                "grid_lock": 0.0,
                "r8": 0.0,
                "r16": 0.0,
                "grid_error_ms": None,
                "grid_drift_ms": None,
                "onset_count": n_onsets,
            }
        ws = ws / w_sum

        def _lock_for(subdiv: int) -> tuple[float, float, float]:
            period = 60.0 / float(bpm) / float(subdiv)
            ang = 2.0 * np.pi * ts / period
            exp_ang = np.exp(1j * ang)
            z = np.sum(ws * exp_ang)
            r_val = float(abs(z))
            phi0 = float(np.angle(z))
            res_rad = np.angle(np.exp(1j * (ang - phi0)))
            err_ms = float(np.median(np.abs(res_rad)) * period / (2.0 * np.pi) * 1000.0)
            mid = len(ts) // 2
            if mid >= 2 and (len(ts) - mid) >= 2:
                w1 = ws[:mid]
                w2 = ws[mid:]
                s1 = float(np.sum(w1))
                s2 = float(np.sum(w2))
                if s1 > 1e-12 and s2 > 1e-12:
                    z1 = np.sum((w1 / s1) * exp_ang[:mid])
                    z2 = np.sum((w2 / s2) * exp_ang[mid:])
                    if abs(z1) > 1e-12 and abs(z2) > 1e-12:
                        dphi = float(np.angle(z2 * np.conj(z1)))
                        drift_ms = abs(dphi) * period / (2.0 * np.pi) * 1000.0
                    else:
                        drift_ms = 0.0
                else:
                    drift_ms = 0.0
            else:
                drift_ms = 0.0
            return r_val, err_ms, drift_ms

        r8, e8, d8 = _lock_for(2)
        r16, e16, d16 = _lock_for(4)
        if r16 >= r8:
            lock, err_ms, drift_ms = r16, e16, d16
        else:
            lock, err_ms, drift_ms = r8, e8, d8
        return {
            "grid_lock": round(lock, 3),
            "r8": round(r8, 3),
            "r16": round(r16, 3),
            "grid_error_ms": round(err_ms, 1),
            "grid_drift_ms": round(drift_ms, 1),
            "onset_count": n_onsets,
        }

    @staticmethod
    def _build_comb_scorer(
        env: np.ndarray,
        env_sr: float,
        s_ds: np.ndarray,
        sp_sr: float,
    ) -> Any:
        """Build an autocorrelation comb scoring callable from precomputed features."""
        if len(env) < 16 or env_sr <= 0 or float(np.std(env)) < 1e-8:
            return None

        x = np.asarray(env, dtype=np.float64) - float(np.mean(env))
        n = len(x)
        fft_size = 1 << (2 * n - 1).bit_length()
        ac_on = np.fft.irfft(np.abs(np.fft.rfft(x, n=fft_size)) ** 2, n=fft_size)[:n]
        ac_on = ac_on / np.arange(n, 0, -1, dtype=np.float64)
        if ac_on[0] <= 1e-12:
            return None
        ac_on = ac_on / ac_on[0]

        if s_ds.ndim == 2 and s_ds.shape[1] >= 16 and sp_sr > 0:
            X = np.asarray(s_ds, dtype=np.float64)
            X = X - np.mean(X, axis=1, keepdims=True)
            n_sp = X.shape[1]
            fft_sp = 1 << (2 * n_sp - 1).bit_length()
            F = np.fft.rfft(X, n=fft_sp, axis=1)
            ac_sp = np.sum(
                np.fft.irfft(np.abs(F) ** 2, n=fft_sp, axis=1)[:, :n_sp], axis=0
            )
            ac_sp = ac_sp / np.arange(n_sp, 0, -1, dtype=np.float64)
            ac_sp = ac_sp / ac_sp[0] if ac_sp[0] > 1e-12 else np.zeros(n_sp)
        else:
            ac_sp = np.zeros(0, dtype=np.float64)

        max_lag_on = 0.75 * (len(ac_on) - 1)
        max_lag_sp = 0.75 * max(0, len(ac_sp) - 1)

        def interp(arr: np.ndarray, max_lag: float, lag: float) -> float | None:
            if len(arr) < 2 or lag < 1.0 or lag >= max_lag:
                return None
            lo = int(lag)
            frac = lag - lo
            return float(arr[lo] * (1.0 - frac) + arr[lo + 1] * frac)

        def comb_score(bpm: float) -> float:
            p_on = 60.0 * env_sr / bpm
            p_sp = 60.0 * sp_sr / bpm if sp_sr > 0 else 0.0
            on_num = 0.0
            on_den = 0.0
            for mult, w in ((1, 1.3), (2, 1.2), (4, 1.6), (8, 1.4), (16, 1.0)):
                v = interp(ac_on, max_lag_on, mult * p_on)
                if v is not None:
                    v_lo = interp(ac_on, max_lag_on, (mult - 0.35) * p_on) or 0.0
                    v_hi = interp(ac_on, max_lag_on, (mult + 0.35) * p_on) or 0.0
                    on_num += w * (v - 0.35 * max(0.0, 0.5 * (v_lo + v_hi)))
                    on_den += w
            on_sc = on_num / on_den if on_den > 0 else 0.0

            sp_num = 0.0
            sp_den = 0.0
            if p_sp > 0:
                for mult, w in ((4, 1.5), (8, 1.5), (16, 1.0)):
                    v = interp(ac_sp, max_lag_sp, mult * p_sp)
                    if v is not None:
                        v_m = interp(ac_sp, max_lag_sp, (mult - 1.5) * p_sp) or 0.0
                        v_p = interp(ac_sp, max_lag_sp, (mult + 1.5) * p_sp) or 0.0
                        sp_num += w * max(0.0, v - 0.5 * (v_m + v_p))
                        sp_den += w
            sp_sc = sp_num / sp_den if sp_den > 0 else 0.0

            raw_sc = 0.80 * on_sc + 0.20 * sp_sc
            prior = float(np.exp(-0.5 * (np.log2(bpm / 128.0) / 0.72) ** 2))
            return raw_sc * (0.85 + 0.15 * prior)

        return comb_score

    @staticmethod
    def _comb_scores_on_features(
        env: np.ndarray,
        env_sr: float,
        s_ds: np.ndarray,
        sp_sr: float,
        min_bpm: int = 80,
        max_bpm: int = 195,
    ) -> dict[int, float] | None:
        """Compute integer-BPM 4/4 onset + spectral comb scores over ``[min_bpm, max_bpm]``."""
        comb_score = LoopEvaluator._build_comb_scorer(env, env_sr, s_ds, sp_sr)
        if comb_score is None:
            return None
        return {b: float(comb_score(float(b))) for b in range(min_bpm, max_bpm + 1)}

    @staticmethod
    def _global_comb_bpm(
        y: np.ndarray,
        sr: int,
        min_bpm: int = 80,
        max_bpm: int = 195,
    ) -> dict[str, Any] | None:
        """Estimate tempo globally in ``[min_bpm, max_bpm]`` with grid-alignment verification."""
        if sr <= 0 or len(y) < int(sr * 1.5) or float(np.max(np.abs(y))) < 1e-6:
            return None
        y_f = np.asarray(y, dtype=np.float32)
        hop = max(64, int(round(sr / 200.0)))
        env_sr = sr / hop
        n_fft = min(1024, max(256, 1 << (len(y_f) - 1).bit_length()))
        n_fft = min(n_fft, len(y_f))
        if n_fft < 32:
            return None
        try:
            S = librosa.feature.melspectrogram(
                y=y_f,
                sr=sr,
                n_fft=n_fft,
                hop_length=hop,
                n_mels=32,
                fmax=min(8000.0, float(sr) * 0.49),
            )
            S_db = librosa.power_to_db(np.maximum(S, 1e-10), ref=np.max)
            env = librosa.onset.onset_strength(S=S_db, sr=sr, hop_length=hop)
        except (RuntimeError, ValueError, librosa.ParameterError):
            return None

        if len(env) < 16 or float(np.std(env)) < 1e-8:
            return None

        stride = 4
        S_ds = np.asarray(S_db[:, ::stride], dtype=np.float64)
        sp_sr = env_sr / stride
        comb_score = LoopEvaluator._build_comb_scorer(env, env_sr, S_ds, sp_sr)
        if comb_score is None:
            return None

        scores = {b: float(comb_score(float(b))) for b in range(min_bpm, max_bpm + 1)}
        peaks: list[tuple[float, int]] = []
        for b in range(min_bpm + 1, max_bpm):
            if scores[b] >= scores[b - 1] and scores[b] >= scores[b + 1]:
                peaks.append((scores[b], b))
        if scores[min_bpm] > scores[min_bpm + 1]:
            peaks.append((scores[min_bpm], min_bpm))
        if scores[max_bpm] > scores[max_bpm - 1]:
            peaks.append((scores[max_bpm], max_bpm))
        peaks.sort(reverse=True)
        if not peaks or peaks[0][0] <= 0.015:
            return None

        candidates: list[tuple[float, int]] = []
        for sc, b in peaks:
            if all(abs(b - kept_b) >= 2 for _, kept_b in candidates):
                candidates.append((sc, b))
                if len(candidates) >= 8:
                    break
        cand_set = {b for _, b in candidates}
        for _, b in list(candidates):
            for mult in (2.0, 0.5):
                ob = int(round(b * mult))
                if min_bpm <= ob <= max_bpm and ob not in cand_set:
                    candidates.append((scores[ob], ob))
                    cand_set.add(ob)

        evaluated: list[tuple[float, float, int, dict[str, Any]]] = []
        for sc, b in candidates:
            g = LoopEvaluator._verify_bpm_grid_alignment(env, env_sr, float(b))
            grid_factor = min(1.0, float(g["grid_lock"]) / 0.55)
            rank_score = sc * (0.20 + 0.80 * grid_factor)
            evaluated.append((rank_score, sc, b, g))
        evaluated.sort(key=lambda item: item[0], reverse=True)

        _best_rank, best_sc, best_int, best_grid = evaluated[0]

        # Octave guard: prefer half tempo if it is >= 150/2 inside range, locks tightly on 16ths,
        # and nearly matches the comb score (prevents double-time inflation).
        half_b = int(round(best_int / 2.0))
        if best_int >= 150 and min_bpm <= half_b <= max_bpm:
            gh = LoopEvaluator._verify_bpm_grid_alignment(env, env_sr, float(half_b))
            if float(gh["r16"]) >= 0.55 and scores[half_b] > best_sc * 0.92:
                best_sc = scores[half_b]
                best_int = half_b
                best_grid = gh

        frac_candidates = [best_int + d / 10.0 for d in range(-5, 6)]
        best_frac = max(frac_candidates, key=comb_score)
        best_frac_sc = float(comb_score(best_frac))
        best_frac_grid = LoopEvaluator._verify_bpm_grid_alignment(
            env, env_sr, float(best_frac)
        )

        use_frac = best_frac_sc > best_sc * 1.15 or (
            float(best_frac_grid["grid_lock"]) - float(best_grid["grid_lock"]) >= 0.15
            and abs(best_frac - best_int) >= 0.15
        )
        if use_frac:
            final_bpm = round(float(best_frac), 2)
            final_sc = best_frac_sc
            final_grid = best_frac_grid
            snapped = False
        else:
            final_bpm = float(best_int)
            final_sc = best_sc
            final_grid = best_grid
            snapped = True

        comb_strength = _clamp(final_sc / 0.35)
        drift_ms = final_grid["grid_drift_ms"]
        if drift_ms is None or float(drift_ms) <= 15.0:
            drift_factor = 1.0
        else:
            drift_factor = _clamp(1.0 - (float(drift_ms) - 15.0) / 25.0, 0.25, 1.0)
        confidence = _clamp(
            (0.45 * comb_strength + 0.55 * float(final_grid["grid_lock"]))
            * drift_factor
        )
        if drift_ms is not None and float(drift_ms) >= 30.0:
            confidence = min(confidence, 0.30)
        confidence = round(confidence, 3)

        tempo_candidates: list[dict[str, Any]] = [
            {
                "bpm": final_bpm,
                "score": round(float(final_sc), 4),
                "grid_lock": final_grid["grid_lock"],
            }
        ]
        for _rk, sc, b, g in evaluated:
            if all(
                abs(float(b) - float(item["bpm"])) >= 1.5 for item in tempo_candidates
            ):
                tempo_candidates.append(
                    {
                        "bpm": float(b),
                        "score": round(float(sc), 4),
                        "grid_lock": g["grid_lock"],
                    }
                )
                if len(tempo_candidates) >= 4:
                    break

        return {
            "bpm": final_bpm,
            "raw_bpm": round(float(best_frac), 2),
            "snapped": snapped,
            "confidence": confidence,
            "tempo_candidates": tempo_candidates,
            "grid_lock": final_grid["grid_lock"],
            "grid_error_ms": final_grid["grid_error_ms"],
            "grid_drift_ms": final_grid["grid_drift_ms"],
        }

    @staticmethod
    def _refine_bpm_to_integer(
        y: np.ndarray, sr: int, raw_bpm: float
    ) -> tuple[float, bool]:
        """Refine a librosa BPM estimate to the best-fitting integer BPM via autocorrelation comb."""
        if (
            not np.isfinite(raw_bpm)
            or raw_bpm <= 0
            or sr <= 0
            or len(y) < int(sr * 1.5)
            or float(np.max(np.abs(y))) < 1e-6
        ):
            return raw_bpm, False
        try:
            hop = max(64, int(round(sr / 200.0)))
            env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
            env_sr = sr / hop
        except (RuntimeError, ValueError, librosa.ParameterError):
            return raw_bpm, False
        if len(env) < 16 or float(np.std(env)) < 1e-8:
            return raw_bpm, False

        x = np.asarray(env, dtype=np.float64) - float(np.mean(env))
        n = len(x)
        fft_size = 1 << (2 * n - 1).bit_length()
        ac = np.fft.irfft(np.abs(np.fft.rfft(x, n=fft_size)) ** 2, n=fft_size)[:n]
        ac = ac / np.arange(n, 0, -1, dtype=np.float64)
        if ac[0] <= 1e-12:
            return raw_bpm, False
        ac = ac / ac[0]

        max_lag = 0.75 * (n - 1)
        multiples = (
            (1, 1.0),
            (2, 1.0),
            (3, 0.7),
            (4, 1.2),
            (6, 0.7),
            (8, 1.2),
            (12, 0.7),
            (16, 1.0),
        )

        def comb_score(bpm: float) -> float:
            period = 60.0 * env_sr / bpm
            weighted_sum = 0.0
            weight_total = 0.0
            for m, w in multiples:
                lag = m * period
                if 1.0 <= lag <= max_lag:
                    lo = int(lag)
                    frac = lag - lo
                    val = float(ac[lo] * (1.0 - frac) + ac[lo + 1] * frac)
                    weighted_sum += w * val
                    weight_total += w
            return weighted_sum / weight_total if weight_total > 0 else 0.0

        lo_int = max(40, round(raw_bpm) - 6)
        hi_int = min(200, round(raw_bpm) + 6)
        best_int = max(
            range(lo_int, hi_int + 1),
            key=lambda b: (comb_score(float(b)), -abs(b - raw_bpm)),
        )
        int_score = comb_score(float(best_int))
        if int_score <= 0:
            return raw_bpm, False

        frac_candidates = [raw_bpm] + [
            best_int + d / 10.0 for d in range(-5, 6) if d != 0
        ]
        best_frac = max(frac_candidates, key=comb_score)
        frac_score = comb_score(best_frac)
        if frac_score > int_score * 1.15:
            return float(best_frac), False
        return float(best_int), abs(float(best_int) - raw_bpm) > 1e-6

    @staticmethod
    def _detect_bpm_info(y: np.ndarray, sr: int) -> dict[str, Any]:
        """Detect BPM via global 4/4 comb search with librosa beat_track fallback."""
        global_info = LoopEvaluator._global_comb_bpm(y, sr)
        if global_info is not None and float(global_info.get("bpm", 0.0)) > 0:
            return global_info
        try:
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            raw_bpm = (
                float(np.atleast_1d(tempo)[0])
                if hasattr(tempo, "__iter__")
                else float(tempo)
            )
            if raw_bpm < 40:
                raw_bpm *= 2
            elif raw_bpm > 200:
                raw_bpm /= 2
            if not np.isfinite(raw_bpm) or raw_bpm <= 0:
                return {
                    "bpm": 0.0,
                    "raw_bpm": 0.0,
                    "snapped": False,
                    "confidence": 0.0,
                    "tempo_candidates": [],
                    "grid_lock": 0.0,
                    "grid_error_ms": None,
                    "grid_drift_ms": None,
                }
            return {
                "bpm": raw_bpm,
                "raw_bpm": raw_bpm,
                "snapped": False,
                "confidence": 0.2,
                "tempo_candidates": [{"bpm": round(raw_bpm, 2), "score": 0.0}],
                "grid_lock": 0.0,
                "grid_error_ms": None,
                "grid_drift_ms": None,
            }
        except (RuntimeError, ValueError, librosa.ParameterError):
            return {
                "bpm": 0.0,
                "raw_bpm": 0.0,
                "snapped": False,
                "confidence": 0.0,
                "tempo_candidates": [],
                "grid_lock": 0.0,
                "grid_error_ms": None,
                "grid_drift_ms": None,
            }

    @staticmethod
    def _detect_bpm(y: np.ndarray, sr: int) -> float:
        """Detect BPM with heuristic tempo correction and integer snapping."""
        return float(LoopEvaluator._detect_bpm_info(y, sr)["bpm"])

    @staticmethod
    def _make_candidate(
        start_time: float,
        end_time: float,
        sr: int,
        bpm: float,
        bar_duration: float,
    ) -> LoopCandidate:
        duration = end_time - start_time
        start_sample = round(start_time * sr)
        end_sample = start_sample + round(duration * sr)
        return LoopCandidate(
            start_sample=start_sample,
            end_sample=end_sample,
            start_time=start_time,
            end_time=end_time,
            duration=duration,
            duration_bars=duration / bar_duration if bar_duration > 0 else 0.0,
            bpm=bpm,
        )

    @staticmethod
    def _overlap_ratio(
        a: ScoredLoopCandidate,
        b: ScoredLoopCandidate,
    ) -> float:
        """Overlap as fraction of the shorter candidate's duration."""
        ca, cb = a.candidate, b.candidate
        overlap_start = max(ca.start_time, cb.start_time)
        overlap_end = min(ca.end_time, cb.end_time)
        overlap = max(0.0, overlap_end - overlap_start)
        shorter = min(ca.duration, cb.duration)
        if shorter <= 0:
            return 0.0
        return overlap / shorter
