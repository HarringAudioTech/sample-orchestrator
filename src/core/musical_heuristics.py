"""Harmonic similarity and musical-awareness heuristics for loop scoring.

Computes a LoopWeave-style harmonic profile (chroma + Tonnetz + spectral
flatness) once per recording, then evaluates both harmonic similarity and a
registry of extensible musical-awareness rules at loop seams and interiors.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import librosa
import numpy as np

# Semitone resolution/consonance table for loop seams: delta = (head_pc - tail_pc) % 12
_SEAM_INTERVAL_SCORES: np.ndarray = np.array(
    [1.00, 0.55, 0.85, 0.80, 0.75, 0.95, 0.15, 0.90, 0.75, 0.80, 0.80, 0.45],
    dtype=np.float64,
)

# Semitone motion table for consecutive internal chunks: delta = (next_pc - prev_pc) % 12
_INTERNAL_INTERVAL_SCORES: np.ndarray = np.array(
    [1.00, 0.55, 0.85, 0.85, 0.85, 0.95, 0.25, 0.95, 0.85, 0.85, 0.85, 0.55],
    dtype=np.float64,
)

# Pairwise matrices M[i, j] = table[(j - i) % 12]
_PC_INDICES = np.arange(12)
_SEAM_INTERVAL_MATRIX: np.ndarray = _SEAM_INTERVAL_SCORES[
    (_PC_INDICES[None, :] - _PC_INDICES[:, None]) % 12
]


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, float(value))))


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors, clipped to [0, 1]."""
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return _clamp(float(np.dot(a, b) / (norm_a * norm_b)))


def _tonnetz_proximity(a: np.ndarray, b: np.ndarray, scale: float = 0.45) -> float:
    """Map Euclidean distance in Tonnetz space to a (0, 1] similarity score."""
    dist = float(np.linalg.norm(a - b))
    return _clamp(float(np.exp(-dist / scale)))


def _weighted_mean(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute an energy-weighted column mean with safe zero handling."""
    if matrix.shape[1] == 0:
        return np.zeros(matrix.shape[0], dtype=np.float64)
    w = np.maximum(weights, 0.0)
    total = float(w.sum())
    if total <= 1e-12:
        return np.mean(matrix, axis=1, dtype=np.float64)
    return (matrix @ w) / total


def _sharpened_distribution(chroma: np.ndarray) -> np.ndarray:
    """Square chroma magnitudes to suppress overtone bleed and normalize."""
    sq = np.square(np.maximum(chroma, 0.0))
    total = float(sq.sum())
    if total <= 1e-12:
        return np.zeros(chroma.shape, dtype=np.float64)
    return sq / total


@dataclass(frozen=True)
class MusicalRuleResult:
    """Outcome of evaluating one musical-awareness heuristic rule."""

    name: str
    score: float
    issue: str | None = None


@dataclass(frozen=True)
class MusicalRule:
    """Weighted, pluggable heuristic rule operating on a ``MusicalContext``."""

    name: str
    weight: float
    evaluator: Callable[[MusicalContext], MusicalRuleResult]


@dataclasses.dataclass
class MusicalContext:
    """Pre-sliced harmonic features for a single loop candidate."""

    is_measurable: bool
    tonality: float
    loop_chroma: np.ndarray
    loop_tonnetz: np.ndarray
    loop_energy: np.ndarray
    global_chroma: np.ndarray
    global_tonnetz: np.ndarray
    head_chroma: np.ndarray
    tail_chroma: np.ndarray
    head_tonnetz: np.ndarray
    tail_tonnetz: np.ndarray
    post_chroma: np.ndarray | None
    chunk_chromas: list[np.ndarray]
    chunk_tonnetz: list[np.ndarray]
    chunk_active: list[bool]
    edge_frames: int


def _unmeasurable_context() -> MusicalContext:
    zero12 = np.zeros(12, dtype=np.float64)
    zero6 = np.zeros(6, dtype=np.float64)
    return MusicalContext(
        is_measurable=False,
        tonality=0.0,
        loop_chroma=np.zeros((12, 0), dtype=np.float64),
        loop_tonnetz=np.zeros((6, 0), dtype=np.float64),
        loop_energy=np.zeros(0, dtype=np.float64),
        global_chroma=zero12,
        global_tonnetz=zero6,
        head_chroma=zero12,
        tail_chroma=zero12,
        head_tonnetz=zero6,
        tail_tonnetz=zero6,
        post_chroma=None,
        chunk_chromas=[],
        chunk_tonnetz=[],
        chunk_active=[],
        edge_frames=1,
    )


class HarmonicProfile:
    """Recording-level chroma, Tonnetz, and spectral-flatness cache."""

    def __init__(self, y: np.ndarray, sr: int, hop_length: int = 512) -> None:
        """Precompute harmonic features once for the entire source recording."""
        self.sr = sr
        self.hop_length = hop_length
        self.chroma = np.zeros((12, 0), dtype=np.float64)
        self.tonnetz = np.zeros((6, 0), dtype=np.float64)
        self.frame_energy = np.zeros(0, dtype=np.float64)
        self.flatness = np.zeros(0, dtype=np.float64)
        self.frame_count = 0

        if sr <= 0 or hop_length < 1 or len(y) < hop_length or not np.any(y):
            return

        y_arr = np.asarray(y, dtype=np.float32)
        n_fft = min(2048, len(y_arr))
        chroma: np.ndarray | None = None

        if sr >= 11025:
            try:
                chroma = librosa.feature.chroma_cqt(
                    y=y_arr, sr=sr, hop_length=hop_length
                )
            except (RuntimeError, ValueError, librosa.ParameterError):
                chroma = None

        if chroma is None:
            try:
                chroma = librosa.feature.chroma_stft(
                    y=y_arr, sr=sr, hop_length=hop_length, n_fft=n_fft
                )
            except (RuntimeError, ValueError, librosa.ParameterError):
                return

        chroma = np.nan_to_num(
            np.asarray(chroma, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        n_frames = int(chroma.shape[1])
        if n_frames == 0:
            return

        try:
            tonnetz = librosa.feature.tonnetz(chroma=chroma)
            tonnetz = np.nan_to_num(
                np.asarray(tonnetz, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
            )
            if tonnetz.shape != (6, n_frames):
                tonnetz = np.zeros((6, n_frames), dtype=np.float64)
        except (RuntimeError, ValueError, librosa.ParameterError):
            tonnetz = np.zeros((6, n_frames), dtype=np.float64)

        try:
            flat_raw = librosa.feature.spectral_flatness(
                y=y_arr, hop_length=hop_length, n_fft=n_fft
            )[0]
            flat_raw = np.nan_to_num(
                np.asarray(flat_raw, dtype=np.float64), nan=1.0, posinf=1.0, neginf=0.0
            )
            if len(flat_raw) >= n_frames:
                flatness = flat_raw[:n_frames]
            elif len(flat_raw) > 0:
                pad_val = float(flat_raw[-1])
                flatness = np.pad(
                    flat_raw, (0, n_frames - len(flat_raw)), constant_values=pad_val
                )
            else:
                flatness = np.ones(n_frames, dtype=np.float64)
        except (RuntimeError, ValueError, librosa.ParameterError):
            flatness = np.zeros(n_frames, dtype=np.float64)

        self.chroma = chroma
        self.tonnetz = tonnetz
        self.frame_energy = chroma.sum(axis=0)
        self.flatness = flatness
        self.frame_count = n_frames

    def build_context(
        self, start_sample: int, end_sample: int, duration_bars: float
    ) -> MusicalContext:
        """Build a ``MusicalContext`` for ``[start_sample, end_sample)``."""
        if self.frame_count < 2 or self.sr <= 0 or end_sample <= start_sample:
            return _unmeasurable_context()

        s_f = max(0, min(start_sample // self.hop_length, self.frame_count))
        e_f = max(
            0,
            min(
                (end_sample + self.hop_length - 1) // self.hop_length,
                self.frame_count,
            ),
        )
        loop_frames = e_f - s_f
        if loop_frames < 2:
            return _unmeasurable_context()

        loop_chroma = self.chroma[:, s_f:e_f]
        loop_tonnetz = self.tonnetz[:, s_f:e_f]
        loop_energy = self.frame_energy[s_f:e_f]
        loop_flatness = self.flatness[s_f:e_f]

        max_energy = float(loop_energy.max())
        active_mask = loop_energy > max(max_energy * 0.05, 1e-8)
        if not np.any(active_mask):
            return _unmeasurable_context()

        active_chroma = loop_chroma[:, active_mask]
        active_flatness = loop_flatness[active_mask]

        p = active_chroma / (active_chroma.sum(axis=0, keepdims=True) + 1e-10)
        entropy = -np.sum(p * np.log(p + 1e-10), axis=0) / np.log(12.0)
        chroma_conc = float(np.clip(1.0 - float(np.mean(entropy)), 0.0, 1.0))
        spec_tonality = float(
            np.clip(1.0 - 2.0 * float(np.mean(active_flatness)), 0.0, 1.0)
        )
        tonality = float(
            np.clip(min(chroma_conc / 0.08, 1.0) * spec_tonality, 0.0, 1.0)
        )

        active_energy = loop_energy[active_mask]
        global_chroma = _weighted_mean(active_chroma, active_energy)
        global_tonnetz = _weighted_mean(loop_tonnetz[:, active_mask], active_energy)

        seam_frames = max(
            1, min(loop_frames // 4, int(round(0.35 * self.sr / self.hop_length)))
        )
        head_chroma = _weighted_mean(
            loop_chroma[:, :seam_frames], loop_energy[:seam_frames]
        )
        head_tonnetz = _weighted_mean(
            loop_tonnetz[:, :seam_frames], loop_energy[:seam_frames]
        )
        tail_chroma = _weighted_mean(
            loop_chroma[:, -seam_frames:], loop_energy[-seam_frames:]
        )
        tail_tonnetz = _weighted_mean(
            loop_tonnetz[:, -seam_frames:], loop_energy[-seam_frames:]
        )

        post_chroma: np.ndarray | None = None
        if e_f + seam_frames <= self.frame_count:
            post_energy = self.frame_energy[e_f : e_f + seam_frames]
            if float(post_energy.sum()) > 1e-8:
                post_chroma = _weighted_mean(
                    self.chroma[:, e_f : e_f + seam_frames], post_energy
                )

        n_chunks = max(4, min(16, int(round(max(duration_bars, 1.0) * 4)), loop_frames))
        boundaries = np.linspace(0, loop_frames, n_chunks + 1, dtype=int)
        chunk_chromas: list[np.ndarray] = []
        chunk_tonnetz: list[np.ndarray] = []
        chunk_energies: list[float] = []
        for idx in range(n_chunks):
            c_lo = int(boundaries[idx])
            c_hi = max(int(boundaries[idx + 1]), c_lo + 1)
            c_hi = min(c_hi, loop_frames)
            c_e = loop_energy[c_lo:c_hi]
            chunk_chromas.append(_weighted_mean(loop_chroma[:, c_lo:c_hi], c_e))
            chunk_tonnetz.append(_weighted_mean(loop_tonnetz[:, c_lo:c_hi], c_e))
            chunk_energies.append(float(np.mean(c_e)) if len(c_e) else 0.0)

        max_chunk_e = max(chunk_energies, default=0.0)
        chunk_active = [e > max(max_chunk_e * 0.05, 1e-8) for e in chunk_energies]

        edge_frames = max(
            1, min(loop_frames // 8, int(round(0.12 * self.sr / self.hop_length)))
        )

        return MusicalContext(
            is_measurable=True,
            tonality=tonality,
            loop_chroma=loop_chroma,
            loop_tonnetz=loop_tonnetz,
            loop_energy=loop_energy,
            global_chroma=global_chroma,
            global_tonnetz=global_tonnetz,
            head_chroma=head_chroma,
            tail_chroma=tail_chroma,
            head_tonnetz=head_tonnetz,
            tail_tonnetz=tail_tonnetz,
            post_chroma=post_chroma,
            chunk_chromas=chunk_chromas,
            chunk_tonnetz=chunk_tonnetz,
            chunk_active=chunk_active,
            edge_frames=edge_frames,
        )


def score_harmonic_similarity(ctx: MusicalContext) -> float:
    """Score LoopWeave-style harmonic coherence across the loop and its seam."""
    if not ctx.is_measurable:
        return 0.5

    active_indices = [i for i, active in enumerate(ctx.chunk_active) if active]
    if active_indices:
        tonnetz_sims = [
            _tonnetz_proximity(ctx.chunk_tonnetz[i], ctx.global_tonnetz, scale=0.45)
            for i in active_indices
        ]
        chroma_sims = [
            _cosine_similarity(ctx.chunk_chromas[i], ctx.global_chroma)
            for i in active_indices
        ]
        mean_tonnetz_sim = float(np.mean(tonnetz_sims))
        mean_chroma_sim = float(np.mean(chroma_sims))
    else:
        mean_tonnetz_sim = 0.5
        mean_chroma_sim = 0.5

    n_frames = ctx.loop_chroma.shape[1]
    mid = max(1, n_frames // 2)
    half1_chroma = _weighted_mean(ctx.loop_chroma[:, :mid], ctx.loop_energy[:mid])
    half2_chroma = _weighted_mean(ctx.loop_chroma[:, mid:], ctx.loop_energy[mid:])
    half_sim = _cosine_similarity(half1_chroma, half2_chroma)

    internal_coherence = (
        0.50 * mean_tonnetz_sim + 0.25 * mean_chroma_sim + 0.25 * half_sim
    )

    boundary_sim = 0.5 * _cosine_similarity(
        ctx.tail_chroma, ctx.head_chroma
    ) + 0.5 * _tonnetz_proximity(ctx.tail_tonnetz, ctx.head_tonnetz, scale=0.45)

    if ctx.post_chroma is not None:
        cont_sim = _cosine_similarity(ctx.post_chroma, ctx.head_chroma)
        seam_continuity = max(boundary_sim, 0.4 * boundary_sim + 0.6 * cont_sim)
    else:
        seam_continuity = boundary_sim

    raw = _clamp(0.55 * seam_continuity + 0.45 * internal_coherence)
    return _clamp(ctx.tonality * raw + (1.0 - ctx.tonality) * 0.5)


def _seam_interval_resolution(ctx: MusicalContext) -> MusicalRuleResult:
    """Evaluate how musically resolved vs jarring the loop wraparound interval is."""
    p_tail = _sharpened_distribution(ctx.tail_chroma)
    p_head = _sharpened_distribution(ctx.head_chroma)
    if not np.any(p_tail) or not np.any(p_head):
        return MusicalRuleResult(name="seam_interval_resolution", score=0.5)

    tail_pc = int(np.argmax(p_tail))
    head_pc = int(np.argmax(p_head))
    delta = (head_pc - tail_pc) % 12
    dominant_score = float(_SEAM_INTERVAL_SCORES[delta])
    expected_score = float(p_tail @ _SEAM_INTERVAL_MATRIX @ p_head)

    score = 0.55 * dominant_score + 0.45 * expected_score

    # Small orphan-note penalty if the boundary dominant pitch is barely present
    # in the interior body of the loop (suggests a stray truncated note).
    n_frames = ctx.loop_chroma.shape[1]
    if n_frames >= 6:
        margin = max(1, min(n_frames // 6, ctx.edge_frames))
        body_chroma = _weighted_mean(
            ctx.loop_chroma[:, margin : n_frames - margin],
            ctx.loop_energy[margin : n_frames - margin],
        )
        p_body = _sharpened_distribution(body_chroma)
        if np.any(p_body):
            penalty = 0.0
            if float(p_body[tail_pc]) < 0.02:
                penalty += 0.08
            if float(p_body[head_pc]) < 0.02:
                penalty += 0.08
            score -= penalty

    score = _clamp(score)
    issue = "Jarring harmonic interval at loop seam" if score < 0.45 else None
    return MusicalRuleResult(name="seam_interval_resolution", score=score, issue=issue)


def _internal_interval_coherence(ctx: MusicalContext) -> MusicalRuleResult:
    """Detect jarring harmonic jumps between consecutive chunks inside the loop."""
    active_indices = [i for i, active in enumerate(ctx.chunk_active) if active]
    if len(active_indices) < 2:
        return MusicalRuleResult(name="internal_interval_coherence", score=0.5)

    step_scores: list[float] = []
    for k in range(len(active_indices) - 1):
        i_prev = active_indices[k]
        i_next = active_indices[k + 1]
        p_prev = _sharpened_distribution(ctx.chunk_chromas[i_prev])
        p_next = _sharpened_distribution(ctx.chunk_chromas[i_next])
        if not np.any(p_prev) or not np.any(p_next):
            continue
        delta = (int(np.argmax(p_next)) - int(np.argmax(p_prev))) % 12
        interval_score = float(_INTERNAL_INTERVAL_SCORES[delta])
        tz_prox = _tonnetz_proximity(
            ctx.chunk_tonnetz[i_prev], ctx.chunk_tonnetz[i_next], scale=0.50
        )
        step_scores.append(0.5 * interval_score + 0.5 * tz_prox)

    if not step_scores:
        return MusicalRuleResult(name="internal_interval_coherence", score=0.5)

    score = _clamp(0.55 * float(np.mean(step_scores)) + 0.45 * float(min(step_scores)))
    issue = (
        "Jarring harmonic jump in middle of loop"
        if (score < 0.45 or float(min(step_scores)) < 0.25)
        else None
    )
    return MusicalRuleResult(
        name="internal_interval_coherence", score=score, issue=issue
    )


def _tonal_center_stability(ctx: MusicalContext) -> MusicalRuleResult:
    """Measure diatonic/modal pitch compactness and half-to-half tonal consistency."""
    g_sum = float(ctx.global_chroma.sum())
    if g_sum <= 1e-12:
        return MusicalRuleResult(name="tonal_center_stability", score=0.5)

    top7 = float(np.sort(ctx.global_chroma)[-7:].sum() / g_sum)
    compactness = _clamp((top7 - 7.0 / 12.0) / (0.90 - 7.0 / 12.0))

    n_frames = ctx.loop_chroma.shape[1]
    mid = max(1, n_frames // 2)
    h1_c = _weighted_mean(ctx.loop_chroma[:, :mid], ctx.loop_energy[:mid])
    h2_c = _weighted_mean(ctx.loop_chroma[:, mid:], ctx.loop_energy[mid:])
    h1_t = _weighted_mean(ctx.loop_tonnetz[:, :mid], ctx.loop_energy[:mid])
    h2_t = _weighted_mean(ctx.loop_tonnetz[:, mid:], ctx.loop_energy[mid:])

    half_tz_prox = _tonnetz_proximity(h1_t, h2_t, scale=0.45)
    half_c_sim = _cosine_similarity(h1_c, h2_c)

    score = _clamp(0.45 * compactness + 0.30 * half_tz_prox + 0.25 * half_c_sim)
    issue = "Unstable tonal center across loop" if score < 0.45 else None
    return MusicalRuleResult(name="tonal_center_stability", score=score, issue=issue)


def _phrase_boundary_harmony(ctx: MusicalContext) -> MusicalRuleResult:
    """Check whether the loop cuts into an intruding chord right at either edge."""
    n_frames = ctx.loop_chroma.shape[1]
    w = ctx.edge_frames
    if n_frames < w * 3:
        return MusicalRuleResult(name="phrase_boundary_harmony", score=0.5)

    start_edge = _weighted_mean(ctx.loop_chroma[:, :w], ctx.loop_energy[:w])
    post_start = _weighted_mean(
        ctx.loop_chroma[:, w : 3 * w], ctx.loop_energy[w : 3 * w]
    )
    end_edge = _weighted_mean(ctx.loop_chroma[:, -w:], ctx.loop_energy[-w:])
    pre_end = _weighted_mean(
        ctx.loop_chroma[:, -3 * w : -w], ctx.loop_energy[-3 * w : -w]
    )

    end_stability = max(
        _cosine_similarity(end_edge, pre_end),
        _cosine_similarity(end_edge, start_edge),
    )
    start_stability = _cosine_similarity(start_edge, post_start)

    score = _clamp(0.65 * end_stability + 0.35 * start_stability)
    issue = (
        "Harmonic change cut mid-transition at loop boundary"
        if (score < 0.45 or min(end_stability, start_stability) < 0.45)
        else None
    )
    return MusicalRuleResult(name="phrase_boundary_harmony", score=score, issue=issue)


DEFAULT_MUSICAL_HEURISTICS: tuple[MusicalRule, ...] = (
    MusicalRule(
        name="seam_interval_resolution",
        weight=0.35,
        evaluator=_seam_interval_resolution,
    ),
    MusicalRule(
        name="internal_interval_coherence",
        weight=0.25,
        evaluator=_internal_interval_coherence,
    ),
    MusicalRule(
        name="tonal_center_stability",
        weight=0.25,
        evaluator=_tonal_center_stability,
    ),
    MusicalRule(
        name="phrase_boundary_harmony",
        weight=0.15,
        evaluator=_phrase_boundary_harmony,
    ),
)


def evaluate_musical_coherence(
    ctx: MusicalContext,
    rules: Sequence[MusicalRule] = DEFAULT_MUSICAL_HEURISTICS,
) -> tuple[float, dict[str, float], list[str]]:
    """Run all musical-awareness rules, returning (score, per_rule_scores, issues)."""
    if not rules:
        return 0.5, {}, []

    if not ctx.is_measurable:
        return 0.5, {rule.name: 0.5 for rule in rules}, []

    per_rule: dict[str, float] = {}
    issues: list[str] = []
    weighted_sum = 0.0
    total_weight = 0.0

    for rule in rules:
        result = rule.evaluator(ctx)
        raw_score = _clamp(result.score)
        blended = _clamp(ctx.tonality * raw_score + (1.0 - ctx.tonality) * 0.5)
        per_rule[rule.name] = blended
        weighted_sum += rule.weight * blended
        total_weight += rule.weight
        if result.issue is not None and ctx.tonality >= 0.3:
            issues.append(result.issue)

    overall = _clamp(weighted_sum / total_weight) if total_weight > 0 else 0.5
    return overall, per_rule, issues
