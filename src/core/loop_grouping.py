"""Vectorized, pluggable upload-wide loop relation detectors and pure-DB clustering."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from sqlmodel import Session, select

from src.database.models import (
    LoopCandidateModel,
    LoopClusterMemberModel,
    LoopClusterModel,
    LoopRelationEdgeModel,
)


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D float32 array with safe zero handling."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    out = mat / safe
    out[norms[:, 0] <= 1e-12] = 0.0
    return out.astype(np.float32, copy=False)


def _shift_cqt_batch(cqt_mat: np.ndarray, semitones: int) -> np.ndarray:
    """Vertically shift a batch of (N, n_bins) CQT spectra by ``semitones``."""
    out = np.zeros_like(cqt_mat)
    n_bins = cqt_mat.shape[1]
    if semitones == 0:
        return cqt_mat.copy()
    if 0 < semitones < n_bins:
        out[:, semitones:] = cqt_mat[:, :-semitones]
    elif 0 < -semitones < n_bins:
        out[:, :semitones] = cqt_mat[:, -semitones:]
    return out


def _resample_batch_cols(arr3d: np.ndarray, target_cols: int) -> np.ndarray:
    """Linearly resample a (N, rows, cols) batch along the last axis to ``target_cols``."""
    n, rows, cols = arr3d.shape
    if n == 0 or cols == 0:
        return np.zeros((n, rows, target_cols), dtype=np.float32)
    if cols == target_cols:
        return arr3d.astype(np.float32, copy=False)
    if cols == 1:
        return np.repeat(arr3d.astype(np.float32, copy=False), target_cols, axis=2)
    idx_f = np.linspace(0.0, cols - 1.0, target_cols)
    lo = np.floor(idx_f).astype(np.int64)
    hi = np.minimum(lo + 1, cols - 1)
    w = (idx_f - lo).astype(np.float32)[None, None, :]
    return arr3d[:, :, lo] * (1.0 - w) + arr3d[:, :, hi] * w


def _bucket_by_bars(nodes: list[CandidateNode]) -> dict[float, list[CandidateNode]]:
    """Group nodes by rounded musical bar length (tol ±5%)."""
    buckets: dict[float, list[CandidateNode]] = {}
    for node in nodes:
        key = round(node.duration_bars, 1)
        if key <= 0:
            continue
        buckets.setdefault(key, []).append(node)
    return buckets


def _stack_bucket(bucket: list[CandidateNode]) -> dict[str, np.ndarray]:
    """Pack and L2-normalize all feature matrices for a same-bar-scale bucket."""
    mel_3d = np.stack([n.mel_16 for n in bucket], axis=0).astype(np.float32, copy=False)
    ch_3d = np.stack([n.chroma_16 for n in bucket], axis=0).astype(
        np.float32, copy=False
    )
    onset = np.stack([n.onset_16 for n in bucket], axis=0).astype(
        np.float32, copy=False
    )
    cqt = np.stack([n.cqt_60 for n in bucket], axis=0).astype(np.float32, copy=False)
    n = len(bucket)
    return {
        "mel_3d": mel_3d,
        "ch_3d": ch_3d,
        "onset": onset,
        "cqt": cqt,
        "mel_n": _l2_normalize_rows(mel_3d.reshape(n, -1)),
        "ch_n": _l2_normalize_rows(ch_3d.reshape(n, -1)),
        "onset_n": _l2_normalize_rows(onset),
        "cqt_n": _l2_normalize_rows(cqt),
    }


def _step_shifts_for_beats(n_beats: int, steps: int) -> list[tuple[int, int]]:
    """Return unique non-zero (step_shift, beat_shift) pairs for ``1..n_beats-1``."""
    seen: set[int] = set()
    pairs: list[tuple[int, int]] = []
    if n_beats < 2 or steps <= 0:
        return pairs
    for k in range(1, n_beats):
        s = round(k * steps / n_beats) % steps
        if s == 0 or s in seen:
            continue
        seen.add(s)
        pairs.append((s, k))
    return pairs


@dataclasses.dataclass(frozen=True)
class GroupingConfig:
    """Thresholds controlling built-in relation detectors."""

    exact_repeat_min_sim: float = 0.88
    exact_repeat_min_component: float = 0.80
    exact_repeat_min_onset: float = 0.70
    beat_rotation_min_sim: float = 0.86
    beat_rotation_min_gain: float = 0.04
    beat_rotation_min_component: float = 0.78
    beat_rotation_min_onset: float = 0.68
    octave_chroma_min_sim: float = 0.86
    octave_unshifted_cqt_max_sim: float = 0.78
    octave_shifted_cqt_min_sim: float = 0.82
    octave_cqt_min_gain: float = 0.08
    rotated_octave_chroma_min_sim: float = 0.84
    rotated_octave_cqt_min_sim: float = 0.80
    scale_containment_min_sim: float = 0.90
    scale_containment_temporal_min_sim: float = 0.82
    scale_containment_full_repeat_min_sim: float = 0.88
    scale_containment_max_parents_per_child: int = 2
    max_extra_edges_per_candidate: int = 3
    enabled_detectors: tuple[str, ...] | None = None


@dataclasses.dataclass(frozen=True)
class CandidateNode:
    """In-memory candidate + decoded numpy fingerprint used by detectors."""

    id: int
    passage_recording_id: int | None
    extraction_pass: int
    source_start_time: float
    source_end_time: float
    duration_bars: float
    overall_score: float
    triage_status: str
    is_static_drone: bool
    mel_16: np.ndarray
    chroma_16: np.ndarray
    cqt_60: np.ndarray
    cqt_60_4: np.ndarray
    onset_16: np.ndarray
    n_beats: int

    @classmethod
    def from_model(cls, row: LoopCandidateModel) -> CandidateNode:
        """Build a ``CandidateNode`` purely from a persisted ``LoopCandidateModel``."""
        fp = row.fingerprint
        mel_16 = np.asarray(fp.get("mel_16") or np.zeros((16, 16)), dtype=np.float32)
        chroma_16 = np.asarray(
            fp.get("chroma_16") or np.zeros((12, 16)), dtype=np.float32
        )
        cqt_60 = np.asarray(fp.get("cqt_60") or np.zeros(60), dtype=np.float32)
        cqt_60_4 = np.asarray(fp.get("cqt_60_4") or np.zeros((60, 4)), dtype=np.float32)
        onset_16 = np.asarray(fp.get("onset_16") or np.zeros(16), dtype=np.float32)
        n_beats = int(fp.get("n_beats") or max(1, round(row.duration_bars * 4.0)))
        return cls(
            id=int(row.id or 0),
            passage_recording_id=row.passage_recording_id,
            extraction_pass=row.extraction_pass,
            source_start_time=row.source_start_time,
            source_end_time=row.source_end_time,
            duration_bars=row.duration_bars,
            overall_score=row.overall_score,
            triage_status=row.triage_status,
            is_static_drone=row.is_static_drone,
            mel_16=mel_16,
            chroma_16=chroma_16,
            cqt_60=cqt_60,
            cqt_60_4=cqt_60_4,
            onset_16=onset_16,
            n_beats=n_beats,
        )


@dataclasses.dataclass(frozen=True)
class DetectedRelation:
    """Directed relation edge emitted by a ``LoopRelationDetector``."""

    source_candidate_id: int
    target_candidate_id: int
    relation_type: str
    confidence: float
    detector_name: str
    detector_version: str
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


class LoopRelationDetector(Protocol):
    """Pluggable contract for discovering musical relations between loop candidates."""

    name: str
    version: str

    def detect(
        self,
        nodes: list[CandidateNode],
        config: GroupingConfig,
    ) -> list[DetectedRelation]:
        """Return all detected relation edges across ``nodes``."""


class ExactRepeatDetector:
    """Detects aligned acoustic repeats and variations across takes or passages."""

    name = "exact_repeat"
    version = "1"

    def detect(
        self, nodes: list[CandidateNode], config: GroupingConfig
    ) -> list[DetectedRelation]:
        edges: list[DetectedRelation] = []
        for bucket in _bucket_by_bars(nodes).values():
            n = len(bucket)
            if n < 2:
                continue
            mats = _stack_bucket(bucket)
            mel_sim = np.clip(mats["mel_n"] @ mats["mel_n"].T, 0.0, 1.0)
            ch_sim = np.clip(mats["ch_n"] @ mats["ch_n"].T, 0.0, 1.0)
            on_sim = np.clip(mats["onset_n"] @ mats["onset_n"].T, 0.0, 1.0)
            sim = 0.45 * mel_sim + 0.40 * ch_sim + 0.15 * on_sim
            iu, ju = np.triu_indices(n, k=1)
            mask = (
                (sim[iu, ju] >= config.exact_repeat_min_sim)
                & (mel_sim[iu, ju] >= config.exact_repeat_min_component)
                & (ch_sim[iu, ju] >= config.exact_repeat_min_component)
                & (on_sim[iu, ju] >= config.exact_repeat_min_onset)
            )
            hits = np.where(mask)[0]
            for h in hits:
                i, j = int(iu[h]), int(ju[h])
                edges.append(
                    DetectedRelation(
                        source_candidate_id=bucket[i].id,
                        target_candidate_id=bucket[j].id,
                        relation_type=self.name,
                        confidence=round(float(sim[i, j]), 4),
                        detector_name=self.name,
                        detector_version=self.version,
                        metadata={
                            "mel_sim": round(float(mel_sim[i, j]), 4),
                            "chroma_sim": round(float(ch_sim[i, j]), 4),
                        },
                    )
                )
        return edges


class BeatRotationDetector:
    """Detects circularly rotated takes shifted by one or more whole beats."""

    name = "beat_rotation"
    version = "1"

    def detect(
        self, nodes: list[CandidateNode], config: GroupingConfig
    ) -> list[DetectedRelation]:
        edges: list[DetectedRelation] = []
        for bucket in _bucket_by_bars(nodes).values():
            n = len(bucket)
            if n < 2:
                continue
            n_beats = bucket[0].n_beats
            mats = _stack_bucket(bucket)
            steps = int(mats["mel_3d"].shape[2])
            shifts = _step_shifts_for_beats(n_beats, steps)
            if not shifts:
                continue

            zero_sim = (
                0.45 * np.clip(mats["mel_n"] @ mats["mel_n"].T, 0.0, 1.0)
                + 0.40 * np.clip(mats["ch_n"] @ mats["ch_n"].T, 0.0, 1.0)
                + 0.15 * np.clip(mats["onset_n"] @ mats["onset_n"].T, 0.0, 1.0)
            )
            best_sim = np.zeros((n, n), dtype=np.float32)
            best_mel = np.zeros((n, n), dtype=np.float32)
            best_ch = np.zeros((n, n), dtype=np.float32)
            best_on = np.zeros((n, n), dtype=np.float32)
            best_shift = np.zeros((n, n), dtype=np.int32)
            for s, k in shifts:
                mel_r = _l2_normalize_rows(
                    np.roll(mats["mel_3d"], shift=-s, axis=2).reshape(n, -1)
                )
                ch_r = _l2_normalize_rows(
                    np.roll(mats["ch_3d"], shift=-s, axis=2).reshape(n, -1)
                )
                on_r = _l2_normalize_rows(np.roll(mats["onset"], shift=-s, axis=1))
                mel_s = np.clip(mats["mel_n"] @ mel_r.T, 0.0, 1.0)
                ch_s = np.clip(mats["ch_n"] @ ch_r.T, 0.0, 1.0)
                on_s = np.clip(mats["onset_n"] @ on_r.T, 0.0, 1.0)
                sim = 0.45 * mel_s + 0.40 * ch_s + 0.15 * on_s
                better = sim > best_sim
                best_sim[better] = sim[better]
                best_mel[better] = mel_s[better]
                best_ch[better] = ch_s[better]
                best_on[better] = on_s[better]
                best_shift[better] = k

            iu, ju = np.triu_indices(n, k=1)
            mask = (
                (best_shift[iu, ju] > 0)
                & (best_sim[iu, ju] >= config.beat_rotation_min_sim)
                & (best_mel[iu, ju] >= config.beat_rotation_min_component)
                & (best_ch[iu, ju] >= config.beat_rotation_min_component)
                & (best_on[iu, ju] >= config.beat_rotation_min_onset)
                & (best_sim[iu, ju] >= zero_sim[iu, ju] + config.beat_rotation_min_gain)
            )
            for h in np.where(mask)[0]:
                i, j = int(iu[h]), int(ju[h])
                edges.append(
                    DetectedRelation(
                        source_candidate_id=bucket[i].id,
                        target_candidate_id=bucket[j].id,
                        relation_type=self.name,
                        confidence=round(float(best_sim[i, j]), 4),
                        detector_name=self.name,
                        detector_version=self.version,
                        metadata={
                            "beat_shift": int(best_shift[i, j]),
                            "n_beats": n_beats,
                        },
                    )
                )
        return edges


class OctaveTranspositionDetector:
    """Detects whole-octave transpositions (high chroma, vertically shifted CQT)."""

    name = "octave_transposition"
    version = "1"

    def detect(
        self, nodes: list[CandidateNode], config: GroupingConfig
    ) -> list[DetectedRelation]:
        edges: list[DetectedRelation] = []
        for bucket in _bucket_by_bars(nodes).values():
            n = len(bucket)
            if n < 2:
                continue
            mats = _stack_bucket(bucket)
            chroma_sim = np.clip(mats["ch_n"] @ mats["ch_n"].T, 0.0, 1.0)
            cqt_zero = np.clip(mats["cqt_n"] @ mats["cqt_n"].T, 0.0, 1.0)
            best_cqt = cqt_zero.copy()
            best_oct = np.zeros((n, n), dtype=np.int32)
            for oct_delta in (-2, -1, 1, 2):
                shifted_n = _l2_normalize_rows(
                    _shift_cqt_batch(mats["cqt"], oct_delta * 12)
                )
                sim = np.clip(mats["cqt_n"] @ shifted_n.T, 0.0, 1.0)
                better = sim > best_cqt
                best_cqt[better] = sim[better]
                best_oct[better] = oct_delta

            cqt_nonzero = np.linalg.norm(mats["cqt"], axis=1) > 1e-8
            pair_nonzero = np.outer(cqt_nonzero, cqt_nonzero)
            iu, ju = np.triu_indices(n, k=1)
            mask = (
                pair_nonzero[iu, ju]
                & (best_oct[iu, ju] != 0)
                & (chroma_sim[iu, ju] >= config.octave_chroma_min_sim)
                & (cqt_zero[iu, ju] < config.octave_unshifted_cqt_max_sim)
                & (best_cqt[iu, ju] >= config.octave_shifted_cqt_min_sim)
                & (best_cqt[iu, ju] >= cqt_zero[iu, ju] + config.octave_cqt_min_gain)
            )
            for h in np.where(mask)[0]:
                i, j = int(iu[h]), int(ju[h])
                conf = 0.5 * float(chroma_sim[i, j]) + 0.5 * float(best_cqt[i, j])
                edges.append(
                    DetectedRelation(
                        source_candidate_id=bucket[i].id,
                        target_candidate_id=bucket[j].id,
                        relation_type=self.name,
                        confidence=round(conf, 4),
                        detector_name=self.name,
                        detector_version=self.version,
                        metadata={
                            "octave_delta": int(best_oct[i, j]),
                            "chroma_sim": round(float(chroma_sim[i, j]), 4),
                            "cqt_shifted_sim": round(float(best_cqt[i, j]), 4),
                        },
                    )
                )
        return edges


class RotatedOctaveDetector:
    """Detects candidates related by both a beat rotation and a whole-octave shift."""

    name = "rotated_octave"
    version = "1"

    def detect(
        self, nodes: list[CandidateNode], config: GroupingConfig
    ) -> list[DetectedRelation]:
        edges: list[DetectedRelation] = []
        for bucket in _bucket_by_bars(nodes).values():
            n = len(bucket)
            if n < 2:
                continue
            n_beats = bucket[0].n_beats
            mats = _stack_bucket(bucket)
            steps = int(mats["ch_3d"].shape[2])
            shifts = _step_shifts_for_beats(n_beats, steps)
            if not shifts:
                continue

            unrot_chroma = np.clip(mats["ch_n"] @ mats["ch_n"].T, 0.0, 1.0)
            best_chroma = np.zeros((n, n), dtype=np.float32)
            best_k = np.zeros((n, n), dtype=np.int32)
            for s, k in shifts:
                ch_r = _l2_normalize_rows(
                    np.roll(mats["ch_3d"], shift=-s, axis=2).reshape(n, -1)
                )
                sim = np.clip(mats["ch_n"] @ ch_r.T, 0.0, 1.0)
                better = sim > best_chroma
                best_chroma[better] = sim[better]
                best_k[better] = k

            cqt_zero = np.clip(mats["cqt_n"] @ mats["cqt_n"].T, 0.0, 1.0)
            best_cqt = cqt_zero.copy()
            best_oct = np.zeros((n, n), dtype=np.int32)
            for oct_delta in (-2, -1, 1, 2):
                shifted_n = _l2_normalize_rows(
                    _shift_cqt_batch(mats["cqt"], oct_delta * 12)
                )
                sim = np.clip(mats["cqt_n"] @ shifted_n.T, 0.0, 1.0)
                better = sim > best_cqt
                best_cqt[better] = sim[better]
                best_oct[better] = oct_delta

            cqt_nonzero = np.linalg.norm(mats["cqt"], axis=1) > 1e-8
            pair_nonzero = np.outer(cqt_nonzero, cqt_nonzero)
            iu, ju = np.triu_indices(n, k=1)
            mask = (
                pair_nonzero[iu, ju]
                & (best_k[iu, ju] > 0)
                & (best_oct[iu, ju] != 0)
                & (best_chroma[iu, ju] >= config.rotated_octave_chroma_min_sim)
                & (
                    best_chroma[iu, ju]
                    >= unrot_chroma[iu, ju] + config.beat_rotation_min_gain
                )
                & (best_cqt[iu, ju] >= config.rotated_octave_cqt_min_sim)
                & (best_cqt[iu, ju] >= cqt_zero[iu, ju] + config.octave_cqt_min_gain)
            )
            for h in np.where(mask)[0]:
                i, j = int(iu[h]), int(ju[h])
                conf = 0.5 * float(best_chroma[i, j]) + 0.5 * float(best_cqt[i, j])
                edges.append(
                    DetectedRelation(
                        source_candidate_id=bucket[i].id,
                        target_candidate_id=bucket[j].id,
                        relation_type=self.name,
                        confidence=round(conf, 4),
                        detector_name=self.name,
                        detector_version=self.version,
                        metadata={
                            "beat_shift": int(best_k[i, j]),
                            "n_beats": n_beats,
                            "octave_delta": int(best_oct[i, j]),
                        },
                    )
                )
        return edges


class ScaleContainmentDetector:
    """Detects shorter loops nested temporally or acoustically inside longer loops."""

    name = "scale_containment"
    version = "2"

    def detect(
        self, nodes: list[CandidateNode], config: GroupingConfig
    ) -> list[DetectedRelation]:
        candidates_by_child: dict[int, list[DetectedRelation]] = {}
        buckets = _bucket_by_bars(nodes)
        stacked = {k: _stack_bucket(v) for k, v in buckets.items()}
        bar_keys = sorted(buckets.keys())

        for p_bars in bar_keys:
            parents = buckets[p_bars]
            p_mats = stacked[p_bars]
            p_starts = np.array(
                [n.source_start_time for n in parents], dtype=np.float64
            )
            p_ends = np.array([n.source_end_time for n in parents], dtype=np.float64)
            n_p = len(parents)
            steps = int(p_mats["mel_3d"].shape[2])

            for c_bars in bar_keys:
                ratio = p_bars / c_bars
                if ratio < 1.9:
                    continue
                children = buckets[c_bars]
                c_mats = stacked[c_bars]
                c_starts = np.array(
                    [n.source_start_time for n in children], dtype=np.float64
                )
                c_ends = np.array(
                    [n.source_end_time for n in children], dtype=np.float64
                )
                n_c = len(children)

                win = max(1, min(steps, round(steps / ratio)))
                c_mel = _l2_normalize_rows(
                    _resample_batch_cols(c_mats["mel_3d"], win).reshape(n_c, -1)
                )
                c_ch = _l2_normalize_rows(
                    _resample_batch_cols(c_mats["ch_3d"], win).reshape(n_c, -1)
                )

                best_sim = np.zeros((n_p, n_c), dtype=np.float32)
                best_pos = np.zeros((n_p, n_c), dtype=np.int32)
                tile_positions = list(range(0, max(1, steps - win + 1), win))
                tile_min_sim = np.ones((n_p, n_c), dtype=np.float32)

                for pos in range(0, steps - win + 1):
                    p_mel = _l2_normalize_rows(
                        p_mats["mel_3d"][:, :, pos : pos + win].reshape(n_p, -1)
                    )
                    p_ch = _l2_normalize_rows(
                        p_mats["ch_3d"][:, :, pos : pos + win].reshape(n_p, -1)
                    )
                    sim = 0.5 * np.clip(p_mel @ c_mel.T, 0.0, 1.0) + 0.5 * np.clip(
                        p_ch @ c_ch.T, 0.0, 1.0
                    )
                    better = sim > best_sim
                    best_sim[better] = sim[better]
                    best_pos[better] = pos
                    if pos in tile_positions:
                        tile_min_sim = np.minimum(tile_min_sim, sim)

                temporal = (p_starts[:, None] <= c_starts[None, :] + 0.05) & (
                    p_ends[:, None] >= c_ends[None, :] - 0.05
                )
                is_full_repeat = (
                    tile_min_sim >= config.scale_containment_full_repeat_min_sim
                )
                emit_mask = (
                    temporal & (best_sim >= config.scale_containment_temporal_min_sim)
                ) | (best_sim >= config.scale_containment_min_sim)

                pi, ci = np.where(emit_mask)
                for idx in range(len(pi)):
                    i, j = int(pi[idx]), int(ci[idx])
                    edge = DetectedRelation(
                        source_candidate_id=parents[i].id,
                        target_candidate_id=children[j].id,
                        relation_type=self.name,
                        confidence=round(float(best_sim[i, j]), 4),
                        detector_name=self.name,
                        detector_version=self.version,
                        metadata={
                            "length_ratio": round(float(ratio), 2),
                            "subwindow_index": int(best_pos[i, j]),
                            "temporal_contained": bool(temporal[i, j]),
                            "is_full_repeat": bool(is_full_repeat[i, j]),
                        },
                    )
                    candidates_by_child.setdefault(children[j].id, []).append(edge)

        cap = max(1, config.scale_containment_max_parents_per_child)
        edges: list[DetectedRelation] = []
        for child_edges in candidates_by_child.values():
            child_edges.sort(
                key=lambda e: (
                    1 if e.metadata.get("temporal_contained") else 0,
                    e.confidence,
                ),
                reverse=True,
            )
            edges.extend(child_edges[:cap])
        return edges


DETECTOR_REGISTRY: dict[str, LoopRelationDetector] = {}


def register_detector(detector: LoopRelationDetector) -> None:
    """Register a pluggable relation detector by name."""
    DETECTOR_REGISTRY[detector.name] = detector


def get_detectors(
    names: tuple[str, ...] | list[str] | None = None,
) -> list[LoopRelationDetector]:
    """Return requested registered detectors (or all built-ins when ``names`` is None)."""
    if names is None:
        return list(DETECTOR_REGISTRY.values())
    return [DETECTOR_REGISTRY[name] for name in names if name in DETECTOR_REGISTRY]


for _builtin in (
    ExactRepeatDetector(),
    BeatRotationDetector(),
    OctaveTranspositionDetector(),
    RotatedOctaveDetector(),
    ScaleContainmentDetector(),
):
    register_detector(_builtin)


def _format_relation_summary(edge: DetectedRelation | None, is_lead: bool) -> str:
    if is_lead:
        return "Lead"
    if edge is None:
        return "Variant"
    meta = edge.metadata
    if edge.relation_type == "exact_repeat":
        return "Repeat"
    if edge.relation_type == "beat_rotation":
        return f"Rotated +{meta.get('beat_shift', '?')} beat(s)"
    if edge.relation_type == "octave_transposition":
        delta = int(meta.get("octave_delta", 0))
        return f"{delta:+d} octave"
    if edge.relation_type == "rotated_octave":
        delta = int(meta.get("octave_delta", 0))
        shift = meta.get("beat_shift", "?")
        return f"Rotated +{shift} beat(s), {delta:+d} oct"
    if edge.relation_type == "scale_containment":
        return f"Sub-loop ({meta.get('length_ratio', '?')}x)"
    return edge.relation_type.replace("_", " ").title()


def cluster_candidate_nodes(
    nodes: list[CandidateNode],
    config: GroupingConfig | None = None,
    detector_names: list[str] | tuple[str, ...] | None = None,
    pinned_leads: set[int] | None = None,
) -> dict[str, Any]:
    """Run detectors, direct score-ordered anchor clustering, and edge sparsification."""
    cfg = config or GroupingConfig()
    pinned = pinned_leads or set()
    active_nodes = [n for n in nodes if not n.is_static_drone]
    drone_nodes = [n for n in nodes if n.is_static_drone]

    names = detector_names if detector_names is not None else cfg.enabled_detectors
    detectors = get_detectors(names)
    all_edges: list[DetectedRelation] = []
    for detector in detectors:
        all_edges.extend(detector.detect(active_nodes, cfg))

    def _lead_sort_key(node: CandidateNode) -> tuple[int, int, float, int]:
        is_pinned = 1 if node.id in pinned else 0
        curated = (
            2
            if node.triage_status == "starred"
            else (1 if node.triage_status == "kept" else 0)
        )
        return (is_pinned, curated, node.overall_score, -node.id)

    relation_priority = {
        "rotated_octave": 5,
        "octave_transposition": 4,
        "beat_rotation": 3,
        "scale_containment": 2,
        "exact_repeat": 1,
    }
    merge_edge_by_pair: dict[tuple[int, int], DetectedRelation] = {}

    for edge in all_edges:
        pair_key = (
            min(edge.source_candidate_id, edge.target_candidate_id),
            max(edge.source_candidate_id, edge.target_candidate_id),
        )
        edge_rank = (relation_priority.get(edge.relation_type, 0), edge.confidence)
        should_merge = edge.relation_type != "scale_containment" or bool(
            edge.metadata.get("is_full_repeat")
        )
        if should_merge:
            mprev = merge_edge_by_pair.get(pair_key)
            mprev_rank = (
                (relation_priority.get(mprev.relation_type, 0), mprev.confidence)
                if mprev is not None
                else (-1, -1.0)
            )
            if mprev is None or edge_rank > mprev_rank:
                merge_edge_by_pair[pair_key] = edge

    # Direct score-ordered anchor clustering: every member must have a direct
    # verified relation to the cluster Lead (no transitive mega-blob chaining).
    sorted_active = sorted(active_nodes, key=_lead_sort_key, reverse=True)
    anchors: list[CandidateNode] = []
    clusters_by_anchor: dict[int, list[CandidateNode]] = {}
    lead_pair_keys: set[tuple[int, int]] = set()
    for node in sorted_active:
        best_anchor_id: int | None = None
        best_rank = (-1, -1.0)
        for anchor in anchors:
            pk = (min(anchor.id, node.id), max(anchor.id, node.id))
            rel = merge_edge_by_pair.get(pk)
            if rel is None:
                continue
            rank = (relation_priority.get(rel.relation_type, 0), rel.confidence)
            if rank > best_rank:
                best_rank = rank
                best_anchor_id = anchor.id
        if best_anchor_id is not None:
            clusters_by_anchor[best_anchor_id].append(node)
            lead_pair_keys.add(
                (min(best_anchor_id, node.id), max(best_anchor_id, node.id))
            )
        else:
            anchors.append(node)
            clusters_by_anchor[node.id] = [node]

    # Sparsify persisted edges: keep all (lead, member) cluster edges plus up to
    # max_extra_edges_per_candidate strongest additional edges per candidate.
    persisted_keys: set[tuple[int, int, str]] = set()
    persisted_edges: list[DetectedRelation] = []

    def _keep_edge(edge: DetectedRelation) -> None:
        key = (edge.source_candidate_id, edge.target_candidate_id, edge.relation_type)
        if key not in persisted_keys:
            persisted_keys.add(key)
            persisted_edges.append(edge)

    for pk in lead_pair_keys:
        rel = merge_edge_by_pair.get(pk)
        if rel is not None:
            _keep_edge(rel)

    extra_by_node: dict[int, list[DetectedRelation]] = {}
    for edge in all_edges:
        pk = (
            min(edge.source_candidate_id, edge.target_candidate_id),
            max(edge.source_candidate_id, edge.target_candidate_id),
        )
        if pk in lead_pair_keys:
            continue
        extra_by_node.setdefault(edge.source_candidate_id, []).append(edge)
        extra_by_node.setdefault(edge.target_candidate_id, []).append(edge)
    extra_cap = max(0, cfg.max_extra_edges_per_candidate)
    if extra_cap > 0:
        for node_edges in extra_by_node.values():
            node_edges.sort(
                key=lambda e: (relation_priority.get(e.relation_type, 0), e.confidence),
                reverse=True,
            )
            for edge in node_edges[:extra_cap]:
                _keep_edge(edge)

    all_groups: list[list[CandidateNode]] = [clusters_by_anchor[a.id] for a in anchors]
    for drone in drone_nodes:
        all_groups.append([drone])

    return {
        "groups": all_groups,
        "merge_edge_by_pair": merge_edge_by_pair,
        "persisted_edges": persisted_edges,
    }


def group_extracted_candidates(
    candidates: Sequence[Any],
    config: GroupingConfig | None = None,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Cluster in-memory extracted candidates for guided preview UI without DB writes."""
    if not candidates:
        return [], []
    nodes: list[CandidateNode] = []
    id_to_orig_idx: dict[int, int] = {}
    for idx, cand in enumerate(candidates):
        node_id = idx + 1
        id_to_orig_idx[node_id] = idx
        fp = getattr(cand, "fingerprint", None) or {}
        duration_bars = float(getattr(cand, "duration_bars", 1.0))
        nodes.append(
            CandidateNode(
                id=node_id,
                passage_recording_id=None,
                extraction_pass=int(getattr(cand, "extraction_pass", 1)),
                source_start_time=float(getattr(cand, "start_time", 0.0)),
                source_end_time=float(getattr(cand, "end_time", 0.0)),
                duration_bars=duration_bars,
                overall_score=float(getattr(cand, "overall_score", 0.0)),
                triage_status="unreviewed",
                is_static_drone=bool(getattr(cand, "is_static_drone", False)),
                mel_16=np.asarray(
                    fp.get("mel_16") or np.zeros((16, 16)), dtype=np.float32
                ),
                chroma_16=np.asarray(
                    fp.get("chroma_16") or np.zeros((12, 16)), dtype=np.float32
                ),
                cqt_60=np.asarray(fp.get("cqt_60") or np.zeros(60), dtype=np.float32),
                cqt_60_4=np.asarray(
                    fp.get("cqt_60_4") or np.zeros((60, 4)), dtype=np.float32
                ),
                onset_16=np.asarray(
                    fp.get("onset_16") or np.zeros(16), dtype=np.float32
                ),
                n_beats=int(fp.get("n_beats") or max(1, round(duration_bars * 4.0))),
            )
        )

    clustered = cluster_candidate_nodes(nodes, config=config)
    raw_groups: list[list[CandidateNode]] = clustered["groups"]
    merge_edge_by_pair: dict[tuple[int, int], DetectedRelation] = clustered[
        "merge_edge_by_pair"
    ]

    # Collapse singleton static drones sharing the same bar length into one
    # family per bar count so Explore never floods dozens of drone cards.
    all_groups: list[list[CandidateNode]] = []
    drones_by_bars: dict[float, list[CandidateNode]] = {}
    for members in raw_groups:
        if len(members) == 1 and members[0].is_static_drone:
            bar_key = round(members[0].duration_bars, 1)
            drones_by_bars.setdefault(bar_key, []).append(members[0])
        else:
            all_groups.append(members)
    for drone_members in drones_by_bars.values():
        drone_members.sort(key=lambda m: (m.overall_score, -m.id), reverse=True)
        all_groups.append(drone_members)

    all_groups.sort(
        key=lambda members: (
            not members[0].is_static_drone,
            members[0].overall_score,
        ),
        reverse=True,
    )

    ordered_indices: list[int] = []
    grouping_meta: list[dict[str, Any]] = []
    for cluster_num, members in enumerate(all_groups, start=1):
        lead = members[0]
        variants = sorted(members[1:], key=lambda m: m.overall_score, reverse=True)
        ordered_members = [lead, *variants]
        lead_pos = len(ordered_indices)
        cluster_id = f"cluster-{cluster_num}"
        cluster_size = len(ordered_members)
        for member in ordered_members:
            is_lead = member.id == lead.id
            pair_key = (min(lead.id, member.id), max(lead.id, member.id))
            rel = merge_edge_by_pair.get(pair_key) if not is_lead else None
            if not is_lead and member.is_static_drone and rel is None:
                rel_type: str | None = "static_drone"
                rel_summary = "Static drone"
            else:
                rel_type = rel.relation_type if rel is not None else None
                rel_summary = _format_relation_summary(rel, is_lead)
            ordered_indices.append(id_to_orig_idx[member.id])
            grouping_meta.append(
                {
                    "cluster_id": cluster_id,
                    "cluster_role": "lead" if is_lead else "variant",
                    "cluster_size": cluster_size,
                    "lead_index": lead_pos,
                    "relation_type": rel_type,
                    "relation_summary": rel_summary,
                }
            )
    return ordered_indices, grouping_meta


def group_upload_candidates(
    db: Session,
    upload_id: int,
    config: GroupingConfig | None = None,
    detector_names: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Group all persisted candidates of an upload purely from SQLite fingerprints."""
    cfg = config or GroupingConfig()
    rows = list(
        db.exec(
            select(LoopCandidateModel)
            .where(LoopCandidateModel.upload_recording_id == upload_id)
            .order_by(LoopCandidateModel.id)
        ).all()
    )
    if not rows:
        return {"cluster_count": 0, "edge_count": 0, "cross_passage_clusters": 0}

    # Preserve any previously user-pinned cluster lead across re-clustering
    pinned_leads = {
        c.representative_candidate_id
        for c in db.exec(
            select(LoopClusterModel).where(
                LoopClusterModel.upload_recording_id == upload_id,
                LoopClusterModel.representative_pinned == True,  # noqa: E712
            )
        ).all()
        if c.representative_candidate_id is not None
    }

    # Atomically clear old edges/members/clusters for this upload
    old_clusters = list(
        db.exec(
            select(LoopClusterModel).where(
                LoopClusterModel.upload_recording_id == upload_id
            )
        ).all()
    )
    old_cluster_ids = [c.id for c in old_clusters if c.id is not None]
    if old_cluster_ids:
        for member in db.exec(
            select(LoopClusterMemberModel).where(
                LoopClusterMemberModel.cluster_id.in_(old_cluster_ids)
            )
        ).all():
            db.delete(member)
    for edge in db.exec(
        select(LoopRelationEdgeModel).where(
            LoopRelationEdgeModel.upload_recording_id == upload_id
        )
    ).all():
        db.delete(edge)
    for cluster in old_clusters:
        db.delete(cluster)
    db.flush()

    nodes = [CandidateNode.from_model(r) for r in rows]
    clustered = cluster_candidate_nodes(
        nodes,
        config=cfg,
        detector_names=detector_names,
        pinned_leads=pinned_leads,
    )
    project_id = rows[0].project_id
    all_groups: list[list[CandidateNode]] = clustered["groups"]
    merge_edge_by_pair: dict[tuple[int, int], DetectedRelation] = clustered[
        "merge_edge_by_pair"
    ]
    persisted_edges: list[DetectedRelation] = clustered["persisted_edges"]

    for edge in persisted_edges:
        db.add(
            LoopRelationEdgeModel(
                project_id=project_id,
                upload_recording_id=upload_id,
                source_candidate_id=edge.source_candidate_id,
                target_candidate_id=edge.target_candidate_id,
                relation_type=edge.relation_type,
                confidence=edge.confidence,
                detector_name=edge.detector_name,
                detector_version=edge.detector_version,
                metadata_json=json.dumps(edge.metadata),
            )
        )

    cross_passage_clusters = 0
    cluster_count = 0
    for members in all_groups:
        lead = members[0]
        passage_ids = {m.passage_recording_id for m in members}
        is_cross = len(passage_ids) > 1
        if is_cross:
            cross_passage_clusters += 1
        has_pass2 = any(m.extraction_pass == 2 for m in members)
        single_passage_id = lead.passage_recording_id if len(passage_ids) == 1 else None
        cluster = LoopClusterModel(
            project_id=project_id,
            upload_recording_id=upload_id,
            passage_recording_id=single_passage_id,
            representative_candidate_id=lead.id,
            representative_pinned=lead.id in pinned_leads,
            cluster_size=len(members),
            has_pass2_members=has_pass2,
            cross_passage=is_cross,
            metadata_json=json.dumps(
                {
                    "is_static_drone": lead.is_static_drone,
                    "bars": sorted({round(m.duration_bars, 2) for m in members}),
                }
            ),
        )
        db.add(cluster)
        db.flush()
        cluster_count += 1

        for m in members:
            is_lead = m.id == lead.id
            pair_key = (min(lead.id, m.id), max(lead.id, m.id))
            rel = merge_edge_by_pair.get(pair_key) if not is_lead else None
            db.add(
                LoopClusterMemberModel(
                    cluster_id=cluster.id,
                    candidate_id=m.id,
                    role="lead" if is_lead else "variant",
                    primary_relation=rel.relation_type if rel is not None else None,
                    relation_summary=_format_relation_summary(rel, is_lead),
                )
            )

    db.commit()
    return {
        "cluster_count": cluster_count,
        "edge_count": len(persisted_edges),
        "cross_passage_clusters": cross_passage_clusters,
    }
