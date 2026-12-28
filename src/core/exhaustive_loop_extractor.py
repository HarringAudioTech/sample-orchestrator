"""Exhaustive Pass-1 + Pass-2 loop extractor with Heuristic v2 scoring and DB persistence."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from typing import Any

import librosa
import numpy as np
from sqlmodel import Session, select

from src.core.audio_span import read_audio_span, resolve_recording_span
from src.core.fragment_finder import FragmentLoopFinder, is_excluded_start
from src.core.loop_evaluator import LoopEvaluator
from src.core.musical_heuristics import (
    DEFAULT_MUSICAL_HEURISTICS,
    HarmonicProfile,
    evaluate_musical_coherence,
    score_harmonic_similarity,
)
from src.core.preservation_service import (
    PreservationConflictError,
    analyze_passage_reextract_impact,
    is_candidate_protected,
    verify_confirmation_token,
)
from src.core.stages.slicing_stage import SlicingStage
from src.database.models import (
    LoopCandidateModel,
    LoopClusterMemberModel,
    LoopClusterModel,
    LoopRelationEdgeModel,
    RecordingModel,
    SampleModel,
)

logger = logging.getLogger(__name__)

DEFAULT_SEAM_SETTINGS: dict[str, Any] = {
    "preset": "auto",
    "seam_strategy": "auto",
    "apply_fades": True,
    "loop_crossfade_ms": 0.0,
    "crossfade_curve": "smoothstep",
    "crossfade_mode": "auto",
    "seam_nudge_mode": "zero_crossing",
    "seam_search_ms": 15.0,
}

HOP_LENGTH = 512
N_MELS = 32
CQT_FMIN_NOTE = "C2"
CQT_MAX_BINS = 60
FINGERPRINT_STEPS = 16


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, float(value))))


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return _clamp(float(np.dot(a, b) / (na * nb)))


def _resample_cols(mat: np.ndarray, target_cols: int) -> np.ndarray:
    """Linearly resample a 2D (rows, cols) feature matrix to ``target_cols`` columns."""
    rows, cols = mat.shape
    if cols == 0:
        return np.zeros((rows, target_cols), dtype=np.float32)
    if cols == target_cols:
        return np.asarray(mat, dtype=np.float32)
    if cols == 1:
        return np.repeat(np.asarray(mat, dtype=np.float32), target_cols, axis=1)
    x_old = np.linspace(0.0, 1.0, cols)
    x_new = np.linspace(0.0, 1.0, target_cols)
    out = np.empty((rows, target_cols), dtype=np.float32)
    for r in range(rows):
        out[r] = np.interp(x_new, x_old, mat[r])
    return out


def _resample_1d(vec: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a 1D feature vector to ``target_len`` samples."""
    n = len(vec)
    if n == 0:
        return np.zeros(target_len, dtype=np.float32)
    if n == target_len:
        return np.asarray(vec, dtype=np.float32)
    if n == 1:
        return np.full(target_len, float(vec[0]), dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, n)
    x_new = np.linspace(0.0, 1.0, target_len)
    return np.asarray(np.interp(x_new, x_old, vec), dtype=np.float32)


def _compute_cqt_mag(
    y: np.ndarray, sr: int, hop_length: int = HOP_LENGTH
) -> np.ndarray:
    """Compute CQT magnitude clamped safely below Nyquist for any sample rate/length."""
    if sr <= 0 or len(y) < max(hop_length * 2, 256):
        return np.zeros((CQT_MAX_BINS, 0), dtype=np.float32)
    fmin = float(librosa.note_to_hz(CQT_FMIN_NOTE))
    nyquist = sr * 0.48
    if nyquist <= fmin:
        return np.zeros((CQT_MAX_BINS, 0), dtype=np.float32)
    max_octaves = math.log2(nyquist / fmin)
    usable_bins = max(12, min(CQT_MAX_BINS, int(math.floor(max_octaves * 12.0))))
    try:
        raw = np.abs(
            librosa.cqt(
                y=np.asarray(y, dtype=np.float32),
                sr=sr,
                hop_length=hop_length,
                fmin=fmin,
                n_bins=usable_bins,
                bins_per_octave=12,
            )
        )
    except (RuntimeError, ValueError, librosa.ParameterError):
        return np.zeros((CQT_MAX_BINS, 0), dtype=np.float32)
    if usable_bins < CQT_MAX_BINS:
        pad = np.zeros((CQT_MAX_BINS - usable_bins, raw.shape[1]), dtype=np.float32)
        raw = np.vstack([raw.astype(np.float32), pad])
    return np.nan_to_num(
        np.asarray(raw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )


def _compute_mel_db(y: np.ndarray, sr: int, hop_length: int = HOP_LENGTH) -> np.ndarray:
    """Compute normalized mel power spectrogram in dB once for a signal."""
    if sr <= 0 or len(y) < hop_length:
        return np.zeros((N_MELS, 0), dtype=np.float32)
    n_fft = min(2048, max(256, 1 << (len(y) - 1).bit_length()))
    n_fft = min(n_fft, len(y))
    if n_fft < 32:
        return np.zeros((N_MELS, 0), dtype=np.float32)
    try:
        mel = librosa.feature.melspectrogram(
            y=np.asarray(y, dtype=np.float32),
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=N_MELS,
        )
        mel_db = librosa.power_to_db(np.maximum(mel, 1e-10), ref=np.max)
    except (RuntimeError, ValueError, librosa.ParameterError):
        return np.zeros((N_MELS, 0), dtype=np.float32)
    return np.nan_to_num(
        np.asarray(mel_db, dtype=np.float32), nan=-80.0, posinf=0.0, neginf=-80.0
    )


def _round_list(arr: np.ndarray) -> list[Any]:
    return np.round(arr.astype(np.float64), 4).tolist()


@dataclasses.dataclass(frozen=True)
class ExtractionConfig:
    """Configuration controlling exhaustive Pass-1 + Pass-2 extraction."""

    bar_counts: tuple[int, ...] = (1, 2, 4, 8)
    min_score: float = 0.25
    micro_jitter_ms: float = 75.0
    run_pass2_fragments: bool = True
    allow_marginal_stretch: bool = False
    max_stretch_ratio: float = 0.05
    silence_top_db: float | None = None
    bpm_override: float | None = None
    reject_unclean_seams: bool = True
    seam_policy: str | None = None
    exclude_drones: bool = False
    max_same_scale_overlap: float | None = None
    default_seam_settings: dict[str, Any] = dataclasses.field(
        default_factory=lambda: dict(DEFAULT_SEAM_SETTINGS)
    )


def _passes_seam_policy(diag: dict[str, Any], seam_score: float, policy: str) -> bool:
    """Evaluate whether a candidate's seam passes the requested cleanliness policy."""
    if policy == "none":
        return True
    if policy == "clean":
        return bool(diag.get("seam_clean", True))
    if policy == "strict":
        return (
            bool(diag.get("seam_clean", True))
            and seam_score >= 0.72
            and float(diag.get("rendered_rms_delta_db", 0.0)) >= -8.0
        )
    if policy == "permissive":
        xf_samples = int(diag.get("crossfade_samples", 0))
        dip_db = float(diag.get("crossfade_rms_dip_db", 0.0))
        true_dip_db = float(diag.get("crossfade_true_dip_db", dip_db))
        phase_corr = diag.get("seam_phase_corr")
        macro_ok = bool(diag.get("macro_slope_aligned", True))
        jump_db = float(diag.get("rendered_jump_db", 0.0))
        click_ratio = float(diag.get("seam_click_ratio", 0.0))
        rms_delta = float(diag.get("rendered_rms_delta_db", 0.0))
        if xf_samples >= 2 and dip_db < -6.0 and true_dip_db < -4.0:
            return False
        if xf_samples >= 2 and phase_corr is not None and float(phase_corr) < -0.35:
            return False
        if not macro_ok and jump_db > -16.0:
            return False
        if jump_db > -12.0 and click_ratio > 4.5:
            return False
        if rms_delta < -16.0:
            return False
        return True
    raise ValueError(f"Unknown seam_policy: {policy!r}")


@dataclasses.dataclass
class ExtractedCandidateData:
    """In-memory candidate produced by exhaustive extraction before DB persistence."""

    extraction_pass: int
    start_time: float
    end_time: float
    duration: float
    duration_bars: float
    bpm: float
    seam_score: float
    musicality_score: float
    overall_score: float
    is_static_drone: bool
    scores: dict[str, Any]
    fingerprint: dict[str, Any]
    seam_settings: dict[str, Any]
    fragment_duration: float | None = None
    stretch_factor: float | None = None
    target_duration: float | None = None
    seam_slide_source_end: float | None = None


@dataclasses.dataclass
class PassageExtractionResult:
    """Complete exhaustive extraction output for one passage or upload."""

    bpm: float
    raw_bpm: float
    bpm_snapped: bool
    bpm_confidence: float
    needs_bpm_review: bool
    duration: float
    sample_rate: int
    candidates: list[ExtractedCandidateData]
    pass1_count: int
    pass2_count: int
    drone_count: int
    excluded_zone_count: int
    rejected_unclean_seams: int = 0
    bpm_grid_lock: float = 0.0
    bpm_grid_error_ms: float | None = None
    bpm_grid_drift_ms: float | None = None


class PassageFeatureCache:
    """Shared audio analysis features computed once per passage for fast scoring."""

    def __init__(
        self,
        y: np.ndarray,
        sr: int,
        bpm_override: float | None = None,
        hop_length: int = HOP_LENGTH,
    ) -> None:
        self.y = np.asarray(y, dtype=np.float32)
        self.sr = int(sr)
        self.hop_length = hop_length
        self.duration = len(self.y) / self.sr if self.sr > 0 else 0.0

        if (
            bpm_override is not None
            and math.isfinite(bpm_override)
            and bpm_override > 0
        ):
            self.bpm = float(bpm_override)
            self.raw_bpm = float(bpm_override)
            self.bpm_snapped = True
            self.bpm_confidence = 1.0
            self.needs_bpm_review = False
            self.bpm_grid_lock = 1.0
            self.bpm_grid_error_ms: float | None = None
            self.bpm_grid_drift_ms: float | None = None
            self.tempo_candidates: list[dict[str, float]] = [
                {"bpm": float(bpm_override), "score": 1.0}
            ]
        else:
            info = LoopEvaluator._detect_bpm_info(self.y, self.sr)
            raw_bpm = float(info["raw_bpm"])
            bpm = float(info["bpm"])
            snapped = bool(info["snapped"])
            self.tempo_candidates = list(info.get("tempo_candidates") or [])
            self.bpm_grid_lock = float(info.get("grid_lock", 0.0))
            self.bpm_grid_error_ms = info.get("grid_error_ms")
            self.bpm_grid_drift_ms = info.get("grid_drift_ms")
            if not math.isfinite(bpm) or bpm <= 0:
                self.bpm = 120.0
                self.raw_bpm = raw_bpm
                self.bpm_snapped = False
                self.bpm_confidence = 0.0
                self.needs_bpm_review = True
            else:
                self.bpm = bpm
                self.raw_bpm = raw_bpm
                self.bpm_snapped = snapped
                self.bpm_confidence = float(
                    info.get("confidence", 0.85 if snapped else 0.35)
                )
                self.needs_bpm_review = self.bpm_confidence < 0.45

        self.bar_duration = 240.0 / self.bpm if self.bpm > 0 else 2.0
        self.beat_duration = self.bar_duration / 4.0

        if len(self.y) >= hop_length and self.sr > 0:
            try:
                self.onset_env = np.asarray(
                    librosa.onset.onset_strength(
                        y=self.y, sr=self.sr, hop_length=hop_length
                    ),
                    dtype=np.float32,
                )
            except (RuntimeError, ValueError, librosa.ParameterError):
                self.onset_env = np.zeros(0, dtype=np.float32)
            try:
                self.rms = np.asarray(
                    librosa.feature.rms(y=self.y, hop_length=hop_length)[0],
                    dtype=np.float32,
                )
            except (RuntimeError, ValueError, librosa.ParameterError):
                self.rms = np.zeros(0, dtype=np.float32)
        else:
            self.onset_env = np.zeros(0, dtype=np.float32)
            self.rms = np.zeros(0, dtype=np.float32)

        self.mel_db = _compute_mel_db(self.y, self.sr, hop_length)
        self.cqt_mag = _compute_cqt_mag(self.y, self.sr, hop_length)
        self.harmonic_profile = HarmonicProfile(self.y, self.sr, hop_length)

        if self.mel_db.shape[1] >= 2:
            mel_lin = 10.0 ** (self.mel_db / 20.0)
            norm_scale = float(np.mean(mel_lin)) + 1e-8
            self.spectral_flux = np.concatenate(
                [
                    np.zeros(1, dtype=np.float32),
                    np.mean(np.abs(np.diff(mel_lin, axis=1)), axis=0) / norm_scale,
                ]
            ).astype(np.float32)
        else:
            self.spectral_flux = np.zeros(self.mel_db.shape[1], dtype=np.float32)

        self.beat_times = LoopEvaluator()._get_beat_times(self.y, self.sr, bpm=self.bpm)
        if len(self.beat_times) == 0:
            self.beat_times = np.array([], dtype=np.float64)

    def frame_bounds(
        self, start_sample: int, end_sample: int, n_frames: int
    ) -> tuple[int, int]:
        """Map sample bounds safely onto frame indices of length ``n_frames``."""
        if n_frames <= 0:
            return 0, 0
        s_f = max(0, min(start_sample // self.hop_length, n_frames - 1))
        e_f = max(
            s_f + 1,
            min((end_sample + self.hop_length - 1) // self.hop_length, n_frames),
        )
        return s_f, e_f


def _build_fingerprint_from_features(
    mel_db: np.ndarray,
    chroma: np.ndarray,
    cqt_mag: np.ndarray,
    onset_env: np.ndarray,
    duration_bars: float,
) -> dict[str, Any]:
    """Pack beat-phase-aligned compact descriptors for pure-DB relation grouping."""
    # Downsample 32 mel bands -> 16 paired bands for compact JSON storage
    if mel_db.shape[0] == N_MELS and mel_db.shape[1] > 0:
        mel_16_bands = mel_db.reshape(16, 2, mel_db.shape[1]).mean(axis=1)
        # Convert to zero-mean unit-energy relative shape per clip for gain invariance
        mel_centered = mel_16_bands - float(np.mean(mel_16_bands))
        mel_16 = _resample_cols(mel_centered, FINGERPRINT_STEPS)
    else:
        mel_16 = np.zeros((16, FINGERPRINT_STEPS), dtype=np.float32)

    if chroma.shape[1] > 0:
        chroma_16 = _resample_cols(chroma, FINGERPRINT_STEPS)
    else:
        chroma_16 = np.zeros((12, FINGERPRINT_STEPS), dtype=np.float32)

    if cqt_mag.shape[1] > 0:
        cqt_60 = np.mean(cqt_mag, axis=1).astype(np.float32)
        cqt_60_4 = _resample_cols(cqt_mag, 4)
    else:
        cqt_60 = np.zeros(CQT_MAX_BINS, dtype=np.float32)
        cqt_60_4 = np.zeros((CQT_MAX_BINS, 4), dtype=np.float32)

    onset_16 = (
        _resample_1d(onset_env, FINGERPRINT_STEPS)
        if len(onset_env) > 0
        else np.zeros(FINGERPRINT_STEPS, dtype=np.float32)
    )
    o_max = float(np.max(onset_16)) if len(onset_16) > 0 else 0.0
    if o_max > 1e-8:
        onset_16 = onset_16 / o_max

    n_beats = max(1, round(duration_bars * 4.0))
    return {
        "mel_16": _round_list(mel_16),
        "chroma_16": _round_list(chroma_16),
        "cqt_60": _round_list(cqt_60),
        "cqt_60_4": _round_list(cqt_60_4),
        "onset_16": _round_list(onset_16),
        "n_beats": n_beats,
        "duration_bars": round(float(duration_bars), 4),
    }


def compute_candidate_fingerprint(
    cache: PassageFeatureCache,
    start_sample: int,
    end_sample: int,
    duration_bars: float,
    rendered_audio: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute a compact, DB-storable fingerprint for Pass-1 or rendered Pass-2 audio."""
    if rendered_audio is not None and len(rendered_audio) >= cache.hop_length:
        y_ren = np.asarray(rendered_audio, dtype=np.float32)
        mel_db = _compute_mel_db(y_ren, cache.sr, cache.hop_length)
        cqt_mag = _compute_cqt_mag(y_ren, cache.sr, cache.hop_length)
        hp = HarmonicProfile(y_ren, cache.sr, cache.hop_length)
        try:
            onset = np.asarray(
                librosa.onset.onset_strength(
                    y=y_ren, sr=cache.sr, hop_length=cache.hop_length
                ),
                dtype=np.float32,
            )
        except (RuntimeError, ValueError, librosa.ParameterError):
            onset = np.zeros(0, dtype=np.float32)
        return _build_fingerprint_from_features(
            mel_db, hp.chroma, cqt_mag, onset, duration_bars
        )

    m0, m1 = cache.frame_bounds(start_sample, end_sample, cache.mel_db.shape[1])
    c0, c1 = cache.frame_bounds(
        start_sample, end_sample, cache.harmonic_profile.chroma.shape[1]
    )
    q0, q1 = cache.frame_bounds(start_sample, end_sample, cache.cqt_mag.shape[1])
    o0, o1 = cache.frame_bounds(start_sample, end_sample, len(cache.onset_env))
    return _build_fingerprint_from_features(
        cache.mel_db[:, m0:m1] if m1 > m0 else np.zeros((N_MELS, 0), dtype=np.float32),
        (
            cache.harmonic_profile.chroma[:, c0:c1]
            if c1 > c0
            else np.zeros((12, 0), dtype=np.float32)
        ),
        (
            cache.cqt_mag[:, q0:q1]
            if q1 > q0
            else np.zeros((CQT_MAX_BINS, 0), dtype=np.float32)
        ),
        cache.onset_env[o0:o1] if o1 > o0 else np.zeros(0, dtype=np.float32),
        duration_bars,
    )


def _compute_seam_and_musicality(
    cache: PassageFeatureCache,
    start_sample: int,
    end_sample: int,
    duration_bars: float,
    seam_settings: dict[str, Any],
    slicer: SlicingStage,
    render_params: dict[str, Any] | None = None,
) -> tuple[float, float, float, bool, dict[str, Any], np.ndarray]:
    """Score achievable seam quality and groove/activity (Heuristic v2)."""
    params = {**slicer.default_params, **seam_settings, **(render_params or {})}
    is_tiled = bool(params.get("target_duration"))
    resolved_seam_settings = dict(seam_settings)
    if is_tiled and params.get("seam_strategy") == "auto":
        target_samples = max(2, round(float(params["target_duration"]) * cache.sr))
        best_tiled: (
            tuple[np.ndarray, int, int, str, int, dict[str, Any], dict[str, Any]] | None
        ) = None
        best_tiled_rank: tuple[int, float] = (-1, -1e9)
        for xf_ms in (0.0, 5.0, 15.0):
            try_params = {
                **params,
                "loop_crossfade_ms": xf_ms,
                "apply_fades": xf_ms > 0.0,
            }
            cand_audio, cand_s, cand_e, _, _ = slicer.render_tiled_loop_audio(
                cache.y, cache.sr, start_sample, end_sample, target_samples, try_params
            )
            cand_xf_samples = (
                max(int(xf_ms * cache.sr / 1000.0), 0) if xf_ms > 0.0 else 0
            )
            cand_xf_mode = "tiled" if cand_xf_samples >= 2 else "none"
            cand_strat = (
                "natural_zero_crossing"
                if xf_ms == 0.0
                else f"auto_crossfade_{int(xf_ms)}ms"
            )
            cand_diag = slicer.compute_seam_diagnostics(
                y=cache.y,
                sr=cache.sr,
                req_start=start_sample,
                req_end=end_sample,
                actual_start=cand_s,
                actual_end=cand_e,
                rendered_audio=cand_audio,
                crossfade_mode_used=cand_xf_mode,
                crossfade_samples=cand_xf_samples,
                seam_strategy_used=cand_strat,
            )
            cand_settings = {
                **resolved_seam_settings,
                "seam_strategy": "auto",
                "seam_strategy_used": cand_strat,
                "loop_crossfade_ms": float(xf_ms),
            }
            ok = (
                float(cand_diag.get("rendered_seam_score", 0.0)) >= 0.70
                and float(cand_diag.get("rendered_jump_db", 0.0)) <= -18.0
            )
            rank = (1 if ok else 0, float(cand_diag.get("rendered_seam_score", 0.0)))
            if rank > best_tiled_rank:
                best_tiled_rank = rank
                best_tiled = (
                    cand_audio,
                    cand_s,
                    cand_e,
                    cand_xf_mode,
                    cand_xf_samples,
                    cand_diag,
                    cand_settings,
                )
            if ok:
                break
        assert best_tiled is not None
        (
            rendered,
            actual_start,
            actual_end,
            xf_mode,
            xf_samples,
            diag,
            resolved_seam_settings,
        ) = best_tiled
    elif not is_tiled and params.get("seam_strategy") == "auto":
        (
            rendered,
            actual_start,
            actual_end,
            xf_mode,
            xf_samples,
            diag,
            auto_settings,
        ) = slicer.resolve_auto_seam(
            cache.y,
            cache.sr,
            start_sample,
            end_sample,
            seam_search_ms=float(params.get("seam_search_ms", 15.0)),
        )
        resolved_seam_settings = {**resolved_seam_settings, **auto_settings}
    else:
        rendered, actual_start, actual_end, _, _loop_frames = slicer.render_loop_audio(
            cache.y, cache.sr, start_sample, end_sample, params
        )
        crossfade_ms = float(params.get("loop_crossfade_ms", 10.0))
        if params.get("apply_fades", True):
            if is_tiled:
                xf_samples = max(int(crossfade_ms * cache.sr / 1000.0), 0)
                xf_mode = "tiled" if xf_samples >= 2 else "none"
            else:
                xf_mode, xf_samples = slicer._source_crossfade_plan(
                    len(cache.y),
                    actual_start,
                    actual_end,
                    cache.sr,
                    crossfade_ms,
                    mode_preference=str(params.get("crossfade_mode", "auto")),
                )
        else:
            xf_mode, xf_samples = "none", 0

        diag = slicer.compute_seam_diagnostics(
            y=cache.y,
            sr=cache.sr,
            req_start=start_sample,
            req_end=end_sample,
            actual_start=actual_start,
            actual_end=actual_end,
            rendered_audio=rendered,
            crossfade_mode_used=xf_mode,
            crossfade_samples=xf_samples,
            seam_strategy_used=str(params.get("seam_strategy_used", "manual")),
        )

    # 1. Achievable Seam Quality (0-1)
    ren_continuity = float(diag["rendered_seam_score"])
    if not diag.get("macro_slope_aligned", True):
        ren_continuity *= 0.4
    jump_db = float(diag["rendered_jump_db"])
    jump_score = _clamp(1.0 - (jump_db + 30.0) / 36.0)
    click_ratio = float(diag.get("seam_click_ratio", 0.0))
    is_src_xf = (
        diag.get("crossfade_mode_used") in ("pre", "post")
        and int(diag.get("crossfade_samples", 0)) >= 2
    )
    eff_continuity = ren_continuity
    eff_jump_score = jump_score
    if diag.get("seam_clean", True) and click_ratio <= 2.2:
        if is_src_xf:
            eff_continuity = max(
                ren_continuity, _clamp(1.0 - max(0.0, click_ratio - 1.0) / 3.0)
            )
        eff_jump_score = max(
            jump_score, _clamp(1.0 - max(0.0, click_ratio - 1.0) / 3.5)
        )

    dip_db = float(diag.get("crossfade_true_dip_db", diag["crossfade_rms_dip_db"]))
    peak_db = float(diag.get("crossfade_true_swell_db", diag["crossfade_rms_peak_db"]))
    phase_corr = diag["seam_phase_corr"]
    dip_penalty = _clamp((-1.5 - dip_db) / 10.0) if dip_db < -1.5 else 0.0
    swell_penalty = (
        _clamp((peak_db - 1.5) / 6.0)
        if (peak_db > 1.5 and phase_corr is not None and float(phase_corr) > 0.2)
        else 0.0
    )
    phase_penalty = (
        _clamp((-float(phase_corr)) * 0.5)
        if phase_corr is not None and float(phase_corr) < 0.0
        else 0.0
    )
    fade_integrity = _clamp(
        1.0 - 0.5 * dip_penalty - 0.35 * swell_penalty - 0.35 * phase_penalty
    )

    # Boundary mel timbre match from cached mel spectrogram
    m0, m1 = cache.frame_bounds(start_sample, end_sample, cache.mel_db.shape[1])
    if m1 - m0 >= 4:
        edge_w = min(4, (m1 - m0) // 2)
        head_mel = np.mean(cache.mel_db[:, m0 : m0 + edge_w], axis=1)
        tail_mel = np.mean(cache.mel_db[:, m1 - edge_w : m1], axis=1)
        mel_dist = float(np.mean(np.abs(head_mel - tail_mel)))
        boundary_timbre = _clamp(1.0 - mel_dist / 30.0)
    else:
        boundary_timbre = 0.5

    musical_ctx = cache.harmonic_profile.build_context(
        start_sample, end_sample, duration_bars
    )
    harmonic_sim = score_harmonic_similarity(musical_ctx)

    # Boundary masking (new note attack at start helps disguise seam)
    o0, o1 = cache.frame_bounds(start_sample, end_sample, len(cache.onset_env))
    if o1 - o0 >= 4:
        env_seg = cache.onset_env[o0:o1]
        env_ref = float(np.percentile(env_seg, 90)) + 1e-6
        head_atk = float(np.max(env_seg[: min(3, len(env_seg))])) / env_ref
        tail_atk = float(np.max(env_seg[max(0, len(env_seg) - 3) :])) / env_ref
        boundary_mask = _clamp(
            0.5 + 0.35 * min(head_atk, 1.5) - 0.25 * min(tail_atk, 1.5)
        )
    else:
        boundary_mask = 0.5

    entry_zero_score = _clamp((-float(diag.get("entry_level_db", 0.0)) - 6.0) / 30.0)
    exit_zero_score = _clamp((-float(diag.get("exit_level_db", 0.0)) - 6.0) / 30.0)
    edge_zero_score = 0.5 * (entry_zero_score + exit_zero_score)

    seam_score = _clamp(
        0.24 * eff_continuity
        + 0.14 * edge_zero_score
        + 0.12 * eff_jump_score
        + 0.18 * fade_integrity
        + 0.14 * boundary_timbre
        + 0.09 * harmonic_sim
        + 0.09 * boundary_mask
    )
    if not diag.get("seam_clean", True):
        seam_score = _clamp(seam_score * 0.75)

    # 2. Musicality & Activity (Anti-Drone)
    r0, r1 = cache.frame_bounds(start_sample, end_sample, len(cache.rms))
    if r1 - r0 >= 2:
        rms_seg = cache.rms[r0:r1]
        rms_mean = float(np.mean(rms_seg))
        rms_cv = float(np.std(rms_seg) / rms_mean) if rms_mean > 1e-8 else 0.0
    else:
        rms_cv = 0.0

    s0, s1 = cache.frame_bounds(start_sample, end_sample, len(cache.spectral_flux))
    spectral_flux_mean = float(np.mean(cache.spectral_flux[s0:s1])) if s1 > s0 else 0.0

    c0, c1 = cache.frame_bounds(
        start_sample, end_sample, cache.harmonic_profile.chroma.shape[1]
    )
    if c1 - c0 >= 2:
        ch_seg = cache.harmonic_profile.chroma[:, c0:c1]
        chroma_motion = float(np.mean(np.abs(np.diff(ch_seg, axis=1))))
    else:
        chroma_motion = 0.0

    duration_sec = max(1e-6, (end_sample - start_sample) / cache.sr)
    if o1 - o0 >= 3 and float(np.max(cache.onset_env[o0:o1])) > 1e-5:
        local_env = cache.onset_env[o0:o1]
        thresh = max(float(np.mean(local_env)) + 0.5 * float(np.std(local_env)), 0.15)
        peaks = int(
            np.sum(
                (local_env[1:-1] >= local_env[:-2])
                & (local_env[1:-1] > local_env[2:])
                & (local_env[1:-1] >= thresh)
            )
        )
        onset_density = peaks / duration_sec
    else:
        onset_density = 0.0

    is_static_drone = (rms_cv < 0.045 and spectral_flux_mean < 0.02) or (
        rms_cv < 0.04
        and spectral_flux_mean < 0.04
        and chroma_motion < 0.03
        and onset_density < 0.25
    )

    # Reward rhythmic OR harmonic/timbral motion (evolving pads still score high!)
    dyn_score = _clamp(rms_cv / 0.30)
    flux_score = _clamp(spectral_flux_mean / 0.22)
    chroma_score = _clamp(chroma_motion / 0.12)
    rhythm_score = _clamp(onset_density / 2.0)
    activity_score = max(
        0.5 * dyn_score + 0.5 * rhythm_score,
        0.5 * flux_score + 0.5 * chroma_score,
        0.4 * dyn_score + 0.35 * flux_score + 0.25 * chroma_score,
    )
    if is_static_drone:
        activity_score = min(activity_score, 0.15)

    coherence, musical_scores, musical_issues = evaluate_musical_coherence(
        musical_ctx, DEFAULT_MUSICAL_HEURISTICS
    )

    # Beat alignment from cached beat times
    start_t = start_sample / cache.sr
    end_t = end_sample / cache.sr
    if len(cache.beat_times) > 0:
        beat_period = cache.beat_duration
        sd = float(np.min(np.abs(cache.beat_times - start_t)))
        ed = float(np.min(np.abs(cache.beat_times - end_t)))
        beat_align = 0.5 * (
            _clamp(1.0 - sd / beat_period) + _clamp(1.0 - ed / beat_period)
        )
    else:
        beat_align = 0.5

    musicality_score = _clamp(
        0.45 * activity_score
        + 0.30 * coherence
        + 0.15 * beat_align
        + 0.10 * rhythm_score
    )

    overall = _clamp(0.55 * seam_score + 0.45 * musicality_score)
    if is_static_drone:
        overall = _clamp(overall * 0.35)

    details: dict[str, Any] = {
        "heuristic_version": "v2",
        "seam_score": round(seam_score, 4),
        "musicality_score": round(musicality_score, 4),
        "overall_score": round(overall, 4),
        "rendered_continuity": round(ren_continuity, 4),
        "jump_score": round(jump_score, 4),
        "fade_integrity": round(fade_integrity, 4),
        "boundary_timbre": round(boundary_timbre, 4),
        "harmonic_similarity": round(harmonic_sim, 4),
        "boundary_masking": round(boundary_mask, 4),
        "activity_score": round(activity_score, 4),
        "musical_coherence": round(coherence, 4),
        "beat_alignment": round(beat_align, 4),
        "rhythm_score": round(rhythm_score, 4),
        "rms_cv": round(rms_cv, 4),
        "spectral_flux_mean": round(spectral_flux_mean, 4),
        "chroma_motion": round(chroma_motion, 4),
        "onset_density": round(onset_density, 4),
        "is_static_drone": is_static_drone,
        "musical_scores": musical_scores,
        "musical_issues": musical_issues,
        "seam_diagnostics": diag,
        "resolved_seam_settings": resolved_seam_settings,
    }
    return seam_score, musicality_score, overall, is_static_drone, details, rendered


def _collapse_micro_jitter(
    candidates: list[ExtractedCandidateData],
    jitter_sec: float,
) -> list[ExtractedCandidateData]:
    """Collapse only near-identical same-bar-length candidates, keeping beat rotations."""
    ordered = sorted(
        candidates,
        key=lambda c: (c.overall_score, -c.start_time, -c.end_time),
        reverse=True,
    )
    kept: list[ExtractedCandidateData] = []
    for cand in ordered:
        bars_key = round(cand.duration_bars, 1)
        duplicate = any(
            round(existing.duration_bars, 1) == bars_key
            and abs(existing.start_time - cand.start_time) <= jitter_sec
            for existing in kept
        )
        if not duplicate:
            kept.append(cand)
    kept.sort(key=lambda c: (c.start_time, c.duration_bars))
    return kept


def _collapse_pass2_cross_bars(
    candidates: list[ExtractedCandidateData],
    jitter_sec: float,
) -> list[ExtractedCandidateData]:
    """Keep the shortest canonical bar target within 0.02 of best for each Pass-2 fragment."""
    groups: list[list[ExtractedCandidateData]] = []
    for cand in sorted(
        candidates, key=lambda c: (c.start_time, c.end_time, c.duration_bars)
    ):
        placed = False
        for group in groups:
            ref = group[0]
            if (
                abs(cand.start_time - ref.start_time) <= jitter_sec
                and abs(cand.end_time - ref.end_time) <= jitter_sec
            ):
                group.append(cand)
                placed = True
                break
        if not placed:
            groups.append([cand])

    kept: list[ExtractedCandidateData] = []
    for group in groups:
        best_score = max(c.overall_score for c in group)
        viable = [c for c in group if c.overall_score >= best_score - 0.02]
        winner = min(viable, key=lambda c: (c.duration_bars, -c.overall_score))
        kept.append(winner)
    kept.sort(key=lambda c: (c.start_time, c.duration_bars))
    return kept


def _suppress_same_scale_overlap(
    candidates: list[ExtractedCandidateData],
    max_overlap_ratio: float,
) -> list[ExtractedCandidateData]:
    """Suppress lower-scoring same-bar-length candidates exceeding temporal overlap ratio."""
    ordered = sorted(
        candidates,
        key=lambda c: (not c.is_static_drone, c.overall_score, -c.start_time),
        reverse=True,
    )
    kept: list[ExtractedCandidateData] = []
    for cand in ordered:
        bars_key = round(cand.duration_bars, 1)
        too_close = False
        for existing in kept:
            if round(existing.duration_bars, 1) != bars_key:
                continue
            overlap = max(
                0.0,
                min(existing.end_time, cand.end_time)
                - max(existing.start_time, cand.start_time),
            )
            min_dur = max(1e-6, min(existing.duration, cand.duration))
            if overlap / min_dur > max_overlap_ratio:
                too_close = True
                break
        if not too_close:
            kept.append(cand)
    kept.sort(key=lambda c: (c.start_time, c.duration_bars))
    return kept


def _enumerate_pass1_intervals(
    cache: PassageFeatureCache,
    config: ExtractionConfig,
) -> list[tuple[int, int, float]]:
    """Enumerate ALL beat-grid (or integer-BPM grid fallback) intervals across bar_counts."""
    evaluator = LoopEvaluator(silence_top_db=config.silence_top_db)
    regions = evaluator._active_regions(cache.y)
    sr = cache.sr
    bar_dur = cache.bar_duration
    beat_dur = cache.beat_duration
    tol = 0.15 * bar_dur
    intervals: list[tuple[int, int, float]] = []
    seen_keys: set[tuple[int, int]] = set()

    def add_interval(s_t: float, e_t: float, n_bars: int) -> None:
        s_idx = max(0, min(round(s_t * sr), len(cache.y)))
        e_idx = max(s_idx, min(round(e_t * sr), len(cache.y)))
        if e_idx - s_idx < max(64, int(0.05 * sr)):
            return
        # Quantize dedup key to 1 ms so exact same grid point isn't evaluated twice
        key = (s_idx // max(1, sr // 1000), e_idx // max(1, sr // 1000))
        if key in seen_keys:
            return
        seen_keys.add(key)
        intervals.append((s_idx, e_idx, float(n_bars)))

    for n_bars in config.bar_counts:
        target_dur = n_bars * bar_dur
        if target_dur > cache.duration + 1e-6 or target_dur < 0.25:
            continue
        if len(cache.beat_times) >= 4:
            for reg_s, reg_e in regions:
                reg_s_t = reg_s / sr
                reg_e_t = reg_e / sr
                reg_beats = cache.beat_times[
                    (cache.beat_times >= reg_s_t) & (cache.beat_times <= reg_e_t)
                ]
                for i, start_t in enumerate(reg_beats):
                    s_f = float(start_t)
                    if s_f + target_dur <= reg_e_t + 1e-6:
                        # Clamp directly to bar length on every beat anchor
                        # so beat rotations (+0, +1, +2, +3 beats) all survive.
                        add_interval(s_f, min(reg_e_t, s_f + target_dur), n_bars)
                        continue
                    for j in range(i + 1, len(reg_beats)):
                        dur = float(reg_beats[j] - start_t)
                        if dur < target_dur - tol:
                            continue
                        if dur > target_dur + tol:
                            break
                        if float(reg_beats[j]) - target_dur >= reg_s_t:
                            add_interval(
                                float(reg_beats[j]) - target_dur,
                                float(reg_beats[j]),
                                n_bars,
                            )
                            break
        else:
            step = max(beat_dur, 0.25)
            for reg_s, reg_e in regions:
                s_t = reg_s / sr
                reg_e_t = reg_e / sr
                while s_t + target_dur <= reg_e_t + 1e-6:
                    add_interval(s_t, s_t + target_dur, n_bars)
                    s_t += step

    return intervals


def extract_loops_from_audio(
    y: np.ndarray,
    sr: int,
    config: ExtractionConfig | None = None,
) -> PassageExtractionResult:
    """Run uncapped Pass-1 (perfect loops) + Pass-2 (fractional repeats) on an array."""
    cfg = config or ExtractionConfig()
    cache = PassageFeatureCache(y, sr, bpm_override=cfg.bpm_override)
    if len(cache.y) == 0 or cache.sr <= 0:
        return PassageExtractionResult(
            bpm=cache.bpm,
            raw_bpm=cache.raw_bpm,
            bpm_snapped=cache.bpm_snapped,
            bpm_confidence=cache.bpm_confidence,
            needs_bpm_review=cache.needs_bpm_review,
            duration=0.0,
            sample_rate=cache.sr,
            candidates=[],
            pass1_count=0,
            pass2_count=0,
            drone_count=0,
            excluded_zone_count=0,
            bpm_grid_lock=cache.bpm_grid_lock,
            bpm_grid_error_ms=cache.bpm_grid_error_ms,
            bpm_grid_drift_ms=cache.bpm_grid_drift_ms,
        )

    slicer = SlicingStage()
    jitter_sec = min(max(0.0, cfg.micro_jitter_ms) / 1000.0, 0.25 * cache.beat_duration)
    policy = (
        cfg.seam_policy
        if cfg.seam_policy is not None
        else ("clean" if cfg.reject_unclean_seams else "none")
    )

    # --- Pass 1: Exhaustive Perfect Loops ---
    rejected_unclean_seams = 0
    raw_pass1: list[ExtractedCandidateData] = []
    intervals = _enumerate_pass1_intervals(cache, cfg)
    for s_idx, e_idx, n_bars in intervals:
        seg = cache.y[s_idx:e_idx]
        if len(seg) == 0 or float(np.sqrt(np.mean(seg * seg))) < 1e-4:
            continue
        seam, mus, overall, is_drone, details, _ = _compute_seam_and_musicality(
            cache, s_idx, e_idx, n_bars, cfg.default_seam_settings, slicer
        )
        if cfg.exclude_drones and is_drone:
            continue
        if not _passes_seam_policy(details["seam_diagnostics"], seam, policy):
            rejected_unclean_seams += 1
            continue
        if not is_drone and overall < cfg.min_score:
            continue
        if is_drone and seam < cfg.min_score:
            continue
        fp = compute_candidate_fingerprint(cache, s_idx, e_idx, n_bars)
        raw_pass1.append(
            ExtractedCandidateData(
                extraction_pass=1,
                start_time=s_idx / cache.sr,
                end_time=e_idx / cache.sr,
                duration=(e_idx - s_idx) / cache.sr,
                duration_bars=n_bars,
                bpm=cache.bpm,
                seam_score=seam,
                musicality_score=mus,
                overall_score=overall,
                is_static_drone=is_drone,
                scores=details,
                fingerprint=fp,
                seam_settings=dict(
                    details.get("resolved_seam_settings") or cfg.default_seam_settings
                ),
            )
        )

    pass1 = _collapse_micro_jitter(raw_pass1, jitter_sec)
    if cfg.max_same_scale_overlap is not None:
        pass1 = _suppress_same_scale_overlap(pass1, cfg.max_same_scale_overlap)

    # Exclusion zones from viable non-drone Pass-1 loops (first 90% of loop span)
    viable_thresh = max(cfg.min_score, 0.35)
    excluded_zones = [
        (c.start_time, c.start_time + 0.90 * c.duration)
        for c in pass1
        if not c.is_static_drone and c.overall_score >= viable_thresh
    ]

    # --- Pass 2: Exhaustive Fractional Repeats on Uncovered Audio ---
    pass2: list[ExtractedCandidateData] = []
    if cfg.run_pass2_fragments and cfg.bar_counts:
        finder = FragmentLoopFinder(
            min_bars=min(cfg.bar_counts),
            max_bars=max(cfg.bar_counts),
            min_score=min(cfg.min_score, 0.25),
            allow_marginal_stretch=cfg.allow_marginal_stretch,
            max_stretch_ratio=cfg.max_stretch_ratio,
            silence_top_db=cfg.silence_top_db,
            exhaustive=True,
            micro_jitter_ms=cfg.micro_jitter_ms,
        )
        found = finder.find_fragments(
            cache.y, cache.sr, cache.bpm, excluded_zones=excluded_zones
        )
        raw_pass2: list[ExtractedCandidateData] = []
        min_repeat_frag_sec = max(0.35, 0.75 * cache.beat_duration)
        for sc in found:
            fc = sc.candidate
            if is_excluded_start(fc.start_time, excluded_zones):
                continue
            if fc.fragment_duration < min_repeat_frag_sec and fc.repeat_count > 4.0:
                continue
            s_idx = max(0, min(round(fc.start_time * cache.sr), len(cache.y) - 1))
            e_idx = max(s_idx + 2, min(round(fc.end_time * cache.sr), len(cache.y)))
            render_params: dict[str, Any] = {
                "target_duration": fc.target_duration,
                "stretch_factor": fc.stretch_factor,
            }
            if fc.seam_slide_source_end is not None:
                render_params["seam_slide_source_end"] = fc.seam_slide_source_end
            seam, mus, overall, is_drone, details, ren_audio = (
                _compute_seam_and_musicality(
                    cache,
                    s_idx,
                    e_idx,
                    float(fc.target_bars),
                    cfg.default_seam_settings,
                    slicer,
                    render_params=render_params,
                )
            )
            if cfg.exclude_drones and is_drone:
                continue
            if not _passes_seam_policy(details["seam_diagnostics"], seam, policy):
                rejected_unclean_seams += 1
                continue
            if not is_drone and overall < cfg.min_score:
                continue
            details["fragment_source"] = "fractional_repeat"
            details["repeat_count"] = fc.repeat_count
            details["seam_slide_ratio"] = fc.seam_slide_ratio
            fp = compute_candidate_fingerprint(
                cache, s_idx, e_idx, float(fc.target_bars), rendered_audio=ren_audio
            )
            raw_pass2.append(
                ExtractedCandidateData(
                    extraction_pass=2,
                    start_time=fc.start_time,
                    end_time=fc.end_time,
                    duration=fc.target_duration,
                    duration_bars=float(fc.target_bars),
                    bpm=cache.bpm,
                    seam_score=seam,
                    musicality_score=mus,
                    overall_score=overall,
                    is_static_drone=is_drone,
                    scores=details,
                    fingerprint=fp,
                    seam_settings=dict(
                        details.get("resolved_seam_settings")
                        or cfg.default_seam_settings
                    ),
                    fragment_duration=fc.fragment_duration,
                    stretch_factor=fc.stretch_factor,
                    target_duration=fc.target_duration,
                    seam_slide_source_end=fc.seam_slide_source_end,
                )
            )
        pass2 = _collapse_pass2_cross_bars(
            _collapse_micro_jitter(raw_pass2, jitter_sec), jitter_sec
        )
        if cfg.max_same_scale_overlap is not None:
            pass2 = _suppress_same_scale_overlap(pass2, cfg.max_same_scale_overlap)

    combined = [*pass1, *pass2]
    drone_count = sum(1 for c in combined if c.is_static_drone)
    return PassageExtractionResult(
        bpm=cache.bpm,
        raw_bpm=cache.raw_bpm,
        bpm_snapped=cache.bpm_snapped,
        bpm_confidence=cache.bpm_confidence,
        needs_bpm_review=cache.needs_bpm_review,
        duration=cache.duration,
        sample_rate=cache.sr,
        candidates=combined,
        pass1_count=len(pass1),
        pass2_count=len(pass2),
        drone_count=drone_count,
        excluded_zone_count=len(excluded_zones),
        rejected_unclean_seams=rejected_unclean_seams,
        bpm_grid_lock=cache.bpm_grid_lock,
        bpm_grid_error_ms=cache.bpm_grid_error_ms,
        bpm_grid_drift_ms=cache.bpm_grid_drift_ms,
    )


def _delete_unprotected_candidates(
    db: Session,
    candidates: list[LoopCandidateModel],
    force_replace_all: bool,
) -> list[LoopCandidateModel]:
    """Delete replaceable candidates (and their cluster/edge refs); return kept ones."""
    kept: list[LoopCandidateModel] = []
    delete_ids: list[int] = []
    for cand in candidates:
        is_exported = cand.triage_status == "exported" or cand.sample_id is not None
        should_keep = is_exported or (
            not force_replace_all and is_candidate_protected(cand)
        )
        if should_keep:
            kept.append(cand)
        elif cand.id is not None:
            delete_ids.append(cand.id)

    if delete_ids:
        for member in db.exec(
            select(LoopClusterMemberModel).where(
                LoopClusterMemberModel.candidate_id.in_(delete_ids)
            )
        ).all():
            db.delete(member)
        for edge in db.exec(
            select(LoopRelationEdgeModel).where(
                (LoopRelationEdgeModel.source_candidate_id.in_(delete_ids))
                | (LoopRelationEdgeModel.target_candidate_id.in_(delete_ids))
            )
        ).all():
            db.delete(edge)
        for cluster in db.exec(
            select(LoopClusterModel).where(
                LoopClusterModel.representative_candidate_id.in_(delete_ids)
            )
        ).all():
            cluster.representative_candidate_id = None
            cluster.representative_pinned = False
            db.add(cluster)
        for cand in candidates:
            if cand.id in delete_ids:
                db.delete(cand)
        db.flush()
    return kept


def extract_and_persist_passage(
    db: Session,
    passage_recording: RecordingModel,
    config: ExtractionConfig | None = None,
    extraction_job_id: int | None = None,
    force_replace_all: bool = False,
    confirmation_token: str | None = None,
) -> list[LoopCandidateModel]:
    """Extract exhaustive Pass-1 + Pass-2 candidates for one passage and persist to SQLite."""
    if passage_recording.id is None:
        raise ValueError("Recording must be persisted before extraction")
    cfg = config or ExtractionConfig()
    if cfg.bpm_override is None and passage_recording.bpm_override is not None:
        cfg = dataclasses.replace(
            cfg, bpm_override=float(passage_recording.bpm_override)
        )

    if force_replace_all:
        impact = analyze_passage_reextract_impact(
            db, passage_recording.id, force_replace_all=True
        )
        if impact.has_at_risk_work and not verify_confirmation_token(
            impact, confirmation_token
        ):
            raise PreservationConflictError(impact)

    span = resolve_recording_span(db, passage_recording)
    y, sr = read_audio_span(
        span.source_path,
        start_sec=span.start_sec,
        end_sec=span.end_sec,
        target_sr=None,
        mono=True,
    )
    result = extract_loops_from_audio(y, sr, cfg)

    upload_id = passage_recording.parent_recording_id or passage_recording.id
    passage_id = (
        passage_recording.id
        if passage_recording.parent_recording_id is not None
        else None
    )
    span_origin = (
        span.start_sec
        if span.is_virtual
        else float(
            passage_recording.effective_span_start
            if passage_recording.parent_recording_id is not None
            else 0.0
        )
    )

    existing = list(
        db.exec(
            select(LoopCandidateModel).where(
                LoopCandidateModel.upload_recording_id == upload_id,
                LoopCandidateModel.passage_recording_id == passage_id,
            )
        ).all()
    )
    preserved = _delete_unprotected_candidates(db, existing, force_replace_all)
    preserved_keys = {
        (c.extraction_pass, round(c.source_start_time, 2), round(c.duration_bars, 1))
        for c in preserved
    }

    created: list[LoopCandidateModel] = []
    for item in result.candidates:
        src_start = span_origin + item.start_time
        src_end = span_origin + item.end_time
        key = (item.extraction_pass, round(src_start, 2), round(item.duration_bars, 1))
        if key in preserved_keys:
            continue
        row = LoopCandidateModel(
            project_id=passage_recording.project_id,
            upload_recording_id=upload_id,
            passage_recording_id=passage_id,
            extraction_job_id=extraction_job_id,
            extraction_pass=item.extraction_pass,
            start_time=item.start_time,
            end_time=item.end_time,
            source_start_time=src_start,
            source_end_time=src_end,
            duration=item.duration,
            duration_bars=item.duration_bars,
            bpm=item.bpm,
            fragment_duration=item.fragment_duration,
            stretch_factor=item.stretch_factor,
            target_duration=item.target_duration,
            seam_slide_source_end=item.seam_slide_source_end,
            seam_score=item.seam_score,
            musicality_score=item.musicality_score,
            overall_score=item.overall_score,
            is_static_drone=item.is_static_drone,
            scores_json=json.dumps(item.scores),
            fingerprint_json=json.dumps(item.fingerprint),
            seam_settings_json=json.dumps(item.seam_settings),
            triage_status="unreviewed",
        )
        db.add(row)
        created.append(row)

    passage_recording.bpm_confidence = result.bpm_confidence
    passage_recording.needs_bpm_review = result.needs_bpm_review
    meta = dict(passage_recording.meta_data)
    meta.update(
        {
            "detected_bpm": result.bpm,
            "raw_bpm": result.raw_bpm,
            "bpm_snapped": result.bpm_snapped,
            "bpm_confidence": result.bpm_confidence,
            "needs_bpm_review": result.needs_bpm_review,
            "bpm_grid_lock": result.bpm_grid_lock,
            "bpm_grid_error_ms": result.bpm_grid_error_ms,
            "bpm_grid_drift_ms": result.bpm_grid_drift_ms,
        }
    )
    passage_recording.metadata_json = json.dumps(meta)
    db.add(passage_recording)
    db.commit()
    for row in created:
        db.refresh(row)
    return [*preserved, *created]


def extract_and_persist_upload(
    db: Session,
    upload_recording: RecordingModel,
    config: ExtractionConfig | None = None,
    extraction_job_id: int | None = None,
    force_replace_all: bool = False,
    confirmation_token: str | None = None,
) -> dict[str, Any]:
    """Extract all passages of an upload (or the upload itself) and group upload-wide."""
    from src.core.loop_grouping import group_upload_candidates

    if upload_recording.id is None:
        raise ValueError("Upload recording must be persisted")
    passages = list(
        db.exec(
            select(RecordingModel)
            .where(RecordingModel.parent_recording_id == upload_recording.id)
            .order_by(RecordingModel.chunk_index)
        ).all()
    )
    targets = passages if passages else [upload_recording]
    total_candidates = 0
    for target in targets:
        # Don't block a safe batch run on preserved passages; force requires confirmation per call.
        rows = extract_and_persist_passage(
            db,
            target,
            config=config,
            extraction_job_id=extraction_job_id,
            force_replace_all=force_replace_all,
            confirmation_token=confirmation_token,
        )
        total_candidates += len(rows)

    grouping_summary = group_upload_candidates(db, upload_recording.id)
    # Keep track of any exported samples referencing this upload
    sample_count = len(
        db.exec(
            select(SampleModel.id).where(
                SampleModel.recording_id == upload_recording.id
            )
        ).all()
    )
    return {
        "upload_id": upload_recording.id,
        "passage_count": len(targets),
        "candidate_count": total_candidates,
        "exported_sample_count": sample_count,
        "grouping": grouping_summary,
    }
