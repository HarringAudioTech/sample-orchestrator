"""Streaming noise-floor-aware silence chunker for long hardware recordings."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import audioread
import librosa
import numpy as np
import soundfile as sf

from src.core.loop_evaluator import LoopEvaluator


@dataclasses.dataclass(frozen=True)
class ChunkingConfig:
    """Configuration for noise-floor-aware extended-silence passage splitting."""

    min_silence_seconds: float = 2.0
    min_chunk_seconds: float = 1.5
    pad_seconds: float = 0.25
    frame_ms: float = 50.0
    noise_margin_enter_db: float = 8.0
    noise_margin_exit_db: float = 14.0
    fixed_threshold_db: float | None = None
    split_on_tempo_changes: bool = True
    min_tempo_segment_seconds: float = 6.0
    tempo_change_threshold_pct: float = 4.0

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.min_silence_seconds)
            or not 0.2 <= self.min_silence_seconds <= 60.0
        ):
            raise ValueError("min_silence_seconds must be between 0.2 and 60.0")
        if (
            not math.isfinite(self.min_chunk_seconds)
            or not 0.2 <= self.min_chunk_seconds <= 60.0
        ):
            raise ValueError("min_chunk_seconds must be between 0.2 and 60.0")
        if not math.isfinite(self.pad_seconds) or not 0.0 <= self.pad_seconds <= 5.0:
            raise ValueError("pad_seconds must be between 0.0 and 5.0")
        if not math.isfinite(self.frame_ms) or not 10.0 <= self.frame_ms <= 250.0:
            raise ValueError("frame_ms must be between 10.0 and 250.0")
        if (
            not math.isfinite(self.noise_margin_enter_db)
            or self.noise_margin_enter_db < 0.0
        ):
            raise ValueError("noise_margin_enter_db must be non-negative")
        if (
            not math.isfinite(self.noise_margin_exit_db)
            or self.noise_margin_exit_db < self.noise_margin_enter_db
        ):
            raise ValueError("noise_margin_exit_db must be >= noise_margin_enter_db")
        if self.fixed_threshold_db is not None and (
            not math.isfinite(self.fixed_threshold_db)
            or not -100.0 <= self.fixed_threshold_db <= -1.0
        ):
            raise ValueError("fixed_threshold_db must be between -100.0 and -1.0")
        if (
            not math.isfinite(self.min_tempo_segment_seconds)
            or not 3.0 <= self.min_tempo_segment_seconds <= 60.0
        ):
            raise ValueError("min_tempo_segment_seconds must be between 3.0 and 60.0")
        if (
            not math.isfinite(self.tempo_change_threshold_pct)
            or not 1.5 <= self.tempo_change_threshold_pct <= 50.0
        ):
            raise ValueError("tempo_change_threshold_pct must be between 1.5 and 50.0")


@dataclasses.dataclass(frozen=True)
class DetectedPassage:
    """A single active audio passage with non-overlapping padded extraction bounds."""

    index: int
    active_start: float
    active_end: float
    padded_start: float
    padded_end: float
    duration: float
    rms_db: float
    peak_db: float
    split_reason: str = "silence"


@dataclasses.dataclass(frozen=True)
class PassageDetectionResult:
    """Summary of silence-based passage detection across a recording."""

    passages: list[DetectedPassage]
    duration: float
    sample_rate: int
    channels: int
    subtype: str | None
    noise_floor_db: float
    threshold_enter_db: float
    threshold_exit_db: float
    silent: bool
    single_continuous: bool
    total_active_seconds: float
    silence_removed_seconds: float
    silence_gaps: list[tuple[float, float]] = dataclasses.field(default_factory=list)
    timeline_peaks: list[float] = dataclasses.field(default_factory=list)
    timeline_rms_db: list[float] = dataclasses.field(default_factory=list)
    tempo_splits_count: int = 0


def _downsample_timeline(
    rms_db: np.ndarray, peak_db: np.ndarray, max_bins: int = 1200
) -> tuple[list[float], list[float]]:
    """Downsample 50 ms frame arrays into compact peak and RMS dBFS arrays."""
    if len(rms_db) == 0:
        return [], []
    n_bins = min(max_bins, len(rms_db))
    peak_linear = np.clip(10.0 ** (peak_db / 20.0), 0.0, 1.0)
    peaks = [
        round(float(np.max(chunk)), 4) for chunk in np.array_split(peak_linear, n_bins)
    ]
    levels = [
        round(float(np.mean(chunk)), 1) for chunk in np.array_split(rms_db, n_bins)
    ]
    return peaks, levels


def _complement_gaps(
    passages: list[DetectedPassage], duration: float, min_gap_sec: float
) -> list[tuple[float, float]]:
    """Compute discarded silent intervals complementing active passages across [0, duration]."""
    if duration <= 0:
        return []
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for p in passages:
        if p.active_start - cursor >= min_gap_sec:
            gaps.append((cursor, p.active_start))
        cursor = max(cursor, p.active_end)
    if duration - cursor >= min_gap_sec:
        gaps.append((cursor, duration))
    return gaps


def _scan_frame_levels(
    file_path: str,
    frame_ms: float,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int, float, str | None, float]:
    """Stream file in ~1s blocks to collect per-frame RMS and peak dBFS arrays."""
    try:
        info = sf.info(file_path)
        sr = int(info.samplerate)
        channels = int(info.channels)
        total_frames = int(info.frames)
        duration = float(info.duration)
        subtype = info.subtype
        frame_samples = max(1, int(round(frame_ms / 1000.0 * sr)))
        block_frames = frame_samples * 20

        rms_chunks: list[np.ndarray] = []
        peak_chunks: list[np.ndarray] = []
        processed = 0
        last_reported = -1.0

        for block in sf.blocks(
            file_path, blocksize=block_frames, dtype="float32", always_2d=True
        ):
            mono = block.mean(axis=1)
            n_complete = len(mono) // frame_samples
            if n_complete > 0:
                matrix = mono[: n_complete * frame_samples].reshape(
                    n_complete, frame_samples
                )
                rms_chunks.append(np.sqrt(np.mean(matrix * matrix, axis=1)))
                peak_chunks.append(np.max(np.abs(matrix), axis=1))
            rem = len(mono) - n_complete * frame_samples
            if rem > 0:
                tail = mono[n_complete * frame_samples :]
                rms_chunks.append(np.array([float(np.sqrt(np.mean(tail * tail)))]))
                peak_chunks.append(np.array([float(np.max(np.abs(tail)))]))
            processed += len(block)
            if progress_cb and total_frames > 0:
                frac = min(1.0, processed / total_frames)
                if frac - last_reported >= 0.05 or frac >= 1.0:
                    progress_cb(frac, f"Scanning audio levels ({int(frac * 100)}%)…")
                    last_reported = frac
    except (OSError, RuntimeError, ValueError, sf.SoundFileError):
        try:
            y, sr_loaded = librosa.load(file_path, sr=None, mono=False)
        except (OSError, RuntimeError, ValueError, audioread.DecodeError) as exc:
            raise ValueError(f"Unable to read audio file: {exc}") from exc
        sr = int(sr_loaded)
        if y.ndim == 1:
            channels = 1
            mono = y.astype(np.float32, copy=False)
        else:
            channels = int(y.shape[0])
            mono = y.mean(axis=0).astype(np.float32, copy=False)
        duration = len(mono) / sr if sr > 0 else 0.0
        subtype = None
        frame_samples = max(1, int(round(frame_ms / 1000.0 * sr)))
        rms_chunks = []
        peak_chunks = []
        n_complete = len(mono) // frame_samples
        if n_complete > 0:
            matrix = mono[: n_complete * frame_samples].reshape(
                n_complete, frame_samples
            )
            rms_chunks.append(np.sqrt(np.mean(matrix * matrix, axis=1)))
            peak_chunks.append(np.max(np.abs(matrix), axis=1))
        rem = len(mono) - n_complete * frame_samples
        if rem > 0:
            tail = mono[n_complete * frame_samples :]
            rms_chunks.append(np.array([float(np.sqrt(np.mean(tail * tail)))]))
            peak_chunks.append(np.array([float(np.max(np.abs(tail)))]))
        if progress_cb:
            progress_cb(1.0, "Scanning audio levels (100%)…")

    if not rms_chunks:
        empty = np.array([], dtype=np.float64)
        return empty, empty, sr, channels, duration, subtype, frame_ms / 1000.0

    rms = np.concatenate(rms_chunks).astype(np.float64)
    peak = np.concatenate(peak_chunks).astype(np.float64)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    peak_db = 20.0 * np.log10(np.maximum(peak, 1e-12))
    frame_sec = frame_samples / sr if sr > 0 else frame_ms / 1000.0
    return rms_db, peak_db, sr, channels, duration, subtype, frame_sec


def _read_mono_slice(
    file_path: str, start_sec: float, end_sec: float
) -> tuple[np.ndarray, int]:
    """Read a mono float32 audio slice without importing audio_span (avoids cycles)."""
    try:
        with sf.SoundFile(file_path, "r") as f:
            sr = int(f.samplerate)
            total = len(f)
            start_frame = max(0, min(round(max(0.0, start_sec) * sr), total))
            end_frame = max(start_frame, min(round(max(0.0, end_sec) * sr), total))
            if end_frame <= start_frame:
                return np.zeros(0, dtype=np.float32), sr
            f.seek(start_frame)
            data = f.read(end_frame - start_frame, dtype="float32", always_2d=True)
            mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
            return np.asarray(mono, dtype=np.float32), sr
    except (OSError, RuntimeError, ValueError, sf.SoundFileError):
        dur = max(0.0, end_sec - start_sec)
        y, sr_loaded = librosa.load(
            file_path, sr=None, mono=True, offset=max(0.0, start_sec), duration=dur
        )
        return np.asarray(y, dtype=np.float32), int(sr_loaded)


def _window_tempo_estimate(
    env_w: np.ndarray,
    env_sr: float,
    s_ds_w: np.ndarray,
    sp_sr: float,
    min_bpm: int,
    max_bpm: int,
) -> tuple[int, float, float, dict[int, float]] | None:
    """Estimate steady tempo, confidence, grid lock, and raw scores for one window."""
    scores = LoopEvaluator._comb_scores_on_features(
        env_w, env_sr, s_ds_w, sp_sr, min_bpm=min_bpm, max_bpm=max_bpm
    )
    if not scores:
        return None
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

    cands: list[tuple[float, int]] = []
    for sc, b in peaks:
        if all(abs(b - kb) >= 2 for _, kb in cands):
            cands.append((sc, b))
            if len(cands) >= 6:
                break
    cand_set = {b for _, b in cands}
    for _, b in list(cands):
        for mult in (2.0, 0.5):
            ob = int(round(b * mult))
            if min_bpm <= ob <= max_bpm and ob not in cand_set:
                cands.append((scores[ob], ob))
                cand_set.add(ob)

    best_rank = -1.0
    best_sc = 0.0
    best_b = min_bpm
    best_lock = 0.0
    for sc, b in cands:
        g = LoopEvaluator._verify_bpm_grid_alignment(env_w, env_sr, float(b))
        lock = float(g["grid_lock"])
        rank = sc * (0.20 + 0.80 * min(1.0, lock / 0.55))
        if rank > best_rank:
            best_rank = rank
            best_sc = sc
            best_b = b
            best_lock = lock

    half_b = int(round(best_b / 2.0))
    if best_b >= 150 and min_bpm <= half_b <= max_bpm:
        gh = LoopEvaluator._verify_bpm_grid_alignment(env_w, env_sr, float(half_b))
        if float(gh["r16"]) >= 0.55 and scores[half_b] > best_sc * 0.92:
            best_sc = scores[half_b]
            best_b = half_b
            best_lock = float(gh["grid_lock"])

    comb_str = min(1.0, max(0.0, best_sc / 0.35))
    conf = min(1.0, max(0.0, 0.45 * comb_str + 0.55 * best_lock))
    return best_b, conf, best_lock, scores


def detect_tempo_change_splits(
    y: np.ndarray,
    sr: int,
    *,
    min_segment_seconds: float = 6.0,
    change_threshold_pct: float = 4.0,
    min_bpm: int = 80,
    max_bpm: int = 195,
) -> list[float]:
    """Detect stable tempo change-points (seconds relative to ``y``) in continuous audio."""
    if sr <= 0 or len(y) == 0:
        return []
    dur = len(y) / sr
    if dur < max(12.0, 2.0 * min_segment_seconds):
        return []
    y_f = np.asarray(y, dtype=np.float32)
    if float(np.max(np.abs(y_f))) < 1e-5:
        return []

    hop = max(64, int(round(sr / 200.0)))
    env_sr = sr / hop
    n_fft = min(1024, max(256, 1 << (len(y_f) - 1).bit_length()))
    n_fft = min(n_fft, len(y_f))
    if n_fft < 32:
        return []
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
        return []

    if len(env) < 32 or float(np.std(env)) < 1e-8:
        return []

    stride = 4
    S_ds = np.asarray(S_db[:, ::stride], dtype=np.float64)
    sp_sr = env_sr / stride

    win_s = 8.0
    hop_s = 2.0
    windows: list[tuple[float, int, float, float, dict[int, float]]] = []
    t = 0.0
    while t + win_s <= dur + 0.01:
        i0 = int(round(t * env_sr))
        i1 = min(len(env), int(round((t + win_s) * env_sr)))
        j0 = int(round(t * sp_sr))
        j1 = min(S_ds.shape[1], int(round((t + win_s) * sp_sr)))
        est = _window_tempo_estimate(
            env[i0:i1], env_sr, S_ds[:, j0:j1], sp_sr, min_bpm, max_bpm
        )
        if est is not None:
            bpm_w, conf_w, lock_w, scores_w = est
            windows.append((t + win_s * 0.5, bpm_w, conf_w, lock_w, scores_w))
        t += hop_s

    if len(windows) < 5:
        return []

    tol_frac = max(0.015, change_threshold_pct / 100.0)

    def _same_tempo(b1: float, b2: float, scores_other: dict[int, float]) -> bool:
        if abs(b1 - b2) / max(b1, b2, 1.0) <= tol_frac:
            return True
        is_octave = (
            abs(b1 - 2.0 * b2) / max(b1, 2.0 * b2, 1.0) <= 0.04
            or abs(2.0 * b1 - b2) / max(2.0 * b1, b2, 1.0) <= 0.04
        )
        if is_octave and scores_other:
            peak_other = max(scores_other.values())
            if peak_other > 0.02:
                b1_i = int(round(b1))
                near = [
                    scores_other[k]
                    for k in range(b1_i - 2, b1_i + 3)
                    if k in scores_other
                ]
                if near and max(near) >= 0.70 * peak_other:
                    return True
        return False

    def _is_confident(item: tuple[float, int, float, float, dict[int, float]]) -> bool:
        return item[2] >= 0.40 and item[3] >= 0.30

    min_run = max(3, int(round(min_segment_seconds / hop_s)))
    regimes: list[list[Any]] = []
    idx = 0
    while idx < len(windows):
        if not _is_confident(windows[idx]):
            idx += 1
            continue
        run_bpms = [float(windows[idx][1])]
        end = idx + 1
        while end < len(windows):
            med = float(np.median(run_bpms))
            if _is_confident(windows[end]) and _same_tempo(
                med, float(windows[end][1]), windows[end][4]
            ):
                run_bpms.append(float(windows[end][1]))
                end += 1
            else:
                break
        if (end - idx) >= min_run:
            regimes.append([idx, end - 1, float(np.median(run_bpms))])
        idx = end

    merged: list[list[Any]] = []
    for reg in regimes:
        if (
            merged
            and abs(float(merged[-1][2]) - float(reg[2]))
            / max(float(merged[-1][2]), float(reg[2]), 1.0)
            <= tol_frac
        ):
            merged[-1][1] = reg[1]
            merged[-1][2] = 0.5 * (float(merged[-1][2]) + float(reg[2]))
        else:
            merged.append(reg)

    if len(merged) <= 1:
        return []

    raw_splits: list[float] = []
    for k in range(len(merged) - 1):
        e_prev = int(merged[k][1])
        b_prev = float(merged[k][2])
        s_next = int(merged[k + 1][0])
        b_next = float(merged[k + 1][2])
        t_left = windows[e_prev][0]
        t_right = windows[s_next][0]
        lo_t = max(min_segment_seconds, t_left - 2.0)
        hi_t = min(dur - min_segment_seconds, t_right + 2.0)
        if hi_t < lo_t:
            cand_t = 0.5 * (t_left + t_right)
            if min_segment_seconds <= cand_t <= dur - min_segment_seconds:
                raw_splits.append(round(cand_t, 2))
            continue

        best_t = 0.5 * (lo_t + hi_t)
        best_val = -1e9
        bp = max(min_bpm, min(max_bpm, int(round(b_prev))))
        bn = max(min_bpm, min(max_bpm, int(round(b_next))))
        t_scan = lo_t
        while t_scan <= hi_t + 1e-6:
            l0 = int(round(max(0.0, t_scan - 4.0) * env_sr))
            l1 = int(round(t_scan * env_sr))
            r0 = int(round(t_scan * env_sr))
            r1 = int(round(min(dur, t_scan + 4.0) * env_sr))
            sl = LoopEvaluator._comb_scores_on_features(
                env[l0:l1],
                env_sr,
                S_ds[:, l0 // stride : l1 // stride],
                sp_sr,
                min_bpm=min_bpm,
                max_bpm=max_bpm,
            )
            sr_ = LoopEvaluator._comb_scores_on_features(
                env[r0:r1],
                env_sr,
                S_ds[:, r0 // stride : r1 // stride],
                sp_sr,
                min_bpm=min_bpm,
                max_bpm=max_bpm,
            )
            if sl and sr_:
                gl = LoopEvaluator._verify_bpm_grid_alignment(
                    env[l0:l1], env_sr, float(bp)
                )
                gr = LoopEvaluator._verify_bpm_grid_alignment(
                    env[r0:r1], env_sr, float(bn)
                )
                val = sl[bp] * (
                    0.20 + 0.80 * min(1.0, float(gl["grid_lock"]) / 0.55)
                ) + sr_[bn] * (0.20 + 0.80 * min(1.0, float(gr["grid_lock"]) / 0.55))
                if val > best_val:
                    best_val = val
                    best_t = float(t_scan)
            t_scan += 0.5
        raw_splits.append(round(best_t, 2))

    # Enforce strict ordering and min_segment_seconds spacing from ends and each other.
    final_splits: list[float] = []
    prev_t = 0.0
    for st in sorted(raw_splits):
        if st - prev_t >= min_segment_seconds and (dur - st) >= min_segment_seconds:
            final_splits.append(st)
            prev_t = st
    return final_splits


def _subdivide_passages_by_tempo(
    file_path: str,
    passages: list[DetectedPassage],
    rms_db: np.ndarray,
    peak_db: np.ndarray,
    frame_sec: float,
    cfg: ChunkingConfig,
) -> tuple[list[DetectedPassage], int]:
    """Subdivide any passage containing stable tempo changes into steady sub-passages."""
    if not cfg.split_on_tempo_changes or not passages:
        return passages, 0

    min_len = max(12.0, 2.0 * cfg.min_tempo_segment_seconds)
    out: list[DetectedPassage] = []
    tempo_splits_count = 0
    n_frames = len(rms_db)

    for passage in passages:
        active_dur = passage.active_end - passage.active_start
        if active_dur < min_len:
            out.append(passage)
            continue
        mono, sr = _read_mono_slice(file_path, passage.active_start, passage.active_end)
        splits = detect_tempo_change_splits(
            mono,
            sr,
            min_segment_seconds=cfg.min_tempo_segment_seconds,
            change_threshold_pct=cfg.tempo_change_threshold_pct,
        )
        if not splits:
            out.append(passage)
            continue

        tempo_splits_count += len(splits)
        bounds = [
            passage.active_start,
            *(passage.active_start + s for s in splits),
            passage.active_end,
        ]
        for k in range(len(bounds) - 1):
            a_start = float(bounds[k])
            a_end = float(bounds[k + 1])
            p_start = passage.padded_start if k == 0 else a_start
            p_end = passage.padded_end if k == len(bounds) - 2 else a_end
            f0 = max(0, min(n_frames - 1, int(round(a_start / frame_sec))))
            f1 = max(f0 + 1, min(n_frames, int(round(a_end / frame_sec))))
            if n_frames > 0:
                seg_rms_linear = np.sqrt(np.mean(10.0 ** (rms_db[f0:f1] / 10.0)))
                seg_rms_db = float(20.0 * np.log10(max(float(seg_rms_linear), 1e-12)))
                seg_peak_db = float(np.max(peak_db[f0:f1]))
            else:
                seg_rms_db = passage.rms_db
                seg_peak_db = passage.peak_db
            out.append(
                DetectedPassage(
                    index=len(out) + 1,
                    active_start=a_start,
                    active_end=a_end,
                    padded_start=p_start,
                    padded_end=p_end,
                    duration=p_end - p_start,
                    rms_db=seg_rms_db,
                    peak_db=seg_peak_db,
                    split_reason=passage.split_reason if k == 0 else "tempo_change",
                )
            )

    reindexed = [dataclasses.replace(p, index=i) for i, p in enumerate(out, start=1)]
    return reindexed, tempo_splits_count


def detect_passages(
    file_path: str,
    config: ChunkingConfig | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> PassageDetectionResult:
    """Detect active musical passages separated by extended real silence."""
    cfg = config or ChunkingConfig()
    rms_db, peak_db, sr, channels, duration, subtype, frame_sec = _scan_frame_levels(
        file_path, cfg.frame_ms, progress_cb=progress_cb
    )
    timeline_peaks, timeline_rms_db = _downsample_timeline(rms_db, peak_db)
    if len(rms_db) == 0 or float(np.max(peak_db)) < -80.0:
        return PassageDetectionResult(
            passages=[],
            duration=duration,
            sample_rate=sr,
            channels=channels,
            subtype=subtype,
            noise_floor_db=-96.0,
            threshold_enter_db=-88.0,
            threshold_exit_db=-82.0,
            silent=True,
            single_continuous=False,
            total_active_seconds=0.0,
            silence_removed_seconds=duration,
            silence_gaps=[(0.0, duration)] if duration > 0 else [],
            timeline_peaks=timeline_peaks,
            timeline_rms_db=timeline_rms_db,
        )

    p5_db = float(np.percentile(rms_db, 5))
    p95_db = float(np.percentile(rms_db, 95))
    noise_floor_db = max(p5_db, -96.0)

    if cfg.fixed_threshold_db is not None:
        th_enter = float(cfg.fixed_threshold_db)
        th_exit = min(th_enter + 4.0, -0.5)
    else:
        if p95_db - p5_db < 15.0:
            overall_rms = float(
                20.0
                * np.log10(max(float(np.sqrt(np.mean(10.0 ** (rms_db / 10.0)))), 1e-12))
            )
            passage = DetectedPassage(
                index=1,
                active_start=0.0,
                active_end=duration,
                padded_start=0.0,
                padded_end=duration,
                duration=duration,
                rms_db=overall_rms,
                peak_db=float(np.max(peak_db)),
            )
            subdivided, tempo_splits_count = _subdivide_passages_by_tempo(
                file_path, [passage], rms_db, peak_db, frame_sec, cfg
            )
            return PassageDetectionResult(
                passages=subdivided,
                duration=duration,
                sample_rate=sr,
                channels=channels,
                subtype=subtype,
                noise_floor_db=noise_floor_db,
                threshold_enter_db=noise_floor_db + cfg.noise_margin_enter_db,
                threshold_exit_db=noise_floor_db + cfg.noise_margin_exit_db,
                silent=False,
                single_continuous=tempo_splits_count == 0,
                total_active_seconds=duration,
                silence_removed_seconds=0.0,
                silence_gaps=[],
                timeline_peaks=timeline_peaks,
                timeline_rms_db=timeline_rms_db,
                tempo_splits_count=tempo_splits_count,
            )
        th_enter = min(noise_floor_db + cfg.noise_margin_enter_db, p95_db - 12.0)
        th_exit = max(
            th_enter + 2.0,
            min(noise_floor_db + cfg.noise_margin_exit_db, p95_db - 6.0),
        )

    # Hysteresis state machine over frame RMS dBFS
    active = np.zeros(len(rms_db), dtype=bool)
    state = bool(rms_db[0] >= th_exit)
    for i, db in enumerate(rms_db):
        if not state and db >= th_exit:
            state = True
        elif state and db < th_enter:
            state = False
        active[i] = state

    # Bridge interior silent gaps shorter than min_silence_seconds
    min_gap_frames = max(1, int(round(cfg.min_silence_seconds / frame_sec)))
    idx = 0
    n_frames = len(active)
    while idx < n_frames:
        if not active[idx]:
            end = idx
            while end < n_frames and not active[end]:
                end += 1
            if idx > 0 and end < n_frames and (end - idx) < min_gap_frames:
                active[idx:end] = True
            idx = end
        else:
            idx += 1

    # Extract active runs meeting min_chunk_seconds
    raw_runs: list[tuple[int, int, float, float]] = []
    idx = 0
    while idx < n_frames:
        if active[idx]:
            end = idx
            while end < n_frames and active[end]:
                end += 1
            a_start = idx * frame_sec
            a_end = min(duration, end * frame_sec)
            if (a_end - a_start) >= cfg.min_chunk_seconds:
                raw_runs.append((idx, end, a_start, a_end))
            idx = end
        else:
            idx += 1

    if not raw_runs:
        return PassageDetectionResult(
            passages=[],
            duration=duration,
            sample_rate=sr,
            channels=channels,
            subtype=subtype,
            noise_floor_db=noise_floor_db,
            threshold_enter_db=th_enter,
            threshold_exit_db=th_exit,
            silent=True,
            single_continuous=False,
            total_active_seconds=0.0,
            silence_removed_seconds=duration,
            silence_gaps=[(0.0, duration)] if duration > 0 else [],
            timeline_peaks=timeline_peaks,
            timeline_rms_db=timeline_rms_db,
        )

    passages: list[DetectedPassage] = []
    for k, (f_start, f_end, a_start, a_end) in enumerate(raw_runs):
        left_limit = 0.0 if k == 0 else (raw_runs[k - 1][3] + a_start) / 2.0
        right_limit = (
            duration if k == len(raw_runs) - 1 else (a_end + raw_runs[k + 1][2]) / 2.0
        )
        p_start = max(left_limit, a_start - cfg.pad_seconds)
        p_end = min(right_limit, a_end + cfg.pad_seconds)
        seg_rms_linear = np.sqrt(np.mean(10.0 ** (rms_db[f_start:f_end] / 10.0)))
        seg_rms_db = float(20.0 * np.log10(max(float(seg_rms_linear), 1e-12)))
        seg_peak_db = float(np.max(peak_db[f_start:f_end]))
        passages.append(
            DetectedPassage(
                index=k + 1,
                active_start=a_start,
                active_end=a_end,
                padded_start=p_start,
                padded_end=p_end,
                duration=p_end - p_start,
                rms_db=seg_rms_db,
                peak_db=seg_peak_db,
            )
        )

    passages, tempo_splits_count = _subdivide_passages_by_tempo(
        file_path, passages, rms_db, peak_db, frame_sec, cfg
    )
    total_active = sum(p.active_end - p.active_start for p in passages)
    single_continuous = (
        tempo_splits_count == 0
        and len(passages) == 1
        and duration > 0
        and (passages[0].active_end - passages[0].active_start) >= 0.98 * duration
    )
    silence_gaps = _complement_gaps(passages, duration, min_gap_sec=frame_sec)
    return PassageDetectionResult(
        passages=passages,
        duration=duration,
        sample_rate=sr,
        channels=channels,
        subtype=subtype,
        noise_floor_db=noise_floor_db,
        threshold_enter_db=th_enter,
        threshold_exit_db=th_exit,
        silent=False,
        single_continuous=single_continuous,
        total_active_seconds=total_active,
        silence_removed_seconds=max(0.0, duration - total_active),
        silence_gaps=silence_gaps,
        timeline_peaks=timeline_peaks,
        timeline_rms_db=timeline_rms_db,
        tempo_splits_count=tempo_splits_count,
    )


def write_passage_wav(
    src_path: str, passage: DetectedPassage, dest_path: Path
) -> dict[str, Any]:
    """Extract one padded passage losslessly to WAV and estimate local BPM."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(src_path, "r") as f:
        sr = int(f.samplerate)
        channels = int(f.channels)
        subtype = f.subtype or "PCM_24"
        total = len(f)
        start_frame = max(0, min(round(passage.padded_start * sr), max(0, total - 1)))
        n_frames = max(
            1,
            min(
                round((passage.padded_end - passage.padded_start) * sr),
                total - start_frame,
            ),
        )
        f.seek(start_frame)
        data = f.read(n_frames, dtype="float32", always_2d=True)

    sf.write(
        str(dest_path),
        data if channels > 1 else data[:, 0],
        sr,
        subtype=subtype,
        format="WAV",
    )
    mono = data.mean(axis=1) if channels > 1 else data[:, 0]
    bpm_info = LoopEvaluator._detect_bpm_info(mono, sr)
    bpm = float(bpm_info["bpm"])
    snapped = bool(bpm_info["snapped"])
    bpm_confidence = float(
        bpm_info.get("confidence", 0.85 if (snapped and bpm > 0) else 0.25)
    )
    return {
        "file_size_bytes": dest_path.stat().st_size,
        "sample_rate": sr,
        "channels": channels,
        "duration": len(data) / sr,
        "detected_bpm": bpm,
        "raw_bpm": float(bpm_info["raw_bpm"]),
        "bpm_snapped": snapped,
        "bpm_confidence": bpm_confidence,
        "needs_bpm_review": bpm <= 0 or bpm_confidence < 0.45,
        "tempo_candidates": list(bpm_info.get("tempo_candidates") or []),
        "bpm_grid_lock": float(bpm_info.get("grid_lock", 0.0)),
        "bpm_grid_error_ms": bpm_info.get("grid_error_ms"),
        "bpm_grid_drift_ms": bpm_info.get("grid_drift_ms"),
    }
