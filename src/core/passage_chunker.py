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
            return PassageDetectionResult(
                passages=[passage],
                duration=duration,
                sample_rate=sr,
                channels=channels,
                subtype=subtype,
                noise_floor_db=noise_floor_db,
                threshold_enter_db=noise_floor_db + cfg.noise_margin_enter_db,
                threshold_exit_db=noise_floor_db + cfg.noise_margin_exit_db,
                silent=False,
                single_continuous=True,
                total_active_seconds=duration,
                silence_removed_seconds=0.0,
                silence_gaps=[],
                timeline_peaks=timeline_peaks,
                timeline_rms_db=timeline_rms_db,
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

    total_active = sum(p.active_end - p.active_start for p in passages)
    single_continuous = (
        len(passages) == 1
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
    return {
        "file_size_bytes": dest_path.stat().st_size,
        "sample_rate": sr,
        "channels": channels,
        "duration": len(data) / sr,
        "detected_bpm": float(bpm_info["bpm"]),
        "raw_bpm": float(bpm_info["raw_bpm"]),
        "bpm_snapped": bool(bpm_info["snapped"]),
    }
