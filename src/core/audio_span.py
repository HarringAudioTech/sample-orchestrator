"""Frame-accurate virtual audio span reading, analysis, and WAV streaming helpers."""

from __future__ import annotations

import dataclasses
import io
import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from sqlmodel import Session

from src.core.loop_evaluator import LoopEvaluator
from src.core.passage_chunker import DetectedPassage
from src.database.models import RecordingModel

SEEKABLE_SF_FORMATS: frozenset[str] = frozenset(
    {"WAV", "AIFF", "FLAC", "WAVEX", "RF64"}
)


@dataclasses.dataclass(frozen=True)
class AudioSpanRef:
    """Resolved on-disk audio source and optional time window for a recording."""

    source_path: str
    start_sec: float = 0.0
    end_sec: float | None = None
    is_virtual: bool = False


def is_seekable_soundfile(path: str) -> bool:
    """Return True when soundfile supports O(1) frame-accurate seeking on ``path``."""
    try:
        info = sf.info(path)
    except (OSError, RuntimeError, ValueError, sf.LibsndfileError):
        return False
    return (info.format or "").upper() in SEEKABLE_SF_FORMATS


def resolve_recording_span(db: Session, recording: RecordingModel) -> AudioSpanRef:
    """Resolve a materialized recording or virtual passage to its backing audio span."""
    if recording.is_virtual_span:
        if recording.parent_recording_id is None:
            raise FileNotFoundError(
                f"Virtual passage {recording.id} is missing parent_recording_id"
            )
        parent = db.get(RecordingModel, recording.parent_recording_id)
        if (
            parent is None
            or not parent.file_path
            or not Path(parent.file_path).is_file()
        ):
            raise FileNotFoundError(
                f"Parent recording file not found for virtual passage {recording.id}"
            )
        return AudioSpanRef(
            source_path=parent.file_path,
            start_sec=recording.effective_span_start,
            end_sec=recording.effective_span_end,
            is_virtual=True,
        )

    if not recording.file_path or not Path(recording.file_path).is_file():
        raise FileNotFoundError(f"Recording file not found: {recording.file_path}")
    return AudioSpanRef(
        source_path=recording.file_path,
        start_sec=0.0,
        end_sec=None,
        is_virtual=False,
    )


def _read_soundfile_frames(
    source_path: str,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> tuple[np.ndarray, int, str]:
    """Read a frame-accurate float32 2D array (frames, channels) via soundfile seek."""
    with sf.SoundFile(source_path, "r") as f:
        sr = int(f.samplerate)
        subtype = f.subtype or "PCM_24"
        total = len(f)
        if total == 0:
            return np.zeros((0, f.channels), dtype=np.float32), sr, subtype
        start_frame = max(0, min(round(max(0.0, start_sec) * sr), total))
        if end_sec is None:
            end_frame = total
        else:
            end_frame = max(start_frame, min(round(max(0.0, end_sec) * sr), total))
        n_frames = end_frame - start_frame
        if n_frames <= 0:
            return np.zeros((0, f.channels), dtype=np.float32), sr, subtype
        f.seek(start_frame)
        data = f.read(n_frames, dtype="float32", always_2d=True)
        return data, sr, subtype


def read_audio_span(
    source_path: str,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    target_sr: int | None = None,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Load an audio window via fast seekable read (or librosa fallback for VBR codecs)."""
    if not Path(source_path).is_file():
        raise FileNotFoundError(f"Input audio file not found: {source_path}")
    if start_sec < 0 or not math.isfinite(start_sec):
        raise ValueError("start_sec must be finite and non-negative")
    if end_sec is not None and (not math.isfinite(end_sec) or end_sec < start_sec):
        raise ValueError("end_sec must be finite and >= start_sec")

    if is_seekable_soundfile(source_path):
        data, sr, _ = _read_soundfile_frames(source_path, start_sec, end_sec)
        if mono:
            audio = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
            audio = np.asarray(audio, dtype=np.float32)
            if target_sr is not None and int(target_sr) != sr and len(audio) > 0:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=int(target_sr))
                sr = int(target_sr)
            elif target_sr is not None and int(target_sr) != sr:
                sr = int(target_sr)
            return audio, sr
        audio_2d = np.asarray(data.T, dtype=np.float32)  # (channels, frames)
        if target_sr is not None and int(target_sr) != sr and audio_2d.shape[1] > 0:
            audio_2d = librosa.resample(
                audio_2d, orig_sr=sr, target_sr=int(target_sr), axis=1
            )
            sr = int(target_sr)
        elif target_sr is not None and int(target_sr) != sr:
            sr = int(target_sr)
        return audio_2d, sr

    duration = (end_sec - start_sec) if end_sec is not None else None
    y, sr_loaded = librosa.load(
        source_path,
        sr=target_sr,
        mono=mono,
        offset=start_sec,
        duration=duration,
    )
    return np.asarray(y, dtype=np.float32), int(sr_loaded)


def render_span_wav_bytes(
    source_path: str,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> bytes:
    """Render a lossless WAV slice in memory for streaming virtual passages."""
    if is_seekable_soundfile(source_path):
        data, sr, subtype = _read_soundfile_frames(source_path, start_sec, end_sec)
        payload = data[:, 0] if data.shape[1] == 1 else data
        buf = io.BytesIO()
        sf.write(buf, payload, sr, subtype=subtype, format="WAV")
        return buf.getvalue()

    audio, sr = read_audio_span(
        source_path, start_sec=start_sec, end_sec=end_sec, target_sr=None, mono=False
    )
    payload = audio[0] if audio.ndim == 2 and audio.shape[0] == 1 else audio.T
    buf = io.BytesIO()
    sf.write(buf, payload, sr, subtype="PCM_24", format="WAV")
    return buf.getvalue()


def parse_byte_range(
    range_header: str | None, total_size: int
) -> tuple[int, int] | None:
    """Parse an HTTP ``Range: bytes=start-end`` header into inclusive byte bounds."""
    if not range_header or total_size <= 0:
        return None
    header = range_header.strip()
    if not header.startswith("bytes="):
        return None
    spec = header[6:].split(",", 1)[0].strip()
    if "-" not in spec:
        return None
    start_str, end_str = spec.split("-", 1)
    try:
        if not start_str and end_str:
            suffix_len = int(end_str)
            if suffix_len <= 0:
                return None
            return max(0, total_size - suffix_len), total_size - 1
        start = int(start_str) if start_str else 0
        end = int(end_str) if end_str else total_size - 1
    except ValueError:
        return None
    if start < 0 or start >= total_size or end < start:
        return None
    return start, min(end, total_size - 1)


def analyze_passage_span(src_path: str, passage: DetectedPassage) -> dict[str, Any]:
    """Analyze a passage span in memory (zero disk writes) and detect local BPM."""
    if is_seekable_soundfile(src_path):
        data, sr, _ = _read_soundfile_frames(
            src_path, passage.padded_start, passage.padded_end
        )
        channels = int(data.shape[1])
        mono = data.mean(axis=1) if channels > 1 else data[:, 0]
        duration = data.shape[0] / sr if sr > 0 else 0.0
    else:
        raw, sr = read_audio_span(
            src_path,
            start_sec=passage.padded_start,
            end_sec=passage.padded_end,
            target_sr=None,
            mono=False,
        )
        channels = int(raw.shape[0]) if raw.ndim == 2 else 1
        mono = raw.mean(axis=0) if raw.ndim == 2 and channels > 1 else raw.reshape(-1)
        duration = len(mono) / sr if sr > 0 else 0.0

    mono = np.asarray(mono, dtype=np.float32)
    bpm_info = LoopEvaluator._detect_bpm_info(mono, sr)
    bpm = float(bpm_info["bpm"])
    snapped = bool(bpm_info["snapped"])
    bpm_confidence = float(
        bpm_info.get("confidence", 0.85 if (snapped and bpm > 0) else 0.25)
    )
    needs_review = bpm <= 0 or bpm_confidence < 0.45
    return {
        "file_size_bytes": 0,
        "sample_rate": int(sr),
        "channels": channels,
        "duration": float(duration),
        "detected_bpm": bpm,
        "raw_bpm": float(bpm_info["raw_bpm"]),
        "bpm_snapped": snapped,
        "bpm_confidence": bpm_confidence,
        "needs_bpm_review": needs_review,
        "tempo_candidates": list(bpm_info.get("tempo_candidates") or []),
        "bpm_grid_lock": float(bpm_info.get("grid_lock", 0.0)),
        "bpm_grid_error_ms": bpm_info.get("grid_error_ms"),
        "bpm_grid_drift_ms": bpm_info.get("grid_drift_ms"),
    }
