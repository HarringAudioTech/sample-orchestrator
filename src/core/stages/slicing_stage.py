"""
Defines the SlicingStage for audio processing pipelines.
This stage is responsible for slicing audio files based on predefined slice points.
"""

import dataclasses
import json
import logging
import os
from typing import Any

import audioread
import librosa
import numpy as np
import soundfile as sf
from sqlalchemy.orm import Session

from src.core.processing_stages import AudioProcessingStage
from src.core.stage_runner import register_stage
from src.database.models import (
    RecordingModel,
    SampleModel,
    SampleStatus,
)

logger = logging.getLogger(__name__)

VALID_CROSSFADE_CURVES: tuple[str, ...] = (
    "equal_power",
    "smoothstep",
    "linear",
    "exponential",
)
VALID_CROSSFADE_MODES: tuple[str, ...] = (
    "auto",
    "pre",
    "post",
    "centered",
    "internal",
)
VALID_SEAM_NUDGE_MODES: tuple[str, ...] = ("rigid", "independent", "off")


class SlicingStage(AudioProcessingStage):
    """
    An audio processing stage that slices audio files based on predefined slice points,
    saves each slice as a new WAV file, and creates corresponding Sample entries in the database.
    """

    @property
    def name(self) -> str:
        return "slicing"

    @property
    def description(self) -> str:
        return "Slices audio files at specified time points and creates sample entries."

    @property
    def input_type(self) -> str:
        return "audio_segments"

    @property
    def output_type(self) -> str:
        return "list_of_sample_data"

    @property
    def default_params(self) -> dict[str, Any]:
        return {
            "bit_depth": 24,
            "normalize": True,
            "apply_fades": True,
            "loop_crossfade_ms": 10.0,
            "crossfade_curve": "smoothstep",
            "crossfade_mode": "auto",
            "seam_nudge_mode": "rigid",
            "seam_search_ms": 10.0,
            "preserve_loop_length": True,
            "write_smpl_metadata": True,
            "fade_in_ms": 2,  # Micro-fade to prevent clicks
            "fade_out_ms": 2,  # Micro-fade to prevent clicks
            "min_sample_length_ms": 20,
            "pre_onset_snap_ms": 5.0,
            "max_sample_length_ms": 10000,
            "librosa_onset_params": {
                "units": "time",
                "hop_length": 512,
                "backtrack": False,
                "fmin": 20.0,
                "fmax": 8000.0,
                "sr": 44100,
            },
            "sample_type": "one_shot",
            "output_format": "wav",
        }

    def _apply_fades(
        self, audio_data: np.ndarray, sr: int, fade_in_ms: float, fade_out_ms: float
    ) -> np.ndarray:
        """Apply linear fade-in and fade-out to audio data."""
        y = audio_data.copy()

        # Calculate fade lengths in samples
        fade_in_samples = int((fade_in_ms / 1000.0) * sr)
        fade_out_samples = int((fade_out_ms / 1000.0) * sr)

        # Ensure fades aren't longer than the audio itself. `>=` is equivalent
        # here: when the sum equals total_samples the scale factor is 1.0.
        total_samples = len(y)
        if fade_in_samples + fade_out_samples > total_samples:  # pragma: no mutate
            # Scale fades proportionally to fit within audio length
            scale = total_samples / (fade_in_samples + fade_out_samples)
            fade_in_samples = int(fade_in_samples * scale)
            fade_out_samples = int(fade_out_samples * scale)

        if fade_in_samples:
            fade_in_curve = np.linspace(0.0, 1.0, fade_in_samples)
            y[:fade_in_samples] *= fade_in_curve

        if fade_out_samples:
            fade_out_curve = np.linspace(1.0, 0.0, fade_out_samples)
            y[-fade_out_samples:] *= fade_out_curve

        return y

    @staticmethod
    def _crossfade_gains(
        overlap: int, curve: str = "smoothstep"
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute complementary fade-out and fade-in gain curves."""
        if curve not in VALID_CROSSFADE_CURVES:
            raise ValueError(f"Unknown crossfade curve '{curve}'")
        t = np.linspace(0.0, 1.0, overlap)
        if curve == "smoothstep":
            g = t * t * (3.0 - 2.0 * t)
            return 1.0 - g, g
        if curve == "equal_power":
            return np.cos(t * (np.pi / 2.0)), np.sin(t * (np.pi / 2.0))
        if curve == "linear":
            return 1.0 - t, t
        g = t * t
        return 1.0 - g, g

    @staticmethod
    def _centered_overlap_split(
        total_length: int,
        start_sample: int,
        end_sample: int,
        overlap: int,
    ) -> tuple[int, int]:
        """Split a centered crossfade into (pre_ov, post_ov) bounded by source and loop."""
        length = end_sample - start_sample
        avail_pre = max(0, start_sample)
        avail_post = max(0, total_length - end_sample)
        quarter = length // 4
        half_target = overlap // 2
        pre_ov = min(half_target, avail_pre, quarter)
        post_ov = min(overlap - pre_ov, avail_post, quarter)
        return pre_ov, post_ov

    def _apply_loop_crossfade(
        self,
        audio_data: np.ndarray,
        sr: int,
        crossfade_ms: float,
        curve: str = "smoothstep",
    ) -> np.ndarray:
        """Overlap tail and head with complementary gains, consuming the overlap.

        The rendered loop starts just after the head overlap and ends with the
        blended transition into that head. Source bounds remain unchanged.
        """
        overlap = min(max(int(crossfade_ms * sr / 1000.0), 0), len(audio_data) // 2)
        if overlap < 2:
            return audio_data.copy()
        fade_out, fade_in = self._crossfade_gains(overlap, curve=curve)
        if audio_data.ndim > 1:
            fade_out = fade_out[:, None]
            fade_in = fade_in[:, None]
        transition = audio_data[-overlap:] * fade_out + audio_data[:overlap] * fade_in
        return np.concatenate([audio_data[overlap:-overlap], transition])

    @staticmethod
    def _source_crossfade_plan(
        total_length: int,
        start_sample: int,
        end_sample: int,
        sr: int,
        crossfade_ms: float,
        prefer_post: bool = False,
        mode_preference: str = "auto",
    ) -> tuple[str, int]:
        """Choose a source-backed crossfade mode and overlap sample count."""
        if mode_preference not in VALID_CROSSFADE_MODES:
            raise ValueError(f"Unknown crossfade mode '{mode_preference}'")
        length = end_sample - start_sample
        overlap = min(max(int(crossfade_ms * sr / 1000.0), 0), length // 2)
        if overlap < 2:
            return "none", 0
        avail_pre = max(0, start_sample)
        avail_post = max(0, total_length - end_sample)
        if mode_preference == "internal":
            return "internal", overlap
        if mode_preference == "pre":
            if avail_pre >= 2:
                return "pre", min(avail_pre, overlap)
            return "internal", overlap
        if mode_preference == "post":
            if avail_post >= 2:
                return "post", min(avail_post, overlap)
            return "internal", overlap
        if mode_preference == "centered":
            pre_ov, post_ov = SlicingStage._centered_overlap_split(
                total_length, start_sample, end_sample, overlap
            )
            if pre_ov >= 2 and post_ov >= 2:
                return "centered", pre_ov + post_ov
        if prefer_post and avail_post >= overlap:
            return "post", overlap
        if avail_pre >= overlap:
            return "pre", overlap
        if avail_post >= overlap:
            return "post", overlap
        best_avail = max(avail_pre, avail_post)
        if best_avail >= 2:
            return ("post" if avail_post >= avail_pre else "pre"), min(
                best_avail, overlap
            )
        return "internal", overlap

    def _apply_source_backed_crossfade(
        self,
        y: np.ndarray,
        start_sample: int,
        end_sample: int,
        sr: int,
        crossfade_ms: float,
        prefer_post: bool = False,
        mode_preference: str = "auto",
        curve: str = "smoothstep",
    ) -> tuple[np.ndarray, int]:
        """Apply a loop crossfade using adjacent source audio to preserve exact length."""
        mode, ov = self._source_crossfade_plan(
            len(y),
            start_sample,
            end_sample,
            sr,
            crossfade_ms,
            prefer_post=prefer_post,
            mode_preference=mode_preference,
        )
        if mode == "none":
            return y[start_sample:end_sample].copy(), 0
        if mode == "internal":
            return (
                self._apply_loop_crossfade(
                    y[start_sample:end_sample], sr, crossfade_ms, curve=curve
                ),
                ov,
            )
        if mode == "centered":
            raw_ov = min(
                max(int(crossfade_ms * sr / 1000.0), 0),
                (end_sample - start_sample) // 2,
            )
            pre_ov, post_ov = self._centered_overlap_split(
                len(y), start_sample, end_sample, raw_ov
            )
            fade_out, fade_in = self._crossfade_gains(pre_ov + post_ov, curve=curve)
            if y.ndim > 1:
                fade_out = fade_out[:, None]
                fade_in = fade_in[:, None]
            tail_blend = (
                y[end_sample - pre_ov : end_sample] * fade_out[:pre_ov]
                + y[start_sample - pre_ov : start_sample] * fade_in[:pre_ov]
            )
            head_blend = (
                y[end_sample : end_sample + post_ov] * fade_out[pre_ov:]
                + y[start_sample : start_sample + post_ov] * fade_in[pre_ov:]
            )
            middle = y[start_sample + post_ov : end_sample - pre_ov]
            return np.concatenate([head_blend, middle, tail_blend]), pre_ov + post_ov
        fade_out, fade_in = self._crossfade_gains(ov, curve=curve)
        if y.ndim > 1:
            fade_out = fade_out[:, None]
            fade_in = fade_in[:, None]
        if mode == "pre":
            transition = (
                y[end_sample - ov : end_sample] * fade_out
                + y[start_sample - ov : start_sample] * fade_in
            )
            return np.concatenate([y[start_sample : end_sample - ov], transition]), ov
        transition = (
            y[end_sample : end_sample + ov] * fade_out
            + y[start_sample : start_sample + ov] * fade_in
        )
        return np.concatenate([transition, y[start_sample + ov : end_sample]]), ov

    @staticmethod
    def compute_seam_diagnostics(
        y: np.ndarray,
        sr: int,
        req_start: int,
        req_end: int,
        actual_start: int,
        actual_end: int,
        rendered_audio: np.ndarray,
        crossfade_mode_used: str,
        crossfade_samples: int,
        pre_overlap_samples: int | None = None,
        post_overlap_samples: int | None = None,
    ) -> dict[str, Any]:
        """Measure raw vs rendered seam continuity, jump dB, and overlap geometry."""
        from src.core.loop_evaluator import LoopEvaluator

        evaluator = LoopEvaluator()

        def _boundary_metrics(audio: np.ndarray) -> dict[str, float]:
            mono = audio.mean(axis=1) if audio.ndim > 1 else audio
            if len(mono) < 2:
                return {"seam_score": 0.0, "jump_db": 0.0, "rms_delta_db": 0.0}
            seam_score = evaluator._score_zero_crossings(mono, 0, len(mono), sr)
            win = min(max(int(0.025 * sr), 2), len(mono) // 2)
            head_rms = float(np.sqrt(np.mean(mono[:win] ** 2)))
            tail_rms = float(np.sqrt(np.mean(mono[-win:] ** 2)))
            edge_rms = max(float(np.sqrt(0.5 * (head_rms**2 + tail_rms**2))), 1e-8)
            jump = abs(float(mono[0] - mono[-1]))
            jump_db = float(20.0 * np.log10(max(jump / edge_rms, 1e-6)))
            rms_delta_db = float(
                20.0 * np.log10(max(head_rms, 1e-8) / max(tail_rms, 1e-8))
            )
            return {
                "seam_score": float(seam_score),
                "jump_db": jump_db,
                "rms_delta_db": rms_delta_db,
            }

        raw_slice = y[req_start:req_end]
        raw_metrics = _boundary_metrics(raw_slice)
        rendered_metrics = _boundary_metrics(rendered_audio)

        if pre_overlap_samples is not None and post_overlap_samples is not None:
            pre_ov, post_ov = pre_overlap_samples, post_overlap_samples
        elif crossfade_mode_used == "centered" and crossfade_samples > 0:
            pre_ov, post_ov = SlicingStage._centered_overlap_split(
                len(y), actual_start, actual_end, crossfade_samples
            )
        elif crossfade_mode_used == "post" and crossfade_samples > 0:
            pre_ov, post_ov = 0, crossfade_samples
        elif crossfade_mode_used in ("pre", "internal") and crossfade_samples > 0:
            pre_ov, post_ov = crossfade_samples, 0
        else:
            pre_ov, post_ov = 0, 0

        y_mono = y.mean(axis=1) if y.ndim > 1 else y
        rendered_mono = (
            rendered_audio.mean(axis=1) if rendered_audio.ndim > 1 else rendered_audio
        )

        # Phase correlation between the two overlapping segments across the seam.
        seam_phase_corr: float | None = None
        corr_win = min(max(crossfade_samples, int(0.020 * sr)), len(y_mono) // 4)
        if corr_win >= 4:
            pair: tuple[np.ndarray, np.ndarray] | None = None
            if (
                crossfade_mode_used == "post"
                and actual_end + corr_win <= len(y_mono)
                and actual_start + corr_win <= len(y_mono)
            ):
                pair = (
                    y_mono[actual_end : actual_end + corr_win],
                    y_mono[actual_start : actual_start + corr_win],
                )
            elif (
                crossfade_mode_used == "internal"
                and actual_end - corr_win >= 0
                and actual_start + corr_win <= len(y_mono)
            ):
                pair = (
                    y_mono[actual_end - corr_win : actual_end],
                    y_mono[actual_start : actual_start + corr_win],
                )
            elif actual_start >= corr_win and actual_end - corr_win >= 0:
                pair = (
                    y_mono[actual_end - corr_win : actual_end],
                    y_mono[actual_start - corr_win : actual_start],
                )
            elif actual_end + corr_win <= len(
                y_mono
            ) and actual_start + corr_win <= len(y_mono):
                pair = (
                    y_mono[actual_end : actual_end + corr_win],
                    y_mono[actual_start : actual_start + corr_win],
                )
            if pair is not None:
                a, b = pair
                norm_a = float(np.linalg.norm(a))
                norm_b = float(np.linalg.norm(b))
                if norm_a > 1e-12 and norm_b > 1e-12:
                    seam_phase_corr = float(
                        np.clip(np.dot(a, b) / (norm_a * norm_b), -1.0, 1.0)
                    )

        # Mid-fade RMS dip (phase cancellation) and swell (equal-power coherent boost).
        crossfade_rms_dip_db = 0.0
        crossfade_rms_peak_db = 0.0
        if (
            crossfade_samples >= 2
            and len(rendered_mono) >= 8
            and (pre_ov > 0 or post_ov > 0)
        ):
            ref_w = min(max(int(0.025 * sr), 8), len(rendered_mono) // 4)
            n_ren = len(rendered_mono)
            if pre_ov > 0 and post_ov > 0:
                fade_seg = np.concatenate(
                    [rendered_mono[-pre_ov:], rendered_mono[:post_ov]]
                )
                ref_before = rendered_mono[
                    max(0, n_ren - pre_ov - ref_w) : n_ren - pre_ov
                ]
                ref_after = rendered_mono[post_ov : min(n_ren, post_ov + ref_w)]
            elif pre_ov > 0:
                fade_seg = rendered_mono[-pre_ov:]
                ref_before = rendered_mono[
                    max(0, n_ren - pre_ov - ref_w) : n_ren - pre_ov
                ]
                ref_after = rendered_mono[: min(n_ren, ref_w)]
            else:
                fade_seg = rendered_mono[:post_ov]
                ref_before = rendered_mono[max(0, n_ren - ref_w) :]
                ref_after = rendered_mono[post_ov : min(n_ren, post_ov + ref_w)]

            rms_before = (
                float(np.sqrt(np.mean(ref_before**2))) if len(ref_before) else None
            )
            rms_after = (
                float(np.sqrt(np.mean(ref_after**2))) if len(ref_after) else None
            )
            if rms_before is not None and rms_after is not None:
                ref_rms = float(np.sqrt(0.5 * (rms_before**2 + rms_after**2)))
            elif rms_before is not None:
                ref_rms = rms_before
            elif rms_after is not None:
                ref_rms = rms_after
            else:
                ref_rms = 0.0

            if ref_rms > 1e-8 and len(fade_seg) >= 4:
                sub_w = min(max(int(0.010 * sr), 4), max(4, len(fade_seg) // 2))
                if len(fade_seg) <= sub_w:
                    win_rms = [float(np.sqrt(np.mean(fade_seg**2)))]
                else:
                    step = max(1, sub_w // 4)
                    win_rms = [
                        float(np.sqrt(np.mean(fade_seg[i : i + sub_w] ** 2)))
                        for i in range(0, len(fade_seg) - sub_w + 1, step)
                    ]
                min_rms = min(win_rms)
                max_rms = max(win_rms)
                crossfade_rms_dip_db = float(
                    20.0 * np.log10(max(min_rms, 1e-8) / ref_rms)
                )
                crossfade_rms_peak_db = float(
                    20.0 * np.log10(max(max_rms, 1e-8) / ref_rms)
                )

        return {
            "nudge_delta_start_ms": (actual_start - req_start) / sr * 1000.0,
            "nudge_delta_end_ms": (actual_end - req_end) / sr * 1000.0,
            "crossfade_mode_used": crossfade_mode_used,
            "crossfade_samples": crossfade_samples,
            "crossfade_ms_actual": crossfade_samples / sr * 1000.0 if sr > 0 else 0.0,
            "pre_overlap_samples": pre_ov,
            "post_overlap_samples": post_ov,
            "raw_seam_score": raw_metrics["seam_score"],
            "rendered_seam_score": rendered_metrics["seam_score"],
            "raw_jump_db": raw_metrics["jump_db"],
            "rendered_jump_db": rendered_metrics["jump_db"],
            "raw_rms_delta_db": raw_metrics["rms_delta_db"],
            "rendered_rms_delta_db": rendered_metrics["rms_delta_db"],
            "seam_phase_corr": seam_phase_corr,
            "crossfade_rms_dip_db": crossfade_rms_dip_db,
            "crossfade_rms_peak_db": crossfade_rms_peak_db,
        }

    @staticmethod
    def _nudge_loop_seam(
        y: np.ndarray,
        start_sample: int,
        end_sample: int,
        seam_search_ms: float,
        sr: int,
        preserve_length: bool = True,
    ) -> tuple[int, int]:
        """Nudge loop bounds to the cleanest wraparound seam nearby.

        When ``preserve_length`` is True, applies a rigid shift so the exact
        bar-length duration is preserved. Otherwise uses independent
        coordinate-descent search on start and end within ±seam_search_ms.
        """
        from src.core.loop_evaluator import LoopEvaluator

        evaluator = LoopEvaluator()
        radius = int(seam_search_ms * sr / 1000.0)
        if radius < 1 or start_sample >= end_sample:
            return start_sample, end_sample

        def seam(s: int, e: int) -> float:
            return evaluator._score_zero_crossings(y, s, e, sr)

        if preserve_length:
            min_shift = max(-radius, -start_sample)
            max_shift = min(radius, len(y) - end_sample)
            best_d = 0
            best = seam(start_sample, end_sample)
            for d in range(min_shift, max_shift + 1):
                if d == 0:
                    continue
                score = seam(start_sample + d, end_sample + d)
                if score > best:
                    best_d, best = d, score
            return start_sample + best_d, end_sample + best_d

        best_s, best_e = start_sample, end_sample
        best = seam(best_s, best_e)
        for s in range(max(0, start_sample - radius), start_sample + radius + 1):
            if s + 2 >= end_sample:
                break
            score = seam(s, best_e)
            if score > best:
                best_s, best = s, score
        for e in range(
            max(best_s + 2, end_sample - radius),
            min(len(y), end_sample + radius) + 1,
        ):
            score = seam(best_s, e)
            if score > best:
                best_e, best = e, score
        return best_s, best_e

    @staticmethod
    def _write_smpl_chunk(
        output_path: str, loop_start: int, loop_end: int, sr: int
    ) -> None:
        """Append a RIFF ``smpl`` chunk with a single forward loop.

        Written after ``sf.write`` so samplers that honor embedded loop
        metadata pick the points up without needing the crossfaded tail.
        """
        import struct

        sample_period = int(1e9 / sr)
        body = struct.pack("<9I", 0, 0, sample_period, 60, 0, 0, 0, 1, 0)
        body += struct.pack("<6I", 0, 0, loop_start, loop_end, 0, 0)
        chunk = b"smpl" + struct.pack("<I", len(body)) + body
        with open(output_path, "r+b") as f:
            f.seek(0, 2)
            file_size = f.tell()
            f.write(chunk)
            f.seek(4)
            f.write(struct.pack("<I", file_size - 8 + len(chunk)))

    @staticmethod
    def _snap_start_to_silence(
        y: np.ndarray, start_sample: int, sr: int, pre_ms: float
    ) -> int:
        """Move a slice start back into the quietest point before the onset.

        Starting on the detected onset and fading in softens the attack
        transient; starting a few ms earlier in the noise floor preserves it.
        """
        radius = int(pre_ms * sr / 1000.0)
        lo = max(0, start_sample - radius)
        if lo >= start_sample:
            return start_sample
        window = max(int(0.002 * sr), 1)  # ~2 ms RMS window
        region = y[lo : start_sample + window]
        if len(region) <= window:
            return lo
        rms = np.sqrt(np.convolve(region**2, np.ones(window) / window, mode="valid"))
        floor = float(rms.min())
        if float(rms[-1]) - floor <= 1e-6:
            return start_sample  # no quieter point exists — keep the onset
        # Among equally quiet candidates, take the one closest to the onset.
        quiet = np.where(rms <= floor * 1.5 + 1e-9)[0]
        return lo + int(quiet[-1])

    def _load_audio_file(
        self, file_path: str, target_sr: int
    ) -> tuple[np.ndarray, int]:
        """Load an audio file with the target sample rate."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Input audio file not found: {file_path}")

        try:
            y, sr = librosa.load(file_path, sr=target_sr, mono=True)
            return (y, int(sr))
        except (OSError, RuntimeError, ValueError, audioread.DecodeError) as e:
            logger.error(f"Error loading audio file {file_path}: {e!s}")
            raise RuntimeError(f"Failed to load audio file: {e!s}") from e

    def _save_audio_slice(
        self,
        audio_data: np.ndarray,
        sample_rate: int,
        output_path: str,
        bit_depth: int,
        normalize: bool,
    ) -> None:
        """Save an audio slice to disk."""
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            if normalize and len(audio_data) > 0:  # pragma: no mutate
                peak = float(np.max(np.abs(audio_data)))
                # Normalize to just below the QC clipping threshold (0.99)
                if peak > 1e-12 and not np.isclose(peak, 0.98):
                    audio_data = audio_data * (0.98 / peak)

            if bit_depth == 16:
                subtype = "PCM_16"  # pragma: no mutate
            elif bit_depth == 24:
                subtype = "PCM_24"
            elif bit_depth == 32:
                subtype = "PCM_32"
            else:
                logger.warning(
                    f"Unsupported bit depth {bit_depth}, defaulting to 24-bit"
                )
                subtype = "PCM_24"

            sf.write(
                output_path,
                audio_data,
                sample_rate,
                subtype=subtype,
                format="WAV",
                endian="LITTLE",
            )
        except Exception as e:
            logger.error(f"Error saving audio slice to {output_path}: {e!s}")
            raise

    @staticmethod
    def _stretch_audio_exact(
        audio: np.ndarray, sr: int, target_samples: int
    ) -> np.ndarray:
        """Time-stretch audio via pedalboard/librubberband to exact ``target_samples``."""
        if target_samples <= 0 or len(audio) == 0:
            return np.zeros(
                (max(target_samples, 0),) + audio.shape[1:], dtype=audio.dtype
            )
        if len(audio) == target_samples:
            return audio.copy()
        speed_ratio = float(len(audio)) / float(target_samples)
        stretched: np.ndarray | None = None
        try:
            import pedalboard

            if hasattr(pedalboard, "time_stretch"):
                inp = (
                    audio.T.astype(np.float32, copy=False)
                    if audio.ndim > 1
                    else audio.astype(np.float32, copy=False)
                )
                raw = pedalboard.time_stretch(
                    inp,
                    float(sr),
                    stretch_factor=speed_ratio,
                    high_quality=True,
                    transient_mode="crisp",
                    preserve_formants=True,
                )
                stretched = raw.T if audio.ndim > 1 else raw[0]
        except (ImportError, RuntimeError, ValueError):
            stretched = None

        if stretched is None or len(stretched) == 0:
            x_old = np.linspace(0.0, 1.0, len(audio))
            x_new = np.linspace(0.0, 1.0, target_samples)
            if audio.ndim > 1:
                stretched = np.column_stack(
                    [
                        np.interp(x_new, x_old, audio[:, ch])
                        for ch in range(audio.shape[1])
                    ]
                )
            else:
                stretched = np.interp(x_new, x_old, audio)

        out = np.asarray(stretched, dtype=audio.dtype)
        if len(out) > target_samples:
            out = out[:target_samples]
        elif len(out) < target_samples:
            pad = target_samples - len(out)
            pad_width = ((0, pad), (0, 0)) if out.ndim > 1 else (0, pad)
            out = np.pad(out, pad_width, mode="edge")
        return out.copy()

    @classmethod
    def _slide_tail_to_exact_length(
        cls,
        audio: np.ndarray,
        sr: int,
        target_samples: int,
        max_window_s: float = 0.25,
    ) -> np.ndarray:
        """Keep the body at 1.0x and locally stretch only the tail edge to fit."""
        if len(audio) == target_samples or len(audio) == 0:
            return audio[:target_samples].copy()
        delta = target_samples - len(audio)
        tail_in = min(max(int(max_window_s * sr), abs(delta) * 6), len(audio))
        tail_out = tail_in + delta
        if tail_in < 4 or tail_out < 4:
            return cls._stretch_audio_exact(audio, sr, target_samples)
        body_len = len(audio) - tail_in
        body = audio[:body_len]
        stretched_tail = cls._stretch_audio_exact(audio[body_len:], sr, tail_out)
        if body_len == 0:
            return stretched_tail
        splice = min(max(int(0.003 * sr), 0), body_len, tail_out)
        if splice >= 2:
            g = np.linspace(0.0, 1.0, splice)
            g = g * g * (3.0 - 2.0 * g)
            if audio.ndim > 1:
                g = g[:, None]
            blend = body[-splice:] * (1.0 - g) + stretched_tail[:splice] * g
            return np.concatenate([body[:-splice], blend, stretched_tail[splice:]])
        return np.concatenate([body, stretched_tail])

    def render_tiled_loop_audio(
        self,
        y: np.ndarray,
        sr: int,
        start_sample: int,
        end_sample: int,
        target_samples: int,
        params: dict[str, Any],
    ) -> tuple[np.ndarray, int, int, int, int]:
        """Tile a fragment (with optional micro-stretch or seam slide) to exact length."""
        stretch_factor = float(params.get("stretch_factor", 1.0))
        seam_slide_source_end = params.get("seam_slide_source_end")
        apply_fades = bool(params.get("apply_fades", True))
        crossfade_ms = float(params.get("loop_crossfade_ms", 10.0))
        curve = str(params.get("crossfade_curve", "smoothstep"))
        nudge_mode = str(params.get("seam_nudge_mode", "rigid"))
        seam_search_ms = float(params.get("seam_search_ms", 10.0))
        is_unstretched = abs(stretch_factor - 1.0) <= 1e-4

        if is_unstretched and nudge_mode != "off" and seam_search_ms > 0:
            start_sample, end_sample = self._nudge_loop_seam(
                y,
                start_sample,
                end_sample,
                seam_search_ms,
                sr,
                preserve_length=(nudge_mode == "rigid"),
            )

        raw_frag = y[start_sample:end_sample]
        if len(raw_frag) < 2 or target_samples < 2:
            out = self._stretch_audio_exact(raw_frag, sr, max(target_samples, 1))
            return out, start_sample, end_sample, end_sample, len(out)

        if is_unstretched:
            frag = raw_frag.copy()
        else:
            eff_frag_len = max(2, round(len(raw_frag) / stretch_factor))
            frag = self._stretch_audio_exact(raw_frag, sr, eff_frag_len)

        frag_len = len(frag)
        full_reps = target_samples // frag_len
        rem_samples = target_samples - full_reps * frag_len

        parts: list[np.ndarray] = []
        rep_block = frag
        if apply_fades and full_reps > 0:
            ov = min(max(int(crossfade_ms * sr / 1000.0), 0), frag_len // 4)
            if ov >= 2:
                fade_out, fade_in = self._crossfade_gains(ov, curve=curve)
                if frag.ndim > 1:
                    fade_out = fade_out[:, None]
                    fade_in = fade_in[:, None]
                lead_in = (
                    y[start_sample - ov : start_sample]
                    if (is_unstretched and start_sample >= ov)
                    else frag[:ov]
                )
                transition = frag[-ov:] * fade_out + lead_in * fade_in
                rep_block = np.concatenate([frag[:-ov], transition])

        for _ in range(full_reps):
            parts.append(rep_block)

        if rem_samples > 0:
            slide_end_sample = (
                round(float(seam_slide_source_end) * sr)
                if seam_slide_source_end is not None
                else None
            )
            if (
                slide_end_sample is not None
                and start_sample < slide_end_sample <= end_sample
            ):
                raw_rem = y[start_sample:slide_end_sample]
                if not is_unstretched:
                    scaled_len = max(2, round(len(raw_rem) / stretch_factor))
                    raw_rem = self._stretch_audio_exact(raw_rem, sr, scaled_len)
                rem_audio = self._slide_tail_to_exact_length(raw_rem, sr, rem_samples)
            else:
                rem_audio = frag[:rem_samples].copy()

            if apply_fades and rem_samples >= 4:
                ov = min(max(int(crossfade_ms * sr / 1000.0), 0), rem_samples // 3)
                if ov >= 2:
                    fade_out, fade_in = self._crossfade_gains(ov, curve=curve)
                    if rem_audio.ndim > 1:
                        fade_out = fade_out[:, None]
                        fade_in = fade_in[:, None]
                    lead_in = (
                        y[start_sample - ov : start_sample]
                        if (is_unstretched and start_sample >= ov)
                        else frag[:ov]
                    )
                    transition = rem_audio[-ov:] * fade_out + lead_in * fade_in
                    rem_audio = np.concatenate([rem_audio[:-ov], transition])
            parts.append(rem_audio)

        out = np.concatenate(parts) if parts else frag[:target_samples].copy()
        if len(out) > target_samples:
            out = out[:target_samples]
        elif len(out) < target_samples:
            pad = target_samples - len(out)
            pad_width = ((0, pad), (0, 0)) if out.ndim > 1 else (0, pad)
            out = np.pad(out, pad_width, mode="edge")
        return out, start_sample, end_sample, end_sample, target_samples

    def render_loop_audio(
        self,
        y: np.ndarray,
        sr: int,
        start_sample: int,
        end_sample: int,
        params: dict[str, Any],
        tail_end_time: float | None = None,
    ) -> tuple[np.ndarray, int, int, int, int]:
        """Render loop boundaries and seam processing for both audition and export."""
        target_duration = params.get("target_duration")
        if (
            isinstance(target_duration, (int, float))
            and np.isfinite(target_duration)
            and target_duration > 0
        ):
            target_samples = max(2, round(float(target_duration) * sr))
            return self.render_tiled_loop_audio(
                y, sr, start_sample, end_sample, target_samples, params
            )
        preserve_length = params.get("preserve_loop_length", True)
        nudge_mode = params.get("seam_nudge_mode")
        if nudge_mode is None:
            nudge_mode = "rigid" if preserve_length else "independent"
        if nudge_mode not in VALID_SEAM_NUDGE_MODES:
            raise ValueError(f"Unknown seam nudge mode '{nudge_mode}'")
        seam_search_ms = float(params.get("seam_search_ms", 10.0))
        curve = str(params.get("crossfade_curve", "smoothstep"))
        mode_preference = str(params.get("crossfade_mode", "auto"))
        if curve not in VALID_CROSSFADE_CURVES:
            raise ValueError(f"Unknown crossfade curve '{curve}'")
        if mode_preference not in VALID_CROSSFADE_MODES:
            raise ValueError(f"Unknown crossfade mode '{mode_preference}'")
        # For loops, first nudge bounds to the cleanest local wraparound
        # seam — good boundary placement beats any crossfade.
        if nudge_mode != "off" and seam_search_ms > 0:
            start_sample, end_sample = self._nudge_loop_seam(
                y,
                start_sample,
                end_sample,
                seam_search_ms,
                sr,
                preserve_length=(nudge_mode == "rigid"),
            )
        # Optional imbricate tail: the exported file keeps the natural
        # decay past the musical boundary so the next chunk can overlap
        # it instead of needing a crossfade.
        tail_end_sample = end_sample
        if tail_end_time is not None:
            tail_end_sample = min(max(int(tail_end_time * sr), end_sample), len(y))
        if params.get("apply_fades", True):  # pragma: no mutate
            if mode_preference == "internal":
                slice_audio = self._apply_loop_crossfade(
                    y[start_sample:end_sample],
                    sr,
                    params.get("loop_crossfade_ms", 10.0),
                    curve=curve,
                )
            elif preserve_length:
                slice_audio, _ = self._apply_source_backed_crossfade(
                    y,
                    start_sample,
                    end_sample,
                    sr,
                    params.get("loop_crossfade_ms", 10.0),
                    prefer_post=tail_end_sample > end_sample,
                    mode_preference=mode_preference,
                    curve=curve,
                )
            else:
                slice_audio = self._apply_loop_crossfade(
                    y[start_sample:end_sample],
                    sr,
                    params.get("loop_crossfade_ms", 10.0),
                    curve=curve,
                )
        else:
            slice_audio = y[start_sample:end_sample]
        loop_frames = len(slice_audio)
        if tail_end_sample > end_sample:
            slice_audio = np.concatenate([slice_audio, y[end_sample:tail_end_sample]])
        return slice_audio, start_sample, end_sample, tail_end_sample, loop_frames

    def render_loop_file(
        self,
        file_path: str,
        output_path: str,
        start_time: float,
        end_time: float,
        params: dict[str, Any] | None = None,
        span_offset_sec: float = 0.0,
        span_end_sec: float | None = None,
    ) -> dict[str, Any]:
        """Write an audition artifact through the production loop renderer and writer."""
        settings = {**self.default_params, **(params or {})}
        if span_offset_sec > 0.0 or span_end_sec is not None:
            from src.core.audio_span import read_audio_span

            y, sr = read_audio_span(
                file_path,
                start_sec=span_offset_sec,
                end_sec=span_end_sec,
                target_sr=44100,
                mono=True,
            )
        else:
            y, sr = self._load_audio_file(file_path, target_sr=44100)
        if not np.isfinite([start_time, end_time]).all() or not (
            0 <= start_time < end_time <= len(y) / sr
        ):
            raise ValueError("Loop boundaries must lie inside the source")
        if end_time - start_time < settings["min_sample_length_ms"] / 1000:
            raise ValueError("Loop is shorter than the minimum sample length")
        req_start = max(round(start_time * sr), 0)
        req_end = min(req_start + round((end_time - start_time) * sr), len(y))
        audio, start, end, _, frames = self.render_loop_audio(
            y, sr, req_start, req_end, settings
        )
        target_duration = settings.get("target_duration")
        is_tiled = (
            isinstance(target_duration, (int, float))
            and np.isfinite(target_duration)
            and target_duration > 0
        )
        crossfade_samples = 0
        crossfade_mode_used = "none"
        pre_ov: int | None = None
        post_ov: int | None = None
        mode_preference = str(settings.get("crossfade_mode", "auto"))
        if settings.get("apply_fades", True):
            if is_tiled:
                crossfade_samples = max(
                    int(settings.get("loop_crossfade_ms", 10.0) * sr / 1000.0), 0
                )
                crossfade_mode_used = "tiled" if crossfade_samples >= 2 else "none"
            elif mode_preference == "internal":
                crossfade_samples = max(0, end - start - frames)
                crossfade_mode_used = "internal" if crossfade_samples >= 2 else "none"
            elif settings.get("preserve_loop_length", True):
                crossfade_mode_used, crossfade_samples = self._source_crossfade_plan(
                    len(y),
                    start,
                    end,
                    sr,
                    settings.get("loop_crossfade_ms", 10.0),
                    mode_preference=mode_preference,
                )
                if crossfade_mode_used == "centered":
                    raw_ov = min(
                        max(
                            int(settings.get("loop_crossfade_ms", 10.0) * sr / 1000.0),
                            0,
                        ),
                        (end - start) // 2,
                    )
                    pre_ov, post_ov = self._centered_overlap_split(
                        len(y), start, end, raw_ov
                    )
            else:
                crossfade_samples = max(0, end - start - frames)
                crossfade_mode_used = "internal" if crossfade_samples >= 2 else "none"
        seam_diagnostics = self.compute_seam_diagnostics(
            y=y,
            sr=sr,
            req_start=req_start,
            req_end=req_end,
            actual_start=start,
            actual_end=end,
            rendered_audio=audio,
            crossfade_mode_used=crossfade_mode_used,
            crossfade_samples=crossfade_samples,
            pre_overlap_samples=pre_ov,
            post_overlap_samples=post_ov,
        )
        self._save_audio_slice(
            audio, sr, output_path, settings["bit_depth"], settings["normalize"]
        )
        if settings["write_smpl_metadata"]:
            self._write_smpl_chunk(output_path, 0, frames - 1, sr)
        return {
            "source_start_time": start / sr,
            "source_end_time": end / sr,
            "duration": len(audio) / sr,
            "sample_rate": sr,
            "bit_depth": settings["bit_depth"],
            "loop_start": 0,
            "loop_end": frames - 1,
            "overlap_samples": 0 if is_tiled else max(0, end - start - frames),
            "crossfade_samples": crossfade_samples,
            "seam_diagnostics": seam_diagnostics,
            "render_settings": settings,
        }

    def process(
        self,
        data: Any,
        params: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Processes an audio file: slices it and saves the slices.

        Args:
            data: The input audio file path.
            params: Parameters for slicing. Expected keys:
                "slice_points": List of dicts with "start" and "end" times in seconds.
                "output_format": Output audio format (default: "wav").
                "bit_depth": Bit depth for output audio (default: 24).
                "normalize": Whether to normalize audio (default: True).
                "sample_type": Type of sample (default: "one_shot").
            context: Must contain:
                - `db_session`: SQLAlchemy session.
                - `recording_id`: ID of the recording being processed.
                - `project_id`: ID of the project this recording belongs to.
                - `output_sample_dir`: Directory to save output samples.

        Returns:
            A list of dictionaries, each representing a created sample.
        """
        if context is None:
            raise ValueError("Context is required and was not provided.")

        required_context = [
            "db_session",
            "recording_id",
            "project_id",
            "output_sample_dir",
        ]
        missing = [key for key in required_context if key not in context]
        if missing:
            missing_key = missing[0]
            raise ValueError(f"Missing required key '{missing_key}' in context")

        db_session: Session = context["db_session"]
        recording_id: int = context["recording_id"]
        output_dir: str = context["output_sample_dir"]

        # Determine the source file path
        file_path = context.get("file_path")
        if not file_path and isinstance(data, str):
            file_path = data

        if not file_path:
            raise ValueError("File path not found in data or context")

        # Get recording from database
        recording = db_session.get(RecordingModel, recording_id)
        if not recording:
            raise ValueError(f"Recording with id {recording_id} not found")

        if params is None:
            params = {}

        merged_params = self.default_params.copy()
        merged_params.update(params)

        # Get slice points from data (if it's a list of segments) or params
        slice_points = []  # pragma: no mutate
        if isinstance(data, list):
            slice_points = data
        else:
            slice_points = params.get("slice_points", [])

        y: np.ndarray | None = None  # pragma: no mutate
        sr: int | None = None  # pragma: no mutate

        # If no slice points provided, detect onsets
        auto_detected = False
        if not slice_points:
            logger.info("No slice points provided, detecting onsets automatically.")
            try:
                y, sr = self._load_audio_file(file_path, target_sr=44100)

                onset_params = merged_params.get("librosa_onset_params", {}).copy()
                onset_params.pop("sr", None)
                onset_params.pop("units", None)
                hop_length = onset_params.pop("hop_length", 512)
                # fmin/fmax/aggregate/n_mels apply to the strength envelope,
                # not to onset_detect's peak picking.
                strength_keys = ("fmin", "fmax", "n_mels", "aggregate")
                strength_params = {
                    k: onset_params.pop(k) for k in strength_keys if k in onset_params
                }
                onset_env = librosa.onset.onset_strength(
                    y=y, sr=sr, hop_length=hop_length, **strength_params
                )
                onset_frames = librosa.onset.onset_detect(
                    onset_envelope=onset_env,
                    y=y,
                    sr=sr,
                    hop_length=hop_length,
                    units="frames",
                    **onset_params,
                )

                onset_times = librosa.frames_to_time(
                    onset_frames, sr=sr, hop_length=hop_length
                )

                duration = len(y) / sr
                if len(onset_times) == 0 or onset_times[0] > 0.1:
                    onset_times = np.insert(onset_times, 0, 0.0)
                # len == 0 is impossible here (bounds inserted above) but the
                # check keeps indexing safe; the != mutant is equivalent.
                if (
                    len(onset_times) == 0 or onset_times[-1] < duration - 0.1
                ):  # pragma: no mutate
                    onset_times = np.append(onset_times, duration)

                for i in range(len(onset_times) - 1):
                    slice_points.append(
                        {
                            "start_time": float(onset_times[i]),
                            "end_time": float(onset_times[i + 1]),
                        }
                    )

                auto_detected = True
                logger.info(f"Detected {len(slice_points)} slices from audio file.")

            except Exception as e:
                error_msg = f"Failed to detect onsets: {e!s}"
                logger.error(error_msg)
                raise RuntimeError(error_msg) from e

        # The onset-detection path above always inserts boundary points, so
        # slice_points is non-empty here by construction.
        created_samples = []

        # Load audio file if not already loaded (y and sr are always set or
        # unset together, so `or` and `and` are equivalent here).
        if y is None or sr is None:  # pragma: no mutate
            y, sr = self._load_audio_file(file_path, target_sr=44100)

        # Process each slice
        processed_slices = 0
        for i, slice_point in enumerate(slice_points):
            # Support both "start"/"end" and "start_time"/"end_time" keys
            start_time = slice_point.get("start", slice_point.get("start_time"))
            end_time = slice_point.get("end", slice_point.get("end_time"))

            if start_time is None or end_time is None:
                logger.warning(
                    f"Skipping invalid slice point (missing start/end): {slice_point}"
                )
                continue

            # Determine sample type from slice metadata or params
            sample_type = slice_point.get(
                "type",
                merged_params.get("sample_type", "one_shot"),  # pragma: no mutate
            )

            if sample_type == "loop":
                start_sample = max(round(start_time * sr), 0)
                end_sample = min(
                    start_sample + round((end_time - start_time) * sr), len(y)
                )
            else:
                start_sample = int(start_time * sr)
                end_sample = int(end_time * sr)
                start_sample = max(start_sample, 0)
                end_sample = min(end_sample, len(y))
            if start_sample >= end_sample:  # pragma: no mutate
                logger.warning(
                    f"Skipping invalid slice (start >= end): {start_time}s - {end_time}s"
                )
                continue

            # Check min/max sample length. Loops are exempt from the maximum:
            # they legitimately run to tens of seconds.
            slice_duration = (end_sample - start_sample) / sr
            min_length = (
                merged_params.get("min_sample_length_ms", 20) / 1000.0
            )  # pragma: no mutate
            max_length = (
                merged_params.get("max_sample_length_ms", 10000) / 1000.0
            )  # pragma: no mutate

            if slice_duration < min_length or (
                slice_duration > max_length and sample_type != "loop"
            ):
                logger.debug(
                    f"Skipping slice outside length range ({slice_duration:.3f}s): "
                    f"min={min_length:.3f}s, max={max_length:.3f}s"
                )
                continue

            tail_end_time = slice_point.get("tail_end_time")
            tail_end_sample = end_sample
            if tail_end_time is not None:
                tail_end_sample = min(max(int(tail_end_time * sr), end_sample), len(y))

            # Frames belonging to the loop region, excluding any appended tail.
            loop_frames: int | None = None
            if sample_type == "loop":
                (
                    slice_audio,
                    start_sample,
                    end_sample,
                    tail_end_sample,
                    loop_frames,
                ) = self.render_loop_audio(
                    y, sr, start_sample, end_sample, merged_params, tail_end_time
                )
            else:
                if auto_detected:
                    # Onset times land on the attack; back off into the
                    # noise floor so the micro-fade can't soften it.
                    start_sample = self._snap_start_to_silence(
                        y,
                        start_sample,
                        sr,
                        merged_params.get("pre_onset_snap_ms", 5.0),
                    )
                slice_audio = y[start_sample:tail_end_sample]
                if merged_params.get("apply_fades", True):  # pragma: no mutate
                    fade_in_ms = merged_params.get("fade_in_ms", 2)  # pragma: no mutate
                    fade_out_ms = merged_params.get(
                        "fade_out_ms", 2
                    )  # pragma: no mutate
                    slice_audio = self._apply_fades(
                        slice_audio, sr, fade_in_ms, fade_out_ms
                    )

            # Generate output filename
            base_name = os.path.splitext(
                os.path.basename(data)
                if isinstance(data, str)
                else f"sample_{recording_id}"
            )[0]
            output_format = merged_params.get(
                "output_format", "wav"
            )  # pragma: no mutate
            output_filename = f"{base_name}_slice_{i + 1:03d}.{output_format}"
            output_path = os.path.join(output_dir, output_filename)

            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            self._save_audio_slice(
                audio_data=slice_audio,
                sample_rate=sr,
                output_path=output_path,
                bit_depth=merged_params.get("bit_depth", 24),  # pragma: no mutate
                normalize=merged_params.get("normalize", True),  # pragma: no mutate
            )

            if (
                loop_frames
                and output_format == "wav"
                and merged_params.get("write_smpl_metadata", True)
            ):
                try:
                    self._write_smpl_chunk(output_path, 0, loop_frames - 1, sr)
                except OSError as e:
                    logger.warning(
                        f"Failed to write smpl chunk for {output_path}: {e!s}"
                    )

            # Record the clamped bounds actually extracted, not the requested times
            actual_start_time = start_sample / sr
            actual_end_time = end_sample / sr
            actual_duration = len(slice_audio) / sr

            # Build metadata
            slice_metadata = {
                "original_file": data if isinstance(data, str) else "in_memory",
                "slice_index": i,
                "total_slices": len(slice_points),
                "bit_depth": merged_params.get("bit_depth", 24),  # pragma: no mutate
                "sample_rate": sr,
                "source_start_time": actual_start_time,
                "source_end_time": actual_end_time,
                "overlap_samples": max(
                    0,
                    end_sample
                    - start_sample
                    - (loop_frames if loop_frames else len(slice_audio)),
                ),
            }
            if loop_frames:
                crossfade_samples = 0
                if merged_params.get("apply_fades", True):
                    mode_preference = str(merged_params.get("crossfade_mode", "auto"))
                    if mode_preference == "internal":
                        crossfade_samples = max(
                            0, end_sample - start_sample - loop_frames
                        )
                    elif merged_params.get("preserve_loop_length", True):
                        _, crossfade_samples = self._source_crossfade_plan(
                            len(y),
                            start_sample,
                            end_sample,
                            sr,
                            merged_params.get("loop_crossfade_ms", 10.0),
                            prefer_post=tail_end_sample > end_sample,
                            mode_preference=mode_preference,
                        )
                    else:
                        crossfade_samples = max(
                            0, end_sample - start_sample - loop_frames
                        )
                slice_metadata["crossfade_samples"] = crossfade_samples
                # File-relative loop region in sample frames, excluding any
                # appended decay tail; consumers that support loops (e.g.
                # Decent Sampler) use these directly.
                slice_metadata["loop_start"] = 0
                slice_metadata["loop_end"] = loop_frames - 1
            if tail_end_sample > end_sample:
                slice_metadata["musical_end_time"] = end_sample / sr
                slice_metadata["tail_seconds"] = (tail_end_sample - end_sample) / sr
            if "metadata" in slice_point:
                slice_metadata.update(slice_point["metadata"])

            # Create sample in database
            sample = SampleModel(
                recording_id=recording_id,
                name=os.path.splitext(os.path.basename(output_path))[0],
                file_path=output_path,
                start_time=float(actual_start_time),
                duration=float(actual_duration),
                sample_type=sample_type,
                status=SampleStatus.PROCESSED.value,
                metadata_json=json.dumps(slice_metadata),
            )

            try:
                db_session.add(sample)
                db_session.flush()
                logger.info(f"Created sample {sample.id} in database")

                created_samples.append(
                    {
                        "id": sample.id,
                        "file_path": output_path,
                        "start_time": actual_start_time,
                        "end_time": actual_end_time,
                        "duration": float(actual_duration),
                        "sample_rate": sr,
                        "bit_depth": merged_params.get(
                            "bit_depth", 24
                        ),  # pragma: no mutate
                        "sample_type": sample_type,
                        "status": "processed",
                    }
                )

                processed_slices += 1
                logger.debug(
                    f"Created sample from {start_time:.2f}s to {end_time:.2f}s"
                )

            except Exception as e:
                error_msg = f"Failed to create sample in database: {e!s}"
                logger.exception(error_msg)
                db_session.rollback()

        # Persist a recording-level summary of loop detection (when a loop
        # stage ran earlier in the chain) so the UI can render relationship
        # metadata for the whole retained candidate inventory.
        loop_result = context.get("loop_detection_result")
        if loop_result is not None:
            try:
                recording_meta = recording.meta_data
                recording_meta["loop_analysis"] = {
                    "detected_bpm": loop_result.detected_bpm,
                    "duration": loop_result.duration,
                    "sample_rate": loop_result.sample_rate,
                    "candidate_count": len(loop_result.all_candidates),
                    "selected_count": len(loop_result.selected_candidates),
                    "issues": list(loop_result.issues),
                    "families": [dataclasses.asdict(f) for f in loop_result.families],
                    "containments": [
                        dataclasses.asdict(c) for c in loop_result.containments
                    ],
                }
                recording.metadata_json = json.dumps(recording_meta)
                db_session.add(recording)
                db_session.flush()
            except Exception:
                logger.exception("Failed to persist loop analysis metadata")

        logger.info(f"Created {processed_slices} samples from recording {recording_id}")
        return created_samples


# Register the stage when this module is imported. The except path only runs
# if registration itself raises at import time, so mutants on it are
# unreachable from tests.
try:
    register_stage(SlicingStage)  # pragma: no mutate
except Exception as e:  # pragma: no mutate
    logger.critical(  # pragma: no mutate
        f"Failed to register SlicingStage: {e}",  # pragma: no mutate
        exc_info=True,  # pragma: no mutate
    )
