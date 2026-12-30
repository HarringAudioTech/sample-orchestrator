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
VALID_SEAM_NUDGE_MODES: tuple[str, ...] = (
    "zero_crossing",
    "zero_crossing_free",
    "rigid",
    "independent",
    "off",
)
VALID_SEAM_STRATEGIES: tuple[str, ...] = ("auto", "manual")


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
            "seam_strategy": "manual",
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
    def _macro_slope_kernel(
        sr: int, max_len: int | None = None
    ) -> tuple[np.ndarray, int]:
        """Return a linear-regression slope kernel and window size (~0.25 ms)."""
        w = max(4, min(int(round(0.00025 * sr)), 12))
        if max_len is not None:
            w = min(w, max_len // 4)
        if w < 4:
            return np.array([-1.0, 1.0], dtype=np.float64), 2
        t = np.arange(w, dtype=np.float64) - 0.5 * (w - 1)
        kernel = t / float(np.dot(t, t))
        return kernel, w

    @staticmethod
    def _check_macro_slope_aligned(mono: np.ndarray, sr: int) -> bool:
        """Verify entry and exit slopes share direction without a flat-trough V-kink."""
        if len(mono) < 8:
            return True
        arr = np.asarray(mono, dtype=np.float64)
        win = min(max(int(round(0.005 * sr)), 4), len(arr) // 2)
        edges = np.concatenate([arr[:win], arr[-win:]])
        edge_rms = float(np.sqrt(np.mean(edges**2)))
        if edge_rms < 1e-5:
            return True
        kernel, w = SlicingStage._macro_slope_kernel(sr, max_len=len(arr))
        if w < 2 or len(arr) < 2 * w:
            return True
        head_macro = float(np.dot(arr[:w], kernel))
        tail_macro = float(np.dot(arr[-w:], kernel))
        diffs = np.concatenate([np.diff(arr[:win]), np.diff(arr[-win:])])
        slope_scale = (
            max(float(np.sqrt(np.mean(diffs**2))), 1e-8) if len(diffs) else 1e-8
        )
        macro_parts: list[np.ndarray] = []
        if win >= w:
            macro_parts.append(np.correlate(arr[:win], kernel, mode="valid"))
            macro_parts.append(np.correlate(arr[-win:], kernel, mode="valid"))
        if macro_parts:
            all_macro = np.concatenate(macro_parts)
            macro_scale = max(
                float(np.sqrt(np.mean(all_macro**2))), slope_scale * 0.5, 1e-8
            )
        else:
            macro_scale = max(slope_scale * 0.5, 1e-8)
        diff = abs(head_macro - tail_macro)
        if head_macro * tail_macro < 0.0 and diff > 0.35 * macro_scale:
            return False
        if diff > 0.65 * macro_scale:
            return False
        return True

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
        seam_strategy_used: str = "manual",
    ) -> dict[str, Any]:
        """Measure raw vs rendered seam continuity, jump dB, and overlap geometry."""
        from src.core.loop_evaluator import LoopEvaluator

        evaluator = LoopEvaluator()

        def _boundary_metrics(audio: np.ndarray) -> dict[str, float]:
            mono = audio.mean(axis=1) if audio.ndim > 1 else audio
            if len(mono) < 2:
                return {
                    "seam_score": 0.0,
                    "jump_db": 0.0,
                    "rms_delta_db": 0.0,
                    "local_roughness_rms": 0.0,
                    "click_ratio": 0.0,
                }
            seam_score = evaluator._score_zero_crossings(mono, 0, len(mono), sr)
            win = min(max(int(0.025 * sr), 2), len(mono) // 2)
            head_rms = float(np.sqrt(np.mean(mono[:win] ** 2)))
            tail_rms = float(np.sqrt(np.mean(mono[-win:] ** 2)))
            edge_rms = max(float(np.sqrt(0.5 * (head_rms**2 + tail_rms**2))), 1e-8)
            raw_step = float(mono[0] - mono[-1])
            if len(mono) >= 4:
                expected_step = 0.5 * (
                    float(mono[1] - mono[0]) + float(mono[-1] - mono[-2])
                )
                jump = abs(raw_step - expected_step)
            else:
                jump = abs(raw_step)
            if len(mono[:win]) >= 3 and len(mono[-win:]) >= 3:
                curv = np.concatenate(
                    [np.diff(mono[:win], n=2), np.diff(mono[-win:], n=2)]
                )
                local_roughness_rms = float(np.sqrt(np.mean(curv**2)))
            else:
                local_roughness_rms = 0.0
            click_ratio = float(jump / max(local_roughness_rms, edge_rms * 0.04, 1e-8))
            jump_db = float(20.0 * np.log10(max(jump / edge_rms, 1e-6)))
            rms_delta_db = float(
                20.0 * np.log10(max(head_rms, 1e-8) / max(tail_rms, 1e-8))
            )
            return {
                "seam_score": float(seam_score),
                "jump_db": jump_db,
                "rms_delta_db": rms_delta_db,
                "local_roughness_rms": local_roughness_rms,
                "click_ratio": click_ratio,
                "entry_level_db": float(
                    20.0 * np.log10(max(abs(float(mono[0])) / edge_rms, 1e-6))
                ),
                "exit_level_db": float(
                    20.0 * np.log10(max(abs(float(mono[-1])) / edge_rms, 1e-6))
                ),
                "entry_abs": abs(float(mono[0])),
                "exit_abs": abs(float(mono[-1])),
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
        crossfade_true_dip_db = 0.0
        crossfade_true_swell_db = 0.0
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
                ref_min = (
                    min(rms_before, rms_after)
                    if (rms_before is not None and rms_after is not None)
                    else ref_rms
                )
                ref_max = (
                    max(rms_before, rms_after)
                    if (rms_before is not None and rms_after is not None)
                    else ref_rms
                )
                crossfade_true_dip_db = float(
                    20.0 * np.log10(max(min_rms, 1e-8) / max(ref_min, 1e-8))
                )
                crossfade_true_swell_db = float(
                    20.0 * np.log10(max(max_rms, 1e-8) / max(ref_max, 1e-8))
                )

        wraps_zero = (
            len(rendered_mono) >= 2
            and float(rendered_mono[0]) * float(rendered_mono[-1]) <= 0.0
        )
        is_source_backed_xfade = (
            crossfade_mode_used in ("pre", "post") and crossfade_samples >= 2
        )
        entry_db = rendered_metrics.get("entry_level_db", 0.0)
        exit_db = rendered_metrics.get("exit_level_db", 0.0)
        entry_zero_crossing = bool(
            entry_db <= -20.0
            or rendered_metrics.get("entry_abs", 1.0) < 0.01
            or (wraps_zero and max(entry_db, exit_db) <= -14.0)
        )
        exit_zero_crossing = bool(
            exit_db <= -20.0
            or rendered_metrics.get("exit_abs", 1.0) < 0.01
            or (wraps_zero and max(entry_db, exit_db) <= -14.0)
        )
        macro_slope_aligned = SlicingStage._check_macro_slope_aligned(rendered_mono, sr)
        rendered_seam_score = float(rendered_metrics["seam_score"])
        rendered_jump_db = float(rendered_metrics["jump_db"])
        rendered_rms_delta_db = float(rendered_metrics["rms_delta_db"])
        click_ratio = float(rendered_metrics.get("click_ratio", 0.0))

        seam_rejection_reasons: list[str] = []
        if is_source_backed_xfade:
            if not wraps_zero and max(entry_db, exit_db) > -10.0:
                seam_rejection_reasons.append("Entry/exit not at zero crossing")
        elif not (entry_zero_crossing and exit_zero_crossing) and not (
            wraps_zero and click_ratio <= 2.0
        ):
            seam_rejection_reasons.append("Entry/exit not at zero crossing")
        if not macro_slope_aligned:
            seam_rejection_reasons.append("Slope kink at repeat boundary")
        if is_source_backed_xfade:
            if rendered_seam_score < 0.50 and click_ratio > 3.5:
                seam_rejection_reasons.append(
                    f"Low seam continuity ({round(rendered_seam_score * 100)}%)"
                )
        elif rendered_seam_score < 0.72 and click_ratio > 2.2:
            seam_rejection_reasons.append(
                f"Low seam continuity ({round(rendered_seam_score * 100)}%)"
            )
        if is_source_backed_xfade:
            if rendered_jump_db > -18.0 and click_ratio > 3.5:
                seam_rejection_reasons.append(
                    f"Audible boundary jump ({rendered_jump_db:.1f} dB)"
                )
        elif rendered_jump_db > -24.0 and click_ratio > 2.5:
            seam_rejection_reasons.append(
                f"Audible boundary jump ({rendered_jump_db:.1f} dB)"
            )
        if (
            crossfade_samples >= 2
            and crossfade_rms_dip_db < -3.5
            and crossfade_true_dip_db < -2.5
        ):
            seam_rejection_reasons.append(
                f"Phase cancellation dip ({crossfade_rms_dip_db:.1f} dB)"
            )
        if (
            crossfade_samples >= 2
            and crossfade_rms_peak_db > 2.5
            and crossfade_true_swell_db > 2.0
            and seam_phase_corr is not None
            and seam_phase_corr > 0.2
        ):
            seam_rejection_reasons.append(
                f"Crossfade gain swell (+{crossfade_rms_peak_db:.1f} dB)"
            )
        if (
            crossfade_samples >= 2
            and seam_phase_corr is not None
            and seam_phase_corr < -0.15
        ):
            seam_rejection_reasons.append(
                f"Out-of-phase crossfade (corr {seam_phase_corr:.2f})"
            )
        if rendered_rms_delta_db < -12.0:
            seam_rejection_reasons.append(
                f"Abrupt tail cutoff ({rendered_rms_delta_db:+.1f} dB)"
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
            "rendered_seam_score": rendered_seam_score,
            "raw_jump_db": raw_metrics["jump_db"],
            "rendered_jump_db": rendered_jump_db,
            "seam_click_ratio": click_ratio,
            "raw_rms_delta_db": raw_metrics["rms_delta_db"],
            "rendered_rms_delta_db": rendered_rms_delta_db,
            "entry_level_db": rendered_metrics.get("entry_level_db", 0.0),
            "exit_level_db": rendered_metrics.get("exit_level_db", 0.0),
            "entry_zero_crossing": entry_zero_crossing,
            "exit_zero_crossing": exit_zero_crossing,
            "macro_slope_aligned": macro_slope_aligned,
            "seam_clean": len(seam_rejection_reasons) == 0,
            "seam_strategy_used": seam_strategy_used,
            "seam_rejection_reasons": seam_rejection_reasons,
            "seam_phase_corr": seam_phase_corr,
            "crossfade_rms_dip_db": crossfade_rms_dip_db,
            "crossfade_rms_peak_db": crossfade_rms_peak_db,
            "crossfade_true_dip_db": crossfade_true_dip_db,
            "crossfade_true_swell_db": crossfade_true_swell_db,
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
    def _nudge_zero_crossing_seam(
        y: np.ndarray,
        start_sample: int,
        end_sample: int,
        seam_search_ms: float,
        sr: int,
        preserve_length: bool = True,
    ) -> tuple[int, int]:
        """Snap loop entry and exit cuts to clean same-polarity zero crossings.

        Uses macroscopic linear-regression slopes (~0.25 ms window) to reject
        flat troughs resting on zero and prevent V-kink regressions where zero
        amplitude would otherwise override broken phase continuity.
        """
        y_mono = (
            np.asarray(y.mean(axis=1), dtype=np.float64)
            if y.ndim > 1
            else np.asarray(y, dtype=np.float64)
        )
        n_tot = len(y_mono)
        radius = int(seam_search_ms * sr / 1000.0)
        if radius < 1 or n_tot < 4 or start_sample >= end_sample:
            return start_sample, end_sample

        start_sample = max(0, min(start_sample, n_tot - 2))
        end_sample = max(start_sample + 2, min(end_sample, n_tot))

        kernel, w = SlicingStage._macro_slope_kernel(
            sr, max_len=end_sample - start_sample
        )
        s_lo = max(0, start_sample - radius)
        s_hi = min(n_tot, start_sample + radius + 1)
        e_lo = max(0, end_sample - radius)
        e_hi = min(n_tot, end_sample + radius + 1)
        edges = np.concatenate([y_mono[s_lo:s_hi], y_mono[e_lo:e_hi]])
        amp_scale = max(float(np.sqrt(np.mean(edges**2))), 1e-6)
        diffs = np.concatenate([np.diff(y_mono[s_lo:s_hi]), np.diff(y_mono[e_lo:e_hi])])
        slope_scale = (
            max(float(np.sqrt(np.mean(diffs**2))), 1e-6) if len(diffs) else 1e-6
        )

        def _macro_at_indices(indices: np.ndarray, offset: int) -> np.ndarray:
            """Evaluate linear-fit slope starting at ``indices + offset``."""
            starts = indices + offset
            # Vectorize via np.correlate over the contiguous bounding slice.
            raw_lo = int(np.min(starts))
            raw_hi = int(np.max(starts)) + w
            pad_lo = max(0, -raw_lo)
            pad_hi = max(0, raw_hi - n_tot)
            slice_lo = max(0, raw_lo)
            slice_hi = min(n_tot, raw_hi)
            if slice_hi <= slice_lo:
                return np.zeros(len(indices), dtype=np.float64)
            seg = y_mono[slice_lo:slice_hi]
            if pad_lo > 0 or pad_hi > 0:
                seg = np.pad(seg, (pad_lo, pad_hi), mode="edge")
            corr = np.correlate(seg, kernel, mode="valid")
            return corr[starts - raw_lo]

        if preserve_length:
            min_shift = max(-radius, -start_sample)
            max_shift = min(radius, n_tot - end_sample)
            if min_shift > max_shift:
                return start_sample, end_sample
            d = np.arange(min_shift, max_shift + 1, dtype=np.int64)
            s_idx = start_sample + d
            e_idx = end_sample + d
            s_val = y_mono[s_idx]
            e_val = y_mono[e_idx - 1]
            s_prev = y_mono[np.maximum(0, s_idx - 1)]
            e_next = y_mono[np.minimum(n_tot - 1, e_idx)]
            s_slope1 = y_mono[np.minimum(n_tot - 1, s_idx + 1)] - s_val
            e_slope1 = e_val - y_mono[np.maximum(0, e_idx - 2)]

            s_macro = _macro_at_indices(s_idx, 0)
            s_pre_macro = _macro_at_indices(s_idx, -w)
            e_macro = _macro_at_indices(e_idx, -w)
            e_post_macro = _macro_at_indices(e_idx, 0)

            all_macro = np.concatenate([s_macro, e_macro])
            macro_scale = max(
                float(np.sqrt(np.mean(all_macro**2))), slope_scale * 0.5, 1e-6
            )

            s_true_zc = (
                (s_prev * s_val <= 0.0) & (s_pre_macro * s_macro > 0.0)
            ).astype(np.float64)
            e_true_zc = (
                (e_val * e_next <= 0.0) & (e_macro * e_post_macro > 0.0)
            ).astype(np.float64)
            zero_score = 1.0 / (
                1.0 + 25.0 * ((s_val / amp_scale) ** 2 + (e_val / amp_scale) ** 2)
            )
            join_step = s_val - e_val
            val_err = (join_step - 0.5 * (s_slope1 + e_slope1)) / amp_scale
            slp1_err = (s_slope1 - e_slope1) / slope_scale
            slp_macro_err = (s_macro - e_macro) / macro_scale
            wrap_score = 1.0 / (
                1.0 + 16.0 * val_err**2 + slp1_err**2 + 3.0 * slp_macro_err**2
            )
            same_dir = np.where(
                (s_macro * e_macro > 0.0)
                & (np.abs(s_macro - e_macro) <= 0.65 * macro_scale),
                1.0,
                0.1,
            )
            tiebreak = 1.0 - 0.02 * (np.abs(d) / max(radius, 1))
            scores = (
                0.55 * wrap_score * same_dir
                + 0.35 * zero_score * (0.25 + 0.75 * wrap_score)
                + 0.10 * 0.5 * (s_true_zc + e_true_zc) * same_dir
            ) * tiebreak

            best_pos = int(np.argmax(scores))
            zero_hits = np.where(d == 0)[0]
            if len(zero_hits):
                base_pos = int(zero_hits[0])
                base_wrap = float(wrap_score[base_pos])
                valid_mask = (wrap_score >= base_wrap - 0.10) | (
                    (wrap_score >= 0.80) & (same_dir == 1.0)
                )
                if not bool(valid_mask[best_pos]):
                    valid_indices = np.where(valid_mask)[0]
                    if len(valid_indices):
                        best_pos = int(
                            valid_indices[int(np.argmax(scores[valid_indices]))]
                        )
                    else:
                        best_pos = base_pos
            best_d = int(d[best_pos])
            return start_sample + best_d, end_sample + best_d

        # Independent zero-crossing snap for both ends using macroscopic slopes.
        s_end_limit = min(end_sample - 2, start_sample + radius)
        s_candidates = np.arange(
            max(0, start_sample - radius),
            max(max(0, start_sample - radius), s_end_limit) + 1,
            dtype=np.int64,
        )
        s_val = y_mono[s_candidates]
        s_prev = y_mono[np.maximum(0, s_candidates - 1)]
        s_macro = _macro_at_indices(s_candidates, 0)
        s_pre_macro = _macro_at_indices(s_candidates, -w)
        s_true_zc = ((s_prev * s_val <= 0.0) & (s_pre_macro * s_macro > 0.0)).astype(
            np.float64
        )
        s_zero = 1.0 / (1.0 + 25.0 * (s_val / amp_scale) ** 2)
        s_tie = 1.0 - 0.05 * (np.abs(s_candidates - start_sample) / max(radius, 1))
        s_scores = (s_zero + 0.25 * s_true_zc) * s_tie
        best_s_pos = int(np.argmax(s_scores))
        best_s = int(s_candidates[best_s_pos])
        best_s_macro = float(s_macro[best_s_pos])

        e_start_limit = max(best_s + 2, end_sample - radius)
        e_max_limit = min(n_tot, end_sample + radius)
        if e_start_limit > e_max_limit:
            return best_s, end_sample
        e_candidates = np.arange(e_start_limit, e_max_limit + 1, dtype=np.int64)
        e_val = y_mono[e_candidates - 1]
        e_next = y_mono[np.minimum(n_tot - 1, e_candidates)]
        e_macro = _macro_at_indices(e_candidates, -w)
        e_post_macro = _macro_at_indices(e_candidates, 0)
        e_true_zc = ((e_val * e_next <= 0.0) & (e_macro * e_post_macro > 0.0)).astype(
            np.float64
        )
        macro_scale = max(
            float(np.sqrt(np.mean(np.concatenate([s_macro, e_macro]) ** 2))),
            slope_scale * 0.5,
            1e-6,
        )
        e_zero = 1.0 / (1.0 + 25.0 * (e_val / amp_scale) ** 2)
        same_dir_e = np.where(
            (e_macro * best_s_macro > 0.0)
            & (np.abs(e_macro - best_s_macro) <= 0.65 * macro_scale),
            1.0,
            0.0,
        )
        e_tie = 1.0 - 0.05 * (np.abs(e_candidates - end_sample) / max(radius, 1))
        e_scores = (e_zero + 0.25 * e_true_zc + 0.45 * same_dir_e) * e_tie
        best_e = int(e_candidates[int(np.argmax(e_scores))])
        return best_s, best_e

    @staticmethod
    def _overlap_phase_corr(
        y_mono: np.ndarray,
        s: int,
        e: int,
        ov: int,
        mode: str,
    ) -> float | None:
        """Compute phase correlation across a source-backed crossfade overlap."""
        n_tot = len(y_mono)
        if ov < 2:
            return None
        if mode == "pre" and s >= ov and e >= ov:
            a = y_mono[e - ov : e]
            b = y_mono[s - ov : s]
        elif mode == "post" and e + ov <= n_tot and s + ov <= n_tot:
            a = y_mono[e : e + ov]
            b = y_mono[s : s + ov]
        else:
            return None
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 1e-12 or nb <= 1e-12:
            return None
        return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))

    @staticmethod
    def _nudge_crossfade_anchor_seam(
        y: np.ndarray,
        start_sample: int,
        end_sample: int,
        seam_search_ms: float,
        sr: int,
        crossfade_ms: float,
        mode_preference: str = "auto",
    ) -> tuple[int, int, str, int]:
        """Rigidly shift bounds so a source-backed crossfade wraps at a zero crossing.

        For ``pre`` mode the rendered wrap boundary is ``y[start-1] -> y[start]``;
        for ``post`` mode it is ``y[end-1] -> y[end]``. Choosing a true zero
        crossing at that anchor guarantees click-free entry/exit while keeping
        adjacent-sample continuity across the repeat boundary.
        """
        n_tot = len(y)
        start_sample = max(0, min(start_sample, n_tot - 2))
        end_sample = max(start_sample + 2, min(end_sample, n_tot))
        mode, ov = SlicingStage._source_crossfade_plan(
            n_tot,
            start_sample,
            end_sample,
            sr,
            crossfade_ms,
            mode_preference=mode_preference,
        )
        radius = int(seam_search_ms * sr / 1000.0)
        if mode not in ("pre", "post") or ov < 2 or radius < 1:
            return start_sample, end_sample, mode, ov

        y_mono = (
            np.asarray(y.mean(axis=1), dtype=np.float64)
            if y.ndim > 1
            else np.asarray(y, dtype=np.float64)
        )
        if mode == "pre":
            min_shift = max(-radius, ov - start_sample)
            max_shift = min(radius, n_tot - end_sample)
        else:
            min_shift = max(-radius, -start_sample)
            max_shift = min(radius, n_tot - ov - end_sample)

        if min_shift > max_shift:
            return start_sample, end_sample, mode, ov

        d = np.arange(min_shift, max_shift + 1, dtype=np.int64)
        anchors = (start_sample + d) if mode == "pre" else (end_sample + d)
        kernel, w = SlicingStage._macro_slope_kernel(
            sr, max_len=end_sample - start_sample
        )

        raw_lo = int(np.min(anchors)) - w
        raw_hi = int(np.max(anchors)) + w
        pad_lo = max(0, -raw_lo)
        pad_hi = max(0, raw_hi - n_tot)
        s_lo = max(0, raw_lo)
        s_hi = min(n_tot, raw_hi)
        if s_hi <= s_lo:
            pre_macro = np.zeros(len(anchors), dtype=np.float64)
            post_macro = np.zeros(len(anchors), dtype=np.float64)
        else:
            seg = y_mono[s_lo:s_hi]
            if pad_lo > 0 or pad_hi > 0:
                seg = np.pad(seg, (pad_lo, pad_hi), mode="edge")
            corr_slope = np.correlate(seg, kernel, mode="valid")
            pre_macro = corr_slope[anchors - w - raw_lo]
            post_macro = corr_slope[anchors - raw_lo]

        a_val = y_mono[np.minimum(n_tot - 1, anchors)]
        a_prev = y_mono[np.maximum(0, anchors - 1)]
        amp_scale = max(float(np.sqrt(np.mean(a_val**2 + a_prev**2))), 1e-6)
        anchor_zero_score = 1.0 / (
            1.0 + 40.0 * ((a_val / amp_scale) ** 2 + (a_prev / amp_scale) ** 2) * 0.5
        )
        anchor_true_zc = (
            (a_prev * a_val <= 0.0) & (pre_macro * post_macro > 0.0)
        ).astype(np.float64)
        tiebreak = 1.0 - 0.03 * (np.abs(d) / max(radius, 1))
        pre_score = (0.70 * anchor_zero_score + 0.30 * anchor_true_zc) * tiebreak

        # Evaluate overlap phase correlation only across the top ~32 anchor candidates.
        top_k = min(32, len(d))
        top_indices = np.argpartition(pre_score, -top_k)[-top_k:]
        best_d = int(d[int(top_indices[0])])
        best_total = -1e9
        for pos in top_indices:
            shift = int(d[int(pos)])
            s_c = start_sample + shift
            e_c = end_sample + shift
            p_corr = SlicingStage._overlap_phase_corr(y_mono, s_c, e_c, ov, mode)
            phase_term = 0.0 if p_corr is None else p_corr
            total = float(pre_score[int(pos)]) + 0.25 * phase_term
            if total > best_total:
                best_total = total
                best_d = shift

        return start_sample + best_d, end_sample + best_d, mode, ov

    def resolve_auto_seam(
        self,
        y: np.ndarray,
        sr: int,
        start_sample: int,
        end_sample: int,
        seam_search_ms: float = 15.0,
    ) -> tuple[np.ndarray, int, int, str, int, dict[str, Any], dict[str, Any]]:
        """Option B Auto Waterfall: Natural 0 ms first, then source-backed crossfades.

        Strictly preserves original untouched sample count with zero resampling
        or time-stretching. Returns ``(audio, actual_start, actual_end, mode,
        overlap_samples, diagnostics, resolved_settings)``.
        """
        y_mono = (
            np.asarray(y.mean(axis=1), dtype=np.float64)
            if y.ndim > 1
            else np.asarray(y, dtype=np.float64)
        )
        req_start = start_sample
        req_end = end_sample

        def _rank_key(diag: dict[str, Any]) -> tuple[int, float]:
            n_reasons = len(diag.get("seam_rejection_reasons") or [])
            dip = min(0.0, float(diag.get("crossfade_rms_dip_db", 0.0)))
            score = (
                float(diag.get("rendered_seam_score", 0.0))
                - 0.1 * n_reasons
                + dip * 0.05
            )
            return (1 if diag.get("seam_clean") else 0, score)

        # Tier 1: Natural (0 ms crossfade, rigid same-polarity zero-crossing cut)
        s0, e0 = self._nudge_zero_crossing_seam(
            y, req_start, req_end, seam_search_ms, sr, preserve_length=True
        )
        audio0 = y[s0:e0].copy()
        diag0 = self.compute_seam_diagnostics(
            y=y,
            sr=sr,
            req_start=req_start,
            req_end=req_end,
            actual_start=s0,
            actual_end=e0,
            rendered_audio=audio0,
            crossfade_mode_used="none",
            crossfade_samples=0,
            seam_strategy_used="natural_zero_crossing",
        )
        settings0: dict[str, Any] = {
            "seam_strategy": "auto",
            "seam_strategy_used": "natural_zero_crossing",
            "loop_crossfade_ms": 0.0,
            "crossfade_curve": "smoothstep",
            "crossfade_mode": "auto",
            "seam_nudge_mode": "zero_crossing",
            "seam_search_ms": float(seam_search_ms),
        }
        if diag0["seam_clean"] and diag0["rendered_rms_delta_db"] >= -6.0:
            return audio0, s0, e0, "none", 0, diag0, settings0

        best = (audio0, s0, e0, "none", 0, diag0, settings0)
        best_rank = _rank_key(diag0)

        # Tier 2: Escalating source-backed crossfades preserving exact length
        for xf_ms in (5.0, 15.0, 30.0):
            s_x, e_x, mode_x, ov_x = self._nudge_crossfade_anchor_seam(
                y, req_start, req_end, seam_search_ms, sr, xf_ms, mode_preference="auto"
            )
            if mode_x == "internal" or mode_x == "none":
                continue
            p_corr = (
                self._overlap_phase_corr(y_mono, s_x, e_x, ov_x, mode_x)
                if mode_x in ("pre", "post")
                else None
            )
            curve = (
                "smoothstep" if (p_corr is None or p_corr >= 0.25) else "equal_power"
            )
            audio_x, actual_ov = self._apply_source_backed_crossfade(
                y, s_x, e_x, sr, xf_ms, mode_preference=mode_x, curve=curve
            )
            strat = f"auto_crossfade_{int(xf_ms)}ms"
            diag_x = self.compute_seam_diagnostics(
                y=y,
                sr=sr,
                req_start=req_start,
                req_end=req_end,
                actual_start=s_x,
                actual_end=e_x,
                rendered_audio=audio_x,
                crossfade_mode_used=mode_x,
                crossfade_samples=actual_ov,
                seam_strategy_used=strat,
            )
            settings_x: dict[str, Any] = {
                "seam_strategy": "auto",
                "seam_strategy_used": strat,
                "loop_crossfade_ms": float(xf_ms),
                "crossfade_curve": curve,
                "crossfade_mode": mode_x,
                "seam_nudge_mode": "zero_crossing",
                "seam_search_ms": float(seam_search_ms),
            }
            if diag_x["seam_clean"]:
                return audio_x, s_x, e_x, mode_x, actual_ov, diag_x, settings_x
            rk = _rank_key(diag_x)
            if rk > best_rank:
                best_rank = rk
                best = (audio_x, s_x, e_x, mode_x, actual_ov, diag_x, settings_x)

        # Tier 3: Honest failure — return least-bad candidate flagged unclean.
        b_audio, b_s, b_e, b_mode, b_ov, b_diag, b_settings = best
        b_diag = {
            **b_diag,
            "seam_clean": False,
            "seam_strategy_used": "unclean_fallback",
        }
        b_settings = {**b_settings, "seam_strategy_used": "unclean_fallback"}
        return b_audio, b_s, b_e, b_mode, b_ov, b_diag, b_settings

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
            if nudge_mode in ("zero_crossing", "zero_crossing_free"):
                start_sample, end_sample = self._nudge_zero_crossing_seam(
                    y,
                    start_sample,
                    end_sample,
                    seam_search_ms,
                    sr,
                    preserve_length=(nudge_mode == "zero_crossing"),
                )
            else:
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
        seam_strategy = str(params.get("seam_strategy", "manual"))
        if seam_strategy not in VALID_SEAM_STRATEGIES:
            raise ValueError(f"Unknown seam strategy '{seam_strategy}'")
        if seam_strategy == "auto":
            seam_search_ms = float(params.get("seam_search_ms", 15.0))
            slice_audio, actual_s, actual_e, _, _, _, _ = self.resolve_auto_seam(
                y, sr, start_sample, end_sample, seam_search_ms=seam_search_ms
            )
            tail_end_sample = actual_e
            if tail_end_time is not None:
                tail_end_sample = min(max(int(tail_end_time * sr), actual_e), len(y))
            loop_frames = len(slice_audio)
            if tail_end_sample > actual_e:
                slice_audio = np.concatenate([slice_audio, y[actual_e:tail_end_sample]])
            return slice_audio, actual_s, actual_e, tail_end_sample, loop_frames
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
        crossfade_ms = float(params.get("loop_crossfade_ms", 10.0))
        apply_fades = bool(params.get("apply_fades", True))
        # For loops, first nudge bounds to the cleanest local wraparound
        # seam — good boundary placement beats any crossfade.
        if nudge_mode != "off" and seam_search_ms > 0:
            if (
                apply_fades
                and crossfade_ms > 0.0
                and nudge_mode == "zero_crossing"
                and preserve_length
                and mode_preference != "internal"
            ):
                start_sample, end_sample, _, _ = self._nudge_crossfade_anchor_seam(
                    y,
                    start_sample,
                    end_sample,
                    seam_search_ms,
                    sr,
                    crossfade_ms,
                    mode_preference=mode_preference,
                )
            elif nudge_mode in ("zero_crossing", "zero_crossing_free"):
                start_sample, end_sample = self._nudge_zero_crossing_seam(
                    y,
                    start_sample,
                    end_sample,
                    seam_search_ms,
                    sr,
                    preserve_length=(nudge_mode == "zero_crossing"),
                )
            else:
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
        target_duration = settings.get("target_duration")
        is_tiled = (
            isinstance(target_duration, (int, float))
            and np.isfinite(target_duration)
            and target_duration > 0
        )
        if not is_tiled and settings.get("seam_strategy") == "auto":
            (
                audio,
                start,
                end,
                crossfade_mode_used,
                crossfade_samples,
                seam_diagnostics,
                resolved_settings,
            ) = self.resolve_auto_seam(
                y,
                sr,
                req_start,
                req_end,
                seam_search_ms=float(settings.get("seam_search_ms", 15.0)),
            )
            frames = len(audio)
            settings = {**settings, **resolved_settings}
        else:
            audio, start, end, _, frames = self.render_loop_audio(
                y, sr, req_start, req_end, settings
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
                    crossfade_mode_used = (
                        "internal" if crossfade_samples >= 2 else "none"
                    )
                elif settings.get("preserve_loop_length", True):
                    crossfade_mode_used, crossfade_samples = (
                        self._source_crossfade_plan(
                            len(y),
                            start,
                            end,
                            sr,
                            settings.get("loop_crossfade_ms", 10.0),
                            mode_preference=mode_preference,
                        )
                    )
                    if crossfade_mode_used == "centered":
                        raw_ov = min(
                            max(
                                int(
                                    settings.get("loop_crossfade_ms", 10.0)
                                    * sr
                                    / 1000.0
                                ),
                                0,
                            ),
                            (end - start) // 2,
                        )
                        pre_ov, post_ov = self._centered_overlap_split(
                            len(y), start, end, raw_ov
                        )
                else:
                    crossfade_samples = max(0, end - start - frames)
                    crossfade_mode_used = (
                        "internal" if crossfade_samples >= 2 else "none"
                    )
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
                seam_strategy_used=str(settings.get("seam_strategy_used", "manual")),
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
