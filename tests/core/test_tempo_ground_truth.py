"""Ground-truth synthetic tempo estimation and tempo-change splitting tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.core.loop_evaluator import LoopEvaluator
from src.core.passage_chunker import (
    ChunkingConfig,
    detect_passages,
    detect_tempo_change_splits,
)

SR = 44100


def _synth_note(
    freq: float, dur: float, sr: int = SR, decay: float = 8.0
) -> np.ndarray:
    n = max(1, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / sr
    wave = (
        sum(
            ((-1) ** (k + 1)) * np.sin(2.0 * np.pi * freq * k * t) / k
            for k in range(1, 7)
        )
        * 0.45
    )
    env = np.exp(-t * decay) * np.minimum(1.0, t / 0.003)
    return (wave * env).astype(np.float32)


def _make_pattern(
    bpm: float, dur_s: float, kind: str, swing: float = 0.0
) -> np.ndarray:
    n = int(round(dur_s * SR))
    y = np.zeros(n, dtype=np.float32)
    step_s = 60.0 / bpm / 4.0
    if kind == "acid16":
        notes = [
            55,
            55,
            110,
            55,
            73.4,
            55,
            82.4,
            55,
            55,
            110,
            65.4,
            55,
            82.4,
            73.4,
            65.4,
            55,
        ]
        acc = [
            1.0,
            0.4,
            0.9,
            0.5,
            0.8,
            0.4,
            0.9,
            0.4,
            1.0,
            0.7,
            0.8,
            0.4,
            0.9,
            0.6,
            0.8,
            0.5,
        ]
    elif kind == "dotted8_3step":
        notes = [110, 0, 0, 130.8, 0, 0, 146.8, 0, 0, 164.8, 0, 0, 146.8, 0, 130.8, 0]
        acc = [1.0 if f else 0.0 for f in notes]
    elif kind == "syncopated_bass":
        notes = [65.4, 0, 0, 65.4, 0, 0, 98.0, 0, 65.4, 0, 87.3, 0, 0, 73.4, 0, 98.0]
        acc = [1.0 if f else 0.0 for f in notes]
    elif kind == "sparse_halftime":
        notes = [82.4, 0, 0, 0, 0, 0, 0, 0, 110.0, 0, 0, 0, 0, 0, 98.0, 0]
        acc = [1.0 if f else 0.0 for f in notes]
    elif kind == "arp_2bar":
        notes = [
            110,
            130.8,
            164.8,
            220,
            164.8,
            130.8,
            110,
            164.8,
            98,
            123.5,
            146.8,
            196,
            146.8,
            123.5,
            98,
            146.8,
            87.3,
            110,
            130.8,
            174.6,
            130.8,
            110,
            87.3,
            130.8,
            98,
            123.5,
            146.8,
            196,
            220,
            196,
            146.8,
            123.5,
        ]
        acc = [1.0 if i % 4 == 0 else 0.55 for i in range(32)]
    else:
        raise ValueError(f"Unknown pattern kind: {kind}")

    length = len(notes)
    step = 0
    while True:
        t0 = step * step_s + (swing * step_s if step % 2 == 1 else 0.0)
        if t0 >= dur_s:
            break
        freq = notes[step % length]
        if freq > 0:
            decay = 4.0 if kind == "sparse_halftime" else 10.0
            note = _synth_note(freq, step_s * 1.4, decay=decay) * acc[step % length]
            i0 = int(round(t0 * SR))
            i1 = min(n, i0 + len(note))
            y[i0:i1] += note[: i1 - i0]
        step += 1
    pk = float(np.max(np.abs(y)))
    return (y / pk * 0.8).astype(np.float32) if pk > 0 else y


def _make_drift(bpm0: float, bpm1: float, dur_s: float) -> np.ndarray:
    n = int(round(dur_s * SR))
    y = np.zeros(n, dtype=np.float32)
    t = 0.0
    idx = 0
    while t < dur_s:
        bpm = bpm0 + (bpm1 - bpm0) * (t / dur_s)
        note = _synth_note(110.0 if idx % 4 == 0 else 165.0, 0.12)
        i0 = int(round(t * SR))
        i1 = min(n, i0 + len(note))
        y[i0:i1] += note[: i1 - i0]
        t += 60.0 / bpm / 2.0
        idx += 1
    return (y / max(float(np.max(np.abs(y))), 1e-6) * 0.8).astype(np.float32)


def _make_random_unmetered(dur_s: float) -> np.ndarray:
    rng = np.random.default_rng(42)
    n = int(round(dur_s * SR))
    y = np.zeros(n, dtype=np.float32)
    t = 0.05
    while t < dur_s:
        note = _synth_note(float(rng.choice([82.4, 110.0, 146.8, 196.0])), 0.18)
        i0 = int(round(t * SR))
        i1 = min(n, i0 + len(note))
        y[i0:i1] += note[: i1 - i0]
        t += float(rng.uniform(0.11, 0.67))
    return (y / max(float(np.max(np.abs(y))), 1e-6) * 0.8).astype(np.float32)


GROUND_TRUTH_CASES = [
    ("acid16", 84.0, 0.0),
    ("syncopated_bass", 92.0, 0.0),
    ("dotted8_3step", 105.0, 0.0),
    ("arp_2bar", 116.0, 0.0),
    ("acid16", 124.0, 0.22),
    ("dotted8_3step", 132.0, 0.0),
    ("sparse_halftime", 138.0, 0.0),
    ("syncopated_bass", 148.0, 0.0),
    ("arp_2bar", 156.0, 0.0),
    ("acid16", 165.0, 0.0),
    ("dotted8_3step", 174.0, 0.0),
    ("acid16", 182.0, 0.0),
    ("syncopated_bass", 185.0, 0.0),
]


def test_ground_truth_synth_patterns_have_zero_non_octave_misses() -> None:
    exact_high = 0
    total_high = 0
    for kind, gt_bpm, swing in GROUND_TRUTH_CASES:
        y = _make_pattern(gt_bpm, 16.0, kind, swing=swing)
        info = LoopEvaluator._detect_bpm_info(y, SR)
        est = float(info["bpm"])
        is_exact = abs(est - gt_bpm) <= 1.0
        is_octave = abs(est - gt_bpm * 2.0) <= 1.5 or abs(est - gt_bpm * 0.5) <= 1.5
        assert is_exact or is_octave, f"{kind} @ {gt_bpm}: got {est}"
        assert info["confidence"] >= 0.45, f"{kind} @ {gt_bpm}: low conf {info}"
        assert info["grid_drift_ms"] is not None
        assert info["grid_drift_ms"] < 6.0, f"{kind} @ {gt_bpm}: high drift {info}"
        if gt_bpm >= 105.0:
            total_high += 1
            if is_exact:
                exact_high += 1
    assert exact_high == total_high


@pytest.mark.parametrize("kind", ["drift", "random"])
def test_drifting_and_unmetered_audio_flag_low_confidence(kind: str) -> None:
    y = (
        _make_drift(115.0, 145.0, 20.0)
        if kind == "drift"
        else _make_random_unmetered(20.0)
    )
    info = LoopEvaluator._detect_bpm_info(y, SR)
    assert info["confidence"] < 0.45
    assert info["grid_lock"] < 0.35


def test_detect_passages_splits_three_tempo_continuous_recording(
    tmp_path: Path,
) -> None:
    y = np.concatenate(
        [
            _make_pattern(124.0, 16.0, "acid16"),
            _make_pattern(158.0, 16.0, "syncopated_bass"),
            _make_pattern(182.0, 16.0, "acid16"),
        ]
    )
    wav = tmp_path / "three_tempos.wav"
    sf.write(str(wav), y, SR, subtype="PCM_16")

    res = detect_passages(str(wav), ChunkingConfig(split_on_tempo_changes=True))
    assert not res.single_continuous
    assert len(res.passages) == 3
    assert res.tempo_splits_count == 2
    assert res.passages[0].active_end == pytest.approx(16.0, abs=2.5)
    assert res.passages[1].active_end == pytest.approx(32.0, abs=2.5)
    assert res.passages[0].split_reason == "silence"
    assert res.passages[1].split_reason == "tempo_change"
    assert res.passages[2].split_reason == "tempo_change"
    # Interior tempo boundaries must not leak across neighbors via padding.
    assert res.passages[0].padded_end == res.passages[0].active_end
    assert res.passages[1].padded_start == res.passages[1].active_start

    for passage, expected in zip(res.passages, (124.0, 158.0, 182.0)):
        seg = y[
            int(round(passage.active_start * SR)) : int(round(passage.active_end * SR))
        ]
        info = LoopEvaluator._detect_bpm_info(seg, SR)
        assert info["bpm"] == pytest.approx(expected, abs=1.0)


def test_detect_passages_splits_two_tempos_and_honors_disable_flag(
    tmp_path: Path,
) -> None:
    y = np.concatenate(
        [
            _make_pattern(140.0, 14.0, "acid16"),
            _make_pattern(96.0, 16.0, "syncopated_bass"),
        ]
    )
    wav = tmp_path / "two_tempos.wav"
    sf.write(str(wav), y, SR, subtype="PCM_16")

    res_on = detect_passages(str(wav), ChunkingConfig(split_on_tempo_changes=True))
    assert len(res_on.passages) == 2
    assert res_on.tempo_splits_count == 1
    assert res_on.passages[0].active_end == pytest.approx(14.0, abs=2.5)

    res_off = detect_passages(str(wav), ChunkingConfig(split_on_tempo_changes=False))
    assert len(res_off.passages) == 1
    assert res_off.tempo_splits_count == 0
    assert res_off.single_continuous


def test_same_tempo_pattern_change_and_drift_do_not_split() -> None:
    same_tempo = np.concatenate(
        [
            _make_pattern(132.0, 14.0, "acid16"),
            _make_pattern(132.0, 14.0, "dotted8_3step"),
        ]
    )
    assert detect_tempo_change_splits(same_tempo, SR) == []

    drifting = _make_drift(115.0, 145.0, 20.0)
    assert detect_tempo_change_splits(drifting, SR) == []
