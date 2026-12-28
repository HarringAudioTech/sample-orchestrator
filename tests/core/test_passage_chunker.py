"""Unit tests for the streaming noise-floor-aware silence passage chunker."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.core.passage_chunker import (
    ChunkingConfig,
    detect_passages,
    write_passage_wav,
)


def _tone(
    duration_s: float, sr: int, freq: float = 220.0, amp: float = 0.3
) -> np.ndarray:
    t = np.arange(int(round(duration_s * sr))) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _noise(duration_s: float, sr: int, db: float = -60.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    amp = 10.0 ** (db / 20.0)
    return (rng.normal(0.0, amp, int(round(duration_s * sr)))).astype(np.float32)


def test_detect_passages_splits_non_zero_noise_floor_and_bridges_short_rest(
    tmp_path: Path,
) -> None:
    """Analog -60 dBFS noise splits cleanly on 2.5 s gaps while bridging 0.5 s rests."""
    sr = 22050
    # Layout:
    # 0.0 - 2.0s: noise (-60 dBFS)
    # 2.0 - 5.0s: passage 1 (3.0s)
    # 5.0 - 7.5s: noise (2.5s gap -> MUST split)
    # 7.5 - 9.5s: passage 2a (2.0s)
    # 9.5 - 10.0s: short rest (0.5s -> MUST bridge into passage 2)
    # 10.0 - 12.0s: passage 2b (2.0s)
    # 12.0 - 14.5s: noise (2.5s gap -> MUST split)
    # 14.5 - 15.2s: short blip (0.7s < 1.5s min_chunk_seconds -> MUST drop)
    # 15.2 - 17.7s: noise (2.5s gap)
    # 17.7 - 20.7s: passage 3 (3.0s)
    # 20.7 - 22.0s: noise
    segments = [
        _noise(2.0, sr, -60.0, seed=1),
        _tone(3.0, sr, 220.0, 0.25),
        _noise(2.5, sr, -60.0, seed=2),
        _tone(2.0, sr, 330.0, 0.25),
        _noise(0.5, sr, -60.0, seed=3),
        _tone(2.0, sr, 330.0, 0.25),
        _noise(2.5, sr, -60.0, seed=4),
        _tone(0.7, sr, 440.0, 0.25),
        _noise(2.5, sr, -60.0, seed=5),
        _tone(3.0, sr, 180.0, 0.25),
        _noise(1.3, sr, -60.0, seed=6),
    ]
    wav = tmp_path / "noisy_session.wav"
    sf.write(wav, np.concatenate(segments), sr, subtype="PCM_24")

    cfg = ChunkingConfig(
        min_silence_seconds=2.0, min_chunk_seconds=1.5, pad_seconds=0.25
    )
    result = detect_passages(str(wav), cfg)

    assert not result.silent
    assert not result.single_continuous
    assert len(result.passages) == 3
    assert result.noise_floor_db == pytest.approx(-60.0, abs=3.0)

    p1, p2, p3 = result.passages
    assert p1.active_start == pytest.approx(2.0, abs=0.15)
    assert p1.active_end == pytest.approx(5.0, abs=0.15)
    assert p2.active_start == pytest.approx(7.5, abs=0.15)
    assert p2.active_end == pytest.approx(12.0, abs=0.15)
    assert p3.active_start == pytest.approx(17.7, abs=0.15)
    assert p3.active_end == pytest.approx(20.7, abs=0.15)

    # Padded bounds stay strictly non-overlapping and include padding.
    assert p1.padded_start < p1.active_start
    assert p1.padded_end > p1.active_end
    assert p1.padded_end <= p2.padded_start
    assert p2.padded_end <= p3.padded_start

    # Timeline envelope & silence gap complement are populated.
    assert 1 <= len(result.timeline_peaks) <= 1200
    assert len(result.timeline_rms_db) == len(result.timeline_peaks)
    assert len(result.silence_gaps) == 4  # leading + 2 interior + trailing
    total_gap = sum(e - s for s, e in result.silence_gaps)
    total_pass = sum(p.active_end - p.active_start for p in result.passages)
    assert total_gap + total_pass == pytest.approx(result.duration, abs=0.2)


def test_detect_passages_continuous_and_silent_edge_cases(tmp_path: Path) -> None:
    """Continuous tone sets single_continuous=True; pure silence sets silent=True."""
    sr = 22050
    continuous = tmp_path / "continuous.wav"
    sf.write(continuous, _tone(5.0, sr, 220.0, 0.3), sr)
    res_cont = detect_passages(str(continuous))
    assert not res_cont.silent
    assert res_cont.single_continuous
    assert len(res_cont.passages) == 1

    silent = tmp_path / "silent.wav"
    sf.write(silent, np.zeros(sr * 3, dtype=np.float32), sr)
    res_sil = detect_passages(str(silent))
    assert res_sil.silent
    assert not res_sil.single_continuous
    assert res_sil.passages == []


def test_write_passage_wav_preserves_format_and_snaps_bpm(tmp_path: Path) -> None:
    """Chunk WAV keeps original sample rate, channels, subtype, and integer BPM."""
    sr = 44100
    dur = 8.0
    t = np.arange(int(sr * dur)) / sr
    # 120 BPM click train (0.5 s period) in stereo
    mono = np.zeros_like(t, dtype=np.float32)
    click_len = 110
    burst = (0.8 * np.sin(2 * np.pi * 1000.0 * np.arange(click_len) / sr)).astype(
        np.float32
    )
    for beat in range(int(dur * 2)):
        idx = int(beat * 0.5 * sr)
        mono[idx : idx + len(burst)] = burst
    stereo = np.column_stack([mono, mono * 0.8])
    src = tmp_path / "stereo_120.wav"
    sf.write(src, stereo, sr, subtype="PCM_24")

    res = detect_passages(str(src), ChunkingConfig(min_chunk_seconds=1.0))
    assert len(res.passages) == 1
    dest = tmp_path / "out" / "chunk_001.wav"
    info = write_passage_wav(str(src), res.passages[0], dest)

    assert dest.is_file()
    out_info = sf.info(dest)
    assert out_info.samplerate == sr
    assert out_info.channels == 2
    assert out_info.subtype == "PCM_24"
    assert info["detected_bpm"] == 120.0


def test_chunking_config_validation() -> None:
    """Out-of-range ChunkingConfig fields raise ValueError."""
    with pytest.raises(ValueError, match="min_silence_seconds"):
        ChunkingConfig(min_silence_seconds=0.05)
    with pytest.raises(ValueError, match="min_chunk_seconds"):
        ChunkingConfig(min_chunk_seconds=0.1)
    with pytest.raises(ValueError, match="pad_seconds"):
        ChunkingConfig(pad_seconds=-1.0)
    with pytest.raises(ValueError, match="fixed_threshold_db"):
        ChunkingConfig(fixed_threshold_db=0.0)
    with pytest.raises(ValueError, match="noise_margin_exit_db"):
        ChunkingConfig(noise_margin_enter_db=12.0, noise_margin_exit_db=8.0)
    with pytest.raises(ValueError, match="min_tempo_segment_seconds"):
        ChunkingConfig(min_tempo_segment_seconds=1.0)
    with pytest.raises(ValueError, match="tempo_change_threshold_pct"):
        ChunkingConfig(tempo_change_threshold_pct=0.5)


def test_execute_chunking_job_preserves_distinct_per_chunk_bpms(
    tmp_path: Path, session
) -> None:
    """Chunking never overwrites a passage's BPM from its siblings (no session consensus)."""
    import json

    from src.core.chunking_jobs import execute_chunking_job
    from src.database.models import ProcessingJobModel, ProjectModel, RecordingModel

    sr = 22050

    def clicks(bpm: float, dur: float) -> np.ndarray:
        y = np.zeros(int(round(dur * sr)), dtype=np.float32)
        t = np.arange(int(0.015 * sr), dtype=np.float32) / sr
        burst = (np.sin(2.0 * np.pi * 880.0 * t) * np.exp(-t * 180.0)).astype(
            np.float32
        )
        pos = 0.0
        while pos < dur - 0.05:
            i0 = int(round(pos * sr))
            i1 = min(len(y), i0 + len(burst))
            y[i0:i1] += burst[: i1 - i0]
            pos += 60.0 / bpm
        return y

    gap = np.zeros(int(3.0 * sr), dtype=np.float32)
    audio = np.concatenate(
        [
            clicks(120.0, 8.0),
            gap,
            clicks(120.0, 8.0),
            gap,
            clicks(120.0, 8.0),
            gap,
            clicks(148.0, 8.0),
        ]
    )
    src = tmp_path / "multi_bpm.wav"
    sf.write(str(src), audio, sr, subtype="PCM_16")

    project = ProjectModel(name="IndependentBpmTest", project_type="sample_pack")
    session.add(project)
    session.flush()
    parent = RecordingModel(project_id=project.id, name="MultiBPM", file_path=str(src))
    session.add(parent)
    session.flush()
    job = ProcessingJobModel(
        project_id=project.id,
        recording_id=parent.id,
        job_type="silence_chunking",
        status="queued",
        params_json=json.dumps(
            {"min_silence_seconds": 1.5, "split_on_tempo_changes": False}
        ),
    )
    session.add(job)
    session.commit()

    execute_chunking_job(job.id, session.get_bind())
    session.expire_all()
    chunks = list(
        session.query(RecordingModel)
        .filter(RecordingModel.parent_recording_id == parent.id)
        .order_by(RecordingModel.chunk_index)
        .all()
    )
    assert len(chunks) == 4
    bpms = [c.meta_data["detected_bpm"] for c in chunks]
    assert bpms[:3] == [120.0, 120.0, 120.0]
    assert bpms[3] == 148.0
    assert all("bpm_reconciled_from" not in c.meta_data for c in chunks)
    assert all("bpm_grid_lock" in c.meta_data for c in chunks)
