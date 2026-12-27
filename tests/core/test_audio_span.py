"""Tests for frame-accurate virtual audio spans, WAV streaming, and audition parity."""

import io
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from sqlmodel import Session

from src.core.audio_span import (
    analyze_passage_span,
    parse_byte_range,
    read_audio_span,
    render_span_wav_bytes,
    resolve_recording_span,
)
from src.core.passage_chunker import DetectedPassage
from src.core.stages.slicing_stage import SlicingStage
from src.database.models import ProjectModel, RecordingModel
from src.ui import loop_audition


def _make_stereo_source(path: Path, sr: int = 44100, duration: float = 6.0) -> Path:
    t = np.arange(int(sr * duration), dtype=np.float32) / sr
    left = 0.35 * np.sin(2.0 * np.pi * 220.0 * t)
    right = 0.35 * np.sin(2.0 * np.pi * 330.0 * t)
    audio = np.stack([left, right], axis=1)
    sf.write(path, audio, sr, subtype="PCM_24")
    return path


def test_read_audio_span_and_wav_bytes_roundtrip(tmp_path: Path) -> None:
    """Span reader and WAV byte renderer match exact frames from the parent WAV."""
    src = _make_stereo_source(tmp_path / "stereo.wav")
    full, sr = sf.read(src, dtype="float32")
    full_mono = full.mean(axis=1)

    span_mono, span_sr = read_audio_span(
        str(src), start_sec=1.5, end_sec=3.5, target_sr=sr, mono=True
    )
    assert span_sr == sr
    expected = full_mono[round(1.5 * sr) : round(3.5 * sr)]
    assert np.allclose(span_mono, expected, atol=1e-6)

    wav_bytes = render_span_wav_bytes(str(src), start_sec=1.5, end_sec=3.5)
    decoded, dec_sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    assert dec_sr == sr
    assert decoded.shape == (round(2.0 * sr), 2)
    assert np.allclose(decoded, full[round(1.5 * sr) : round(3.5 * sr)], atol=1e-6)


def test_parse_byte_range() -> None:
    assert parse_byte_range(None, 100) is None
    assert parse_byte_range("bytes=0-9", 100) == (0, 9)
    assert parse_byte_range("bytes=50-", 100) == (50, 99)
    assert parse_byte_range("bytes=-10", 100) == (90, 99)
    assert parse_byte_range("bytes=100-120", 100) is None
    assert parse_byte_range("bytes=20-10", 100) is None


def test_analyze_passage_span_writes_zero_files(tmp_path: Path) -> None:
    """Virtual passage span analysis inspects audio in memory without writing WAVs."""
    src = _make_stereo_source(tmp_path / "source.wav", duration=5.0)
    before = set(tmp_path.iterdir())
    passage = DetectedPassage(
        index=1,
        active_start=1.0,
        active_end=4.0,
        padded_start=0.75,
        padded_end=4.25,
        duration=3.5,
        rms_db=-12.0,
        peak_db=-6.0,
    )
    info = analyze_passage_span(str(src), passage)
    assert set(tmp_path.iterdir()) == before
    assert info["file_size_bytes"] == 0
    assert info["channels"] == 2
    assert info["sample_rate"] == 44100
    assert abs(info["duration"] - 3.5) < 1e-3
    assert isinstance(info["needs_bpm_review"], bool)


def test_render_loop_file_virtual_span_matches_materialized_wav(
    tmp_path: Path,
) -> None:
    """Virtual span loop rendering matches rendering from a materialized passage WAV."""
    src = _make_stereo_source(tmp_path / "full.wav", sr=44100, duration=6.0)
    full, sr = sf.read(src, dtype="float32")
    mat_path = tmp_path / "passage.wav"
    sf.write(
        mat_path,
        full[round(1.5 * sr) : round(4.5 * sr)],
        sr,
        subtype="PCM_24",
    )

    stage = SlicingStage()
    params = {
        "loop_crossfade_ms": 10.0,
        "crossfade_curve": "smoothstep",
        "seam_nudge_mode": "rigid",
        "seam_search_ms": 10.0,
    }
    out_mat = tmp_path / "out_mat.wav"
    out_virt = tmp_path / "out_virt.wav"
    stage.render_loop_file(str(mat_path), str(out_mat), 0.5, 2.0, params)
    stage.render_loop_file(
        str(src),
        str(out_virt),
        0.5,
        2.0,
        params,
        span_offset_sec=1.5,
        span_end_sec=4.5,
    )

    a_mat, sr_mat = sf.read(out_mat, dtype="float32")
    a_virt, sr_virt = sf.read(out_virt, dtype="float32")
    assert sr_mat == sr_virt
    assert a_mat.shape == a_virt.shape
    assert np.allclose(a_mat, a_virt, atol=1e-5)


def test_virtual_passage_audition_and_seam_comparison(
    session: Session, tmp_path: Path, monkeypatch: Any
) -> None:
    """Virtual passages resolve cleanly through loop_audition and seam_comparison_data."""
    monkeypatch.setattr(loop_audition, "AUDITION_ROOT", tmp_path / "auditions")
    src = _make_stereo_source(tmp_path / "parent.wav", sr=44100, duration=6.0)

    project = ProjectModel(name="SpanAud", project_type="sample_pack")
    session.add(project)
    session.flush()
    parent = RecordingModel(
        project_id=project.id,
        name="Parent",
        file_path=str(src),
        recording_role="upload",
    )
    session.add(parent)
    session.flush()
    passage = RecordingModel(
        project_id=project.id,
        parent_recording_id=parent.id,
        chunk_index=1,
        source_start_time=1.25,
        source_end_time=4.75,
        padded_start_time=1.0,
        padded_end_time=5.0,
        recording_role="passage_chunk",
        is_materialized=False,
        file_path="",
        name="Virtual Passage 01",
    )
    session.add(passage)
    session.commit()

    span = resolve_recording_span(session, passage)
    assert span.is_virtual is True
    assert span.source_path == str(src)
    assert span.start_sec == 1.0
    assert span.end_sec == 5.0

    manifest = loop_audition.render_audition(
        span.source_path,
        project.id,
        passage.id,
        0.5,
        2.0,
        {"loop_crossfade_ms": 10.0, "crossfade_curve": "smoothstep"},
        span_offset_sec=span.start_sec,
        span_end_sec=span.end_sec,
    )
    seam = loop_audition.seam_comparison_data(
        passage, manifest["token"], half_ms=10.0, source_path=span.source_path
    )
    assert seam["sample_rate"] == 44100
    assert seam["rendered_head"]["mode"] == "samples"
    assert seam["raw_head"]["mode"] == "samples"
