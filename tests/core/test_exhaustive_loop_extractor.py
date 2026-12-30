"""Unit and integration tests for exhaustive Pass-1/Pass-2 extraction and Heuristic v2."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from sqlmodel import Session, select

from src.core.exhaustive_loop_extractor import (
    ExtractionConfig,
    extract_and_persist_passage,
    extract_and_persist_upload,
    extract_loops_from_audio,
)
from src.core.preservation_service import (
    PreservationConflictError,
    analyze_passage_reextract_impact,
)
from src.database.models import (
    LoopCandidateModel,
    ProjectModel,
    RecordingModel,
)

SR = 22050


def _make_groove(bars: int = 4, bpm: float = 120.0, sr: int = SR) -> np.ndarray:
    """Build a rhythmic 4/4 synth+kick groove with distinct pitch/energy motion."""
    beat_sec = 60.0 / bpm
    bar_freqs = [110.0, 146.83, 130.81, 164.81]
    chunks: list[np.ndarray] = []
    for _ in range(bars):
        for b in range(4):
            n = int(round(beat_sec * sr))
            t = np.arange(n, dtype=np.float32) / sr
            freq = bar_freqs[b]
            env = np.exp(-5.0 * t)
            kick = 0.4 * np.sin(2.0 * np.pi * (55.0 + 90.0 * np.exp(-25.0 * t)) * t)
            synth = 0.35 * np.sin(2.0 * np.pi * freq * t) * env
            hat = (
                0.08 * np.sin(2.0 * np.pi * 6200.0 * t) * np.exp(-40.0 * t)
                if b % 2 == 1
                else 0.0
            )
            chunks.append((kick * np.exp(-10.0 * t) + synth + hat).astype(np.float32))
    return np.concatenate(chunks)


def _make_static_drone(
    duration: float = 8.0, freq: float = 220.0, sr: int = SR
) -> np.ndarray:
    t = np.arange(int(round(duration * sr)), dtype=np.float32) / sr
    return (0.4 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_heuristic_v2_ranks_musical_groove_above_static_drone() -> None:
    """Static pure tones are flagged as drones and scored far below rhythmic grooves."""
    groove = _make_groove(bars=4, bpm=120.0)
    drone = _make_static_drone(duration=8.0, freq=220.0)
    cfg = ExtractionConfig(
        bar_counts=(1, 2),
        min_score=0.1,
        run_pass2_fragments=False,
        bpm_override=120.0,
        silence_top_db=None,
    )

    g_res = extract_loops_from_audio(groove, SR, cfg)
    d_res = extract_loops_from_audio(drone, SR, cfg)

    assert g_res.pass1_count > 0
    assert d_res.pass1_count > 0
    assert d_res.drone_count == d_res.pass1_count
    assert all(c.is_static_drone for c in d_res.candidates)
    best_groove = max(c.overall_score for c in g_res.candidates)
    best_drone = max(c.overall_score for c in d_res.candidates)
    assert best_groove > best_drone + 0.25


def test_exhaustive_pass1_preserves_beat_rotations_without_cap() -> None:
    """Micro-jitter collapse preserves all distinct beat-rotated 1-bar takes."""
    groove = _make_groove(bars=4, bpm=120.0)
    cfg = ExtractionConfig(
        bar_counts=(1,),
        min_score=0.1,
        run_pass2_fragments=False,
        bpm_override=120.0,
        silence_top_db=None,
        micro_jitter_ms=75.0,
        reject_unclean_seams=False,
    )
    res = extract_loops_from_audio(groove, SR, cfg)
    # 4 bars @ 120 BPM = 16 beats; 1-bar = 4 beats => 13 distinct beat-aligned starts (0..12)
    assert res.pass1_count >= 10
    beat_positions = sorted({round(c.start_time * 2.0) for c in res.candidates})
    # Distinct beat rotations (+0, +1, +2, +3 beats mod 4) are all retained
    assert {p % 4 for p in beat_positions} == {0, 1, 2, 3}


def test_pass2_fractional_repeats_enter_unified_pool() -> None:
    """Uncovered 3-beat motif material yields Pass-2 fractional-repeat candidates."""
    beat_sec = 0.5
    freqs = [261.63, 329.63, 392.0]
    motif_parts = []
    for f in freqs:
        t = np.arange(int(round(beat_sec * SR)), dtype=np.float32) / SR
        motif_parts.append(
            (0.45 * np.sin(2.0 * np.pi * f * t) * np.exp(-4.0 * t)).astype(np.float32)
        )
    audio = np.tile(np.concatenate(motif_parts), 3)  # 4.5s
    cfg = ExtractionConfig(
        bar_counts=(2, 4),
        min_score=0.2,
        run_pass2_fragments=True,
        allow_marginal_stretch=False,
        bpm_override=120.0,
        silence_top_db=None,
    )
    res = extract_loops_from_audio(audio, SR, cfg)
    assert res.pass2_count > 0
    pass2 = [c for c in res.candidates if c.extraction_pass == 2]
    assert all(
        c.fragment_duration is not None and c.target_duration is not None for c in pass2
    )
    assert all(
        "mel_16" in c.fingerprint and "chroma_16" in c.fingerprint for c in pass2
    )


def test_extract_and_persist_virtual_passage_and_preservation(
    session: Session, tmp_path: Path
) -> None:
    """Virtual passages persist canonical source bounds and honor preservation guards."""
    groove = _make_groove(bars=4, bpm=120.0)
    silence = np.zeros(int(2.0 * SR), dtype=np.float32)
    full_audio = np.concatenate([silence, groove, silence])
    src = tmp_path / "session.wav"
    sf.write(src, full_audio, SR, subtype="PCM_24")

    project = ProjectModel(name="B2Test", project_type="sample_pack")
    session.add(project)
    session.flush()
    upload = RecordingModel(
        project_id=project.id,
        name="Upload",
        file_path=str(src),
        recording_role="upload",
    )
    session.add(upload)
    session.flush()
    passage = RecordingModel(
        project_id=project.id,
        parent_recording_id=upload.id,
        chunk_index=1,
        source_start_time=2.0,
        source_end_time=10.0,
        padded_start_time=2.0,
        padded_end_time=10.0,
        recording_role="passage_chunk",
        is_materialized=False,
        file_path="",
        name="P1",
    )
    session.add(passage)
    session.commit()

    cfg = ExtractionConfig(
        bar_counts=(1,),
        min_score=0.2,
        run_pass2_fragments=False,
        bpm_override=120.0,
        silence_top_db=None,
    )
    rows = extract_and_persist_passage(session, passage, config=cfg)
    assert len(rows) > 0
    # Canonical parent bounds are shifted by +2.0s offset
    assert all(r.source_start_time >= 2.0 - 1e-3 for r in rows)
    assert all(abs((r.source_start_time - r.start_time) - 2.0) < 1e-3 for r in rows)

    # Mark first candidate starred with custom seam settings
    starred = rows[0]
    starred.triage_status = "starred"
    starred.seam_customized = True
    session.add(starred)
    session.commit()
    starred_id = starred.id

    # Safe re-run preserves the starred candidate
    rerun_rows = extract_and_persist_passage(session, passage, config=cfg)
    assert any(r.id == starred_id for r in rerun_rows)
    assert session.get(LoopCandidateModel, starred_id) is not None

    # Destructive force_replace_all without token raises PreservationConflictError
    with pytest.raises(PreservationConflictError):
        extract_and_persist_passage(
            session, passage, config=cfg, force_replace_all=True
        )

    # With matching preflight confirmation token, force replace proceeds
    impact = analyze_passage_reextract_impact(
        session, passage.id, force_replace_all=True
    )
    replaced = extract_and_persist_passage(
        session,
        passage,
        config=cfg,
        force_replace_all=True,
        confirmation_token=impact.confirmation_token,
    )
    # SQLite may reuse rowid 1; verify no starred/customized row survived.
    assert all(
        r.triage_status == "unreviewed" and not r.seam_customized for r in replaced
    )
    assert (
        session.exec(
            select(LoopCandidateModel).where(
                LoopCandidateModel.passage_recording_id == passage.id,
                LoopCandidateModel.seam_customized == True,  # noqa: E712
            )
        ).all()
        == []
    )


def test_extract_and_persist_upload_runs_grouping(
    session: Session, tmp_path: Path
) -> None:
    """extract_and_persist_upload extracts across passages and creates upload-wide clusters."""
    groove = _make_groove(bars=2, bpm=120.0)
    silence = np.zeros(int(2.0 * SR), dtype=np.float32)
    src = tmp_path / "two_passages.wav"
    sf.write(src, np.concatenate([groove, silence, groove]), SR, subtype="PCM_24")

    project = ProjectModel(name="B2Upload", project_type="sample_pack")
    session.add(project)
    session.flush()
    upload = RecordingModel(
        project_id=project.id,
        name="TwoPass",
        file_path=str(src),
        recording_role="upload",
    )
    session.add(upload)
    session.flush()
    p1 = RecordingModel(
        project_id=project.id,
        parent_recording_id=upload.id,
        chunk_index=1,
        source_start_time=0.0,
        source_end_time=4.0,
        padded_start_time=0.0,
        padded_end_time=4.0,
        recording_role="passage_chunk",
        is_materialized=False,
        file_path="",
        name="P1",
    )
    p2 = RecordingModel(
        project_id=project.id,
        parent_recording_id=upload.id,
        chunk_index=2,
        source_start_time=6.0,
        source_end_time=10.0,
        padded_start_time=6.0,
        padded_end_time=10.0,
        recording_role="passage_chunk",
        is_materialized=False,
        file_path="",
        name="P2",
    )
    session.add_all([p1, p2])
    session.commit()

    cfg = ExtractionConfig(
        bar_counts=(1,),
        min_score=0.2,
        run_pass2_fragments=False,
        bpm_override=120.0,
        silence_top_db=None,
    )
    summary = extract_and_persist_upload(session, upload, config=cfg)
    assert summary["passage_count"] == 2
    assert summary["candidate_count"] > 0
    assert summary["grouping"]["cluster_count"] > 0
    assert summary["grouping"]["cross_passage_clusters"] >= 1
    persisted = session.exec(
        select(LoopCandidateModel).where(
            LoopCandidateModel.upload_recording_id == upload.id
        )
    ).all()
    assert len(persisted) == summary["candidate_count"]


def test_extract_loops_rejects_unclean_out_of_phase_seams() -> None:
    """With reject_unclean_seams=True, 180° out-of-phase drone loops are dropped honestly."""
    t = np.arange(SR * 4, dtype=np.float64) / SR
    # 50.25 Hz => 1.0s (0.5 bar) = 50.25 cycles, 2.0s (1 bar) = 100.5 cycles (180° out of phase!).
    y = (0.5 * np.sin(2.0 * np.pi * 50.25 * t)).astype(np.float32)
    cfg_strict = ExtractionConfig(
        bar_counts=(1,),
        min_score=0.0,
        run_pass2_fragments=False,
        bpm_override=120.0,
        silence_top_db=None,
        reject_unclean_seams=True,
    )
    cfg_loose = ExtractionConfig(
        bar_counts=(1,),
        min_score=0.0,
        run_pass2_fragments=False,
        bpm_override=120.0,
        silence_top_db=None,
        reject_unclean_seams=False,
    )
    strict = extract_loops_from_audio(y, SR, cfg_strict)
    loose = extract_loops_from_audio(y, SR, cfg_loose)
    assert loose.pass1_count > 0
    assert strict.rejected_unclean_seams > 0
    assert strict.pass1_count < loose.pass1_count


def test_seam_policy_exclude_drones_and_overlap_suppression() -> None:
    """ExtractionConfig enforces seam_policy, exclude_drones, and max_same_scale_overlap."""
    groove = _make_groove(bars=4, bpm=120.0)
    drone = _make_static_drone(duration=8.0, freq=220.0)

    # exclude_drones removes all static drone candidates
    with_drones = extract_loops_from_audio(
        drone,
        SR,
        ExtractionConfig(
            bar_counts=(1,),
            min_score=0.0,
            run_pass2_fragments=False,
            bpm_override=120.0,
            seam_policy="none",
            exclude_drones=False,
        ),
    )
    no_drones = extract_loops_from_audio(
        drone,
        SR,
        ExtractionConfig(
            bar_counts=(1,),
            min_score=0.0,
            run_pass2_fragments=False,
            bpm_override=120.0,
            seam_policy="none",
            exclude_drones=True,
        ),
    )
    assert with_drones.drone_count > 0
    assert no_drones.pass1_count == 0

    # max_same_scale_overlap trims heavily overlapping beat-rotated 1-bar takes
    untrimmed = extract_loops_from_audio(
        groove,
        SR,
        ExtractionConfig(
            bar_counts=(1,),
            min_score=0.0,
            run_pass2_fragments=False,
            bpm_override=120.0,
            seam_policy="none",
            max_same_scale_overlap=None,
        ),
    )
    trimmed = extract_loops_from_audio(
        groove,
        SR,
        ExtractionConfig(
            bar_counts=(1,),
            min_score=0.0,
            run_pass2_fragments=False,
            bpm_override=120.0,
            seam_policy="none",
            max_same_scale_overlap=0.5,
        ),
    )
    assert trimmed.pass1_count < untrimmed.pass1_count
    assert trimmed.pass1_count > 0

    # strict seam_policy rejects more or equal candidates than permissive
    permissive = extract_loops_from_audio(
        groove,
        SR,
        ExtractionConfig(
            bar_counts=(1, 2),
            min_score=0.0,
            run_pass2_fragments=False,
            bpm_override=120.0,
            seam_policy="permissive",
        ),
    )
    strict = extract_loops_from_audio(
        groove,
        SR,
        ExtractionConfig(
            bar_counts=(1, 2),
            min_score=0.0,
            run_pass2_fragments=False,
            bpm_override=120.0,
            seam_policy="strict",
        ),
    )
    assert strict.pass1_count <= permissive.pass1_count


def test_passage_feature_cache_locks_beat_tracking_to_override() -> None:
    """PassageFeatureCache passes bpm_override into _get_beat_times."""
    from unittest.mock import patch

    from src.core.exhaustive_loop_extractor import PassageFeatureCache
    from src.core.loop_evaluator import LoopEvaluator

    groove = _make_groove(bars=2, bpm=120.0)
    with patch.object(
        LoopEvaluator, "_get_beat_times", return_value=np.array([0.0, 0.4255])
    ) as mock_bt:
        cache = PassageFeatureCache(groove, SR, bpm_override=141.0)
    assert cache.bpm == 141.0
    assert cache.bpm_confidence == 1.0
    assert cache.needs_bpm_review is False
    assert mock_bt.call_count == 1
    assert mock_bt.call_args.kwargs.get("bpm") == 141.0
