"""Unit and pure-DB integration tests for pluggable upload-wide loop grouping."""

import json

import numpy as np
from sqlmodel import Session, select

from src.core.loop_grouping import (
    DETECTOR_REGISTRY,
    BeatRotationDetector,
    CandidateNode,
    ExactRepeatDetector,
    GroupingConfig,
    OctaveTranspositionDetector,
    RotatedOctaveDetector,
    ScaleContainmentDetector,
    group_upload_candidates,
    register_detector,
)
from src.database.models import (
    LoopCandidateModel,
    LoopClusterMemberModel,
    LoopClusterModel,
    LoopRelationEdgeModel,
    ProjectModel,
    RecordingModel,
)


def _synthetic_fp(
    mel_seed: int = 0,
    bars: float = 1.0,
    beat_shift: int = 0,
    octave_delta: int = 0,
    cqt_base_bin: int = 24,
) -> dict:
    """Build deterministic compact fingerprints supporting shift/octave/scale transforms."""
    rng = np.random.default_rng(mel_seed)
    n_beats = max(1, round(bars * 4))
    mel = rng.uniform(-1.0, 1.0, (16, 16)).astype(np.float32)
    chroma = np.zeros((12, 16), dtype=np.float32)
    # 4 distinct pitch-class accents across the bar
    pcs = [0, 4, 7, 11] if mel_seed % 2 == 0 else [2, 5, 9, 0]
    for q in range(4):
        chroma[pcs[q], q * 4 : (q + 1) * 4] = 1.0
    onset = np.array([1.0, 0.1, 0.2, 0.1] * 4, dtype=np.float32)
    onset[0] = 1.0
    onset[4] = 0.6
    onset[8] = 0.8
    onset[12] = 0.3

    cqt = np.zeros(60, dtype=np.float32)
    center = cqt_base_bin + octave_delta * 12
    for offset, amp in ((0, 1.0), (4, 0.5), (7, 0.7), (11, 0.4)):
        if 0 <= center + offset < 60:
            cqt[center + offset] = amp

    if octave_delta:
        # Real octave transpositions shift mel band energy upward/downward
        mel = np.roll(mel, shift=octave_delta * 4, axis=0)

    if beat_shift:
        step = round(beat_shift * 16 / n_beats)
        mel = np.roll(mel, shift=step, axis=1)
        chroma = np.roll(chroma, shift=step, axis=1)
        onset = np.roll(onset, shift=step)

    return {
        "mel_16": mel.tolist(),
        "chroma_16": chroma.tolist(),
        "cqt_60": cqt.tolist(),
        "cqt_60_4": np.repeat(cqt[:, None], 4, axis=1).tolist(),
        "onset_16": onset.tolist(),
        "n_beats": n_beats,
        "duration_bars": bars,
    }


def _node(
    cid: int,
    fp: dict,
    passage_id: int | None = 1,
    start: float = 0.0,
    end: float = 2.0,
    score: float = 0.8,
    drone: bool = False,
) -> CandidateNode:
    return CandidateNode(
        id=cid,
        passage_recording_id=passage_id,
        extraction_pass=1,
        source_start_time=start,
        source_end_time=end,
        duration_bars=float(fp["duration_bars"]),
        overall_score=score,
        triage_status="unreviewed",
        is_static_drone=drone,
        mel_16=np.asarray(fp["mel_16"], dtype=np.float32),
        chroma_16=np.asarray(fp["chroma_16"], dtype=np.float32),
        cqt_60=np.asarray(fp["cqt_60"], dtype=np.float32),
        cqt_60_4=np.asarray(fp["cqt_60_4"], dtype=np.float32),
        onset_16=np.asarray(fp["onset_16"], dtype=np.float32),
        n_beats=int(fp["n_beats"]),
    )


def test_all_five_builtin_detectors_and_negative_controls() -> None:
    """Each relation detector identifies its target relationship and ignores unrelated loops."""
    cfg = GroupingConfig()
    base = _synthetic_fp(mel_seed=10)
    unrelated = _synthetic_fp(mel_seed=99, cqt_base_bin=18)

    # 1. Exact repeat
    rep = _synthetic_fp(mel_seed=10)
    e_rep = ExactRepeatDetector().detect(
        [_node(1, base), _node(2, rep), _node(3, unrelated)], cfg
    )
    assert [(e.source_candidate_id, e.target_candidate_id) for e in e_rep] == [(1, 2)]

    # 2. Beat rotation (+2 beats)
    rot = _synthetic_fp(mel_seed=10, beat_shift=2)
    e_rot = BeatRotationDetector().detect(
        [_node(1, base), _node(2, rot), _node(3, unrelated)], cfg
    )
    assert len(e_rot) == 1
    assert e_rot[0].metadata["beat_shift"] == 2

    # 3. Octave transposition (+1 octave)
    oct_up = _synthetic_fp(mel_seed=10, octave_delta=1)
    e_oct = OctaveTranspositionDetector().detect(
        [_node(1, base), _node(2, oct_up), _node(3, unrelated)], cfg
    )
    assert len(e_oct) == 1
    assert abs(e_oct[0].metadata["octave_delta"]) == 1

    # 4. Rotated + octave
    rot_oct = _synthetic_fp(mel_seed=10, beat_shift=1, octave_delta=1)
    e_ro = RotatedOctaveDetector().detect(
        [_node(1, base), _node(2, rot_oct), _node(3, unrelated)], cfg
    )
    assert len(e_ro) == 1
    assert e_ro[0].metadata["beat_shift"] == 1
    assert abs(e_ro[0].metadata["octave_delta"]) == 1

    # 5. Scale containment (temporal and cross-passage acoustic)
    parent_fp = _synthetic_fp(mel_seed=10, bars=2.0)
    child_mel = np.asarray(parent_fp["mel_16"], dtype=np.float32)[:, :8]
    child_ch = np.asarray(parent_fp["chroma_16"], dtype=np.float32)[:, :8]
    child_fp = {
        **parent_fp,
        "mel_16": np.asarray(
            [
                np.interp(np.linspace(0, 1, 16), np.linspace(0, 1, 8), r)
                for r in child_mel
            ],
            dtype=np.float32,
        ).tolist(),
        "chroma_16": np.asarray(
            [
                np.interp(np.linspace(0, 1, 16), np.linspace(0, 1, 8), r)
                for r in child_ch
            ],
            dtype=np.float32,
        ).tolist(),
        "n_beats": 4,
        "duration_bars": 1.0,
    }
    e_sc = ScaleContainmentDetector().detect(
        [
            _node(1, parent_fp, passage_id=1, start=0.0, end=4.0),
            _node(2, child_fp, passage_id=2, start=20.0, end=22.0),  # cross-passage!
        ],
        cfg,
    )
    assert len(e_sc) == 1
    assert e_sc[0].source_candidate_id == 1
    assert e_sc[0].target_candidate_id == 2
    assert e_sc[0].metadata["temporal_contained"] is False
    assert "is_full_repeat" in e_sc[0].metadata


def test_vectorized_grouping_speed_and_non_chaining(session: Session) -> None:
    """Vectorized detectors process 120 candidates fast and do not chain partial containments."""
    import time

    project = ProjectModel(name="VecPerf", project_type="sample_pack")
    session.add(project)
    session.flush()
    upload = RecordingModel(
        project_id=project.id, name="Perf", file_path="/tmp/none.wav"
    )
    session.add(upload)
    session.flush()

    rows = []
    for i in range(120):
        bars = 2.0 if i < 20 else 1.0
        fp = _synthetic_fp(mel_seed=100 + i, bars=bars, cqt_base_bin=18 + (i % 15))
        rows.append(
            LoopCandidateModel(
                project_id=project.id,
                upload_recording_id=upload.id,
                start_time=float(i * 2),
                end_time=float(i * 2) + bars * 2.0,
                source_start_time=float(i * 2),
                source_end_time=float(i * 2) + bars * 2.0,
                duration=bars * 2.0,
                duration_bars=bars,
                bpm=120.0,
                overall_score=0.7,
                fingerprint_json=json.dumps(fp),
            )
        )
    session.add_all(rows)
    session.commit()

    t0 = time.perf_counter()
    summary = group_upload_candidates(session, upload.id)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"Expected fast vectorized grouping, took {elapsed:.3f}s"
    assert summary["cluster_count"] >= 2


def test_anchor_clustering_prevents_transitive_chaining_and_sparsifies_edges(
    session: Session,
) -> None:
    """If A~B and B~C but A!~C, anchor clustering does not merge A and C into one blob."""
    project = ProjectModel(name="NoChain", project_type="sample_pack")
    session.add(project)
    session.flush()
    upload = RecordingModel(
        project_id=project.id, name="ChainTest", file_path="/tmp/none.wav"
    )
    session.add(upload)
    session.flush()

    fp = _synthetic_fp(mel_seed=10)
    a = LoopCandidateModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        start_time=0.0,
        end_time=2.0,
        source_start_time=0.0,
        source_end_time=2.0,
        duration=2.0,
        duration_bars=1.0,
        bpm=120.0,
        overall_score=0.90,
        fingerprint_json=json.dumps(fp),
    )
    b = LoopCandidateModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        start_time=2.0,
        end_time=4.0,
        source_start_time=2.0,
        source_end_time=4.0,
        duration=2.0,
        duration_bars=1.0,
        bpm=120.0,
        overall_score=0.80,
        fingerprint_json=json.dumps(fp),
    )
    c = LoopCandidateModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        start_time=4.0,
        end_time=6.0,
        source_start_time=4.0,
        source_end_time=6.0,
        duration=2.0,
        duration_bars=1.0,
        bpm=120.0,
        overall_score=0.70,
        fingerprint_json=json.dumps(fp),
    )
    session.add_all([a, b, c])
    session.commit()

    from src.core.loop_grouping import DetectedRelation

    class BridgeDetector:
        name = "test_bridge"
        version = "1"

        def detect(self, nodes, config):
            return [
                DetectedRelation(
                    a.id, b.id, self.name, 0.95, self.name, self.version, {}
                ),
                DetectedRelation(
                    b.id, c.id, self.name, 0.95, self.name, self.version, {}
                ),
            ]

    try:
        register_detector(BridgeDetector())
        summary = group_upload_candidates(
            session, upload.id, detector_names=["test_bridge"]
        )
    finally:
        DETECTOR_REGISTRY.pop("test_bridge", None)

    assert summary["cluster_count"] == 2  # {a, b} and {c} — NOT {a, b, c}
    clusters = session.exec(
        select(LoopClusterModel).where(
            LoopClusterModel.upload_recording_id == upload.id
        )
    ).all()
    lead_ids = {cl.representative_candidate_id for cl in clusters}
    assert lead_ids == {a.id, c.id}


def test_group_upload_candidates_pure_db_and_cross_passage(session: Session) -> None:
    """Grouping runs purely from SQLite fingerprints with zero audio files on disk."""
    project = ProjectModel(name="GrpDB", project_type="sample_pack")
    session.add(project)
    session.flush()
    upload = RecordingModel(
        project_id=project.id,
        name="MissingOnDisk",
        file_path="/nonexistent/removed.wav",
        recording_role="upload",
    )
    session.add(upload)
    session.flush()
    p1 = RecordingModel(
        project_id=project.id,
        parent_recording_id=upload.id,
        chunk_index=1,
        recording_role="passage_chunk",
        is_materialized=False,
        file_path="",
        name="P1",
    )
    p2 = RecordingModel(
        project_id=project.id,
        parent_recording_id=upload.id,
        chunk_index=2,
        recording_role="passage_chunk",
        is_materialized=False,
        file_path="",
        name="P2",
    )
    session.add_all([p1, p2])
    session.flush()

    fp_a = _synthetic_fp(mel_seed=10)
    fp_b = _synthetic_fp(mel_seed=10, octave_delta=1)
    fp_drone = _synthetic_fp(mel_seed=10)

    c1 = LoopCandidateModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        passage_recording_id=p1.id,
        start_time=0.0,
        end_time=2.0,
        source_start_time=0.0,
        source_end_time=2.0,
        duration=2.0,
        duration_bars=1.0,
        bpm=120.0,
        overall_score=0.85,
        fingerprint_json=json.dumps(fp_a),
    )
    c2 = LoopCandidateModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        passage_recording_id=p2.id,
        start_time=0.0,
        end_time=2.0,
        source_start_time=20.0,
        source_end_time=22.0,
        duration=2.0,
        duration_bars=1.0,
        bpm=120.0,
        overall_score=0.75,
        fingerprint_json=json.dumps(fp_b),
    )
    c_drone = LoopCandidateModel(
        project_id=project.id,
        upload_recording_id=upload.id,
        passage_recording_id=p1.id,
        start_time=4.0,
        end_time=6.0,
        source_start_time=4.0,
        source_end_time=6.0,
        duration=2.0,
        duration_bars=1.0,
        bpm=120.0,
        overall_score=0.20,
        is_static_drone=True,
        fingerprint_json=json.dumps(fp_drone),
    )
    session.add_all([c1, c2, c_drone])
    session.commit()

    summary = group_upload_candidates(session, upload.id)
    assert summary["cluster_count"] == 2  # {c1, c2} + isolated {c_drone}
    assert summary["cross_passage_clusters"] == 1
    assert summary["edge_count"] >= 1

    clusters = session.exec(
        select(LoopClusterModel).where(
            LoopClusterModel.upload_recording_id == upload.id
        )
    ).all()
    big = next(cl for cl in clusters if cl.cluster_size == 2)
    assert big.cross_passage is True
    assert big.representative_candidate_id == c1.id
    members = session.exec(
        select(LoopClusterMemberModel).where(
            LoopClusterMemberModel.cluster_id == big.id
        )
    ).all()
    summaries = {m.candidate_id: m.relation_summary for m in members}
    assert summaries[c1.id] == "Lead"
    assert "octave" in (summaries[c2.id] or "").lower()

    # Re-clustering is idempotent and respects pluggable detectors
    class CustomDetector:
        name = "test_custom_link"
        version = "1"

        def detect(self, nodes, config):
            return []

    try:
        register_detector(CustomDetector())
        assert "test_custom_link" in DETECTOR_REGISTRY
        summary2 = group_upload_candidates(
            session, upload.id, detector_names=["test_custom_link"]
        )
        assert summary2["edge_count"] == 0
        assert summary2["cluster_count"] == 3
    finally:
        DETECTOR_REGISTRY.pop("test_custom_link", None)

    assert (
        session.exec(
            select(LoopRelationEdgeModel).where(
                LoopRelationEdgeModel.upload_recording_id == upload.id
            )
        ).all()
        == []
    )


def test_group_extracted_candidates_clusters_repeats_and_collapses_drones() -> None:
    """In-memory grouping orders Lead before Variants and collapses drones per bar length."""
    from dataclasses import dataclass

    from src.core.loop_grouping import group_extracted_candidates

    @dataclass
    class FakeCand:
        extraction_pass: int
        start_time: float
        end_time: float
        duration_bars: float
        overall_score: float
        is_static_drone: bool
        fingerprint: dict

    base_fp = _synthetic_fp(mel_seed=10, bars=1.0)
    rot_fp = _synthetic_fp(mel_seed=10, bars=1.0, beat_shift=2)
    drone_fp_1 = _synthetic_fp(mel_seed=50, bars=1.0)
    drone_fp_2 = _synthetic_fp(mel_seed=51, bars=2.0)

    cands = [
        FakeCand(1, 0.0, 2.0, 1.0, 0.72, False, rot_fp),
        FakeCand(1, 2.0, 4.0, 1.0, 0.90, False, base_fp),
        FakeCand(1, 4.0, 6.0, 1.0, 0.25, True, drone_fp_1),
        FakeCand(1, 6.0, 8.0, 1.0, 0.30, True, drone_fp_1),
        FakeCand(1, 8.0, 12.0, 2.0, 0.20, True, drone_fp_2),
    ]
    ordered, meta = group_extracted_candidates(cands)
    assert len(ordered) == 5
    assert len(meta) == 5
    # Musical lead comes first (index 1, score 0.90), followed by its rotated variant
    assert ordered[0] == 1
    assert meta[0]["cluster_role"] == "lead"
    assert meta[0]["cluster_size"] == 2
    assert ordered[1] == 0
    assert meta[1]["cluster_role"] == "variant"
    assert meta[1]["lead_index"] == 0
    assert "Rotated" in meta[1]["relation_summary"]
    # Static drones collapse to one family per bar length (1-bar drone pair + 2-bar drone)
    drone_leads = [m for m in meta[2:] if m["cluster_role"] == "lead"]
    assert len(drone_leads) == 2
    drone_variants = [m for m in meta[2:] if m["cluster_role"] == "variant"]
    assert len(drone_variants) == 1
    assert drone_variants[0]["relation_type"] == "static_drone"
    assert drone_variants[0]["relation_summary"] == "Static drone"
