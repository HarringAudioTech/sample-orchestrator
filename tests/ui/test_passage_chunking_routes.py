"""Integration tests for async silence chunking jobs, provenance, routes, and DB migration."""

import io
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlmodel import Session, create_engine, select

from src.core import chunking_jobs
from src.core.passage_chunker import ChunkingConfig
from src.database.models import (
    ProjectModel,
    RecordingModel,
    SampleModel,
)
from src.database.utils import _ensure_recording_provenance_columns


def _multi_passage_wav(path: Path, sr: int = 22050) -> Path:
    rng = np.random.default_rng(7)

    def noise(d: float) -> np.ndarray:
        return rng.normal(0.0, 10.0 ** (-60.0 / 20.0), int(d * sr)).astype(np.float32)

    def tone(d: float, f: float) -> np.ndarray:
        return (0.3 * np.sin(2 * np.pi * f * np.arange(int(d * sr)) / sr)).astype(
            np.float32
        )

    audio = np.concatenate(
        [noise(1.0), tone(2.5, 220.0), noise(2.5), tone(2.5, 330.0), noise(1.0)]
    )
    sf.write(path, audio, sr, subtype="PCM_24")
    return path


def test_enqueue_chunking_job_provenance_and_preserve_sampled_chunks(
    session: Session, tmp_path: Path, monkeypatch: Any
) -> None:
    """Chunking creates child recordings with provenance and preserves chunks with samples."""
    monkeypatch.setattr(chunking_jobs, "CHUNK_ROOT", tmp_path / "chunks")
    src = _multi_passage_wav(tmp_path / "session.wav")
    project = ProjectModel(name="Chunking", project_type="sample_pack")
    session.add(project)
    session.flush()
    parent = RecordingModel(
        project_id=project.id, name="Synth Jam", file_path=str(src), status="uploaded"
    )
    session.add(parent)
    session.commit()

    cfg = ChunkingConfig(
        min_silence_seconds=2.0, min_chunk_seconds=1.5, pad_seconds=0.2
    )
    job = chunking_jobs.enqueue_chunking_job(session, parent, cfg, run_sync=True)
    assert job.status == "completed"
    assert job.progress == 1.0
    assert job.result["chunk_count"] == 2
    assert parent.status == "chunked"

    chunks = session.exec(
        select(RecordingModel)
        .where(RecordingModel.parent_recording_id == parent.id)
        .order_by(RecordingModel.chunk_index)
    ).all()
    assert len(chunks) == 2
    assert chunks[0].recording_role == "passage_chunk"
    assert chunks[0].is_materialized is False
    assert chunks[0].is_virtual_span is True
    assert chunks[0].file_path == ""
    assert chunks[0].padded_start_time is not None
    assert chunks[0].padded_end_time is not None
    assert chunks[0].chunk_index == 1
    assert chunks[0].source_start_time is not None
    assert chunks[0].source_end_time is not None
    assert chunks[0].meta_data["provenance"]["parent_recording_id"] == parent.id
    assert not (tmp_path / "chunks").exists()

    # Attach a saved sample to chunk 1, then re-chunk: chunk 1 must be preserved, chunk 2 replaced.
    chunk1_id = chunks[0].id
    chunk2_id = chunks[1].id
    sample = SampleModel(
        recording_id=chunk1_id,
        name="Keep Me",
        file_path=str(tmp_path / "keep.wav"),
    )
    session.add(sample)
    session.commit()

    # Use min_chunk_seconds=5.0 so no replacement chunks are emitted: chunk 1 stays, chunk 2 is removed.
    cfg_prune = ChunkingConfig(
        min_silence_seconds=2.0, min_chunk_seconds=5.0, pad_seconds=0.2
    )
    job2 = chunking_jobs.enqueue_chunking_job(session, parent, cfg_prune, run_sync=True)
    session.expire_all()
    assert job2.status == "completed"
    assert job2.result["preserved_count"] == 1
    assert session.get(RecordingModel, chunk1_id) is not None
    assert session.get(RecordingModel, chunk2_id) is None


def test_chunk_routes_and_dashboard_filtering(
    client: TestClient, session: Session, tmp_path: Path, monkeypatch: Any
) -> None:
    """POST /chunk, GET /jobs/{id}, dashboard badges, and provenance navigation work."""
    monkeypatch.setattr(chunking_jobs, "CHUNK_ROOT", tmp_path / "chunks")
    src = _multi_passage_wav(tmp_path / "jam.wav")
    project = ProjectModel(name="Routes", project_type="sample_pack")
    session.add(project)
    session.flush()
    other_project = ProjectModel(name="Other", project_type="sample_pack")
    session.add(other_project)
    session.flush()
    parent = RecordingModel(
        project_id=project.id, name="Main Upload", file_path=str(src)
    )
    session.add(parent)
    session.commit()

    # Run job synchronously inside the test route call by patching executor.
    def sync_enqueue(db, recording, config, **kwargs):
        kwargs["run_sync"] = True
        return orig_enqueue(db, recording, config, **kwargs)

    orig_enqueue = chunking_jobs.enqueue_chunking_job
    with patch.object(chunking_jobs, "enqueue_chunking_job", side_effect=sync_enqueue):
        resp = client.post(
            f"/projects/{project.id}/recordings/{parent.id}/chunk",
            data={"min_silence_seconds": "2.0", "min_chunk_seconds": "1.5"},
            headers={"Accept": "application/json"},
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["status"] == "completed"

    # Poll job status endpoint
    status_resp = client.get(payload["status_url"])
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert len(status_data["chunks"]) == 2
    chunk1_id = status_data["chunks"][0]["id"]
    chunk2_id = status_data["chunks"][1]["id"]

    # Cross-project isolation
    assert (
        client.get(f"/projects/{other_project.id}/jobs/{payload['job_id']}").status_code
        == 404
    )

    # Cannot chunk a derived passage chunk
    bad = client.post(f"/projects/{project.id}/recordings/{chunk1_id}/chunk")
    assert bad.status_code == 422

    # Dashboard shows only parent upload + badge
    dash = client.get(f"/projects/{project.id}")
    assert dash.status_code == 200
    assert "Main Upload" in dash.text
    assert "2 passages" in dash.text
    assert "Passage 01" not in dash.text

    # Chunk view_recording and /process show provenance banner + prev/next links
    chunk_view = client.get(f"/ui/projects/{project.id}/recordings/{chunk1_id}")
    assert chunk_view.status_code == 200
    assert "Passage #1" in chunk_view.text
    assert "Main Upload" in chunk_view.text
    assert "Next Chunk" in chunk_view.text

    proc_view = client.get(f"/projects/{project.id}/recordings/{chunk1_id}/process")
    assert proc_view.status_code == 200
    assert "Passage #1" in proc_view.text
    assert f"/projects/{project.id}/recordings/{chunk2_id}/process" in proc_view.text


def test_import_audio_auto_chunk_flag(
    client: TestClient, session: Session, tmp_path: Path, monkeypatch: Any
) -> None:
    """import_audio enqueues chunking only when auto_chunk is enabled."""
    project = ProjectModel(name="ImportTest", project_type="sample_pack")
    session.add(project)
    session.commit()

    buf = io.BytesIO()
    sf.write(buf, np.zeros(4410, dtype=np.float32), 44100, format="WAV")
    wav_bytes = buf.getvalue()

    with patch.object(chunking_jobs, "enqueue_chunking_job") as mock_enqueue:
        r_no = client.post(
            f"/projects/{project.id}/import_audio",
            data={"name": "NoChunk"},
            files={"file": ("no_chunk.wav", wav_bytes, "audio/wav")},
            follow_redirects=False,
        )
        assert r_no.status_code == 303
        mock_enqueue.assert_not_called()

        r_yes = client.post(
            f"/projects/{project.id}/import_audio",
            data={
                "name": "WithChunk",
                "auto_chunk": "on",
                "min_silence_seconds": "2.0",
            },
            files={"file": ("with_chunk.wav", wav_bytes, "audio/wav")},
            follow_redirects=False,
        )
        assert r_yes.status_code == 303
        mock_enqueue.assert_called_once()


def test_sqlite_legacy_migration_adds_provenance_columns(tmp_path: Path) -> None:
    """_ensure_recording_provenance_columns upgrades legacy recordings table without data loss."""
    db_file = tmp_path / "legacy.db"
    engine = create_engine(f"sqlite:///{db_file}")
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE recordings ("
                "id INTEGER PRIMARY KEY, project_id INTEGER NOT NULL, "
                "name VARCHAR(255) NOT NULL, file_path VARCHAR(512) NOT NULL)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO recordings (id, project_id, name, file_path) "
                "VALUES (1, 1, 'Old Take', '/tmp/old.wav')"
            )
        )

    _ensure_recording_provenance_columns(engine)
    # Idempotent on second run
    _ensure_recording_provenance_columns(engine)

    with engine.begin() as conn:
        cols = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(recordings)")).fetchall()
        }
        assert {
            "parent_recording_id",
            "chunk_index",
            "source_start_time",
            "source_end_time",
            "recording_role",
        }.issubset(cols)
        row = conn.execute(
            text("SELECT name, recording_role FROM recordings WHERE id = 1")
        ).fetchone()
        assert row == ("Old Take", "upload")
    engine.dispose()


def test_import_audio_json_and_active_jobs_endpoint(
    client: TestClient, session: Session, tmp_path: Path
) -> None:
    """XHR upload returns JSON redirect/job_id and /jobs/active lists only queued/running jobs."""
    from src.database.models import ProcessingJobModel

    project = ProjectModel(name="AsyncUpload", project_type="sample_pack")
    session.add(project)
    session.commit()

    buf = io.BytesIO()
    sf.write(buf, np.zeros(4410, dtype=np.float32), 44100, format="WAV")
    wav_bytes = buf.getvalue()

    with patch.object(chunking_jobs, "enqueue_chunking_job") as mock_enqueue:
        mock_job = ProcessingJobModel(
            id=42,
            project_id=project.id,
            recording_id=1,
            job_type="silence_chunking",
            status="queued",
            progress=0.0,
        )
        mock_enqueue.return_value = mock_job
        resp = client.post(
            f"/projects/{project.id}/import_audio",
            data={"name": "XHR Upload", "auto_chunk": "on"},
            files={"file": ("xhr.wav", wav_bytes, "audio/wav")},
            headers={"Accept": "application/json"},
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["job_id"] == 42
    assert "/ui/projects/" in payload["redirect_url"]

    rec = session.exec(
        select(RecordingModel).where(RecordingModel.project_id == project.id)
    ).first()
    active_job = ProcessingJobModel(
        project_id=project.id,
        recording_id=rec.id,
        job_type="silence_chunking",
        status="running",
        progress=0.45,
        message="Extracting passage 2/4",
    )
    done_job = ProcessingJobModel(
        project_id=project.id,
        recording_id=rec.id,
        job_type="silence_chunking",
        status="completed",
        progress=1.0,
        message="Done",
    )
    session.add(active_job)
    session.add(done_job)
    session.commit()

    active_resp = client.get("/jobs/active")
    assert active_resp.status_code == 200
    jobs = active_resp.json()["jobs"]
    assert len(jobs) == 1
    assert jobs[0]["job_id"] == active_job.id
    assert jobs[0]["recording_name"] == "XHR Upload"


def test_chunking_worker_subprocess_wal_and_timeline(tmp_path: Path) -> None:
    """Standalone chunking_worker CLI runs in a separate OS process with WAL and timeline JSON."""
    import subprocess
    import sys

    from sqlmodel import SQLModel

    from src.database.models import ProcessingJobModel
    from src.database.utils import _configure_sqlite_wal

    db_file = tmp_path / "worker.db"
    db_url = f"sqlite:///{db_file}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    _configure_sqlite_wal(engine)
    SQLModel.metadata.create_all(engine)

    src = _multi_passage_wav(tmp_path / "worker_src.wav")
    chunk_root = tmp_path / "worker_chunks"
    with Session(engine) as s:
        proj = ProjectModel(name="WorkerProj", project_type="sample_pack")
        s.add(proj)
        s.flush()
        rec = RecordingModel(
            project_id=proj.id, name="Worker Jam", file_path=str(src), status="chunking"
        )
        s.add(rec)
        s.flush()
        job = ProcessingJobModel(
            project_id=proj.id,
            recording_id=rec.id,
            job_type="silence_chunking",
            status="queued",
            progress=0.0,
            params_json='{"min_silence_seconds": 2.0, "min_chunk_seconds": 1.5, "pad_seconds": 0.2, "replace_existing": true}',
        )
        s.add(job)
        s.commit()
        job_id = job.id
        rec_id = rec.id

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.core.chunking_worker",
            str(job_id),
            db_url,
            str(chunk_root),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    with Session(engine) as s:
        finished = s.get(ProcessingJobModel, job_id)
        assert finished.status == "completed"
        assert finished.result["chunk_count"] == 2
        assert len(finished.result["timeline_peaks"]) > 0
        assert len(finished.result["timeline_rms_db"]) == len(
            finished.result["timeline_peaks"]
        )
        assert len(finished.result["silence_gaps"]) == 3
        assert len(finished.result["planned_passages"]) == 2
        children = s.exec(
            select(RecordingModel).where(RecordingModel.parent_recording_id == rec_id)
        ).all()
        assert len(children) == 2
        assert all(not c.is_materialized and c.file_path == "" for c in children)
        assert not chunk_root.exists()
        mode = s.execute(text("PRAGMA journal_mode")).fetchone()[0]
        assert mode.lower() == "wal"
    engine.dispose()


def test_view_recording_server_renders_timeline_delta_and_nocache(
    client: TestClient, session: Session, tmp_path: Path, monkeypatch: Any
) -> None:
    """view_recording server-renders SVG timeline, persisted params, previous-job delta, and no-cache headers."""
    monkeypatch.setattr(chunking_jobs, "CHUNK_ROOT", tmp_path / "chunks")
    src = _multi_passage_wav(tmp_path / "ssr.wav")
    project = ProjectModel(name="SSRProj", project_type="sample_pack")
    session.add(project)
    session.flush()
    parent = RecordingModel(
        project_id=project.id, name="SSR Upload", file_path=str(src)
    )
    session.add(parent)
    session.commit()

    cfg1 = ChunkingConfig(
        min_silence_seconds=2.0, min_chunk_seconds=1.5, pad_seconds=0.25
    )
    chunking_jobs.enqueue_chunking_job(session, parent, cfg1, run_sync=True)
    cfg2 = ChunkingConfig(
        min_silence_seconds=1.0, min_chunk_seconds=1.0, pad_seconds=0.05
    )
    chunking_jobs.enqueue_chunking_job(session, parent, cfg2, run_sync=True)

    page = client.get(f"/ui/projects/{project.id}/recordings/{parent.id}")
    assert page.status_code == 200
    body = page.text
    # Panel is visible without JS (no hidden attribute on chunk-timeline-panel).
    assert (
        '<div id="chunk-timeline-panel" >' in body
        or '<div id="chunk-timeline-panel">' in body
    )
    assert 'data-silence-gap="true"' in body
    assert 'data-passage-status="ready"' in body
    assert 'id="chunk-timeline-waveform"' in body
    assert 'id="chunk-timeline-svg"' not in body
    assert "wavesurfer.min.js" in body
    assert "wavesurfer-helpers.js" in body
    assert "data-floor-db=" in body
    assert "data-enter-db=" in body
    assert "data-exit-db=" in body
    assert "chunking-monitor.js?v=" in body
    assert "Change from previous split:" in body
    assert 'value="1.0"' in body
    assert 'value="0.05"' in body

    js_resp = client.get("/static/chunking-monitor.js")
    assert js_resp.status_code == 200
    assert js_resp.headers.get("cache-control") == "no-cache"


def test_virtual_passage_streaming_materialization_and_409_guard(
    client: TestClient, session: Session, tmp_path: Path, monkeypatch: Any
) -> None:
    """Virtual passages stream WAV ranges, materialize on demand, and guard destructive re-chunk."""
    from src.database.models import LoopCandidateModel

    monkeypatch.setattr(chunking_jobs, "CHUNK_ROOT", tmp_path / "chunks")
    src = _multi_passage_wav(tmp_path / "virtual_src.wav")
    project = ProjectModel(name="VirtualRoutes", project_type="sample_pack")
    session.add(project)
    session.flush()
    parent = RecordingModel(
        project_id=project.id, name="Virtual Upload", file_path=str(src)
    )
    session.add(parent)
    session.commit()

    cfg = ChunkingConfig(
        min_silence_seconds=2.0, min_chunk_seconds=1.5, pad_seconds=0.2
    )
    chunking_jobs.enqueue_chunking_job(session, parent, cfg, run_sync=True)
    chunks = session.exec(
        select(RecordingModel)
        .where(RecordingModel.parent_recording_id == parent.id)
        .order_by(RecordingModel.chunk_index)
    ).all()
    assert len(chunks) == 2
    p1 = chunks[0]
    assert p1.is_virtual_span is True

    # Virtual WAV streaming (full 200 and partial 206 Range)
    full_resp = client.get(f"/projects/{project.id}/recordings/{p1.id}/source")
    assert full_resp.status_code == 200
    assert full_resp.headers["content-type"] == "audio/wav"
    assert full_resp.headers["accept-ranges"] == "bytes"
    wav_data, sr = sf.read(io.BytesIO(full_resp.content), dtype="float32")
    assert sr == 22050
    assert len(wav_data) > 0

    range_resp = client.get(
        f"/projects/{project.id}/recordings/{p1.id}/source",
        headers={"Range": "bytes=0-1023"},
    )
    assert range_resp.status_code == 206
    assert len(range_resp.content) == 1024
    assert range_resp.headers["content-range"].startswith("bytes 0-1023/")

    # Mark a protected candidate on p1 and verify 409 destructive guardrail
    cand = LoopCandidateModel(
        project_id=project.id,
        upload_recording_id=parent.id,
        passage_recording_id=p1.id,
        start_time=0.0,
        end_time=1.0,
        source_start_time=1.0,
        source_end_time=2.0,
        duration=1.0,
        duration_bars=0.5,
        bpm=120.0,
        triage_status="starred",
        seam_customized=True,
    )
    session.add(cand)
    session.commit()

    # Safe re-chunk preserves passage with starred candidate even with no SampleModel
    chunking_jobs.enqueue_chunking_job(session, parent, cfg, run_sync=True)
    session.expire_all()
    assert session.get(RecordingModel, p1.id) is not None

    # Destructive force_replace_all without token returns 409 with itemized breakdown
    conflict = client.post(
        f"/projects/{project.id}/recordings/{parent.id}/chunk",
        data={
            "min_silence_seconds": "2.0",
            "min_chunk_seconds": "1.5",
            "force_replace_all": "true",
        },
        headers={"Accept": "application/json"},
    )
    assert conflict.status_code == 409
    impact = conflict.json()["impact"]
    assert impact["starred_count"] == 1
    assert impact["customized_seam_count"] == 1
    assert "1 starred loop(s)" in conflict.json()["detail"]

    # Preflight endpoint produces the matching confirmation token
    pre = client.post(
        f"/projects/{project.id}/recordings/{parent.id}/preflight-impact",
        data={"action": "rechunk", "force_replace_all": "true"},
    )
    assert pre.status_code == 200
    token = pre.json()["confirmation_token"]
    assert token == impact["confirmation_token"]

    # Explicit materialization writes WAVs on disk
    mat = client.post(
        f"/projects/{project.id}/recordings/{parent.id}/materialize-passages",
        headers={"Accept": "application/json"},
    )
    assert mat.status_code == 200
    assert mat.json()["materialized_count"] >= 2
    session.expire_all()
    p1_after = session.get(RecordingModel, p1.id)
    assert p1_after.is_materialized is True
    assert Path(p1_after.file_path).is_file()


def test_split_on_tempo_changes_form_and_overview_grid_metrics(
    client: TestClient, session: Session, tmp_path: Path, monkeypatch: Any
) -> None:
    """Chunking form honors hidden-before-checkbox ordering and /overview exposes grid metrics."""
    from urllib.parse import urlencode

    from src.database.models import ProcessingJobModel

    monkeypatch.setattr(chunking_jobs, "CHUNK_ROOT", tmp_path / "chunks")
    orig_enqueue = chunking_jobs.enqueue_chunking_job
    monkeypatch.setattr(
        chunking_jobs,
        "enqueue_chunking_job",
        lambda *args, **kwargs: orig_enqueue(*args, run_sync=True, **kwargs),
    )
    src = _multi_passage_wav(tmp_path / "overview_grid.wav")
    project = ProjectModel(name="GridMetricsUI", project_type="sample_pack")
    session.add(project)
    session.flush()
    rec = RecordingModel(project_id=project.id, name="Grid Upload", file_path=str(src))
    session.add(rec)
    session.commit()

    hdrs = {
        "Accept": "application/json",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    # Hidden input BEFORE checkbox: checked sends ["false", "true"] -> Starlette reads "true"
    resp_on = client.post(
        f"/projects/{project.id}/recordings/{rec.id}/chunk",
        content=urlencode(
            [
                ("min_silence_seconds", "2.0"),
                ("min_chunk_seconds", "1.5"),
                ("split_on_tempo_changes", "false"),
                ("split_on_tempo_changes", "true"),
            ]
        ),
        headers=hdrs,
    )
    assert resp_on.status_code == 200
    job_on = session.get(ProcessingJobModel, resp_on.json()["job_id"])
    assert job_on.params["split_on_tempo_changes"] is True

    # Unchecked sends only ["false"]
    resp_off = client.post(
        f"/projects/{project.id}/recordings/{rec.id}/chunk",
        content=urlencode(
            [
                ("min_silence_seconds", "2.0"),
                ("min_chunk_seconds", "1.5"),
                ("split_on_tempo_changes", "false"),
            ]
        ),
        headers=hdrs,
    )
    assert resp_off.status_code == 200
    job_off = session.get(ProcessingJobModel, resp_off.json()["job_id"])
    assert job_off.params["split_on_tempo_changes"] is False

    # Recording overview exposes grid alignment metrics
    ov = client.get(f"/projects/{project.id}/recordings/{rec.id}/overview")
    assert ov.status_code == 200
    data = ov.json()
    assert "bpm_grid_lock" in data
    assert "bpm_grid_error_ms" in data
    assert "bpm_grid_drift_ms" in data
