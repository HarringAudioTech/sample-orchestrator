"""
HTTP-level tests for UI routes that were previously uncovered:
project creation validation, import page, process recording route,
generation/rendering config CRUD, and manifest route error paths.
"""

import itertools
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from src.database.models import (
    LoopGenerationConfigModel,
    LoopRenderingConfigModel,
    ProjectModel,
    ProjectType,
    RecordingModel,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
ONE_SHOT = FIXTURES / "oneshots" / "WAEDMM Snare1.wav"


_counter = itertools.count()


def _uname(base: str) -> str:
    """Unique name per call — the shared test DB accumulates rows across tests."""
    return f"{base}-{next(_counter)}-{id(object())}"


def _newest(session: Session, model, name: str):
    """Select the most recently created row with the given name."""
    return session.exec(
        select(model).where(model.name == name).order_by(model.id.desc())
    ).first()


def _project(session: Session, ptype=ProjectType.SAMPLE_PACK) -> ProjectModel:
    p = ProjectModel(name="P", project_type=ptype.value)
    session.add(p)
    session.commit()
    return p


# --- project creation ---


def test_create_project_submit_persists(client: TestClient, session: Session):
    response = client.post(
        "/projects/create",
        data={
            "project_name": _uname("New Pack"),
            "project_description": "desc",
            "project_type": ProjectType.SAMPLE_PACK.value,
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert (
        session.exec(
            select(ProjectModel).where(ProjectModel.name.like("New Pack-%"))
        ).first()
        is not None
    )


def test_create_project_submit_rejects_bad_type(client: TestClient, session: Session):
    """A bogus project_type must not create a zombie project."""
    response = client.post(
        "/projects/create",
        data={"project_name": "Bad", "project_type": "hologram"},
    )
    assert response.status_code == 422
    assert (
        session.exec(select(ProjectModel).where(ProjectModel.name == "Bad")).first()
        is None
    )


# --- import_audio page ---


def test_import_audio_page_loads(client: TestClient, session: Session):
    project = _project(session)
    response = client.get(f"/projects/{project.id}/import_audio")
    assert response.status_code == 200
    assert "file" in response.text


def test_import_audio_page_404(client: TestClient):
    assert client.get("/projects/9999/import_audio").status_code == 404


# --- process_recording routes ---


def test_process_page_404_on_cross_project(client: TestClient, session: Session):
    """A recording belonging to project A can't be processed under project B."""
    a, b = _project(session), _project(session)
    session.add_all([a, b])
    session.commit()
    rec = RecordingModel(project_id=a.id, name="r", file_path="/tmp/r.wav")
    session.add(rec)
    session.commit()
    assert (
        client.get(f"/projects/{b.id}/recordings/{rec.id}/process").status_code == 404
    )


def test_process_submit_unknown_workflow_rejected(client: TestClient, session: Session):
    """An unrecognized workflow name is an error, not a silent fallback."""
    project = _project(session)
    rec = RecordingModel(project_id=project.id, name="r", file_path="/tmp/r.wav")
    session.add(rec)
    session.commit()
    response = client.post(
        f"/projects/{project.id}/recordings/{rec.id}/process",
        data={"workflow_name": "does_not_exist"},
    )
    assert response.status_code == 400


def test_process_submit_runs_registered_workflow(
    client: TestClient, session: Session, tmp_path, monkeypatch
):
    """POST with a real workflow runs it on a real fixture and redirects."""
    project = _project(session)
    rec = RecordingModel(project_id=project.id, name="snare", file_path=str(ONE_SHOT))
    session.add(rec)
    session.commit()
    monkeypatch.chdir(tmp_path)  # keep sample output inside tmp

    response = client.post(
        f"/projects/{project.id}/recordings/{rec.id}/process",
        data={"workflow_name": "audio_ingestion_workflow"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    session.expire_all()
    assert rec.samples


# --- generation config CRUD ---


def test_gen_config_create_and_edit(client: TestClient, session: Session):
    """Create then update a generation config through the form routes."""
    gen_name = _uname("bass-cfg")
    response = client.post(
        "/configs/generation",
        data={
            "name": gen_name,
            "engine_id": "bass",
            "tempo": "121.5",
            "key": "D",
            "meter": "4/4",
            "bars": "8",
            "seed": "7",
            "engine_options_json": '{"swing": 0.1}',
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    cfg = _newest(session, LoopGenerationConfigModel, gen_name)
    assert cfg is not None
    assert cfg.tempo == 121.5 and cfg.bars == 8

    # Update it via ?config_id=
    response = client.post(
        f"/configs/generation?config_id={cfg.id}",
        data={"name": gen_name, "tempo": "99.0"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    session.expire_all()
    cfg2 = session.get(LoopGenerationConfigModel, cfg.id)
    assert cfg2.name == gen_name and cfg2.tempo == 99.0


def test_gen_config_edit_page_loads(client: TestClient, session: Session):
    cfg = LoopGenerationConfigModel(name="edit-me")
    session.add(cfg)
    session.commit()
    response = client.get(f"/configs/generation?config_id={cfg.id}")
    assert response.status_code == 200
    assert "edit-me" in response.text


def test_gen_config_invalid_json_rejected(client: TestClient):
    response = client.post(
        "/configs/generation",
        data={"name": "x", "engine_options_json": "{not json"},
    )
    assert response.status_code == 422


def test_gen_config_missing_config_id_404(client: TestClient):
    response = client.post(
        "/configs/generation?config_id=999999",
        data={"name": "x"},
    )
    assert response.status_code == 404


def test_gen_config_nonint_config_id_422(client: TestClient):
    response = client.post(
        "/configs/generation?config_id=abc",
        data={"name": "x"},
    )
    assert response.status_code == 422


# --- rendering config CRUD ---


def test_render_config_create_and_edit(client: TestClient, session: Session):
    rname = _uname("render-cfg")
    response = client.post(
        "/configs/rendering",
        data={
            "name": rname,
            "midi_port": "USB1",
            "capture_tail_seconds": "3.5",
            "patch_data_json": "{}",
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    cfg = _newest(session, LoopRenderingConfigModel, rname)
    assert cfg is not None
    assert cfg.midi_port == "USB1" and cfg.capture_tail_seconds == 3.5

    response = client.post(
        f"/configs/rendering?config_id={cfg.id}",
        data={"name": rname, "midi_port": "USB2"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    session.expire_all()
    assert session.get(LoopRenderingConfigModel, cfg.id).midi_port == "USB2"


def test_render_config_invalid_patch_json_422(client: TestClient):
    response = client.post(
        "/configs/rendering",
        data={"name": "x", "midi_port": "p", "patch_data_json": "nope"},
    )
    assert response.status_code == 422


def test_render_config_missing_id_404(client: TestClient):
    response = client.post(
        "/configs/rendering?config_id=999999",
        data={"name": "x", "midi_port": "p"},
    )
    assert response.status_code == 404


# --- manifest route error paths ---


def test_manifest_status_missing_project_404(client: TestClient):
    response = client.get("/projects/9999/manifest/status")
    assert response.status_code == 404


def test_fulfill_rule_missing_rule_404(client: TestClient, session: Session):
    """Fulfilling a nonexistent rule is a 404, not a 500."""
    project = _project(session, ProjectType.CONSTRUCTION_KIT)
    render = LoopRenderingConfigModel(name="r", midi_port="p")
    session.add(render)
    session.commit()

    response = client.post(
        f"/projects/{project.id}/manifest/fulfill/999999",
        data={"render_config_id": str(render.id)},
    )
    assert response.status_code == 404


def test_fulfill_rule_missing_rule_404_without_amanuensis(
    client: TestClient, session: Session
):
    """Missing rule stays 404 even when Amanuensis is unavailable; generation fails loudly."""
    from src.core.amanuensis_service import AmanuensisService

    project = _project(session, ProjectType.CONSTRUCTION_KIT)
    render = LoopRenderingConfigModel(name="r", midi_port="p")
    session.add(render)
    session.commit()

    with patch("src.core.amanuensis_service.AMANUENSIS_AVAILABLE", False):
        response = client.post(
            f"/projects/{project.id}/manifest/fulfill/999999",
            data={"render_config_id": str(render.id)},
        )
        assert response.status_code == 404

        with pytest.raises(RuntimeError, match="Amanuensis integration is disabled"):
            AmanuensisService(session).generate_monophonic_loop(project.id, "lbl")


def test_export_kit_missing_project_404(client: TestClient):
    response = client.post("/projects/9999/manifest/export")
    assert response.status_code == 404


def test_export_kit_exporter_value_error_400(client: TestClient, session: Session):
    """A ValueError from the exporter (e.g. nothing to export) is a 400."""
    project = _project(session)
    project.project_type = ProjectType.CONSTRUCTION_KIT.value
    session.commit()
    with patch("src.ui.manifest_routes.ConstructionKitExporter") as mock_cls:
        exporter = MagicMock()
        exporter.export_kit.side_effect = ValueError("no samples to export")
        mock_cls.return_value = exporter
        response = client.post(f"/projects/{project.id}/manifest/export")
    assert response.status_code == 400
