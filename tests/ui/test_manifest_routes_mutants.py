"""Mutant-killing tests for src/ui/manifest_routes.py and data_routes.py."""
import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from src.database.models import (
    ManifestModel,
    ManifestRuleModel,
    ProjectModel,
    ProjectType,
)
from src.ui.manifest_routes import _sanitize_path


def _kit(session: Session, name: str = "kit") -> ProjectModel:
    project = ProjectModel(name=name, project_type=ProjectType.CONSTRUCTION_KIT.value)
    session.add(project)
    session.commit()
    return project


def _pack(session: Session, name: str = "pack") -> ProjectModel:
    project = ProjectModel(name=name, project_type=ProjectType.SAMPLE_PACK.value)
    session.add(project)
    session.commit()
    return project


class TestSanitizePath:
    def test_empty_and_blank(self):
        assert _sanitize_path("") == "unknown"
        assert _sanitize_path(None) == "unknown"

    def test_alnum_space_dash_underscore_kept(self):
        assert _sanitize_path("My Kit_v2-x") == "My Kit_v2-x"

    def test_special_chars_become_underscores(self):
        assert _sanitize_path("a/b\\c:d") == "a_b_c_d"
        assert _sanitize_path("...") == "___"

    def test_strip(self):
        assert _sanitize_path("  pad  ") == "pad"


class TestProjectOr404:
    def test_missing_project_404(self, client: TestClient):
        response = client.get("/projects/99999999/manifest/builder")
        assert response.status_code == 404
        assert response.json()["message"] == "Project not found"

    def test_non_kit_redirects_to_dashboard(self, client: TestClient, session: Session):
        pack = _pack(session)
        for url in (
            f"/projects/{pack.id}/manifest/builder",
            f"/projects/{pack.id}/manifest/status",
        ):
            response = client.get(url, follow_redirects=False)
            assert response.status_code == 303
            assert response.headers["location"] == f"/projects/{pack.id}"

    def test_non_kit_post_routes_rejected(self, client: TestClient, session: Session):
        pack = _pack(session)
        response = client.post(
            f"/projects/{pack.id}/manifest/builder",
            data={"rules_json": "[]"},
            follow_redirects=False,
        )
        assert response.status_code == 303
        response = client.post(
            f"/projects/{pack.id}/manifest/fulfill/1",
            data={"render_config_id": 1},
            follow_redirects=False,
        )
        assert response.status_code == 303
        response = client.post(
            f"/projects/{pack.id}/manifest/export", follow_redirects=False
        )
        assert response.status_code == 303


class TestManifestBuilder:
    def test_creates_manifest_on_first_load(self, client: TestClient, session: Session):
        project = _kit(session)
        response = client.get(f"/projects/{project.id}/manifest/builder")
        assert response.status_code == 200
        manifest = session.exec(
            select(ManifestModel).where(ManifestModel.project_id == project.id)
        ).one()
        assert manifest.project_id == project.id

    def test_submit_replaces_rules_not_appends(
        self, client: TestClient, session: Session
    ):
        project = _kit(session)
        manifest = ManifestModel(project_id=project.id)
        session.add(manifest)
        session.commit()
        session.add(
            ManifestRuleModel(
                manifest_id=manifest.id, name="old", required_tags_json="{}"
            )
        )
        session.commit()

        rules = [{"name": "new", "category": "Bass", "target_count": 3}]
        response = client.post(
            f"/projects/{project.id}/manifest/builder",
            data={"rules_json": json.dumps(rules)},
            follow_redirects=False,
        )
        assert response.status_code == 303
        assert response.headers["location"].endswith("/manifest/builder")

        rows = session.exec(
            select(ManifestRuleModel).where(
                ManifestRuleModel.manifest_id == manifest.id
            )
        ).all()
        assert len(rows) == 1
        assert rows[0].name == "new"
        assert rows[0].category == "Bass"
        assert rows[0].target_count == 3

    def test_submit_defaults(self, client: TestClient, session: Session):
        project = _kit(session)
        response = client.post(
            f"/projects/{project.id}/manifest/builder",
            data={"rules_json": json.dumps([{"name": "r"}])},
            follow_redirects=False,
        )
        assert response.status_code == 303
        rule = session.exec(
            select(ManifestRuleModel)
            .join(ManifestModel)
            .where(ManifestModel.project_id == project.id)
        ).one()
        assert rule.target_count == 1
        assert json.loads(rule.required_tags_json) == {}
        assert rule.category is None

    def test_submit_invalid_json_400(self, client: TestClient, session: Session):
        project = _kit(session)
        response = client.post(
            f"/projects/{project.id}/manifest/builder",
            data={"rules_json": "not json{"},
        )
        assert response.status_code == 400
        assert "Error saving manifest" in response.json()["detail"]

    def test_submit_invalid_json_rolls_back(
        self, client: TestClient, session: Session
    ):
        project = _kit(session)
        manifest = ManifestModel(project_id=project.id)
        session.add(manifest)
        session.commit()
        existing = ManifestRuleModel(
            manifest_id=manifest.id, name="keep", required_tags_json="{}"
        )
        session.add(existing)
        session.commit()

        response = client.post(
            f"/projects/{project.id}/manifest/builder",
            data={"rules_json": "{broken"},
        )
        assert response.status_code == 400
        session.expire_all()
        names = [
            r.name
            for r in session.exec(
                select(ManifestRuleModel).where(
                    ManifestRuleModel.manifest_id == manifest.id
                )
            ).all()
        ]
        assert names == ["keep"]


class TestFulfill:
    def test_missing_rule_value_error_404(self, client: TestClient, session: Session):
        project = _kit(session)
        with patch(
            "src.ui.manifest_routes.LoopOrchestrator"
        ) as orch_cls:
            orch_cls.return_value.fulfill_manifest_rule.side_effect = ValueError(
                "no such rule"
            )
            response = client.post(
                f"/projects/{project.id}/manifest/fulfill/1",
                data={"render_config_id": 1},
            )
        assert response.status_code == 404
        assert response.json()["message"] == "no such rule"

    def test_runtime_error_500(self, client: TestClient, session: Session):
        project = _kit(session)
        with patch("src.ui.manifest_routes.LoopOrchestrator") as orch_cls:
            orch_cls.return_value.fulfill_manifest_rule.side_effect = RuntimeError(
                "midi dead"
            )
            response = client.post(
                f"/projects/{project.id}/manifest/fulfill/1",
                data={"render_config_id": 1},
            )
        assert response.status_code == 500
        assert response.json()["detail"] == "midi dead"

    def test_success_redirects_to_status(self, client: TestClient, session: Session):
        project = _kit(session)
        with patch("src.ui.manifest_routes.LoopOrchestrator") as orch_cls:
            orch = orch_cls.return_value
            response = client.post(
                f"/projects/{project.id}/manifest/fulfill/7",
                data={"render_config_id": 9},
                follow_redirects=False,
            )
        assert response.status_code == 303
        assert response.headers["location"].endswith("/manifest/status")
        orch.fulfill_manifest_rule.assert_called_once_with(
            project_id=project.id, rule_id=7, render_config_id=9
        )


class TestExport:
    def test_value_error_400(self, client: TestClient, session: Session):
        project = _kit(session)
        with patch(
            "src.ui.manifest_routes.ConstructionKitExporter"
        ) as exp_cls:
            exp_cls.return_value.export_kit.side_effect = ValueError("nothing to export")
            response = client.post(f"/projects/{project.id}/manifest/export")
        assert response.status_code == 400
        assert response.json()["detail"] == "nothing to export"

    def test_oserror_500(self, client: TestClient, session: Session):
        project = _kit(session)
        with patch("src.ui.manifest_routes.ConstructionKitExporter") as exp_cls:
            exp_cls.return_value.export_kit.side_effect = OSError("disk full")
            response = client.post(f"/projects/{project.id}/manifest/export")
        assert response.status_code == 500
        assert response.json()["detail"] == "disk full"

    def test_success_returns_zip(self, client: TestClient, session: Session, tmp_path):
        project = _kit(session)
        zf = tmp_path / "kit.zip"
        zf.write_bytes(b"PK\x03\x04fake")
        with patch("src.ui.manifest_routes.ConstructionKitExporter") as exp_cls:
            exp_cls.return_value.export_kit.return_value = str(zf)
            response = client.post(f"/projects/{project.id}/manifest/export")
        assert response.status_code == 200
        assert response.content[:2] == b"PK"
        assert "kit.zip" in response.headers.get("content-disposition", "")
        exp_cls.return_value.export_kit.assert_called_once()
        args = exp_cls.return_value.export_kit.call_args
        assert args[0][0] == project.id
        assert args[0][1].endswith("kit_kit.zip")


class TestManifestStatus:
    def test_status_context(self, client: TestClient, session: Session):
        project = _kit(session)
        with patch(
            "src.ui.manifest_routes.ManifestEvaluator"
        ) as ev_cls:
            ev_cls.return_value.evaluate_project.return_value = {"rules": []}
            response = client.get(f"/projects/{project.id}/manifest/status")
        assert response.status_code == 200
        ev_cls.return_value.evaluate_project.assert_called_once_with(project.id)


@pytest.mark.usefixtures("session")
class TestDataRouteTitles:
    def test_recording_title_includes_name(
        self, client: TestClient, session: Session
    ):
        from src.database.models import RecordingModel

        project = _pack(session, "titled")
        rec = RecordingModel(
            name="Rec Title", project_id=project.id, file_path="/r.wav"
        )
        session.add(rec)
        session.commit()
        response = client.get(f"/ui/projects/{project.id}/recordings/{rec.id}")
        assert response.status_code == 200
        assert "Recording - Rec Title" in response.text

    def test_sample_title_includes_id(self, client: TestClient, session: Session):
        from src.database.models import RecordingModel, SampleModel

        project = _pack(session, "titled2")
        rec = RecordingModel(
            name="r", project_id=project.id, file_path="/r.wav"
        )
        session.add(rec)
        session.commit()
        sample = SampleModel(name="s", recording_id=rec.id, file_path="/s.wav")
        session.add(sample)
        session.commit()
        response = client.get(f"/ui/projects/{project.id}/samples/{sample.id}")
        assert response.status_code == 200
        assert "Sample - s" in response.text


