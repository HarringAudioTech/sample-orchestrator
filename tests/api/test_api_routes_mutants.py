"""Contract and mutant-killing tests for src/api/routes.py."""
import asyncio
import threading
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from sqlmodel import Session, select

from src.database.models import (
    LoopGenerationConfigModel,
    ProjectModel,
    ProjectType,
)


def _project(session: Session, ptype=ProjectType.SAMPLE_PACK) -> ProjectModel:
    project = ProjectModel(name="api-proj", project_type=ptype.value)
    session.add(project)
    session.commit()
    return project


class TestCreateProject:
    def test_creates_directory_structure(
        self, client: TestClient, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(
            "src.core.project_manager.ProjectManager.get_project_dir",
            classmethod(lambda cls, pid, cfg=None: tmp_path / f"project_{pid}"),
        )

        def create(pid, ptype, app_config=None, base_dir=None):
            from src.core.project_manager import ProjectManager

            return ProjectManager.__dict__["create_project_directory"]

        created = []

        class PM:
            @staticmethod
            def create_project_directory(project_id, project_type, app_config=None):
                created.append((project_id, project_type))
                from src.core.project_manager import ProjectManager as RealPM

                return RealPM.create_project_directory(
                    project_id, project_type, app_config, base_dir=tmp_path
                )

        monkeypatch.setattr("src.api.routes.ProjectManager", PM)
        response = client.post(
            "/api/projects",
            json={"name": "API Pack", "project_type": "sample_pack"},
        )
        assert response.status_code == 201
        pid = response.json()["id"]
        assert created == [(pid, "sample_pack")]
        assert (tmp_path / f"project_{pid}" / "samples").is_dir()

    def test_rejects_invalid_project_type(self, client: TestClient):
        response = client.post(
            "/api/projects",
            json={"name": "Bad", "project_type": "nonsense"},
        )
        assert response.status_code == 422

    def test_rejects_missing_name(self, client: TestClient):
        response = client.post(
            "/api/projects", json={"project_type": "sample_pack"}
        )
        assert response.status_code == 422

    def test_directory_creation_failure_rolls_back_project(
        self, client: TestClient, session: Session, monkeypatch
    ):
        """A failed create_project_directory must not leave a committed project."""

        def fail(project_id, project_type, app_config=None, base_dir=None):
            raise ValueError("disk full")

        class PM:
            create_project_directory = staticmethod(fail)

        monkeypatch.setattr("src.api.routes.ProjectManager", PM)
        before = session.exec(select(ProjectModel)).all()
        response = client.post(
            "/api/projects",
            json={"name": "doomed", "project_type": "sample_pack"},
        )
        assert response.status_code == 400
        assert "disk full" in response.text
        after = session.exec(select(ProjectModel)).all()
        assert [p.id for p in after] == [p.id for p in before]
        assert all(p.name != "doomed" for p in after)

    def test_error_details_exact(self, client: TestClient):
        resp = client.post(
            "/api/projects",
            json={"name": "", "project_type": "sample_pack"},
        )
        assert resp.status_code == 422
        assert resp.json()["detail"] == "Project name is required"

        resp = client.post(
            "/api/projects",
            json={"name": "x", "project_type": "nonsense"},
        )
        assert resp.status_code == 422
        assert resp.json()["detail"] == "Invalid project type"

        resp = client.get("/api/projects/99999999")
        assert resp.status_code == 404
        assert resp.json()["message"] == "Project not found"

        resp = client.post(
            "/api/projects/99999999/recordings",
            data={"name": "x"},
            files={"file": ("a.wav", BytesIO(b"x"), "audio/wav")},
        )
        assert resp.status_code == 404
        assert resp.json()["message"] == "Project not found"

        resp = client.get("/api/projects/99999999/recordings")
        assert resp.status_code == 404
        assert resp.json()["message"] == "Project not found"

        project_resp = client.post(
            "/api/projects",
            json={"name": "det-test", "project_type": "sample_pack"},
        )
        assert project_resp.json()["id"] is not None
        resp = client.get("/api/projects")
        assert resp.status_code == 200


class TestOpenApiTags:
    def test_router_tags_in_openapi(self, client: TestClient):
        spec = client.get("/openapi.json").json()
        path_tags = set()
        for path in spec["paths"].values():
            for op in path.values():
                path_tags.update(op.get("tags", []))
        assert "Projects" in path_tags
        assert "Configurations" in path_tags

    def test_created_project_fields_returned(self, client: TestClient):
        response = client.post(
            "/api/projects",
            json={"name": "fields", "project_type": "sample_pack"},
        )
        assert response.status_code == 201
        body = response.json()
        assert body["name"] == "fields"
        assert body["project_type"] == "sample_pack"
        assert body["id"] is not None


class TestListProjects:
    def test_filter_by_project_type(self, client: TestClient, session: Session):
        _project(session, ProjectType.SAMPLE_PACK)
        _project(session, ProjectType.VIRTUAL_INSTRUMENT)
        response = client.get(
            "/api/projects", params={"project_type": "virtual_instrument"}
        )
        assert response.status_code == 200
        types = {p["project_type"] for p in response.json()}
        assert types == {"virtual_instrument"}

    def test_list_all(self, client: TestClient, session: Session):
        _project(session)
        response = client.get("/api/projects")
        assert response.status_code == 200
        assert any(p["name"] == "api-proj" for p in response.json())

    def test_projects_ordered_newest_first(self, client: TestClient, session: Session):
        old = _project(session)
        old.name = "older"
        new = _project(session)
        new.name = "newer"
        session.commit()
        response = client.get("/api/projects")
        names = [p["name"] for p in response.json()]
        assert names.index("newer") < names.index("older")


class TestListRecordings:
    def test_missing_project_404(self, client: TestClient):
        response = client.get("/api/projects/424242/recordings")
        assert response.status_code == 404

    def test_lists_only_project_recordings(self, client: TestClient, session: Session):
        from src.database.models import RecordingModel

        project = _project(session)
        other = _project(session)
        session.add(
            RecordingModel(name="mine", project_id=project.id, file_path="/a.wav")
        )
        session.add(
            RecordingModel(name="not-mine", project_id=other.id, file_path="/b.wav")
        )
        session.commit()
        response = client.get(f"/api/projects/{project.id}/recordings")
        assert response.status_code == 200
        names = {r["name"] for r in response.json()}
        assert "mine" in names
        assert "not-mine" not in names


class TestRecordingUpload:
    def test_filename_path_traversal_sanitized(
        self, client: TestClient, session: Session, monkeypatch, tmp_path
    ):
        """A filename with directory components must not escape the upload dir."""
        project = _project(session)
        monkeypatch.chdir(tmp_path)

        captured = {}

        def fake_add(file_path, name):
            captured["file_path"] = file_path
            from src.database.models import RecordingModel

            r = RecordingModel(
                name=name, project_id=project.id, file_path=file_path
            )
            session.add(r)
            session.commit()
            return r

        monkeypatch.setattr(
            "src.core.project.Project.add_recording", lambda self, file_path, name: fake_add(file_path, name)
        )
        response = client.post(
            f"/api/projects/{project.id}/recordings",
            data={"name": "evil"},
            files={"file": ("../../pwned.wav", BytesIO(b"RIFF"), "audio/wav")},
        )
        assert response.status_code == 201
        path = Path(captured["file_path"])
        assert path.name == "pwned.wav"
        assert path.parent.name == f"project_{project.id}"

    def test_failed_recording_removes_uploaded_file(
        self, client: TestClient, session: Session, monkeypatch, tmp_path
    ):
        """When add_recording rejects the file, no orphaned upload remains."""
        project = _project(session)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "src.core.project.Project.add_recording",
            lambda self, file_path, name: (_ for _ in ()).throw(
                ValueError("bad audio")
            ),
        )
        response = client.post(
            f"/api/projects/{project.id}/recordings",
            data={"name": "bad"},
            files={"file": ("bad.wav", BytesIO(b"x"), "audio/wav")},
        )
        assert response.status_code == 400
        upload_dir = tmp_path / "data" / "uploads" / f"project_{project.id}"
        assert list(upload_dir.iterdir()) == []

    def test_recording_for_missing_project_404(self, client: TestClient):
        response = client.post(
            "/api/projects/424242/recordings",
            data={"name": "x"},
            files={"file": ("a.wav", BytesIO(b"x"), "audio/wav")},
        )
        assert response.status_code == 404

    def test_unlink_tolerates_pre_deleted_upload(
        self, client: TestClient, session: Session, monkeypatch, tmp_path
    ):
        """If the uploaded file is already gone, cleanup must not raise."""
        from pathlib import Path

        project = _project(session)
        monkeypatch.chdir(tmp_path)

        def fake_add(self, file_path, name):
            Path(file_path).unlink()
            raise ValueError("bad audio")

        monkeypatch.setattr(
            "src.core.project.Project.add_recording", fake_add
        )
        response = client.post(
            f"/api/projects/{project.id}/recordings",
            data={"name": "bad"},
            files={"file": ("bad.wav", BytesIO(b"x"), "audio/wav")},
        )
        assert response.status_code == 400

    def test_unlink_missing_ok_direct(
        self, session: Session, monkeypatch, tmp_path
    ):
        """Cleanup unlink must tolerate a missing file (missing_ok=True)."""
        from fastapi import UploadFile

        from src.api.routes import add_project_recording

        project = _project(session)
        monkeypatch.chdir(tmp_path)

        def fake_add(self, file_path, name):
            Path(file_path).unlink()
            raise RuntimeError("explode")

        monkeypatch.setattr(
            "src.core.project.Project.add_recording", fake_add
        )
        upload = UploadFile(filename="bad.wav", file=BytesIO(b"x"))

        result: list = []

        def run():
            try:
                asyncio.run(
                    add_project_recording(project.id, "bad", upload, session)
                )
            except Exception as e:  # noqa: BLE001 - capture for assertion
                result.append(e)

        t = threading.Thread(target=run)
        t.start()
        t.join(30)
        assert len(result) == 1
        assert isinstance(result[0], RuntimeError)


class TestGenConfigApi:
    def test_create_and_list(self, client: TestClient):
        response = client.post(
            "/api/configs/generation", json={"name": "gen-1", "engine_id": "bass"}
        )
        assert response.status_code == 201
        assert response.json()["engine_id"] == "bass"
        listing = client.get("/api/configs/generation")
        assert listing.status_code == 200
        assert any(c["name"] == "gen-1" for c in listing.json())

    def test_list_empty(self, client: TestClient, session: Session):
        session.exec(select(LoopGenerationConfigModel)).all()
        assert client.get("/api/configs/generation").status_code == 200
