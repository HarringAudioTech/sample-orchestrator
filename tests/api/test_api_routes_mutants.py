"""Contract and mutant-killing tests for src/api/routes.py."""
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
