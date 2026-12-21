"""Mutant-killing tests for src/app.py — exact-value contracts."""
from fastapi.testclient import TestClient

from src.app import app


class TestAppMetadata:
    def test_title_description_version(self):
        assert app.title == "Sample Orchestrator"
        assert app.version == "2.0.0"
        assert (
            app.description
            == "Modern audio sample management and processing API"
        )


class TestStaticMount:
    def test_static_mount_name_and_path(self):
        mounts = {getattr(r, "name", None): r.path for r in app.routes}
        assert mounts.get("static") == "/static"


class TestCorsExact:
    def test_cors_options(self):
        cors = [m for m in app.user_middleware if "CORSMiddleware" in str(m.cls)]
        assert len(cors) == 1
        opts = cors[0].kwargs
        assert opts["allow_origins"] == ["*"]
        assert opts["allow_credentials"] is True
        assert opts["allow_methods"] == ["*"]
        assert opts["allow_headers"] == ["*"]


class TestErrorHandlers:
    def test_404_preserves_http_detail(self, client: TestClient):
        resp = client.get("/api/projects/99999999")
        assert resp.status_code == 404
        body = resp.json()
        assert body["error"] == "Not Found"
        assert body["message"] == "Project not found"

    def test_404_generic_route_uses_fallback(self, client: TestClient):
        resp = client.get("/definitely-not-a-route-xyz")
        assert resp.status_code == 404
        body = resp.json()
        assert body["error"] == "Not Found"
        assert body["message"] == "Not Found"

    def test_500_handler_dispatch_and_body(self, monkeypatch):
        """An unhandled route error must produce the custom JSON 500 body."""
        monkeypatch.setattr(
            "src.api.routes.select",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.get("/api/configs/generation")
        assert resp.status_code == 500
        assert resp.json() == {
            "error": "Internal Server Error",
            "message": "An unexpected error occurred.",
        }

    def test_500_handler_http_detail_preserved(self):
        import asyncio
        import threading

        from starlette.exceptions import HTTPException as StarletteHTTPException

        from src.app import internal_server_error_handler

        exc = StarletteHTTPException(500, detail="specific boom")
        result: list = []

        def run():
            result.append(
                asyncio.run(internal_server_error_handler(None, exc))
            )

        t = threading.Thread(target=run)
        t.start()
        t.join(30)
        import json

        assert json.loads(result[0].body) == {
            "error": "Internal Server Error",
            "message": "specific boom",
        }


class TestUploadDirs:
    def test_folder_constants(self):
        from src.app import PROJECT_ROOT, SAMPLES_BASE_DIR, UPLOAD_FOLDER

        assert UPLOAD_FOLDER.name == "uploads"
        assert UPLOAD_FOLDER.parent.name == "data"
        assert UPLOAD_FOLDER.parent.parent == PROJECT_ROOT
        assert SAMPLES_BASE_DIR.name == "projects"
        assert SAMPLES_BASE_DIR.parent.name == "data"
