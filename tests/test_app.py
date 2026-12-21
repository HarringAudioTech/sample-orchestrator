"""Contract tests for src/app.py wiring and lifecycle."""
import asyncio
import threading
from collections.abc import Coroutine
from typing import Any

from fastapi.routing import Mount


def _run_coro(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run a coroutine to completion on a dedicated thread.

    pytest-playwright's sync API keeps a dispatcher loop running in the main
    thread, which makes bare ``asyncio.run`` raise ``RuntimeError``. Running
    the coroutine on a fresh thread sidesteps that entirely.
    """
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001 - re-raised in caller thread
            box["error"] = exc

    thread = threading.Thread(target=target)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")


class TestAppWiring:
    def test_routers_mounted(self):
        from src.app import app

        paths = {getattr(r, "path", "") for r in app.routes}
        for expected in (
            "/api/projects",
            "/projects/create",
            "/projects/{project_id}/manifest/builder",
            "/ui/projects/{project_id}/recordings/{recording_id}",
        ):
            assert expected in paths, f"missing route {expected}"

    def test_static_mounted(self):
        from src.app import app

        mounts = [r for r in app.routes if isinstance(r, Mount)]
        assert any(m.path == "/static" for m in mounts)

    def test_cors_middleware(self):
        from src.app import app

        cors = [m for m in app.user_middleware if "CORSMiddleware" in str(m.cls)]
        assert cors


class TestLifespan:
    def test_startup_creates_directories_and_db(self, tmp_path, monkeypatch):
        import src.app as app_module

        uploads = tmp_path / "data" / "up"
        samples = tmp_path / "data" / "proj"
        monkeypatch.setattr(app_module, "UPLOAD_FOLDER", uploads)
        monkeypatch.setattr(app_module, "SAMPLES_BASE_DIR", samples)

        calls = []
        monkeypatch.setattr(
            app_module, "init_db", lambda: calls.append("init")
        )

        async def run():
            async with app_module.lifespan(app_module.app):
                return "inside"

        assert _run_coro(run()) == "inside"
        assert uploads.is_dir()
        assert samples.is_dir()
        assert calls == ["init"]

class TestErrorHandlers:
    def test_404_handler_shape(self):
        from starlette.exceptions import HTTPException as StarletteHTTPException

        from src.app import not_found_exception_handler

        exc = StarletteHTTPException(404, detail="Not Found")
        response = _run_coro(not_found_exception_handler(None, exc))
        assert response.status_code == 404
        assert response.body

    def test_500_handler_shape(self):
        from src.app import internal_server_error_handler

        response = _run_coro(internal_server_error_handler(None, Exception()))
        assert response.status_code == 500
