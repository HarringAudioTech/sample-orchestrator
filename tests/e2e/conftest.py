"""Fixtures for browser-level end-to-end tests.

A real uvicorn server is started in a subprocess on an ephemeral port with an
isolated SQLite database, and pytest-playwright drives a real Chromium browser
against it. External hardware/midi libraries are stubbed out in the server
process exactly as in tests/conftest.py.
"""

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()
FIXTURES_DIR = PROJECT_ROOT / "fixtures"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def live_server(tmp_path_factory):
    """Start the real app under uvicorn on an ephemeral port; yields base URL."""
    tmp = tmp_path_factory.mktemp("e2e")
    db_path = tmp / "e2e.db"
    port = _free_port()

    runner = tmp / "run_server.py"
    runner.write_text(
        "import sys, unittest.mock as _m\n"
        "sys.modules.setdefault('patchlab', _m.MagicMock())\n"
        "sys.modules.setdefault('soundcard', _m.MagicMock())\n"
        "sys.modules.setdefault('mido', _m.MagicMock())\n"
        "sys.modules.setdefault('mido.ports', _m.MagicMock())\n"
        "import uvicorn\n"
        f"uvicorn.run('src.app:app', host='127.0.0.1', port={port}, log_level='warning')\n"
    )

    env = {
        **os.environ,
        "DATABASE_URL": f"sqlite:///{db_path}",
        "PYTHONPATH": str(PROJECT_ROOT),
    }
    log_file = open(tmp / "server.log", "w")
    proc = subprocess.Popen(
        [sys.executable, str(runner)],  # same interpreter as pytest venv
        cwd=PROJECT_ROOT,
        env=env,
        stdout=log_file,
        stderr=log_file,
    )
    base_url = f"http://127.0.0.1:{port}"

    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            log_file.close()
            raise RuntimeError(
                f"E2E server exited during startup; log:\n{(tmp / 'server.log').read_text()[-4000:]}"
            )
        try:
            urllib.request.urlopen(base_url + "/", timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    else:
        proc.kill()
        log_file.close()
        raise RuntimeError(
            f"E2E server did not become ready in time; log:\n{(tmp / 'server.log').read_text()[-4000:]}"
        )

    yield base_url

    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


@pytest.fixture
def created_project(live_server):
    """Create a project through the public API; returns its id."""

    import json

    req = urllib.request.Request(
        live_server + "/api/projects",
        data=json.dumps(
            {"name": "E2E Seed Project", "project_type": "sample_pack"}
        ).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read())["id"]
