"""
Integration tests for the loop generation UI routes.

The LoopOrchestrator is mocked at the hardware boundary: its
capture_loop_batch_with_config method drives MIDI output, synth rendering
and audio capture, none of which exist in the test environment.
"""
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from sqlmodel import Session

from src.database.models import (
    LoopGenerationConfigModel,
    LoopRenderingConfigModel,
    ProjectModel,
    ProjectType,
)


def create_project(session: Session) -> ProjectModel:
    """Creates a virtual instrument project."""
    project = ProjectModel(
        name="VI", project_type=ProjectType.VIRTUAL_INSTRUMENT.value
    )
    session.add(project)
    session.commit()
    return project


def create_configs(session: Session) -> tuple[int, int]:
    """Creates one generation and one rendering config; returns their ids."""
    gen = LoopGenerationConfigModel(name="gen")
    render = LoopRenderingConfigModel(name="render", midi_port="hw")
    session.add_all([gen, render])
    session.commit()
    return gen.id, render.id


def test_run_loop_generation_calls_orchestrator(
    client: TestClient, session: Session
):
    """The form POST drives LoopOrchestrator.capture_loop_batch_with_config."""
    project = create_project(session)
    gen_id, render_id = create_configs(session)

    with patch("src.ui.routes.LoopOrchestrator") as mock_cls:
        orchestrator = MagicMock()
        mock_cls.return_value = orchestrator
        response = client.post(
            f"/projects/{project.id}/loop_generation",
            data={
                "batch_label": "batch_a",
                "gen_config_id": str(gen_id),
                "render_config_id": str(render_id),
                "count": "3",
            },
            follow_redirects=False,
        )

    assert response.status_code == 303
    orchestrator.capture_loop_batch_with_config.assert_called_once_with(
        project_id=project.id,
        batch_label="batch_a",
        count=3,
        gen_config_id=gen_id,
        render_config_id=render_id,
    )


def test_run_loop_generation_bad_config_returns_400(
    client: TestClient, session: Session
):
    """A config id the orchestrator rejects surfaces as HTTP 400."""
    project = create_project(session)

    with patch("src.ui.routes.LoopOrchestrator") as mock_cls:
        orchestrator = MagicMock()
        orchestrator.capture_loop_batch_with_config.side_effect = ValueError(
            "generation config not found"
        )
        mock_cls.return_value = orchestrator
        response = client.post(
            f"/projects/{project.id}/loop_generation",
            data={
                "batch_label": "b",
                "gen_config_id": "999",
                "render_config_id": "999",
                "count": "1",
            },
        )

    assert response.status_code == 400
    assert "generation config not found" in response.text


def test_run_loop_generation_hardware_failure_returns_500(
    client: TestClient, session: Session
):
    """A capture failure surfaces as HTTP 500, not a silent success."""
    project = create_project(session)
    gen_id, render_id = create_configs(session)

    with patch("src.ui.routes.LoopOrchestrator") as mock_cls:
        orchestrator = MagicMock()
        orchestrator.capture_loop_batch_with_config.side_effect = RuntimeError(
            "midi port unavailable"
        )
        mock_cls.return_value = orchestrator
        response = client.post(
            f"/projects/{project.id}/loop_generation",
            data={
                "batch_label": "b",
                "gen_config_id": str(gen_id),
                "render_config_id": str(render_id),
                "count": "1",
            },
        )

    assert response.status_code == 500
    assert "midi port unavailable" in response.text


def test_run_loop_generation_missing_project_404(
    client: TestClient, session: Session
):
    """Posting to a nonexistent project returns 404 without capturing."""
    with patch("src.ui.routes.LoopOrchestrator") as mock_cls:
        response = client.post(
            "/projects/9999/loop_generation",
            data={
                "batch_label": "b",
                "gen_config_id": "1",
                "render_config_id": "1",
                "count": "1",
            },
        )
    assert response.status_code == 404
    mock_cls.assert_not_called()
