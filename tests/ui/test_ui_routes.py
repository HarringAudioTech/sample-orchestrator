"""
Integration tests for UI routes, specifically focused on the dashboard rendering.
Migrated to FastAPI and SQLModel.
"""

from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from src.database.models import ProjectModel, ProjectType, RecordingModel

# --- UI Route Tests ---


def test_ui_root_route(client: TestClient):
    """Test the UI root route (/) loads properly."""
    response = client.get("/")
    assert response.status_code == 200
    assert "My Projects" in response.text


def test_dashboard_not_found(client: TestClient):
    """Test the dashboard returns 404 when project ID doesn't exist."""
    response = client.get("/projects/99999")
    assert response.status_code == 404


def test_dashboard_loads_with_project(client: TestClient, session: Session):
    """Test the dashboard loads properly when a valid project ID is provided."""
    # Create a test project
    project = ProjectModel(
        name="Test Project", project_type=ProjectType.SAMPLE_PACK.value
    )
    session.add(project)
    session.commit()

    response = client.get(f"/projects/{project.id}")
    assert response.status_code == 200
    assert "Test Project" in response.text


def test_dashboard_shows_project_description(client: TestClient, session: Session):
    """Test the dashboard displays project description when available."""
    # Create a test project with a description
    project = ProjectModel(
        name="Project with Description",
        project_type=ProjectType.SAMPLE_PACK.value,
        description="This is a test project description",
    )
    session.add(project)
    session.commit()

    response = client.get(f"/projects/{project.id}")
    assert response.status_code == 200
    assert "This is a test project description" in response.text


def test_dashboard_shows_default_description_message(
    client: TestClient, session: Session
):
    """Test the dashboard displays default message when no project description is available."""
    # Create a test project without a description
    project = ProjectModel(
        name="Project without Description", project_type=ProjectType.SAMPLE_PACK.value
    )
    session.add(project)
    session.commit()

    response = client.get(f"/projects/{project.id}")
    assert response.status_code == 200
    # Update expectation based on new UI templates
    assert (
        "No description provided" in response.text
        or "Sonic masterpiece" in response.text
    )


def test_dashboard_shows_recordings(client: TestClient, session: Session):
    """Test the dashboard displays recordings associated with the project."""
    # Create a test project
    project = ProjectModel(
        name="Project with Recordings", project_type=ProjectType.SAMPLE_PACK.value
    )
    session.add(project)
    session.commit()

    # Add recordings to the project
    recording1 = RecordingModel(
        name="Test Recording 1",
        project_id=project.id,
        file_path="/path/to/recording1.wav",
    )
    recording2 = RecordingModel(
        name="Test Recording 2",
        project_id=project.id,
        file_path="/path/to/recording2.wav",
    )
    session.add(recording1)
    session.add(recording2)
    session.commit()

    response = client.get(f"/projects/{project.id}")
    assert response.status_code == 200
    assert "Test Recording 1" in response.text
    assert "Test Recording 2" in response.text


def test_dashboard_xss_protection(client: TestClient, session: Session):
    """Test that the dashboard properly escapes HTML in project names to prevent XSS."""
    # Create a test project with potentially dangerous HTML in the name
    special_name = "Project with <script>alert('XSS')</script> & \"quotes\""
    project = ProjectModel(
        name=special_name, project_type=ProjectType.SAMPLE_PACK.value
    )
    session.add(project)
    session.commit()

    response = client.get(f"/projects/{project.id}")
    assert response.status_code == 200

    # The raw script tags should not be present in the response
    assert "<script>alert('XSS')</script>" not in response.text
    # Check for escaped version (Jinja2 does this by default)
    assert "&lt;script&gt;" in response.text


def test_dashboard_with_unicode_chars(client: TestClient, session: Session):
    """Test that the dashboard properly handles project names with Unicode characters."""
    # Create a test project with Unicode characters in the name
    unicode_name = "Projet de Test Français (éàçüö)"
    project = ProjectModel(
        name=unicode_name, project_type=ProjectType.SAMPLE_PACK.value
    )
    session.add(project)
    session.commit()

    response = client.get(f"/projects/{project.id}")
    assert response.status_code == 200
    assert unicode_name in response.text


def test_create_project_form_loads(client: TestClient):
    """Test that the create project form page loads correctly."""
    response = client.get("/projects/new")
    assert response.status_code == 200
    assert "Create Project" in response.text
    assert "Project Name" in response.text
    assert "<form" in response.text


def test_styleguide_loads(client: TestClient):
    """Test that the styleguide page loads correctly."""
    response = client.get("/styleguide")
    assert response.status_code == 200
    assert "Design System Styleguide" in response.text


class UIElements(HTMLParser):
    """Collect rendered elements without coupling tests to CSS classes."""

    def __init__(self) -> None:
        """Initialize the element collection."""
        super().__init__()
        self.elements: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Record each element and its attributes."""
        self.elements.append((tag, dict(attrs)))


@pytest.mark.parametrize(
    "path", ["/", "/projects/new", "/configs/generation", "/configs/rendering"]
)
def test_shared_accessible_shell(client: TestClient, path: str) -> None:
    """Every top-level page has a consistent theme and navigable landmark."""
    response = client.get(path)
    assert response.status_code == 200
    page = UIElements()
    page.feed(response.text)
    assert ("html", {"lang": "en", "data-theme": "studio"}) in page.elements
    assert any(
        tag == "main" and attrs.get("id") == "main-content"
        for tag, attrs in page.elements
    )
    assert any(
        tag == "a" and attrs.get("href") == "#main-content"
        for tag, attrs in page.elements
    )
    assert any(
        tag == "nav" and attrs.get("aria-label") == "Primary"
        for tag, attrs in page.elements
    )
    assert "theme-controller" not in response.text
    assert "localStorage" not in response.text


def test_creation_fields_have_accessible_labels(client: TestClient) -> None:
    """Reusable form fields expose labels and descriptive help text."""
    page = UIElements()
    page.feed(client.get("/projects/new").text)
    for name in ("project_name", "project_type", "project_description"):
        assert any(
            tag == "label" and attrs.get("for") == name for tag, attrs in page.elements
        )
        assert any(attrs.get("id") == name for _, attrs in page.elements)
    assert any(
        attrs.get("aria-describedby") == "project_name-help"
        for _, attrs in page.elements
    )


def test_project_navigation_on_import(client: TestClient, session: Session) -> None:
    """Project navigation persists even on routes without a project context object."""
    project = ProjectModel(name="Navigation Project", project_type="sample_pack")
    session.add(project)
    session.commit()
    page = UIElements()
    page.feed(client.get(f"/projects/{project.id}/import_audio").text)
    assert any(
        tag == "nav" and attrs.get("aria-label") == "Project"
        for tag, attrs in page.elements
    )
    assert any(
        tag == "a"
        and attrs.get("href", "").endswith(f"/projects/{project.id}/import_audio")
        and attrs.get("aria-current") == "page"
        for tag, attrs in page.elements
    )
