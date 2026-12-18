"""User-agent (real browser) end-to-end tests for the web UI.

These run against a live uvicorn server (see conftest.py) with a real
Chromium browser, exercising the actual rendered pages, forms and navigation -
not just HTTP responses. Real audio fixtures are used for upload/processing
flows.
"""

from pathlib import Path

import httpx
import pytest
from playwright.sync_api import Page, expect

FIXTURES = Path(__file__).parent.parent.parent / "fixtures"
SNARE = FIXTURES / "oneshots" / "WAEDMM Snare1.wav"


@pytest.fixture
def uploaded_recording(live_server, created_project):
    """Upload a real fixture file to the seed project via the API; return recording id."""
    with open(SNARE, "rb") as fh:
        resp = httpx.post(
            f"{live_server}/api/projects/{created_project}/recordings",
            data={"name": "E2E Snare"},
            files={"file": (SNARE.name, fh, "audio/wav")},
            timeout=30,
        )
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


class TestProjectBrowsing:
    def test_home_page_lists_projects(self, page: Page, live_server, created_project):
        page.goto(live_server + "/")
        assert page.locator("text=My Projects").count() >= 1
        assert page.locator("text=E2E Seed Project").count() >= 1

    def test_dashboard_404_for_unknown_project(self, page: Page, live_server):
        resp = page.goto(live_server + "/projects/99999")
        assert resp.status == 404


class TestProjectCreation:
    def test_create_project_via_form(self, page: Page, live_server):
        """Full form flow: fill name/description/type -> submit -> dashboard."""
        page.goto(live_server + "/projects/new")

        page.fill('input[name="project_name"]', "Browser Created Project")
        page.fill('textarea[name="project_description"]', "Made by Playwright")
        page.select_option('select[name="project_type"]', value="virtual_instrument")

        page.click('button[type="submit"]:has-text("Create Project")')

        # Should land on the project dashboard showing our input
        page.wait_for_url("**/projects/*")
        assert "/projects/new" not in page.url
        assert page.locator("text=Browser Created Project").count() >= 1
        assert page.locator("text=Made by Playwright").count() >= 1

    def test_empty_name_blocked_by_form(self, page: Page, live_server):
        """Required field prevents submission while name is empty."""
        page.goto(live_server + "/projects/new")
        page.click('button[type="submit"]:has-text("Create Project")')
        # HTML5 validation: still on the form, name input marked invalid
        assert "/projects/new" in page.url

    def test_new_project_appears_in_project_list(
        self, page: Page, live_server, created_project
    ):
        page.goto(live_server + "/")
        assert page.locator("text=E2E Seed Project").count() >= 1


class TestAudioImport:
    def test_import_page_renders(self, page: Page, live_server, created_project):
        """The import page must render (previously 500 on a bad url_for)."""
        resp = page.goto(live_server + f"/projects/{created_project}/import_audio")
        assert resp.status == 200
        assert page.locator('input[name="name"]').count() == 1
        assert page.locator('input[name="file"]').count() == 1

    def test_upload_audio_via_form(self, page: Page, live_server, created_project):
        """Upload a real fixture file through the real form; verify it persists."""
        page.goto(live_server + f"/projects/{created_project}/import_audio")

        page.fill('input[name="name"]', "Form Uploaded Snare")
        page.set_input_files('input[name="file"]', str(SNARE))
        page.click('button[type="submit"]')

        page.wait_for_load_state()
        # Dashboard should now list the recording
        page.goto(live_server + f"/projects/{created_project}")
        assert page.locator("text=Form Uploaded Snare").count() >= 1

    def test_view_recording_page(
        self, page: Page, live_server, created_project, uploaded_recording
    ):
        page.goto(
            f"{live_server}/ui/projects/{created_project}/recordings/{uploaded_recording}"
        )
        assert page.locator("text=E2E Snare").count() >= 1

    def test_recording_404_for_other_project(
        self, page: Page, live_server, uploaded_recording
    ):
        """A recording must not be viewable under a different project."""
        other = httpx.post(
            live_server + "/api/projects",
            json={"name": "Other", "project_type": "sample_pack"},
            timeout=10,
        ).json()["id"]
        resp = page.goto(
            f"{live_server}/ui/projects/{other}/recordings/{uploaded_recording}"
        )
        assert resp.status == 404


class TestProcessingFlow:
    def test_process_page_and_workflow_run(
        self, page: Page, live_server, created_project, uploaded_recording
    ):
        """Full pipeline: open process page -> run workflow -> samples listed."""
        page.goto(
            f"{live_server}/projects/{created_project}/recordings/{uploaded_recording}/process"
        )
        # Page must render the workflow dropdown with registered workflows
        select = page.locator('select[name="workflow_name"]')
        expect(select).to_be_visible()
        select.select_option(value="sample_pack_workflow")

        page.click('button[type="submit"]:has-text("Run Workflow")')

        # Redirects to the recording page which lists produced samples
        page.wait_for_url("**/recordings/*", timeout=60000)
        assert page.locator("td").count() >= 1


class TestConditionalUI:
    def test_dspreset_button_only_for_virtual_instrument(
        self, page: Page, live_server, created_project
    ):
        """DSPreset Settings button shown only for virtual_instrument projects."""
        vi = httpx.post(
            live_server + "/api/projects",
            json={"name": "VI Project", "project_type": "virtual_instrument"},
            timeout=10,
        ).json()["id"]

        page.goto(live_server + f"/projects/{vi}")
        assert page.locator("text=DSPreset Settings").count() >= 1

        page.goto(live_server + f"/projects/{created_project}")
        assert page.locator("text=DSPreset Settings").count() == 0


class TestLoopGenerationUI:
    def test_loop_generation_page_renders(
        self, page: Page, live_server, created_project
    ):
        resp = page.goto(
            live_server + f"/projects/{created_project}/loop_generation"
        )
        assert resp.status == 200
        assert page.locator('select[name="gen_config_id"]').count() == 1
        assert page.locator('select[name="render_config_id"]').count() == 1

    def test_create_gen_config_via_form(
        self, page: Page, live_server, created_project
    ):
        """New MIDI config via the edit form appears in the dropdown."""
        page.goto(
            live_server + f"/projects/{created_project}/loop_generation"
        )
        page.click('a[href*="configs/generation"]:has-text("New")')
        page.fill('input[name="name"]', "E2E Gen Config")
        page.fill('input[name="tempo"]', "115")
        page.click('button[type="submit"]')

        # Redirected back to loop generation; config appears in the select
        page.wait_for_url("**/loop_generation")
        option = page.locator('select[name="gen_config_id"] option:has-text("E2E Gen Config")')
        expect(option).to_have_count(1)
