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

        page.wait_for_url("**/ui/projects/*/recordings/*", timeout=30000)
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
    @pytest.mark.parametrize("width", [320, 390, 768, 1280])
    def test_guided_loop_workbench(
        self, page: Page, live_server, created_project, uploaded_recording, width
    ):
        """Real processed audio repeats, edits re-render, and export preserves the bytes."""
        page.set_viewport_size({"width": width, "height": 900})
        base = (
            f"{live_server}/projects/{created_project}/recordings/{uploaded_recording}"
        )
        page.add_init_script("""
            window.actualLoopSources = [];
            const originalCreate = AudioContext.prototype.createBufferSource;
            AudioContext.prototype.createBufferSource = function(...args) {
                const source = originalCreate.apply(this, args);
                source.actualEnded = false;
                source.addEventListener('ended', () => { source.actualEnded = true; });
                window.actualLoopSources.push(source);
                return source;
            };
        """)
        page.goto(f"{base}/process")
        expect(page.locator("#processing_mode")).to_have_value("guided")
        expect(page.locator("#loop_max_bars")).to_have_value("4")
        expect(page.locator("#preview-plan")).to_be_enabled(timeout=60000)
        expect(page.locator("#source-waveform canvas").first).to_be_visible()
        expect(page.locator("#region-summary")).to_contain_text(
            "Searching full recording"
        )
        expect(page.locator('#source-waveform [data-excluded="true"]')).to_have_count(0)
        page.click("#preview-plan")
        expect(page.locator("#plan-status")).to_contain_text(
            "No loops found", timeout=60000
        )
        page.route(
            "**/plan",
            lambda route: route.fulfill(
                json={
                    "slices": [
                        {
                            "start_time": 0.02,
                            "end_time": 0.2,
                            "metadata": {
                                "confidence": 0.8,
                                "issues": ["Test seam warning"],
                            },
                        }
                    ]
                }
            ),
        )
        page.click("#preview-plan")
        expect(page.locator("#source-waveform [data-candidate]")).to_have_count(1)
        card_preview = page.locator('#planned-slices [data-loop-preview="0"]')
        expect(card_preview.locator("canvas").first).to_be_visible()
        seam_line = card_preview.locator('[data-seam-line="true"]')
        expect(seam_line).to_have_count(1)
        box = card_preview.bounding_box()
        seam_box = seam_line.bounding_box()
        assert box is not None and seam_box is not None
        assert (
            abs((seam_box["x"] + seam_box["width"] / 2) - (box["x"] + box["width"] / 2))
            <= 6.0
        )
        page.get_by_role("button", name="Audition loop 1").click()
        transport = page.locator("#loop-transport")
        expect(transport).to_have_attribute("data-looping", "true", timeout=30000)
        page.wait_for_function(
            "Number(document.getElementById('loop-transport').dataset.pass) >= 3"
        )
        assert page.evaluate(
            "window.actualLoopSources.length === 1 && window.actualLoopSources[0].loop && !window.actualLoopSources[0].actualEnded && window.actualLoopSources[0].loopEnd === window.actualLoopSources[0].buffer.duration"
        )
        expect(page.locator("#rendered-seam canvas").first).to_be_visible()
        expect(card_preview).to_have_attribute("data-source", "rendered")
        expect(card_preview.locator("canvas").first).to_be_visible()
        expect(card_preview.locator('[data-seam-line="true"]')).to_have_count(1)
        expect(page.locator("#planned-slices")).to_contain_text("Test seam warning")
        first_token = transport.get_attribute("data-render-token")
        start = page.get_by_role("slider", name="Loop start", exact=True)
        start.focus()
        start.press("ArrowRight")
        expect(page.locator("#planned-slices")).to_contain_text("boundaries edited")
        expect(transport).not_to_have_attribute(
            "data-render-token", first_token, timeout=30000
        )
        expect(transport).to_have_attribute("data-looping", "true")
        edited_token = transport.get_attribute("data-render-token")
        page.select_option("#loop-seam", "soft")
        expect(transport).not_to_have_attribute(
            "data-render-token", edited_token, timeout=30000
        )
        expect(transport).to_have_attribute("data-looping", "true")
        token = transport.get_attribute("data-render-token")
        actual_audio = httpx.get(f"{base}/audition/{token}").content
        page.click("#hear-seam")
        expect(transport).to_have_attribute("data-looping", "true")
        assert transport.get_attribute("data-render-token") == token
        page.click("#stop-loop")
        expect(transport).to_have_attribute("data-looping", "false")
        assert page.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth"
        )
        with page.expect_response("**/accept-loops") as accepted:
            page.get_by_role("button", name="Create selected loops for review").click()
        assert accepted.value.status == 200
        page.wait_for_url("**/recordings/*")
        samples = page.locator('a[href*="/samples/"]')
        expect(samples).to_have_count(1)
        sample_url = samples.first.get_attribute("href")
        exported = httpx.get(f"{sample_url}/audio")
        assert exported.content == actual_audio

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

        page.select_option("#processing_mode", value="advanced")
        page.click('button[type="submit"]:has-text("Run Workflow")')

        # Redirects to the recording page which lists produced samples
        page.wait_for_url("**/recordings/*", timeout=60000)
        assert page.locator("td").count() >= 1

    def test_submillisecond_boundaries_submit_without_invalidating_score(
        self, page: Page, live_server, created_project, uploaded_recording
    ):
        """6-decimal planned bounds pass native validation and keep scores on no-op change."""
        base = (
            f"{live_server}/projects/{created_project}/recordings/{uploaded_recording}"
        )
        page.route(
            "**/plan",
            lambda route: route.fulfill(
                json={
                    "slices": [
                        {
                            "start_time": 0.021347,
                            "end_time": 0.201893,
                            "metadata": {"confidence": 0.8},
                        }
                    ]
                }
            ),
        )
        page.goto(f"{base}/process")
        expect(page.locator("#preview-plan")).to_be_enabled(timeout=60000)
        page.click("#preview-plan")
        page.get_by_role("button", name="Audition loop 1").click()
        transport = page.locator("#loop-transport")
        expect(transport).to_have_attribute("data-looping", "true", timeout=30000)
        validity = page.evaluate("""
            () => ['loop-start', 'loop-end'].map(id => {
                const el = document.getElementById(id);
                return {valid: el.checkValidity(), stepMismatch: el.validity.stepMismatch};
            })
        """)
        assert validity == [
            {"valid": True, "stepMismatch": False},
            {"valid": True, "stepMismatch": False},
        ]
        # Re-dispatching change with the displayed 6-decimal value must not edit/invalidate.
        page.locator("#loop-start").dispatch_event("change")
        expect(page.locator("#planned-slices")).to_contain_text("heuristic score 80%")
        expect(page.locator("#planned-slices")).not_to_contain_text("boundaries edited")
        with page.expect_response("**/accept-loops") as accepted:
            page.get_by_role("button", name="Create selected loops for review").click()
        assert accepted.value.status == 200
        page.wait_for_url("**/recordings/*")
        # Also verify an actual boundary move (+1 ms) still invalidates scores.
        page.goto(f"{base}/process")
        expect(page.locator("#preview-plan")).to_be_enabled(timeout=60000)
        page.click("#preview-plan")
        page.get_by_role("button", name="Audition loop 1").click()
        expect(transport).to_have_attribute("data-looping", "true", timeout=30000)
        start = page.get_by_role("slider", name="Loop start", exact=True)
        start.focus()
        start.press("ArrowRight")
        expect(page.locator("#planned-slices")).to_contain_text("boundaries edited")

    def test_per_loop_seam_isolation_zoom_and_score_breakdown(
        self, page: Page, live_server, created_project, uploaded_recording
    ):
        """Granular seam controls stay scoped to one loop; zoom, full waveform, BPM, and scores work."""
        base = (
            f"{live_server}/projects/{created_project}/recordings/{uploaded_recording}"
        )
        page.route(
            "**/plan",
            lambda route: route.fulfill(
                json={
                    "slices": [
                        {
                            "start_time": 0.02,
                            "end_time": 0.25,
                            "metadata": {
                                "confidence": 0.72,
                                "loop_scores": {
                                    "beat_alignment": 0.9,
                                    "rms_energy_consistency": 0.4,
                                    "harmonic_similarity": 0.8,
                                },
                                "musical_scores": {
                                    "seam_interval_resolution": 0.85,
                                },
                            },
                        },
                        {
                            "start_time": 0.25,
                            "end_time": 0.50,
                            "metadata": {
                                "confidence": 0.65,
                                "loop_scores": {
                                    "beat_alignment": 0.6,
                                    "rms_energy_consistency": 0.7,
                                },
                            },
                        },
                    ]
                }
            ),
        )
        page.goto(f"{base}/process")
        expect(page.locator("#preview-plan")).to_be_enabled(timeout=60000)
        expect(page.locator("#loop_bpm")).to_be_visible()
        page.click("#preview-plan")
        expect(page.locator("#planned-slices [data-seam-badge]")).to_have_count(2)

        # Audition Loop 1 and change its seam to smooth (10 ms smoothstep).
        page.get_by_role("button", name="Audition loop 1").click()
        transport = page.locator("#loop-transport")
        expect(transport).to_have_attribute("data-looping", "true", timeout=30000)
        expect(page.locator("#full-loop-waveform canvas").first).to_be_visible()
        expect(page.locator("#loop-seam")).to_have_value("auto")
        page.select_option("#loop-seam", "smooth")
        expect(page.locator('[data-seam-badge="0"]')).to_contain_text("10ms")
        expect(page.locator('[data-seam-badge="1"]')).to_contain_text("Auto")

        # Seam zoom updates magnifier mode attribute.
        page.locator('[data-seam-zoom="5"]').click()
        expect(page.locator("#rendered-seam")).to_have_attribute("data-zoom-ms", "5")
        expect(page.locator("#rendered-seam")).to_have_attribute(
            "data-render-mode", "samples"
        )
        page.locator('[data-seam-zoom="100"]').click()
        expect(page.locator("#rendered-seam")).to_have_attribute("data-zoom-ms", "100")
        expect(page.locator("#rendered-seam")).to_have_attribute(
            "data-render-mode", "envelope"
        )

        # Score breakdown displays per-heuristic rows.
        page.locator("#score-breakdown summary").click()
        expect(
            page.locator("#score-breakdown-body [data-heuristic-row]")
        ).to_have_count(3)

        # Switching to Loop 2 keeps Loop 2's own default auto seam settings.
        page.get_by_role("button", name="Audition loop 2").click()
        expect(transport).to_have_attribute("data-looping", "true", timeout=30000)
        expect(page.locator("#loop-seam")).to_have_value("auto")
        expect(page.locator("#per-loop-seam-badge")).to_contain_text("Loop 2 only")

        # BPM override button doubles tempo and invalidates current plan.
        before_bpm = float(page.locator("#loop_bpm").input_value())
        page.click("#bpm-double")
        after_bpm = float(page.locator("#loop_bpm").input_value())
        assert after_bpm == pytest.approx(min(300.0, before_bpm * 2.0), abs=0.05)
        expect(page.locator("#plan-status")).to_contain_text("Search settings changed")

    def test_async_silence_chunking_and_passage_navigation(
        self, page: Page, live_server, created_project, tmp_path
    ):
        """Upload multi-passage WAV, split async on silence, and navigate passages in /process."""
        import numpy as np
        import soundfile as sf

        sr = 22050
        rng = np.random.default_rng(11)

        def noise(d: float) -> np.ndarray:
            return rng.normal(0.0, 10.0 ** (-60.0 / 20.0), int(d * sr)).astype(
                np.float32
            )

        def tone(d: float, f: float) -> np.ndarray:
            return (0.3 * np.sin(2 * np.pi * f * np.arange(int(d * sr)) / sr)).astype(
                np.float32
            )

        wav_path = tmp_path / "multi_passage.wav"
        sf.write(
            wav_path,
            np.concatenate(
                [noise(1.0), tone(2.2, 220.0), noise(2.4), tone(2.2, 330.0), noise(1.0)]
            ),
            sr,
        )

        page.goto(f"{live_server}/projects/{created_project}/import_audio")
        page.fill("#recording_name", "Multi Passage Session")
        page.set_input_files("#audio_file", str(wav_path))
        expect(page.locator("#auto_chunk")).to_be_checked()
        page.click('button[type="submit"]:has-text("Upload Audio")')
        page.wait_for_url("**/ui/projects/*/recordings/*", timeout=30000)

        expect(page.locator("#chunk-job-status-badge")).to_have_text(
            "Completed", timeout=30000
        )
        expect(page.locator("#passage-chunks-body tr")).to_have_count(2, timeout=30000)
        expect(page.locator("#passage-count-badge")).to_have_text("2 passages")
        # Visual WaveSurfer timeline shows discarded silence gaps, ready passages, and loudness thresholds.
        expect(page.locator("#chunk-timeline-panel")).to_be_visible()
        expect(page.locator("#chunk-timeline-waveform canvas").first).to_be_visible()
        expect(
            page.locator('#chunk-timeline-waveform [data-silence-gap="true"]')
        ).to_have_count(3)
        expect(
            page.locator('#chunk-timeline-waveform [data-passage-status="ready"]')
        ).to_have_count(2)
        expect(page.locator("#chunk-level-svg [data-floor-db]")).to_have_count(1)
        expect(page.locator("#chunk-level-svg [data-enter-db]")).to_have_count(1)
        expect(page.locator("#chunk-level-svg [data-exit-db]")).to_have_count(1)
        # Zoom in updates window label and zoom all resets to full recording.
        full_label = page.locator("#tl-window-label").inner_text()
        page.click("#tl-zoom-in")
        expect(page.locator("#tl-window-label")).not_to_have_text(full_label)
        page.click("#tl-zoom-all")
        expect(page.locator("#tl-window-label")).to_have_text(full_label)
        assert page.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth"
        )

        page.locator(
            '#passage-chunks-body tr:first-child a:has-text("Find Loops")'
        ).click()
        page.wait_for_url("**/process", timeout=30000)
        expect(page.locator("body")).to_contain_text("Passage #1")
        page.locator('a:has-text("Next Passage")').click()
        page.wait_for_url("**/process", timeout=30000)
        expect(page.locator("body")).to_contain_text("Passage #2")

    def test_eight_bar_option_and_fractional_repeat_second_pass(
        self, page: Page, live_server, created_project, uploaded_recording
    ):
        """Guided mode offers 8 bars and appends second-pass fractional-repeat loops."""
        base = (
            f"{live_server}/projects/{created_project}/recordings/{uploaded_recording}"
        )
        page.route(
            "**/plan",
            lambda route: route.fulfill(
                json={
                    "plan_token": "0" * 32,
                    "slices": [
                        {
                            "start_time": 0.02,
                            "end_time": 0.12,
                            "metadata": {
                                "confidence": 0.85,
                                "source": "loop_detection",
                            },
                        }
                    ],
                }
            ),
        )
        page.route(
            "**/plan-fragments",
            lambda route: route.fulfill(
                json={
                    "plan_token": "1" * 32,
                    "excluded_zone_count": 1,
                    "fragments": [
                        {
                            "start_time": 0.12,
                            "end_time": 0.22,
                            "metadata": {
                                "confidence": 0.72,
                                "source": "fractional_repeat",
                                "target_bars": 1,
                                "target_duration": 0.2,
                                "fragment_duration": 0.1,
                                "repeat_count": 2.0,
                                "stretch_factor": 1.03,
                            },
                        }
                    ],
                }
            ),
        )
        page.goto(f"{base}/process")
        expect(page.locator('#loop_max_bars option[value="8"]')).to_have_count(1)
        page.select_option("#loop_max_bars", "8")
        expect(page.locator("#loop_max_bars")).to_have_value("8")
        expect(page.locator("#preview-plan")).to_be_enabled(timeout=60000)
        expect(page.locator("#preview-fragments-wrap")).to_be_hidden()

        page.click("#preview-plan")
        expect(page.locator("#planned-slices > div")).to_have_count(1)
        expect(page.locator("#preview-fragments-wrap")).to_be_visible()
        expect(page.locator("#preview-fragments")).to_be_enabled()

        # Toggling marginal stretch must not invalidate pass-1 results.
        page.uncheck("#allow_marginal_stretch")
        expect(page.locator("#planned-slices > div")).to_have_count(1)
        page.check("#allow_marginal_stretch")

        page.click("#preview-fragments")
        expect(page.locator("#planned-slices > div")).to_have_count(2)
        expect(page.locator("#planned-slices")).to_contain_text("fractional repeat")
        expect(page.locator("#planned-slices")).to_contain_text("stretch +3.0%")
        expect(
            page.locator('#planned-slices [data-loop-preview="1"] canvas').first
        ).to_be_visible()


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
        resp = page.goto(live_server + f"/projects/{created_project}/loop_generation")
        assert resp.status == 200
        assert page.locator('select[name="gen_config_id"]').count() == 1
        assert page.locator('select[name="render_config_id"]').count() == 1

    def test_create_gen_config_via_form(self, page: Page, live_server, created_project):
        """New MIDI config via the edit form appears in the dropdown."""
        page.goto(live_server + f"/projects/{created_project}/loop_generation")
        page.click('a[href*="configs/generation"]:has-text("New")')
        page.fill('input[name="name"]', "E2E Gen Config")
        page.fill('input[name="tempo"]', "115")
        page.click('button[type="submit"]')

        # Redirected back to loop generation; config appears in the select
        page.wait_for_url("**/loop_generation")
        option = page.locator(
            'select[name="gen_config_id"] option:has-text("E2E Gen Config")'
        )
        expect(option).to_have_count(1)


@pytest.mark.parametrize("width", [320, 390, 768, 1280])
def test_responsive_pages(
    page: Page, live_server: str, created_project: int, width: int
) -> None:
    """Core pages keep navigation visible and contain overflow at common widths."""
    page.set_viewport_size({"width": width, "height": 900})
    for path in (
        "/",
        "/projects/new",
        "/configs/generation",
        "/configs/rendering",
        f"/projects/{created_project}",
        f"/projects/{created_project}/import_audio",
        f"/projects/{created_project}/loop_generation",
        "/styleguide",
    ):
        response = page.goto(live_server + path)
        assert response.status == 200
        expect(
            page.get_by_role("navigation", name="Primary", exact=True)
        ).to_be_visible()
        expect(page.get_by_role("heading", level=1)).to_have_count(1)
        assert page.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth"
        ), path
        assert page.locator("html").get_attribute("data-theme") == "studio"


def test_keyboard_skip_link_and_form_labels(page: Page, live_server: str) -> None:
    """Keyboard users can skip navigation and fill fields by their visible labels."""
    page.goto(live_server + "/projects/new")
    page.keyboard.press("Tab")
    expect(page.get_by_role("link", name="Skip to content")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.get_by_role("main")).to_be_focused()
    page.get_by_label("Project Name", exact=False).fill("Accessible project")
    page.get_by_label("Description", exact=False).fill("Keyboard-friendly form")
    page.get_by_label("Project Type", exact=False).select_option("sample_pack")
    expect(
        page.get_by_role("button", name="Create Project", exact=True)
    ).to_be_enabled()


def test_project_navigation_and_config_return(
    page: Page, live_server: str, created_project: int
) -> None:
    """Project tabs show the current page and config creation returns to the project."""
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(f"{live_server}/projects/{created_project}/import_audio")
    navigation = page.get_by_role("navigation", name="Project", exact=True)
    expect(
        navigation.get_by_role("link", name="Import audio", exact=True)
    ).to_have_attribute("aria-current", "page")
    navigation.get_by_role("link", name="Loop generation", exact=True).click()
    page.get_by_role("link", name="New", exact=True).first.click()
    page.get_by_label("Configuration Name").fill("Navigation MIDI config")
    page.get_by_role("button", name="Save Configuration").click()
    page.wait_for_url(f"**/projects/{created_project}/loop_generation")
    expect(
        page.locator(
            'select[name="gen_config_id"] option:has-text("Navigation MIDI config")'
        )
    ).to_have_count(1)


def test_recording_table_stays_inside_mobile_page(
    page: Page, live_server: str, created_project: int, uploaded_recording: int
) -> None:
    """Wide recording data scrolls inside its region rather than the whole page."""
    page.set_viewport_size({"width": 320, "height": 800})
    page.goto(f"{live_server}/projects/{created_project}")
    expect(page.get_by_role("region", name="Imported Audio Files")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    expect(
        page.get_by_role("link", name="Process E2E Snare", exact=True)
    ).to_be_visible()
    page.goto(
        f"{live_server}/ui/projects/{created_project}/recordings/{uploaded_recording}"
    )
    expect(page.get_by_role("navigation", name="Project", exact=True)).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def test_construction_kit_mobile_controls(page: Page, live_server: str) -> None:
    """Manifest controls remain usable and labeled on a narrow display."""
    response = httpx.post(
        live_server + "/api/projects",
        json={"name": "Mobile kit", "project_type": "construction_kit"},
        timeout=10,
    )
    project_id = response.json()["id"]
    page.set_viewport_size({"width": 320, "height": 800})
    page.goto(f"{live_server}/projects/{project_id}/manifest/builder")
    expect(
        page.get_by_role("heading", name="Manifest Builder", exact=True)
    ).to_be_visible()
    page.get_by_role("button", name="Add Rule", exact=True).click()
    page.get_by_role("textbox", name="Rule name", exact=True).fill("Bass loop")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.get_by_role("button", name="Save Manifest", exact=True).click()
    page.get_by_role("link", name="View Status", exact=True).click()
    expect(
        page.get_by_role("heading", name="Construction Kit Fulfillment")
    ).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def test_virtual_instrument_mobile_layers(page: Page, live_server: str) -> None:
    """Native layer fields remain labeled, responsive, and persist after saving."""
    response = httpx.post(
        live_server + "/api/projects",
        json={"name": "Mobile instrument", "project_type": "virtual_instrument"},
        timeout=10,
    )
    project_id = response.json()["id"]
    page.set_viewport_size({"width": 320, "height": 800})
    page.goto(f"{live_server}/projects/{project_id}/dspreset_settings")
    page.get_by_role("button", name="Add Velocity Layer", exact=True).click()
    page.get_by_label("Name:", exact=True).fill("Soft")
    page.get_by_label("Base Note:", exact=True).fill("0")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.get_by_role("button", name="Save Settings", exact=True).click()
    expect(page.get_by_label("Name:", exact=True)).to_have_value("Soft")
    expect(page.get_by_label("Base Note:", exact=True)).to_have_value("0")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def test_grouped_loop_cards_and_flat_toggle(
    page: Page, live_server, created_project, uploaded_recording
) -> None:
    """Guided plan renders Lead cards with collapsible Variants drawer and flat view toggle."""
    base = f"{live_server}/projects/{created_project}/recordings/{uploaded_recording}"
    page.route(
        "**/plan",
        lambda route: route.fulfill(
            json={
                "plan_token": "a" * 32,
                "bpm": 120.0,
                "silent": False,
                "cluster_count": 1,
                "slices": [
                    {
                        "start_time": 0.0,
                        "end_time": 1.0,
                        "type": "loop",
                        "metadata": {
                            "confidence": 0.9,
                            "source": "loop_detection",
                            "rank": 1,
                            "bpm": 120.0,
                            "duration_bars": 0.5,
                            "cluster_id": "cluster-1",
                            "cluster_role": "lead",
                            "cluster_size": 2,
                            "lead_index": 0,
                            "relation_summary": "Lead",
                            "default_seam_settings": {
                                "seam_strategy_used": "natural_zero_crossing",
                                "loop_crossfade_ms": 0.0,
                            },
                        },
                    },
                    {
                        "start_time": 0.25,
                        "end_time": 1.25,
                        "type": "loop",
                        "metadata": {
                            "confidence": 0.78,
                            "source": "loop_detection",
                            "rank": 2,
                            "bpm": 120.0,
                            "duration_bars": 0.5,
                            "cluster_id": "cluster-1",
                            "cluster_role": "variant",
                            "cluster_size": 2,
                            "lead_index": 0,
                            "relation_type": "beat_rotation",
                            "relation_summary": "Rotated +1 beat(s)",
                            "default_seam_settings": {
                                "seam_strategy_used": "auto_crossfade_5ms",
                                "loop_crossfade_ms": 5.0,
                                "crossfade_mode": "pre",
                            },
                        },
                    },
                ],
            }
        ),
    )
    page.goto(f"{base}/process")
    expect(page.locator("#preview-plan")).to_be_enabled(timeout=60000)
    page.click("#preview-plan")

    expect(page.locator("#plan-cluster-controls")).to_be_visible()
    expect(page.locator("#plan-cluster-summary")).to_contain_text(
        "1 distinct loop family · 2 total takes"
    )
    # Grouped mode shows 1 top-level card with 1 collapsed variant row inside
    expect(page.locator("#planned-slices > div")).to_have_count(1)
    expect(page.locator('[data-seam-badge="0"]')).to_contain_text("Natural 0ms")
    page.locator('[data-variant-drawer="0"] summary').click()
    expect(page.locator('[data-variant-row="1"]')).to_be_visible()
    expect(page.locator('[data-variant-row="1"]')).to_contain_text("Rotated +1 beat(s)")
    expect(page.locator('[data-seam-badge="1"]')).to_contain_text("5ms pre")

    # Toggle to flat view -> 2 top-level cards; toggle back -> 1 card
    page.click("#toggle-cluster-view")
    expect(page.locator("#planned-slices > div")).to_have_count(2)
    expect(page.locator("#toggle-cluster-view")).to_have_text("Group by family")
    page.click("#toggle-cluster-view")
    expect(page.locator("#planned-slices > div")).to_have_count(1)
