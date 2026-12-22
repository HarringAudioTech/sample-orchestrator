"""Contract and mutant-killing tests for src/ui/routes.py.

Covers project creation parity with the API (directory creation), form
validation, cross-project ownership checks, and workflow dispatch.
"""

from fastapi.testclient import TestClient
from sqlmodel import Session, select

from src.core.project_manager import ProjectManager
from src.database.models import (
    LoopGenerationConfigModel,
    LoopRenderingConfigModel,
    ProjectModel,
    ProjectType,
    RecordingModel,
    SampleMappingItemModel,
    SampleModel,
    VelocityGroupModel,
)


def _project(session: Session, ptype=ProjectType.SAMPLE_PACK, name="p") -> ProjectModel:
    project = ProjectModel(name=name, project_type=ptype.value)
    session.add(project)
    session.commit()
    return project


class TestCreateProjectSubmit:
    def test_valid_type_redirects_and_persists(self, client: TestClient, session: Session):
        response = client.post(
            "/projects/create",
            data={"project_name": "UI Pack", "project_type": "sample_pack"},
            follow_redirects=False,
        )
        assert response.status_code == 303
        project = session.exec(
            select(ProjectModel).where(ProjectModel.name == "UI Pack")
        ).one()
        assert response.headers["location"] == f"/projects/{project.id}"

    def test_invalid_project_type_rejected(self, client: TestClient):
        response = client.post(
            "/projects/create",
            data={"project_name": "Bad", "project_type": "nonsense"},
        )
        assert response.status_code == 422
        assert "Invalid project type" in response.text

    def test_creates_project_directory(
        self, client: TestClient, session: Session, monkeypatch, tmp_path
    ):
        """UI creation must build the same directory structure as API creation."""
        monkeypatch.setattr(
            "src.core.project_manager.ProjectManager.get_project_dir",
            classmethod(
                lambda cls, pid, cfg=None: tmp_path / f"project_{pid}"
            ),
        )
        calls = []
        original = ProjectManager.create_project_directory

        def spy(project_id, project_type, app_config=None, base_dir=None):
            calls.append((project_id, project_type))
            return original(
                project_id, project_type, app_config=app_config, base_dir=tmp_path
            )

        monkeypatch.setattr(
            "src.ui.routes.ProjectManager.create_project_directory", spy
        )
        response = client.post(
            "/projects/create",
            data={"project_name": "Dir Pack", "project_type": "virtual_instrument"},
            follow_redirects=False,
        )
        assert response.status_code == 303
        project = session.exec(
            select(ProjectModel).where(ProjectModel.name == "Dir Pack")
        ).one()
        assert calls == [(project.id, "virtual_instrument")]
        assert (tmp_path / f"project_{project.id}" / "samples" / "raw").is_dir()


class TestDspresetSettings:
    def test_non_vi_project_forbidden(self, client: TestClient, session: Session):
        project = _project(session, ProjectType.SAMPLE_PACK)
        response = client.get(f"/projects/{project.id}/dspreset_settings")
        assert response.status_code == 403

    def test_missing_project_404(self, client: TestClient):
        assert client.get("/projects/424242/dspreset_settings").status_code == 404

    def test_submit_rejects_foreign_velocity_group(
        self, client: TestClient, session: Session
    ):
        """A velocity group from another project must not be assignable."""
        vi = _project(session, ProjectType.VIRTUAL_INSTRUMENT, "vi")
        other = _project(session, ProjectType.VIRTUAL_INSTRUMENT, "other")
        foreign_group = VelocityGroupModel(project_id=other.id, name="fg")
        recording = RecordingModel(
            project_id=vi.id, name="r", file_path="/f.wav"
        )
        session.add_all([foreign_group, recording])
        session.commit()
        sample = SampleModel(
            recording_id=recording.id, name="s", file_path="/s.wav"
        )
        session.add(sample)
        session.commit()

        response = client.post(
            f"/projects/{vi.id}/dspreset_settings",
            data={
                "project_name": "vi",
                "selected_samples": [str(sample.id)],
                f"sample_velocity_group_{sample.id}": str(foreign_group.id),
            },
            follow_redirects=False,
        )
        assert response.status_code == 303
        session.refresh(sample)
        assert sample.sample_mapping_items[0].velocity_group_id is None


class TestProcessRecording:
    def test_cross_project_recording_rejected(
        self, client: TestClient, session: Session
    ):
        project = _project(session, name="a")
        other = _project(session, name="b")
        recording = RecordingModel(
            project_id=other.id, name="r", file_path="/f.wav"
        )
        session.add(recording)
        session.commit()
        response = client.get(
            f"/projects/{project.id}/recordings/{recording.id}/process"
        )
        assert response.status_code == 404

    def test_unknown_workflow_rejected(
        self, client: TestClient, session: Session
    ):
        project = _project(session)
        recording = RecordingModel(
            project_id=project.id, name="r", file_path="/f.wav"
        )
        session.add(recording)
        session.commit()
        response = client.post(
            f"/projects/{project.id}/recordings/{recording.id}/process",
            data={"workflow_name": "does_not_exist"},
        )
        assert response.status_code == 400
        assert "Unknown workflow" in response.text


class TestParseInt:
    def test_invalid_integer_is_422(self, client: TestClient):
        response = client.post(
            "/configs/generation?config_id=abc",
            data={"name": "c", "engine_options_json": "{}"},
        )
        assert response.status_code == 422

    def test_gen_config_rejects_invalid_json(self, client: TestClient):
        response = client.post(
            "/configs/generation",
            data={"name": "c", "engine_options_json": "{not json"},
        )
        assert response.status_code == 422

    def test_render_config_rejects_invalid_json(self, client: TestClient):
        response = client.post(
            "/configs/rendering",
            data={"name": "r", "midi_port": "p", "patch_data_json": "["},
        )
        assert response.status_code == 422

    def test_edit_missing_config_404(self, client: TestClient):
        response = client.post(
            "/configs/generation?config_id=424242",
            data={"name": "c", "engine_options_json": "{}"},
        )
        assert response.status_code == 404


class TestTemplateFilters:
    def test_filters_registered_and_functional(self):
        from src.ui.routes import templates

        assert templates.env.filters["replace"]("a_b", "_", "-") == "a-b"
        assert templates.env.filters["title"]("hello world") == "Hello World"

    def test_router_tags(self):
        from src.ui.routes import ui_router

        assert ui_router.tags == ["UI"]


class TestIndex:
    def test_root_lists_project_names(self, client: TestClient, session: Session):
        _project(session, name="Listed Pack")
        response = client.get("/")
        assert response.status_code == 200
        assert "Listed Pack" in response.text
        assert "My Projects" in response.text


class TestCreateProjectForm:
    def test_form_shows_formatted_types(self, client: TestClient):
        response = client.get("/projects/new")
        assert "Sample Pack" in response.text
        assert "Virtual Instrument" in response.text
        assert "Construction Kit" in response.text
        assert 'value="sample_pack"' in response.text

    def test_error_detail_text(self, client: TestClient):
        response = client.post(
            "/projects/create",
            data={"project_name": "x", "project_type": "bogus"},
        )
        assert response.json()["detail"] == "Invalid project type"


class TestLoopGenerationForm:
    def test_page_loads(self, client: TestClient, session: Session):
        project = _project(session)
        response = client.get(f"/projects/{project.id}/loop_generation")
        assert response.status_code == 200

    def test_missing_project_404(self, client: TestClient):
        response = client.get("/projects/313131/loop_generation")
        assert response.status_code == 404
        assert response.json()["message"] == "Project not found"

    def test_run_default_count(
        self, client: TestClient, session: Session, monkeypatch
    ):
        project = _project(session)
        calls = {}

        class FakeOrch:
            def __init__(self, db):
                calls["db"] = db

            def capture_loop_batch_with_config(self, **kw):
                calls["kw"] = kw

        monkeypatch.setattr("src.ui.routes.LoopOrchestrator", FakeOrch)
        gen = LoopGenerationConfigModel(name="g")
        render = LoopRenderingConfigModel(name="r", midi_port="p")
        session.add_all([gen, render])
        session.commit()
        response = client.post(
            f"/projects/{project.id}/loop_generation",
            data={
                "batch_label": "b1",
                "gen_config_id": str(gen.id),
                "render_config_id": str(render.id),
            },
            follow_redirects=False,
        )
        assert response.status_code == 303
        assert response.headers["location"] == (
            f"/projects/{project.id}/loop_generation"
        )
        assert calls["kw"]["count"] == 4
        assert calls["kw"]["batch_label"] == "b1"

    def test_run_failure_detail(self, client: TestClient, session: Session, monkeypatch):
        project = _project(session)

        class FailOrch:
            def __init__(self, db):
                pass

            def capture_loop_batch_with_config(self, **kw):
                raise OSError("hw dead")

        monkeypatch.setattr("src.ui.routes.LoopOrchestrator", FailOrch)
        response = client.post(
            f"/projects/{project.id}/loop_generation",
            data={"batch_label": "b", "gen_config_id": "1", "render_config_id": "1"},
        )
        assert response.status_code == 500
        assert response.json()["detail"] == "Batch generation failed: hw dead"


class TestGenConfigSubmit:
    def test_defaults_and_fields_persist(self, client: TestClient, session: Session):
        response = client.post(
            "/configs/generation",
            data={"name": "cfg-defaults"},
            follow_redirects=False,
        )
        assert response.status_code == 303
        cfg = session.exec(
            select(LoopGenerationConfigModel).where(
                LoopGenerationConfigModel.name == "cfg-defaults"
            )
        ).one()
        assert cfg.engine_id == "bass"
        assert cfg.tempo == 120.0
        assert cfg.key == "C"
        assert cfg.meter == "4/4"
        assert cfg.bars == 4
        assert cfg.seed == 42
        assert cfg.engine_options_json == "{}"

    def test_next_param_redirect(self, client: TestClient):
        response = client.post(
            "/configs/generation?next=/projects/1",
            data={"name": "cfg-next"},
            follow_redirects=False,
        )
        assert response.status_code == 303
        assert response.headers["location"] == "/projects/1"

    def test_missing_next_redirects_root(self, client: TestClient):
        response = client.post(
            "/configs/generation",
            data={"name": "cfg-no-next"},
            follow_redirects=False,
        )
        assert response.headers["location"] == "/"

    def test_error_details(self, client: TestClient):
        r = client.post(
            "/configs/generation?config_id=nope",
            data={"name": "x", "engine_options_json": "{}"},
        )
        assert r.json()["detail"] == "Invalid 'config_id'"
        r = client.post(
            "/configs/generation",
            data={"name": "x", "engine_options_json": "bad"},
        )
        assert r.json()["detail"] == "engine_options must be valid JSON"
        r = client.post(
            "/configs/generation?config_id=987654",
            data={"name": "x", "engine_options_json": "{}"},
        )
        assert r.json()["message"] == "Config not found"


class TestRenderConfig:
    def test_get_page(self, client: TestClient, session: Session):
        cfg = LoopRenderingConfigModel(name="rc", midi_port="p")
        session.add(cfg)
        session.commit()
        assert client.get("/configs/rendering").status_code == 200
        assert client.get(f"/configs/rendering?config_id={cfg.id}").status_code == 200

    def test_submit_defaults_and_fields(self, client: TestClient, session: Session):
        response = client.post(
            "/configs/rendering",
            data={"name": "rc-new", "midi_port": "port1"},
            follow_redirects=False,
        )
        assert response.status_code == 303
        cfg = session.exec(
            select(LoopRenderingConfigModel).where(
                LoopRenderingConfigModel.name == "rc-new"
            )
        ).one()
        assert cfg.midi_port == "port1"
        assert cfg.capture_tail_seconds == 2.0
        assert cfg.audio_device_index is None
        assert cfg.patch_data_json == "{}"

    def test_submit_updates_existing(self, client: TestClient, session: Session):
        cfg = LoopRenderingConfigModel(name="rc-old", midi_port="old")
        session.add(cfg)
        session.commit()
        response = client.post(
            f"/configs/rendering?config_id={cfg.id}&next=/x",
            data={
                "name": "rc-upd",
                "midi_port": "newport",
                "audio_device_index": "3",
                "capture_tail_seconds": "1.5",
                "patch_data_json": '{"a": 1}',
            },
            follow_redirects=False,
        )
        assert response.headers["location"] == "/x"
        session.refresh(cfg)
        assert cfg.name == "rc-upd"
        assert cfg.audio_device_index == 3
        assert cfg.capture_tail_seconds == 1.5
        assert cfg.patch_data_json == '{"a": 1}'

    def test_error_details(self, client: TestClient):
        r = client.post(
            "/configs/rendering",
            data={"name": "x", "midi_port": "p", "patch_data_json": "bad"},
        )
        assert r.json()["detail"] == "patch_data must be valid JSON"
        r = client.post(
            "/configs/rendering?config_id=987654",
            data={"name": "x", "midi_port": "p", "patch_data_json": "{}"},
        )
        assert r.json()["message"] == "Config not found"


class TestDspresetSubmit:
    def _vi(self, session: Session) -> ProjectModel:
        project = _project(session, ProjectType.VIRTUAL_INSTRUMENT, "vi-dsp")
        return project

    def test_submit_redirect_url(self, client: TestClient, session: Session):
        project = self._vi(session)
        response = client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={"project_name": "vi-dsp"},
            follow_redirects=False,
        )
        assert response.status_code == 303
        assert response.headers["location"] == (
            f"/projects/{project.id}/dspreset_settings"
        )

    def test_submit_details(self, client: TestClient, session: Session):
        project = _project(session, ProjectType.SAMPLE_PACK, "sp")
        r = client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={"project_name": "sp"},
        )
        assert r.status_code == 403
        assert r.json()["detail"] == (
            "DSPreset settings only available for virtual instruments"
        )
        r = client.post(
            "/projects/777777/dspreset_settings", data={"project_name": "x"}
        )
        assert r.status_code == 404
        assert r.json()["message"] == "Project not found"

    def test_invalid_layer_id_is_422(self, client: TestClient, session: Session):
        project = self._vi(session)
        r = client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={"project_name": "vi", "layer_id": ["garbage"]},
        )
        assert r.status_code == 422

    def test_invalid_int_field_is_422(self, client: TestClient, session: Session):
        project = self._vi(session)
        r = client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={
                "project_name": "vi",
                "layer_id": ["new_1"],
                "layer_low_vel_new_1": "abc",
            },
        )
        assert r.status_code == 422
        assert "layer_low_vel_new_1" in r.json()["detail"]

    def test_new_layer_defaults_and_name(
        self, client: TestClient, session: Session
    ):
        project = self._vi(session)
        client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={"project_name": "vi", "layer_id": ["new_1"]},
        )
        group = session.exec(
            select(VelocityGroupModel).where(
                VelocityGroupModel.project_id == project.id
            )
        ).one()
        assert group.name == "default"
        assert group.low_vel == 0
        assert group.high_vel == 127

    def test_delete_layer_nulls_mapping_items(
        self, client: TestClient, session: Session
    ):
        project = self._vi(session)
        group = VelocityGroupModel(project_id=project.id, name="g")
        rec = RecordingModel(project_id=project.id, name="r", file_path="/f")
        session.add_all([group, rec])
        session.commit()
        sample = SampleModel(recording_id=rec.id, name="s", file_path="/s")
        session.add(sample)
        session.commit()
        item = SampleMappingItemModel(
            sample_id=sample.id, velocity_group_id=group.id
        )
        session.add(item)
        session.commit()

        response = client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={
                "project_name": "vi",
                "layer_id": [str(group.id)],
                "deleted_layers": [str(group.id)],
                "selected_samples": [str(sample.id)],
            },
            follow_redirects=False,
        )
        assert response.status_code == 303
        remaining = session.exec(
            select(SampleMappingItemModel).where(
                SampleMappingItemModel.sample_id == sample.id
            )
        ).one()
        assert remaining.velocity_group_id is None
        assert session.get(VelocityGroupModel, group.id) is None

    def test_artwork_upload_persists_path(
        self, client: TestClient, session: Session, tmp_path, monkeypatch
    ):
        import json as _json

        monkeypatch.chdir(tmp_path)
        project = self._vi(session)
        response = client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={"project_name": "vi"},
            files={"artwork": ("ui.png", b"PNGDATA", "image/png")},
            follow_redirects=False,
        )
        assert response.status_code == 303
        artwork = (
            tmp_path / "data" / "projects" / str(project.id) / "artwork" / "ui.png"
        )
        assert artwork.read_bytes() == b"PNGDATA"
        session.refresh(project)
        meta = _json.loads(project.metadata_json)
        assert meta["artwork_path"].endswith("ui.png")


class TestProcessRecordingPage:
    def test_page_renders_workflows(self, client: TestClient, session: Session):
        project = _project(session)
        rec = RecordingModel(project_id=project.id, name="r1", file_path="/f.wav")
        session.add(rec)
        session.commit()
        response = client.get(
            f"/projects/{project.id}/recordings/{rec.id}/process"
        )
        assert response.status_code == 200

    def test_missing_project_404(self, client: TestClient, session: Session):
        project = _project(session)
        rec = RecordingModel(project_id=project.id, name="r", file_path="/f")
        session.add(rec)
        session.commit()
        r = client.get(f"/projects/888888/recordings/{rec.id}/process")
        assert r.status_code == 404
        assert r.json()["message"] == "Recording not found"

    def test_missing_recording_404(self, client: TestClient, session: Session):
        project = _project(session)
        r = client.get(f"/projects/{project.id}/recordings/888888/process")
        assert r.status_code == 404

    def test_submit_detail_and_context(
        self, client: TestClient, session: Session, monkeypatch
    ):
        project = _project(session)
        rec = RecordingModel(project_id=project.id, name="r", file_path="/f.wav")
        session.add(rec)
        session.commit()

        r = client.post(
            f"/projects/{project.id}/recordings/{rec.id}/process",
            data={"workflow_name": "ghost"},
        )
        assert r.status_code == 400
        assert r.json()["detail"] == "Unknown workflow 'ghost'"

        captured = {}

        class FakeWF:
            def __init__(self, db_session):
                self.db = db_session

            def run(self, path, key, context):
                captured.update({"path": path, "key": key, "context": context})

        monkeypatch.setitem(
            "src.core.workflows.WORKFLOW_REGISTRY".split(".") and
            __import__("src.core.workflows", fromlist=["WORKFLOW_REGISTRY"]).WORKFLOW_REGISTRY,
            "fake_wf",
            FakeWF,
        )
        response = client.post(
            f"/projects/{project.id}/recordings/{rec.id}/process",
            data={
                "workflow_name": "fake_wf",
                "instrument_name": "IName",
                "instrument_author": "IAuth",
            },
            follow_redirects=False,
        )
        assert response.status_code == 303
        ctx = captured["context"]
        assert captured["path"] == "/f.wav"
        assert captured["key"] == "file_path"
        assert ctx["db_session"] is session
        assert ctx["recording_id"] == rec.id
        assert ctx["project_id"] == project.id
        assert ctx["output_sample_dir"] == (
            f"data/samples/project_{project.id}/recording_{rec.id}"
        )
        assert ctx["file_path"] == "/f.wav"
        assert ctx["project_type"] == project.project_type
        assert ctx["instrument_name"] == "IName"
        assert ctx["instrument_author"] == "IAuth"


class TestTakesSession:
    def test_with_and_without_session_arg(self):
        from src.ui.routes import _takes_session

        class WithSession:
            def __init__(self, db_session):
                pass

        class WithoutSession:
            def __init__(self):
                pass

        class NoInit:
            pass

        assert _takes_session(WithSession) is True
        assert _takes_session(WithoutSession) is False
        assert _takes_session(NoInit) is False


class TestContextAndDetailStrings:
    def test_import_audio_page_uses_project_name(self, client: TestClient, session: Session):
        """`project_name` context key must reach the template."""
        project = _project(session, name="NamedProj")
        response = client.get(f"/projects/{project.id}/import_audio")
        assert response.status_code == 200
        assert "NamedProj" in response.text

    def test_import_audio_missing_project_detail(self, client: TestClient):
        response = client.get("/projects/99887766/import_audio")
        assert response.status_code == 404
        assert response.json()["message"] == "Project not found"

    def test_dashboard_missing_project_detail(self, client: TestClient):
        response = client.get("/projects/99887765")
        assert response.status_code == 404
        assert response.json()["message"] == "Project not found"

    def test_loop_gen_page_lists_configs(self, client: TestClient, session: Session):
        """gen_configs/render_configs context keys must reach the template."""
        project = _project(session, name="lgp")
        gen = LoopGenerationConfigModel(name="GenCfgX", engine_id="bass")
        render = LoopRenderingConfigModel(name="RenderCfgY", midi_port="p")
        session.add_all([gen, render])
        session.commit()
        response = client.get(f"/projects/{project.id}/loop_generation")
        assert response.status_code == 200
        assert "GenCfgX" in response.text
        assert "RenderCfgY" in response.text

    def test_loop_gen_missing_project_detail(self, client: TestClient):
        response = client.get("/projects/99887764/loop_generation")
        assert response.status_code == 404
        assert response.json()["message"] == "Project not found"

    def test_loop_gen_failure_logs_exact_message(
        self, client: TestClient, session: Session, caplog
    ):
        import logging
        from unittest.mock import patch

        project = _project(session, name="lgf2")
        gen = LoopGenerationConfigModel(name="g3", engine_id="bass")
        render = LoopRenderingConfigModel(name="r3", midi_port="p")
        session.add_all([gen, render])
        session.commit()
        with patch(
            "src.ui.routes.LoopOrchestrator"
        ) as orch_cls:
            orch_cls.return_value.capture_loop_batch_with_config.side_effect = (
                RuntimeError("x")
            )
            with caplog.at_level(logging.ERROR, logger="src.ui.routes"):
                client.post(
                    f"/projects/{project.id}/loop_generation",
                    data={
                        "batch_label": "b",
                        "gen_config_id": str(gen.id),
                        "render_config_id": str(render.id),
                        "count": "1",
                    },
                )
        assert any(
            r.message == "Loop generation batch failed" for r in caplog.records
        )

    def test_dspreset_missing_project_detail(self, client: TestClient):
        response = client.get("/projects/99887763/dspreset_settings")
        assert response.status_code == 404
        assert response.json()["message"] == "Project not found"

    def test_dspreset_wrong_type_403_detail(self, client: TestClient, session: Session):
        project = _project(session, ProjectType.SAMPLE_PACK, "sp403")
        response = client.get(f"/projects/{project.id}/dspreset_settings")
        assert response.status_code == 403
        assert response.json()["detail"] == (
            "DSPreset settings only available for virtual instruments"
        )

    def test_render_config_edit_prefills(self, client: TestClient, session: Session):
        """config_id must be fetched and passed to the template."""
        config = LoopRenderingConfigModel(
            name="PrefillName", midi_port="port-x", capture_tail_seconds=3.5
        )
        session.add(config)
        session.commit()
        response = client.get(f"/configs/rendering?config_id={config.id}")
        assert response.status_code == 200
        assert "PrefillName" in response.text
        assert "port-x" in response.text

    def test_render_config_bad_id_field_name_in_detail(
        self, client: TestClient
    ):
        response = client.post(
            "/configs/rendering?config_id=abc",
            data={"name": "x", "midi_port": "p"},
        )
        assert response.status_code == 422
        assert response.json()["detail"] == "Invalid 'config_id'"

    def test_config_submit_redirects_to_root(self, client: TestClient):
        response = client.post(
            "/configs/rendering",
            data={"name": "rd", "midi_port": "p"},
            follow_redirects=False,
        )
        assert response.headers["location"] == "/"


class TestDspresetFormEdges:
    def _vi(self, session: Session, name: str = "vi2") -> ProjectModel:
        return _project(session, ProjectType.VIRTUAL_INSTRUMENT, name)

    def test_empty_int_fields_use_defaults(self, client: TestClient, session: Session):
        """An empty form field is 'not provided', not an error."""
        project = self._vi(session)
        response = client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={
                "project_name": "vi",
                "layer_id": ["new_1"],
                "layer_name_new_1": "g",
                "layer_low_vel_new_1": "",
                "layer_high_vel_new_1": "",
            },
            follow_redirects=False,
        )
        assert response.status_code == 303
        group = session.exec(
            select(VelocityGroupModel).where(
                VelocityGroupModel.project_id == project.id
            )
        ).one()
        assert group.low_vel == 0
        assert group.high_vel == 127

    def test_bad_int_field_422_detail(self, client: TestClient, session: Session):
        project = self._vi(session, "vi422")
        response = client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={
                "project_name": "v",
                "layer_id": ["1"],
                "layer_low_vel_1": "abc",
            },
        )
        assert response.status_code == 422
        assert response.json()["detail"] == (
            "Invalid integer value for 'layer_low_vel_1'"
        )

    def test_bad_layer_id_422_detail(self, client: TestClient, session: Session):
        project = self._vi(session, "vi422b")
        response = client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={"project_name": "v", "layer_id": ["notanint"]},
        )
        assert response.status_code == 422
        assert response.json()["detail"] == "Invalid 'layer_id'"

    def test_artwork_upload_existing_dir(self, client: TestClient, session: Session, tmp_path, monkeypatch):
        """Artwork upload must succeed when the dir already exists."""
        import io
        from pathlib import Path as P

        project = self._vi(session, "viart")
        artwork_dir = P(f"data/projects/{project.id}/artwork")
        artwork_dir.mkdir(parents=True, exist_ok=True)
        files = {"artwork": ("cover.png", io.BytesIO(b"PNGDATA"), "image/png")}
        response = client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={"project_name": "v"},
            files=files,
            follow_redirects=False,
        )
        assert response.status_code == 303
        assert (artwork_dir / "cover.png").read_bytes() == b"PNGDATA"
        session.refresh(project)
        assert "cover.png" in project.meta_data["artwork_path"]

    def test_deleted_new_layer_skipped(self, client: TestClient, session: Session):
        """deleted_layers entries for never-saved 'new_*' ids must be skipped."""
        project = self._vi(session, "videl")
        response = client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={
                "project_name": "v",
                "layer_id": ["new_1"],
                "deleted_layers": ["new_1"],
            },
            follow_redirects=False,
        )
        assert response.status_code == 303
        assert (
            session.exec(
                select(VelocityGroupModel).where(
                    VelocityGroupModel.project_id == project.id
                )
            ).all()
            == []
        )

    def test_deleted_missing_layer_ok(self, client: TestClient, session: Session):
        """Deleting a layer id that no longer exists is a no-op, not a crash."""
        project = self._vi(session, "videlm")
        response = client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={
                "project_name": "v",
                "layer_id": ["987654"],
                "deleted_layers": ["987654"],
            },
            follow_redirects=False,
        )
        assert response.status_code == 303

    def test_missing_layer_update_ignored(self, client: TestClient, session: Session):
        project = self._vi(session, "vilupd")
        response = client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={"project_name": "v", "layer_id": ["987653"]},
            follow_redirects=False,
        )
        assert response.status_code == 303

    def test_delete_unlinks_own_items_sets_none_not_empty(
        self, client: TestClient, session: Session
    ):
        """Only items of the deleted group are unlinked, to NULL (not "" or
        items of other groups). Observed on items whose samples are not part
        of this project, since same-project mappings are deleted wholesale."""
        project = self._vi(session, "vifor")
        other = _project(session, ProjectType.VIRTUAL_INSTRUMENT, "vifor_other")
        g1 = VelocityGroupModel(project_id=project.id, name="g1")
        g2 = VelocityGroupModel(project_id=project.id, name="g2")
        session.add_all([g1, g2])
        session.commit()
        rec = RecordingModel(project_id=other.id, name="r", file_path="/r.wav")
        session.add(rec)
        session.commit()
        s1 = SampleModel(name="s1", recording_id=rec.id, file_path="/a.wav")
        s2 = SampleModel(name="s2", recording_id=rec.id, file_path="/b.wav")
        session.add_all([s1, s2])
        session.commit()
        i1 = SampleMappingItemModel(sample_id=s1.id, velocity_group_id=g1.id)
        i2 = SampleMappingItemModel(sample_id=s2.id, velocity_group_id=g2.id)
        session.add_all([i1, i2])
        session.commit()

        client.post(
            f"/projects/{project.id}/dspreset_settings",
            data={
                "project_name": "v",
                "layer_id": [str(g1.id)],
                "deleted_layers": [str(g1.id)],
            },
            follow_redirects=False,
        )
        session.refresh(i1)
        session.refresh(i2)
        assert i1.velocity_group_id is None
        assert i2.velocity_group_id == g2.id


class TestProcessRecordingDetail:
    def test_missing_recording_404_detail(self, client: TestClient, session: Session):
        project = _project(session, name="pr404")
        response = client.get(
            f"/projects/{project.id}/recordings/99998888/process"
        )
        assert response.status_code == 404
        assert response.json()["message"] == "Recording not found"

    def test_missing_project_also_404(self, client: TestClient, session: Session):
        _project(session, name="pr404b")
        response = client.get(
            "/projects/99998887/recordings/1/process"
        )
        assert response.status_code == 404
