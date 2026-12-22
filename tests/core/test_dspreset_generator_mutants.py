"""Mutation-hardening tests for src/core/dspreset_generator.py.

Drives the generator end-to-end into a tmp_path with real model objects
(the generator only needs `project.project_model`, so a lightweight stub
stands in for the Project facade) and pins the exact XML shape, printed
output, and error paths.
"""

import types
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from sqlmodel import Session

from src.core.dspreset_generator import DecentSamplerPresetGenerator
from src.core.instrument_data import InstrumentData
from src.database.models import (
    ProjectModel,
    ProjectType,
    RecordingModel,
    SampleMappingItemModel,
    SampleModel,
    VelocityGroupModel,
)

FIXTURE_WAV = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_audio.wav"


def _project_stub(session: Session) -> types.SimpleNamespace:
    pm = ProjectModel(name="VI", project_type=ProjectType.VIRTUAL_INSTRUMENT.value)
    session.add(pm)
    session.commit()
    session.refresh(pm)
    return types.SimpleNamespace(project_model=pm)


def _add_recording(session: Session, pm: ProjectModel) -> RecordingModel:
    rec = RecordingModel(
        name="r", project_id=pm.id, file_path="unused", status="uploaded"
    )
    session.add(rec)
    session.commit()
    session.refresh(rec)
    return rec


def _add_sample(session: Session, rec: RecordingModel, name: str) -> SampleModel:
    s = SampleModel(recording_id=rec.id, name=name, file_path=str(FIXTURE_WAV))
    session.add(s)
    session.commit()
    session.refresh(s)
    return s


def _gen(project_stub, instrument_data, out_dir) -> DecentSamplerPresetGenerator:
    return DecentSamplerPresetGenerator(project_stub, instrument_data, str(out_dir))


def _out_lines(capsys) -> list[str]:
    return capsys.readouterr().out.splitlines()


class TestSanitizeFilename:
    def test_spaces_and_case(self, tmp_path, session):
        stub = _project_stub(session)
        g = _gen(stub, InstrumentData(name="My Grand Piano", author="a"), tmp_path)
        assert g._sanitize_filename("My Grand Piano") == "my_grand_piano"
        assert g._sanitize_filename("NoSpaces") == "nospaces"
        assert g._sanitize_filename("A  B") == "a__b"


class TestGeneratePreset:
    def test_full_preset_structure(self, session, tmp_path, capsys):
        stub = _project_stub(session)
        rec = _add_recording(session, stub.project_model)
        s = _add_sample(session, rec, "s1")
        vg = VelocityGroupModel(
            project_id=stub.project_model.id, name="loud", low_vel=64, high_vel=127
        )
        session.add(vg)
        session.commit()
        session.refresh(vg)
        session.add(
            SampleMappingItemModel(
                sample_id=s.id,
                velocity_group_id=vg.id,
                key_range_start=36,
                key_range_end=48,
                root_note=40,
            )
        )
        session.commit()

        g = _gen(
            stub,
            InstrumentData(name="Test Piano", author="me", version="2.1"),
            tmp_path,
        )
        g.generate_preset()

        inst_dir = tmp_path / "test_piano"
        dspreset = inst_dir / "test_piano.dspreset"
        assert dspreset.exists()
        assert (inst_dir / "Samples" / "dummy_audio.wav").exists()
        assert (inst_dir / "Artwork").is_dir()

        tree = ET.parse(dspreset)
        root = tree.getroot()
        assert root.tag == "DecentSampler"
        assert root.get("minVersion") == "1.0.0"
        assert root.get("version") == "2.1"
        assert root.find("ui") is not None

        groups = root.find("groups")
        names = [gr.get("name") for gr in groups]
        assert "loud" in names
        loud = next(gr for gr in groups if gr.get("name") == "loud")
        assert loud.get("loVel") == "64"
        assert loud.get("hiVel") == "127"
        sample_el = loud.find("sample")
        assert sample_el is not None
        assert sample_el.get("path") == str(Path("Samples") / "dummy_audio.wav")
        assert sample_el.get("rootNote") == "40"
        assert sample_el.get("loKey") == "36"
        assert sample_el.get("hiKey") == "48"

        lines = _out_lines(capsys)
        assert f"INFO: Created instrument directory: {inst_dir}" in lines
        assert f"INFO: Created Samples directory: {inst_dir / 'Samples'}" in lines
        assert f"INFO: Created Artwork directory: {inst_dir / 'Artwork'}" in lines
        assert f"INFO: Generated preset file: {dspreset}" in lines
        assert all(gr.tag == "group" for gr in groups)

    def test_regenerate_is_idempotent(self, session, tmp_path, capsys):
        # exist_ok=True mutants: second run into the same tree must not raise.
        stub = _project_stub(session)
        g = _gen(stub, InstrumentData(name="P", author="a"), tmp_path)
        g.generate_preset()
        capsys.readouterr()  # discard first run's output
        g.generate_preset()
        assert (
            f"INFO: Generated preset file: {tmp_path / 'p' / 'p.dspreset'}"
            in _out_lines(capsys)
        )
        assert (tmp_path / "p" / "p.dspreset").exists()

    def test_no_version_attribute_when_unset(self, session, tmp_path):
        stub = _project_stub(session)
        _gen(stub, InstrumentData(name="P", author="a"), tmp_path).generate_preset()
        root = ET.parse(tmp_path / "p" / "p.dspreset").getroot()
        assert root.get("version") is None

    def test_xml_declaration_written(self, session, tmp_path):
        stub = _project_stub(session)
        _gen(stub, InstrumentData(name="P", author="a"), tmp_path).generate_preset()
        text = (tmp_path / "p" / "p.dspreset").read_text()
        assert text.startswith("<?xml")

    def test_unassigned_sample_lands_in_default_group(self, session, tmp_path):
        stub = _project_stub(session)
        rec = _add_recording(session, stub.project_model)
        _add_sample(session, rec, "s1")  # no mapping item
        _gen(stub, InstrumentData(name="P", author="a"), tmp_path).generate_preset()
        groups = ET.parse(tmp_path / "p" / "p.dspreset").getroot().find("groups")
        default = next(gr for gr in groups if gr.get("name") == "Unassigned")
        assert default.get("loVel") == "0"
        assert default.get("hiVel") == "127"
        sample_el = default.find("sample")
        # Unmapped sample gets default root note 60 with key range = root note
        assert sample_el.get("rootNote") == "60"
        assert sample_el.get("loKey") == "60"
        assert sample_el.get("hiKey") == "60"

    def test_mapped_group_membership_uses_velocity_group_id(self, session, tmp_path):
        stub = _project_stub(session)
        rec = _add_recording(session, stub.project_model)
        s = _add_sample(session, rec, "s1")
        vg = VelocityGroupModel(
            project_id=stub.project_model.id, name="soft", low_vel=0, high_vel=63
        )
        session.add(vg)
        session.commit()
        session.refresh(vg)
        # Mapping exists but velocity_group_id is NULL -> Unassigned group.
        session.add(
            SampleMappingItemModel(sample_id=s.id, velocity_group_id=None, root_note=72)
        )
        session.commit()
        _gen(stub, InstrumentData(name="P", author="a"), tmp_path).generate_preset()
        groups = ET.parse(tmp_path / "p" / "p.dspreset").getroot().find("groups")
        soft = next(gr for gr in groups if gr.get("name") == "soft")
        assert soft.find("sample") is None
        unassigned = next(gr for gr in groups if gr.get("name") == "Unassigned")
        assert unassigned.find("sample").get("rootNote") == "72"

    def test_missing_sample_file_warns_and_skips(self, session, tmp_path, capsys):
        stub = _project_stub(session)
        rec = _add_recording(session, stub.project_model)
        s = SampleModel(
            recording_id=rec.id, name="ghost", file_path="/nonexistent/x.wav"
        )
        session.add(s)
        session.commit()
        _gen(stub, InstrumentData(name="P", author="a"), tmp_path).generate_preset()
        assert (
            "WARNING: Sample source file not found, skipping: /nonexistent/x.wav"
            in _out_lines(capsys)
        )
        unassigned = (
            ET.parse(tmp_path / "p" / "p.dspreset")
            .getroot()
            .find("groups")
            .find("group")
        )
        assert unassigned.find("sample") is None

    def test_copy_error_reports_and_skips(self, session, tmp_path, capsys):
        stub = _project_stub(session)
        rec = _add_recording(session, stub.project_model)
        _add_sample(session, rec, "s1")
        with patch(
            "src.core.dspreset_generator.shutil.copy2",
            side_effect=OSError("disk full"),
        ):
            _gen(stub, InstrumentData(name="P", author="a"), tmp_path).generate_preset()
        assert (
            "ERROR: Could not copy sample file dummy_audio.wav: disk full"
            in _out_lines(capsys)
        )

    def test_makedirs_failure_aborts(self, session, tmp_path, capsys):
        stub = _project_stub(session)
        with patch(
            "src.core.dspreset_generator.os.makedirs",
            side_effect=OSError("read-only"),
        ):
            _gen(stub, InstrumentData(name="P", author="a"), tmp_path).generate_preset()
        assert (
            "ERROR: Could not create instrument directories: read-only"
            in _out_lines(capsys)
        )
        assert not (tmp_path / "p" / "p.dspreset").exists()

    def test_write_failure_reports(self, session, tmp_path, capsys):
        stub = _project_stub(session)
        with patch.object(ET.ElementTree, "write", side_effect=OSError("no space")):
            _gen(stub, InstrumentData(name="P", author="a"), tmp_path).generate_preset()
        assert "ERROR: Could not write .dspreset file: no space" in _out_lines(capsys)

    def test_artwork_copied_and_in_ui(self, session, tmp_path, capsys):
        stub = _project_stub(session)
        art = tmp_path / "bg.png"
        art.write_bytes(b"\x89PNG")
        _gen(
            stub,
            InstrumentData(name="P", author="a", ui_background_image_path=str(art)),
            tmp_path / "out",
        ).generate_preset()
        inst_dir = tmp_path / "out" / "p"
        assert (inst_dir / "Artwork" / "bg.png").exists()
        root = ET.parse(inst_dir / "p.dspreset").getroot()
        bg = root.find("ui").find("tab").find("background")
        assert bg.get("image") == str(Path("Artwork") / "bg.png")
        assert (
            f"INFO: Copied artwork: {art} to {inst_dir / 'Artwork' / 'bg.png'}"
            in _out_lines(capsys)
        )

    def test_missing_artwork_warns_no_background(self, session, tmp_path, capsys):
        stub = _project_stub(session)
        missing = str(tmp_path / "gone.png")
        _gen(
            stub,
            InstrumentData(name="P", author="a", ui_background_image_path=missing),
            tmp_path,
        ).generate_preset()
        assert f"WARNING: Artwork source file not found: {missing}" in _out_lines(
            capsys
        )
        root = ET.parse(tmp_path / "p" / "p.dspreset").getroot()
        assert root.find("ui").find("tab") is None

    def test_artwork_copy_error_no_background(self, session, tmp_path, capsys):
        stub = _project_stub(session)
        art = tmp_path / "bg.png"
        art.write_bytes(b"\x89PNG")
        with patch(
            "src.core.dspreset_generator.shutil.copy2",
            side_effect=OSError("denied"),
        ):
            _gen(
                stub,
                InstrumentData(name="P", author="a", ui_background_image_path=str(art)),
                tmp_path / "out",
            ).generate_preset()
        assert "ERROR: Could not copy artwork file bg.png: denied" in _out_lines(capsys)
        root = ET.parse(tmp_path / "out" / "p" / "p.dspreset").getroot()
        assert root.find("ui").find("tab") is None

    def test_project_without_velocity_groups(self, session, tmp_path, capsys):
        pm = ProjectModel(name="VI", project_type=ProjectType.VIRTUAL_INSTRUMENT.value)
        session.add(pm)
        session.commit()
        session.refresh(pm)
        # Break the relationship attribute entirely
        stub = types.SimpleNamespace(project_model=None)
        g = DecentSamplerPresetGenerator(
            stub, InstrumentData(name="P", author="a"), str(tmp_path)
        )
        groups = g._create_groups_element(str(tmp_path))
        assert (
            "INFO: Project is not a virtual instrument or has no velocity groups."
            in _out_lines(capsys)
        )
        assert len(list(groups)) == 0

        # A non-None project model that simply lacks the attribute must also
        # take the early return (kills `or` -> `and` on the guard).
        stub2 = types.SimpleNamespace(
            project_model=types.SimpleNamespace(recordings=[])
        )
        g2 = DecentSamplerPresetGenerator(
            stub2, InstrumentData(name="P", author="a"), str(tmp_path)
        )
        capsys.readouterr()
        groups2 = g2._create_groups_element(str(tmp_path))
        assert (
            "INFO: Project is not a virtual instrument or has no velocity groups."
            in _out_lines(capsys)
        )
        assert len(list(groups2)) == 0


class TestLoopAttributes:
    def test_loop_sample_gets_loop_attributes_from_metadata(self, session, tmp_path):
        import json

        import soundfile as sf

        stub = _project_stub(session)
        rec = _add_recording(session, stub.project_model)
        s = _add_sample(session, rec, "loop1")
        s.sample_type = "loop"
        s.metadata_json = json.dumps({"loop_start": 100, "loop_end": 2000})
        session.commit()
        _gen(stub, InstrumentData(name="P", author="a"), tmp_path).generate_preset()
        sample_el = (
            ET.parse(tmp_path / "p" / "p.dspreset")
            .getroot()
            .find("groups")
            .find("group")
            .find("sample")
        )
        assert sample_el.get("loopEnabled") == "true"
        assert sample_el.get("loopStart") == "100"
        assert sample_el.get("loopEnd") == "2000"

        frames = sf.info(str(tmp_path / "p" / "Samples" / "dummy_audio.wav")).frames
        assert frames > 0

    def test_loop_sample_without_metadata_loops_whole_file(self, session, tmp_path):
        import soundfile as sf

        stub = _project_stub(session)
        rec = _add_recording(session, stub.project_model)
        s = _add_sample(session, rec, "loop1")
        s.sample_type = "loop"
        session.commit()
        _gen(stub, InstrumentData(name="P", author="a"), tmp_path).generate_preset()
        sample_el = (
            ET.parse(tmp_path / "p" / "p.dspreset")
            .getroot()
            .find("groups")
            .find("group")
            .find("sample")
        )
        frames = sf.info(str(tmp_path / "p" / "Samples" / "dummy_audio.wav")).frames
        assert sample_el.get("loopEnabled") == "true"
        assert sample_el.get("loopStart") == "0"
        assert sample_el.get("loopEnd") == str(frames - 1)

    def test_one_shot_sample_has_no_loop_attributes(self, session, tmp_path):
        stub = _project_stub(session)
        rec = _add_recording(session, stub.project_model)
        _add_sample(session, rec, "hit1")
        _gen(stub, InstrumentData(name="P", author="a"), tmp_path).generate_preset()
        sample_el = (
            ET.parse(tmp_path / "p" / "p.dspreset")
            .getroot()
            .find("groups")
            .find("group")
            .find("sample")
        )
        assert sample_el.get("loopEnabled") is None
        assert sample_el.get("loopStart") is None
        assert sample_el.get("loopEnd") is None


class TestCreateUiElement:
    def test_requires_both_path_and_copy_success(self, session, tmp_path):
        stub = _project_stub(session)
        g = _gen(
            stub,
            InstrumentData(name="P", author="a", ui_background_image_path="/x/bg.png"),
            tmp_path,
        )
        # `and` semantics: either condition alone is insufficient.
        ui = g._create_ui_element(artwork_successfully_copied=False)
        assert ui.find("tab") is None
        g.instrument_data.ui_background_image_path = None
        ui = g._create_ui_element(artwork_successfully_copied=True)
        assert ui.find("tab") is None

        # Default flag is False: an artwork path alone must not emit a tab.
        g.instrument_data.ui_background_image_path = "/x/bg.png"
        ui = g._create_ui_element()
        assert ui.find("tab") is None

    def test_tab_structure(self, session, tmp_path):
        stub = _project_stub(session)
        g = _gen(
            stub,
            InstrumentData(name="P", author="a", ui_background_image_path="/x/bg.png"),
            tmp_path,
        )
        ui = g._create_ui_element(artwork_successfully_copied=True)
        tab = ui.find("tab")
        assert tab is not None
        assert tab.get("name") == "main"
        bg = tab.find("background")
        assert bg is not None
        assert bg.get("image") == str(Path("Artwork") / "bg.png")


class TestCreateRootElement:
    def test_min_version_and_optional_version(self, session, tmp_path):
        stub = _project_stub(session)
        g = _gen(stub, InstrumentData(name="P", author="a"), tmp_path)
        root = g._create_root_element()
        assert root.tag == "DecentSampler"
        assert root.get("minVersion") == "1.0.0"
        assert root.get("version") is None

        g.instrument_data.version = "3.0"
        assert g._create_root_element().get("version") == "3.0"
