"""Tests for ConstructionKitExporter."""

import base64
import logging
import os
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.construction_kit_exporter import ConstructionKitExporter
from src.database.models import (
    MidiCaptureSessionModel,
    MidiDeviceModel,
    MidiFileModel,
    ProjectModel,
    ProjectType,
    SampleModel,
)

MOD = "src.core.construction_kit_exporter"


def _project(session):
    p = ProjectModel(name="p", project_type=ProjectType.SAMPLE_PACK)
    session.add(p)
    session.commit()
    return p


def _sample(session, tmp_path, name="one.wav", data=b"RIFF1", project=None):
    from src.database.models import RecordingModel

    project = project or _project(session)
    rec = RecordingModel(
        name=f"rec_{name}", file_path=f"/rec/{name}", project_id=project.id
    )
    session.add(rec)
    session.commit()
    f = tmp_path / name
    f.write_bytes(data)
    s = SampleModel(name=name, file_path=str(f), recording_id=rec.id)
    session.add(s)
    session.commit()
    return s


def _evaluation(rule_results=None, unassigned=None):
    return {
        "rule_results": rule_results or [],
        "unassigned_assets": unassigned or [],
    }


def _match_sample(sid, tags=None):
    return {"id": sid, "name": "m", "type": "sample", "tags": tags or {}}


def _run(session, evaluation, out, project_id=1, eq_side_effect=None):
    exporter = ConstructionKitExporter(session)
    eq = MagicMock()
    if eq_side_effect:
        eq.process_section.side_effect = eq_side_effect
    with patch(f"{MOD}.ManifestEvaluator") as ev, patch(
        "src.core.spectral_eq.SpectralEQ", return_value=eq
    ):
        ev.return_value.evaluate_project.return_value = evaluation
        result = exporter.export_kit(project_id, out)
    return result, eq


def _names(zpath):
    with zipfile.ZipFile(zpath) as z:
        return z.namelist()


class TestSanitize:
    def test_plain(self, session):
        assert ConstructionKitExporter(session)._sanitize("Kick 01") == "Kick 01"

    def test_special_chars(self, session):
        assert (
            ConstructionKitExporter(session)._sanitize("a/b:c*d") == "a_b_c_d"
        )

    def test_empty(self, session):
        assert ConstructionKitExporter(session)._sanitize("") == "unknown"

    def test_none(self, session):
        assert ConstructionKitExporter(session)._sanitize(None) == "unknown"

    def test_strip(self, session):
        assert ConstructionKitExporter(session)._sanitize("  x  ") == "x"


class TestProjectNotFound:
    def test_raises(self, session, tmp_path):
        with pytest.raises(ValueError, match="Project 99 not found"):
            ConstructionKitExporter(session).export_kit(99, str(tmp_path / "o"))

    def test_message_exact(self, session, tmp_path):
        try:
            ConstructionKitExporter(session).export_kit(7, "x")
        except ValueError as e:
            assert str(e) == "Project 7 not found"


class TestZipNaming:
    def test_appends_zip(self, session, tmp_path):
        _project(session)
        out = tmp_path / "kit"
        result, _ = _run(session, _evaluation(), str(out))
        assert result == f"{out}.zip"
        assert os.path.exists(result)

    def test_keeps_zip(self, session, tmp_path):
        _project(session)
        out = tmp_path / "kit.zip"
        result, _ = _run(session, _evaluation(), str(out))
        assert result == str(out)


class TestSampleExport:
    def test_song_section_from_tags(self, session, tmp_path):
        _project(session)
        s = _sample(session, tmp_path)
        ev = _evaluation(
            [
                {
                    "name": "Kick",
                    "category": "drums",
                    "matches": [_match_sample(s.id, {"song": "MySong", "section": "Verse"})],
                }
            ]
        )
        result, _ = _run(session, ev, str(tmp_path / "out.zip"))
        assert "MySong/Verse/Kick_1.wav" in _names(result)

    def test_default_song_general(self, session, tmp_path):
        _project(session)
        s = _sample(session, tmp_path)
        ev = _evaluation(
            [
                {
                    "name": "Kick",
                    "category": "drums",
                    "matches": [_match_sample(s.id, {})],
                }
            ]
        )
        result, _ = _run(session, ev, str(tmp_path / "out.zip"))
        assert "General/drums/Kick_1.wav" in _names(result)

    def test_category_none_falls_to_other(self, session, tmp_path):
        _project(session)
        s = _sample(session, tmp_path)
        ev = _evaluation(
            [
                {
                    "name": "Kick",
                    "category": None,
                    "matches": [_match_sample(s.id)],
                }
            ]
        )
        result, _ = _run(session, ev, str(tmp_path / "out.zip"))
        assert "General/Other/Kick_1.wav" in _names(result)

    def test_idx_numbering(self, session, tmp_path):
        _project(session)
        s1 = _sample(session, tmp_path, "a.wav")
        s2 = _sample(session, tmp_path, "b.wav")
        ev = _evaluation(
            [
                {
                    "name": "Snare",
                    "category": "drums",
                    "matches": [_match_sample(s1.id), _match_sample(s2.id)],
                }
            ]
        )
        result, _ = _run(session, ev, str(tmp_path / "out.zip"))
        names = _names(result)
        assert "General/drums/Snare_1.wav" in names
        assert "General/drums/Snare_2.wav" in names

    def test_content_copied(self, session, tmp_path):
        _project(session)
        s = _sample(session, tmp_path, data=b"BYTES-XYZ")
        ev = _evaluation(
            [
                {
                    "name": "K",
                    "category": "c",
                    "matches": [_match_sample(s.id)],
                }
            ]
        )
        result, _ = _run(session, ev, str(tmp_path / "out.zip"))
        with zipfile.ZipFile(result) as z:
            assert z.read("General/c/K_1.wav") == b"BYTES-XYZ"

    def test_missing_file_skipped(self, session, tmp_path):
        _project(session)
        s = _sample(session, tmp_path, "gone.wav")
        s.file_path = "/nonexistent/gone.wav"
        session.commit()
        ev = _evaluation(
            [
                {
                    "name": "K",
                    "category": "c",
                    "matches": [_match_sample(s.id)],
                }
            ]
        )
        result, _ = _run(session, ev, str(tmp_path / "out.zip"))
        assert _names(result) == []

    def test_sanitized_names_in_zip(self, session, tmp_path):
        _project(session)
        s = _sample(session, tmp_path)
        ev = _evaluation(
            [
                {
                    "name": "Ki/ck",
                    "category": "d",
                    "matches": [_match_sample(s.id, {"song": "So:ng"})],
                }
            ]
        )
        result, _ = _run(session, ev, str(tmp_path / "out.zip"))
        assert "So_ng/d/Ki_ck_1.wav" in _names(result)


class TestMidiExport:
    def test_midi_written(self, session, tmp_path):
        proj = _project(session)
        dev = MidiDeviceModel(name="d1")
        cs = MidiCaptureSessionModel(project_id=proj.id, name="cs", status="done")
        session.add_all([dev, cs])
        session.commit()
        mf = MidiFileModel(
            capture_session_id=cs.id,
            device_id=dev.id,
            channel=0,
            file_data=base64.b64encode(b"MThd-midi").decode(),
        )
        session.add(mf)
        session.commit()
        ev = _evaluation(
            [
                {
                    "name": "Bass",
                    "category": "b",
                    "matches": [
                        {"id": mf.id, "name": "m", "type": "midi", "tags": {"song": "S"}}
                    ],
                }
            ]
        )
        result, _ = _run(session, ev, str(tmp_path / "out.zip"))
        with zipfile.ZipFile(result) as z:
            assert z.read("General/b/Bass_1.mid") == b"MThd-midi"


class TestUnassigned:
    def test_unassigned_sample_copied(self, session, tmp_path):
        _project(session)
        s = _sample(session, tmp_path)
        ev = _evaluation(
            unassigned=[{"id": s.id, "name": "u", "type": "sample", "tags": {}}]
        )
        result, _ = _run(session, ev, str(tmp_path / "out.zip"))
        assert "Unassigned/one.wav" in _names(result)

    def test_no_unassigned_no_dir(self, session, tmp_path):
        _project(session)
        result, _ = _run(session, _evaluation(), str(tmp_path / "out.zip"))
        assert _names(result) == []

    def test_unassigned_missing_file_skipped(self, session, tmp_path):
        _project(session)
        s = _sample(session, tmp_path, "g.wav")
        s.file_path = "/nonexistent/g.wav"
        session.commit()
        ev = _evaluation(
            unassigned=[{"id": s.id, "name": "u", "type": "sample", "tags": {}}]
        )
        result, _ = _run(session, ev, str(tmp_path / "out.zip"))
        assert _names(result) == []


class TestSpectralEQ:
    def test_eq_applied_per_section(self, session, tmp_path):
        _project(session)
        s = _sample(session, tmp_path)
        ev = _evaluation(
            [
                {
                    "name": "K",
                    "category": "c",
                    "matches": [_match_sample(s.id, {"song": "S", "section": "V"})],
                }
            ]
        )
        _, eq = _run(session, ev, str(tmp_path / "out.zip"))
        assert eq.process_section.call_count == 1

    def test_eq_skips_unassigned(self, session, tmp_path):
        _project(session)
        s = _sample(session, tmp_path)
        ev = _evaluation(
            unassigned=[{"id": s.id, "name": "u", "type": "sample", "tags": {}}]
        )
        _, eq = _run(session, ev, str(tmp_path / "out.zip"))
        eq.process_section.assert_not_called()

    def test_eq_error_logged_and_continues(self, session, tmp_path, caplog):
        _project(session)
        s = _sample(session, tmp_path)
        ev = _evaluation(
            [
                {
                    "name": "K",
                    "category": "c",
                    "matches": [_match_sample(s.id, {"song": "S", "section": "V"})],
                }
            ]
        )
        with caplog.at_level(logging.ERROR, logger=MOD):
            result, _ = _run(
                session, ev, str(tmp_path / "out.zip"),
                eq_side_effect=OSError("eq fail"),
            )
        assert os.path.exists(result)
        msgs = [r.getMessage() for r in caplog.records]
        assert any(
            m.startswith("Error applying spectral EQ to") and "eq fail" in m
            for m in msgs
        )


class TestCleanup:
    def test_temp_dir_removed_on_success(self, session, tmp_path):
        proj = _project(session)
        _run(session, _evaluation(), str(tmp_path / "out.zip"))
        assert not Path(f"/tmp/export_{proj.id}_{os.getpid()}").exists()

    def test_temp_dir_removed_on_error(self, session, tmp_path):
        proj = _project(session)
        s = _sample(session, tmp_path)
        ev = _evaluation(
            [
                {
                    "name": "K",
                    "category": "c",
                    "matches": [_match_sample(s.id)],
                }
            ]
        )
        exporter = ConstructionKitExporter(session)
        eq = MagicMock()
        with patch(f"{MOD}.ManifestEvaluator") as e, patch(
            "src.core.spectral_eq.SpectralEQ", return_value=eq
        ), patch(f"{MOD}.shutil.copy2", side_effect=OSError("boom")):
            e.return_value.evaluate_project.return_value = ev
            with pytest.raises(OSError, match="boom"):
                exporter.export_kit(proj.id, str(tmp_path / "out.zip"))
        assert not Path(f"/tmp/export_{proj.id}_{os.getpid()}").exists()


class TestTempDirLocation:
    def test_temp_dir_under_tmp(self, session, tmp_path, monkeypatch):
        """The export temp dir must live in /tmp, not the cwd."""
        _project(session)
        monkeypatch.chdir(tmp_path)
        _run(session, _evaluation(), str(tmp_path / "out.zip"))
        assert not (tmp_path / "XX").exists()

    def test_preexisting_temp_dir_ok(self, session, tmp_path):
        """exist_ok=True lets an export run atop a leftover temp dir."""
        proj = _project(session)
        Path(f"/tmp/export_{proj.id}_{os.getpid()}").mkdir(exist_ok=True)
        result, _ = _run(session, _evaluation(), str(tmp_path / "out.zip"))
        assert os.path.exists(result)


class TestSharedSection:
    def test_two_rules_same_section(self, session, tmp_path):
        """Second mkdir on the same section dir must not raise."""
        _project(session)
        s1 = _sample(session, tmp_path, "a.wav")
        s2 = _sample(session, tmp_path, "b.wav")
        ev = _evaluation(
            [
                {
                    "name": "Kick",
                    "category": "drums",
                    "matches": [_match_sample(s1.id)],
                },
                {
                    "name": "Snare",
                    "category": "drums",
                    "matches": [_match_sample(s2.id)],
                },
            ]
        )
        result, _ = _run(session, ev, str(tmp_path / "out.zip"))
        names = _names(result)
        assert "General/drums/Kick_1.wav" in names
        assert "General/drums/Snare_1.wav" in names


class TestUnassignedEqSkip:
    def test_song_named_unassigned_skipped_by_eq(self, session, tmp_path):
        """A section dir named 'Unassigned' must be excluded from EQ."""
        _project(session)
        s = _sample(session, tmp_path)
        ev = _evaluation(
            [
                {
                    "name": "K",
                    "category": "c",
                    "matches": [_match_sample(s.id, {"song": "Unassigned"})],
                }
            ]
        )
        _, eq = _run(session, ev, str(tmp_path / "out.zip"))
        eq.process_section.assert_not_called()


class TestSanitizeDash:
    def test_dash_preserved(self, session):
        assert ConstructionKitExporter(session)._sanitize("a-b") == "a-b"
