"""Mutation-hardening tests for src/core/project.py.

Exercises the Project facade directly — both session modes (caller-provided
and internally-managed), exact error/log text, metadata extraction, and the
MIDI-capture wrappers with the hardware boundary mocked.
"""

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.inspection import inspect
from sqlmodel import Session, select

from src.core.project import Project
from src.database.models import (
    MidiCaptureSessionModel,
    MidiFileModel,
    ProjectModel,
    ProjectType,
    RecordingModel,
    SampleModel,
)

FIXTURE_WAV = Path(__file__).resolve().parent / "fixtures" / "dummy_audio.wav"


@pytest.fixture
def project(session: Session) -> ProjectModel:
    p = ProjectModel(name="P", project_type=ProjectType.SAMPLE_PACK.value)
    session.add(p)
    session.commit()
    return p


def _messages(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records]


class TestInit:
    def test_provided_session(self, session, project, caplog):
        with caplog.at_level(logging.DEBUG):
            core = Project(project.id, db_session=session)
        assert core.project_model.id == project.id
        assert "Using provided db_session for Project initialization." in _messages(
            caplog
        )
        assert (
            f"Successfully initialized Project core for project: {project.name}"
            in _messages(caplog)
        )

    def test_missing_project_with_session(self, session, caplog):
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(ValueError, match="^Project with id 999999 not found$"),
        ):
            Project(999999, db_session=session)
        assert "Project with id 999999 not found in database." in _messages(caplog)

    def test_missing_project_no_session(self, engine):
        with pytest.raises(ValueError, match="^No project found with ID 999999$"):
            Project(999999)


class TestAddRecording:
    def test_missing_file(self, session, project, caplog):
        core = Project(project.id, db_session=session)
        missing = "/nonexistent/nope.wav"
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(FileNotFoundError),
        ):
            core.add_recording(missing, "take1")
        assert f"Recording file not found: {missing}" in _messages(caplog)

    def test_metadata_extracted_from_real_audio(self, session, project):
        core = Project(project.id, db_session=session)
        rec = core.add_recording(str(FIXTURE_WAV), "take1")
        assert rec.id is not None
        assert rec.name == "take1"
        assert rec.project_id == project.id
        assert rec.status == "uploaded"
        assert rec.duration and rec.duration > 0
        assert rec.sample_rate and rec.sample_rate > 0
        assert rec.channels in (1, 2)
        assert rec.file_size_bytes and rec.file_size_bytes > 0

    def test_caller_session_flush_only(self, session, project):
        # manage_session=False: flush assigns an id but nothing is committed —
        # a rollback must drop the row.
        core = Project(project.id, db_session=session)
        rec = core.add_recording(str(FIXTURE_WAV), "take1")
        assert rec.id is not None
        session.rollback()
        assert (
            session.exec(
                select(RecordingModel).where(RecordingModel.id == rec.id)
            ).first()
            is None
        )

    def test_managed_session_commits(self, engine, session, project):
        # No caller session -> the Project commits internally.
        core = Project(project.id)  # uses session_scope internally
        rec = core.add_recording(str(FIXTURE_WAV), "take1")
        assert (
            session.exec(
                select(RecordingModel).where(RecordingModel.id == rec.id)
            ).first()
            is not None
        )

    def test_invalid_audio_rejected(self, session, project, tmp_path, caplog):
        bad = tmp_path / "bad.wav"
        bad.write_text("not audio")
        core = Project(project.id, db_session=session)
        with caplog.at_level(logging.ERROR):
            with pytest.raises(ValueError, match="^Invalid audio file or unsupported format:"):
                core.add_recording(str(bad), "take1")
        assert any(
            m.startswith("Error getting audio properties for ")
            for m in _messages(caplog)
        )


class TestGetAndListRecordings:
    def _seed(self, session, project) -> RecordingModel:
        rec = RecordingModel(
            name="r1",
            project_id=project.id,
            file_path="/x.wav",
            status="uploaded",
        )
        session.add(rec)
        session.commit()
        return rec

    def test_get_found(self, session, project, caplog):
        rec = self._seed(session, project)
        core = Project(project.id, db_session=session)
        with caplog.at_level(logging.DEBUG):
            got = core.get_recording(rec.id)
        assert got is not None and got.id == rec.id
        assert f"Found recording: {rec.name}" in _messages(caplog)

    def test_get_wrong_project(self, session, project, caplog):
        other = ProjectModel(name="Q", project_type=ProjectType.SAMPLE_PACK.value)
        session.add(other)
        session.commit()
        rec = RecordingModel(
            name="r", project_id=other.id, file_path="/x.wav", status="uploaded"
        )
        session.add(rec)
        session.commit()
        core = Project(project.id, db_session=session)
        with caplog.at_level(logging.DEBUG):
            assert core.get_recording(rec.id) is None
        msgs = _messages(caplog)
        assert (
            f"Recording ID {rec.id} found but does not belong to project ID {project.id}."
            in msgs
        )

    def test_get_missing(self, session, project, caplog):
        core = Project(project.id, db_session=session)
        with caplog.at_level(logging.DEBUG):
            assert core.get_recording(424242) is None
        assert (
            f"Recording ID 424242 not found for project ID {project.id}."
            in _messages(caplog)
        )

    def test_list_only_own_project(self, session, project, caplog):
        self._seed(session, project)
        other = ProjectModel(name="Q", project_type=ProjectType.SAMPLE_PACK.value)
        session.add(other)
        session.commit()
        session.add(
            RecordingModel(
                name="other", project_id=other.id,
                file_path="/y.wav", status="uploaded",
            )
        )
        session.commit()
        core = Project(project.id, db_session=session)
        with caplog.at_level(logging.DEBUG):
            recs = core.list_recordings()
        assert [r.name for r in recs] == ["r1"]
        assert (
            f"Found 1 recordings for project ID {project.id}." in _messages(caplog)
        )


class TestProcessRecording:
    def test_missing_recording(self, session, project, tmp_path, caplog):
        core = Project(project.id, db_session=session)
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(
                ValueError,
                match=f"^Recording ID 555 not found for project {project.id}.$",
            ),
        ):
            core.process_recording(555, str(tmp_path / "out"))
        assert (
            f"Recording ID 555 not found for project {project.id}."
            in _messages(caplog)
        )

    def test_chain_context_and_params(self, session, project, tmp_path):
        rec = RecordingModel(
            name="r", project_id=project.id,
            file_path=str(FIXTURE_WAV), status="uploaded",
        )
        session.add(rec)
        session.commit()
        core = Project(project.id, db_session=session)

        captured = {}

        def fake_chain(initial_data, initial_data_type, chain_definition, context):
            captured.update(
                initial_data=initial_data,
                initial_data_type=initial_data_type,
                chain=chain_definition,
                context=context,
            )
            return [{"id": 1}]

        with patch(
            "src.core.project.execute_stage_chain", side_effect=fake_chain
        ):
            out = core.process_recording(
                rec.id, str(tmp_path / "out"), process_params={"extra": 1}
            )
        assert out == [{"id": 1}]
        assert captured["initial_data"] == rec.file_path
        assert captured["initial_data_type"] == "file_path"
        chain = captured["chain"]
        assert chain[0]["stage_name"] == "intelligent_slicing"
        assert chain[0]["params"]["enable_quality_control"] is True
        assert chain[0]["params"]["extra"] == 1
        ctx = captured["context"]
        assert ctx["recording_id"] == rec.id
        assert ctx["project_id"] == project.id
        assert ctx["db_session"] is session
        assert ctx["file_path"] == rec.file_path
        assert ctx["audio_file"] == rec.file_path
        assert ctx["project_type"] == project.project_type

    def test_chain_failure_marks_failed_and_cleans(
        self, session, project, tmp_path, caplog
    ):
        rec = RecordingModel(
            name="r", project_id=project.id,
            file_path=str(FIXTURE_WAV), status="uploaded",
        )
        session.add(rec)
        session.commit()
        core = Project(project.id, db_session=session)
        with (
            caplog.at_level(logging.ERROR),
            patch(
                "src.core.project.execute_stage_chain",
                side_effect=RuntimeError("boom"),
            ),
            pytest.raises(RuntimeError, match="boom"),
        ):
            core.process_recording(rec.id, str(tmp_path / "out"))
        assert rec.status == "failed"
        assert f"Failed to process recording {rec.id}" in _messages(caplog)


class TestMidi:
    def test_list_devices(self, session, project, caplog):
        core = Project(project.id, db_session=session)
        with (
            caplog.at_level(logging.INFO),
            patch(
                "src.core.project.list_available_midi_devices",
                return_value=["dev1", "dev2"],
            ) as m,
        ):
            devices = core.list_midi_devices()
        assert devices == ["dev1", "dev2"]
        m.assert_called_once_with(session)
        assert "Found 2 MIDI devices." in _messages(caplog)

    def test_list_devices_error_logged(self, session, project, caplog):
        core = Project(project.id, db_session=session)
        with (
            caplog.at_level(logging.ERROR),
            patch(
                "src.core.project.list_available_midi_devices",
                side_effect=RuntimeError("hw gone"),
            ),
            pytest.raises(RuntimeError),
        ):
            core.list_midi_devices()
        assert (
            "Error listing MIDI devices in Project.list_midi_devices"
            in _messages(caplog)
        )

    def test_create_capture_session(self, session, project, caplog):
        core = Project(project.id, db_session=session)
        recorder = MagicMock()
        with (
            caplog.at_level(logging.INFO),
            patch("src.core.project.MidiRecorder", return_value=recorder) as cls,
        ):
            out = core.create_midi_capture_session("keys", ["dev1"])
        assert out is recorder
        assert cls.call_args.kwargs == {
            "project_id": project.id,
            "selected_device_names": ["dev1"],
            "session_name": "keys",
            "db": session,
        }
        assert (
            "Successfully initialized MidiRecorder for session 'keys'."
            in _messages(caplog)
        )

    def test_create_capture_session_error_logged(self, session, project, caplog):
        core = Project(project.id, db_session=session)
        with (
            caplog.at_level(logging.ERROR),
            patch(
                "src.core.project.MidiRecorder", side_effect=ValueError("bad")
            ),
            pytest.raises(ValueError),
        ):
            core.create_midi_capture_session("keys", ["dev1"])
        assert (
            "Error creating MIDI capture session 'keys' in Project"
            in _messages(caplog)
        )

    def _seed_session(self, session, project, name="s1") -> MidiCaptureSessionModel:
        cs = MidiCaptureSessionModel(
            name=name, project_id=project.id, status="completed"
        )
        session.add(cs)
        session.commit()
        return cs

    def test_list_capture_sessions(self, session, project, caplog):
        self._seed_session(session, project)
        core = Project(project.id, db_session=session)
        with caplog.at_level(logging.DEBUG):
            sessions = core.list_midi_capture_sessions()
        names = [s.name for s in sessions if s.project_id == project.id]
        assert "s1" in names
        assert (
            f"Found {len(sessions)} MIDI capture sessions for project ID {project.id}."
            in _messages(caplog)
        )

    def test_get_capture_session_paths(self, session, project, caplog):
        cs = self._seed_session(session, project)
        core = Project(project.id, db_session=session)
        with caplog.at_level(logging.DEBUG):
            assert core.get_midi_capture_session(cs.id) is not None
            assert core.get_midi_capture_session(999999) is None
        msgs = _messages(caplog)
        assert f"Found MIDI capture session: {cs.name}" in msgs
        assert (
            f"MIDI capture session ID 999999 not found for project ID {project.id}."
            in msgs
        )

    def test_get_midi_files_missing_session(self, session, project, caplog):
        core = Project(project.id, db_session=session)
        with caplog.at_level(logging.WARNING):
            assert core.get_midi_files_for_session(999999) == []
        assert (
            f"MIDI capture session ID 999999 not found or does not belong to "
            f"project ID {project.id}." in _messages(caplog)
        )

    def test_get_midi_files_ordered(self, session, project):
        cs = self._seed_session(session, project)
        f1 = MidiFileModel(
            capture_session_id=cs.id, device_id=1, channel=0, file_data="a"
        )
        f2 = MidiFileModel(
            capture_session_id=cs.id, device_id=1, channel=0, file_data="b"
        )
        session.add_all([f1, f2])
        session.commit()
        core = Project(project.id, db_session=session)
        files = core.get_midi_files_for_session(cs.id)
        assert [f.file_data for f in files] == ["a", "b"]


class TestExactMessagesAndEdges:
    """Pins exact log/exception text and boundary behavior mutants flip."""

    def test_init_and_load_logs(self, session, project, caplog):
        with caplog.at_level(logging.DEBUG):
            Project(project.id, db_session=session)
        msgs = _messages(caplog)
        assert f"Initializing Project core for project_id: {project.id}" in msgs

    def test_load_log_on_managed_session(
        self, engine, session, project, caplog
    ):
        # "Successfully loaded project" is only logged on the internally
        # managed session path; the provided-session path logs a different line.
        with caplog.at_level(logging.DEBUG):
            Project(project.id)
        msgs = _messages(caplog)
        assert (
            "No db_session provided, creating local session for Project "
            "initialization." in msgs
        )
        assert (
            f"Successfully loaded project: {project.name} (ID: {project.id})"
            in msgs
        )

    def test_init_db_error_logged(self, session, project, caplog):
        with (
            caplog.at_level(logging.ERROR),
            patch.object(
                session, "get", side_effect=SQLAlchemyError("db down")
            ),
            pytest.raises(SQLAlchemyError),
        ):
            Project(project.id, db_session=session)
        assert any(
            m.startswith(
                f"Database error during Project initialization for project_id "
                f"{project.id}:"
            )
            for m in _messages(caplog)
        )

    def test_missing_file_message(self, session, project):
        core = Project(project.id, db_session=session)
        with pytest.raises(
            FileNotFoundError, match="^Recording file not found: /nonexistent/x.wav$"
        ):
            core.add_recording("/nonexistent/x.wav", "n")

    def test_add_recording_logs_and_mono_channels(
        self, session, project, caplog
    ):
        core = Project(project.id, db_session=session)
        with caplog.at_level(logging.INFO):
            rec = core.add_recording(str(FIXTURE_WAV), "take1")
        msgs = _messages(caplog)
        assert rec.channels == 1  # dummy_audio.wav is mono
        assert any(
            m.startswith(
                f"Adding recording 'take1' from path '{FIXTURE_WAV}' "
                f"to project ID {project.id}."
            )
            for m in msgs
        )
        assert any(
            m.startswith(
                f"Extracted metadata using librosa for {FIXTURE_WAV}: "
                f"SR={rec.sample_rate}, Duration={rec.duration}s, Channels=1"
            )
            for m in msgs
        )
        assert any(
            m.startswith(f"Retrieved file size for {FIXTURE_WAV}: ")
            for m in msgs
        )
        assert (
            f"Successfully added recording 'take1' with ID {rec.id}." in msgs
        )

    def test_stereo_file_reports_two_channels(
        self, session, project, tmp_path
    ):
        stereo = tmp_path / "stereo.wav"
        sf.write(stereo, np.zeros((4410, 2), dtype="float32"), 44100)
        core = Project(project.id, db_session=session)
        rec = core.add_recording(str(stereo), "st")
        assert rec.channels == 2

    def test_filesize_failure_still_adds_recording(
        self, session, project, caplog
    ):
        core = Project(project.id, db_session=session)
        with (
            caplog.at_level(logging.ERROR),
            patch(
                "src.core.project.os.path.getsize",
                side_effect=OSError("denied"),
            ),
        ):
            rec = core.add_recording(str(FIXTURE_WAV), "take1")
        assert rec.id is not None
        assert rec.file_size_bytes is None
        assert any(
            m.startswith(
                f"Could not get file size for {FIXTURE_WAV}. "
                f"Recording will be added without filesize."
            )
            for m in _messages(caplog)
        )

    def test_add_recording_db_error_logged(self, session, project, caplog):
        core = Project(project.id, db_session=session)
        with (
            caplog.at_level(logging.ERROR),
            patch.object(
                session, "flush", side_effect=SQLAlchemyError("db down")
            ),
            pytest.raises(SQLAlchemyError),
        ):
            core.add_recording(str(FIXTURE_WAV), "take1")
        assert any(
            m.startswith("Database error adding recording 'take1':")
            for m in _messages(caplog)
        )

    def test_get_recording_logs_and_db_error(self, session, project, caplog):
        rec = RecordingModel(
            name="r1", project_id=project.id,
            file_path="/x.wav", status="uploaded",
        )
        session.add(rec)
        session.commit()
        core = Project(project.id, db_session=session)
        with caplog.at_level(logging.DEBUG):
            core.get_recording(rec.id)
        assert (
            f"Retrieving recording ID {rec.id} for project ID {project.id}."
            in _messages(caplog)
        )
        with (
            caplog.at_level(logging.ERROR),
            patch.object(
                session, "get", side_effect=SQLAlchemyError("db down")
            ),
            pytest.raises(SQLAlchemyError),
        ):
            core.get_recording(rec.id)
        assert any(
            m.startswith(f"Database error retrieving recording ID {rec.id}:")
            for m in _messages(caplog)
        )

    def test_list_recordings_logs_and_db_error(
        self, session, project, caplog
    ):
        core = Project(project.id, db_session=session)
        with caplog.at_level(logging.DEBUG):
            core.list_recordings()
        assert (
            f"Listing all recordings for project ID {project.id}."
            in _messages(caplog)
        )
        with (
            caplog.at_level(logging.ERROR),
            patch.object(
                session, "exec", side_effect=SQLAlchemyError("db down")
            ),
            pytest.raises(SQLAlchemyError),
        ):
            core.list_recordings()
        assert any(
            m.startswith(
                f"Database error listing recordings for project ID {project.id}:"
            )
            for m in _messages(caplog)
        )

    def test_process_recording_logs_and_output_dir_error(
        self, session, project, tmp_path, caplog
    ):
        rec = RecordingModel(
            name="r", project_id=project.id,
            file_path=str(FIXTURE_WAV), status="uploaded",
        )
        session.add(rec)
        session.commit()
        core = Project(project.id, db_session=session)

        captured = {}
        def fake_chain(initial_data, initial_data_type, chain_definition, context):
            captured["context"] = context
            return [{"id": 1}]

        out_dir = str(tmp_path / "out")
        with (
            caplog.at_level(logging.DEBUG),
            patch("src.core.project.execute_stage_chain", side_effect=fake_chain),
        ):
            core.process_recording(rec.id, out_dir)
        msgs = _messages(caplog)
        assert (
            f"Initiating processing for recording ID {rec.id} in project "
            f"{project.id}." in msgs
        )
        assert f"Ensured output directory exists: {out_dir}" in msgs
        assert f"Processing recording: {FIXTURE_WAV}" in msgs
        assert (
            f"Successfully processed recording {rec.id}. Created 1 samples."
            in msgs
        )
        assert captured["context"]["output_sample_dir"] == out_dir

        with (
            caplog.at_level(logging.ERROR),
            patch(
                "src.core.project.os.makedirs",
                side_effect=OSError("read-only fs"),
            ),
            pytest.raises(OSError),
        ):
            core.process_recording(rec.id, str(tmp_path / "blocked"))
        assert any(
            m.startswith(
                f"Error creating output directory {tmp_path / 'blocked'}: "
            )
            and m.endswith("Processing aborted.")
            for m in _messages(caplog)
        )

    def test_failed_chain_cleans_only_new_samples(
        self, session, project
    ):
        rec = RecordingModel(
            name="r", project_id=project.id,
            file_path=str(FIXTURE_WAV), status="uploaded",
        )
        session.add(rec)
        session.commit()
        preexisting = SampleModel(
            recording_id=rec.id, name="old", file_path="/old.wav"
        )
        session.add(preexisting)
        session.commit()
        preexisting_id = preexisting.id

        core = Project(project.id, db_session=session)

        def failing_chain(**kwargs):
            ctx = kwargs["context"]
            db = ctx["db_session"]
            # A flushed "new" sample (gets an id -> delete path) ...
            new_sample = SampleModel(
                recording_id=rec.id, name="new", file_path="/new.wav"
            )
            db.add(new_sample)
            db.flush()
            # ... plus an unflushed pending for THIS recording (expunge
            # path) and one for a DIFFERENT recording (must be left alone).
            db.add(
                SampleModel(
                    recording_id=rec.id, name="pend", file_path="/p.wav"
                )
            )
            other = SampleModel(
                recording_id=rec.id + 99999, name="other", file_path="/o.wav"
            )
            db.add(other)
            failing_chain.other_pending = other
            raise RuntimeError("chain exploded")

        with (
            patch(
                "src.core.project.execute_stage_chain",
                side_effect=failing_chain,
            ),
            pytest.raises(RuntimeError),
        ):
            core.process_recording(rec.id, "/tmp/out_irrelevant")

        # Newly-added rows for this recording are gone; the preexisting
        # row and the unrelated pending are untouched.
        remaining = session.exec(
            select(SampleModel).where(SampleModel.recording_id == rec.id)
        ).all()
        assert [s.id for s in remaining] == [preexisting_id]
        # Autoflush may have persisted the unrelated pending, but the cleanup
        # must not have expunged it — only pendings for THIS recording go.
        assert inspect(failing_chain.other_pending).session is session
        assert rec.status == "failed"

    def test_midi_logs_and_db_errors(self, session, project, caplog):
        core = Project(project.id, db_session=session)
        cs = MidiCaptureSessionModel(
            name="s1", project_id=project.id, status="completed"
        )
        session.add(cs)
        session.commit()

        with caplog.at_level(logging.DEBUG):
            core.list_midi_devices()
            core.list_midi_capture_sessions()
            core.get_midi_capture_session(cs.id)
            core.get_midi_files_for_session(cs.id)
        msgs = _messages(caplog)
        assert f"Listing MIDI devices for project ID {project.id}." in msgs
        assert (
            f"Listing MIDI capture sessions for project ID {project.id}."
            in msgs
        )
        assert (
            f"Retrieving MIDI capture session ID {cs.id} for project ID "
            f"{project.id}." in msgs
        )
        assert (
            f"Retrieving MIDI files for session ID {cs.id} (project ID "
            f"{project.id})." in msgs
        )
        assert f"Found 0 MIDI files for session ID {cs.id}." in msgs

        with (
            caplog.at_level(logging.ERROR),
            patch.object(
                session, "exec", side_effect=SQLAlchemyError("db down")
            ),
            pytest.raises(SQLAlchemyError),
        ):
            core.list_midi_capture_sessions()
        assert any(
            m.startswith(
                f"Database error listing MIDI capture sessions for project ID "
                f"{project.id}:"
            )
            for m in _messages(caplog)
        )

        with (
            caplog.at_level(logging.ERROR),
            patch.object(
                session, "exec", side_effect=SQLAlchemyError("db down")
            ),
            pytest.raises(SQLAlchemyError),
        ):
            core.get_midi_files_for_session(cs.id)
        assert any(
            m.startswith(
                f"Database error retrieving MIDI files for session ID {cs.id}:"
            )
            for m in _messages(caplog)
        )

        with (
            caplog.at_level(logging.ERROR),
            patch.object(
                session, "exec", side_effect=SQLAlchemyError("db down")
            ),
            pytest.raises(SQLAlchemyError),
        ):
            core.get_midi_capture_session(cs.id)
        assert any(
            m.startswith(
                f"Database error retrieving MIDI capture session ID {cs.id}:"
            )
            for m in _messages(caplog)
        )

    def test_create_capture_session_log(self, session, project, caplog):
        core = Project(project.id, db_session=session)
        with (
            caplog.at_level(logging.INFO),
            patch("src.core.project.MidiRecorder", return_value=MagicMock()),
        ):
            core.create_midi_capture_session("keys", ["dev1"])
        assert (
            f"Creating MIDI capture session 'keys' for project ID {project.id} "
            f"with devices: ['dev1']" in _messages(caplog)
        )
