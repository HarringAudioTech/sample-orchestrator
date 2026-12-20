"""Tests for midi_capture — mido hardware boundary is mocked; DB is real."""

import base64
import datetime
import logging
from unittest.mock import MagicMock

import pytest

import src.core.midi_capture as mc
from src.core.midi_capture import (
    MidiRecorder,
    get_midi_device_by_name,
    list_available_midi_devices,
    sanitize_filename,
)
from src.database.models import (
    MidiCaptureSessionModel,
    MidiDeviceModel,
    MidiFileModel,
    ProjectModel,
    ProjectType,
)

MOD = "src.core.midi_capture"


def _project(session, name="P"):
    p = ProjectModel(name=name, project_type=ProjectType.SAMPLE_PACK)
    session.add(p)
    session.commit()
    return p


def _device(session, name):
    """The suite shares one DB — get-or-create by unique name."""
    d = session.query(MidiDeviceModel).filter_by(name=name).first()
    if not d:
        d = MidiDeviceModel(name=name)
        session.add(d)
        session.commit()
    return d


class TestSanitizeFilename:
    def test_empty(self):
        assert sanitize_filename("") == "unknown"
        assert sanitize_filename(None) == "unknown"

    def test_spaces(self):
        assert sanitize_filename("My Device") == "My_Device"

    def test_special_removed(self):
        assert sanitize_filename("a/b:c*d!") == "abcd"

    def test_keeps_safe(self):
        assert sanitize_filename("dev-1_2.wav") == "dev-1_2.wav"


class TestListDevices:
    def test_creates_new_devices(self, session, mocker):
        mocker.patch.object(mc.mido, "get_input_names", return_value=["New A", "New B"])
        out = list_available_midi_devices(session)
        assert [d.name for d in out] == ["New A", "New B"]
        names = {r.name for r in session.query(MidiDeviceModel).all()}
        assert {"New A", "New B"} <= names

    def test_existing_devices_updated_not_duplicated(self, session, mocker):
        _device(session, "Upd A")
        before = session.query(MidiDeviceModel).filter_by(name="Upd A").one()
        before.updated_at = datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC)
        session.commit()
        mocker.patch.object(mc.mido, "get_input_names", return_value=["Upd A"])
        out = list_available_midi_devices(session)
        assert len(out) == 1
        assert session.query(MidiDeviceModel).filter_by(name="Upd A").count() == 1
        assert out[0].updated_at > datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC)

    def test_mido_error_raises(self, session, mocker):
        mocker.patch.object(
            mc.mido, "get_input_names", side_effect=OSError("no midi")
        )
        with pytest.raises(OSError, match="no midi"):
            list_available_midi_devices(session)

    def test_db_error_rolls_back(self, session, mocker):
        mocker.patch.object(mc.mido, "get_input_names", return_value=["DbErr1"])
        mocker.patch.object(session, "commit", side_effect=Exception("db down"))
        with pytest.raises(Exception, match="db down"):
            list_available_midi_devices(session)


class TestGetDeviceByName:
    def test_found(self, session):
        _device(session, "Lookup A")
        assert get_midi_device_by_name(session, "Lookup A").name == "Lookup A"

    def test_not_found(self, session):
        assert get_midi_device_by_name(session, "nope") is None


class TestRecorderInit:
    def test_project_not_found(self, session):
        with pytest.raises(ValueError, match="Project with ID 999999 not found."):
            MidiRecorder(999999, ["d"], "s", session)

    def test_no_valid_devices_rolls_back(self, session, caplog):
        with caplog.at_level(logging.WARNING, logger=MOD), pytest.raises(
            ValueError, match="No valid MIDI devices were found"
        ):
            MidiRecorder(_project(session).id, ["ghost"], "s", session)
        assert session.query(MidiCaptureSessionModel).filter_by(
            name="s", project_id=session.query(ProjectModel).first().id
        ).count() == 0

    def test_success(self, session):
        _project(session)
        _device(session, "Init A")
        r = MidiRecorder(1, ["Init A", "ghost"], "Take 1", session)
        assert r.capture_session is not None
        assert r.capture_session.status == "pending"
        assert r.capture_session.project_id == 1
        assert r.capture_session.name == "Take 1"
        assert [d.name for d in r.target_devices] == ["Init A"]
        assert r.active is False


class TestStartRecording:
    def _recorder(self, session, devices=("Start A",)):
        _project(session)
        for d in devices:
            _device(session, d)
        return MidiRecorder(1, list(devices), "s", session)

    def test_already_active_warns(self, session, caplog):
        r = self._recorder(session)
        r.active = True
        with caplog.at_level(logging.WARNING, logger=MOD):
            r.start_recording(session)
        assert any(
            "already active" in x.getMessage() for x in caplog.records
        )

    def test_no_session_raises(self, session):
        _project(session)
        _device(session, "NoSess A")
        r = MidiRecorder.__new__(MidiRecorder)
        r.active = False
        r.capture_session = None
        with pytest.raises(
            ValueError, match="not properly initialized"
        ):
            r.start_recording(session)

    def test_opens_ports_and_records(self, session, mocker):
        r = self._recorder(session)
        port = MagicMock()
        op = mocker.patch.object(mc.mido, "open_input", return_value=port)
        r.start_recording(session)
        assert r.active is True
        assert r.capture_session.status == "recording"
        assert r.capture_session.start_time is not None
        op.assert_called_once()
        assert op.call_args[0][0] == "Start A"
        assert r.midi_inputs["Start A"] is port

    def test_all_ports_fail_marks_failed(self, session, mocker):
        r = self._recorder(session)
        mocker.patch.object(
            mc.mido, "open_input", side_effect=OSError("busy")
        )
        r.start_recording(session)
        assert r.active is False
        assert r.capture_session.status == "failed"

    def test_partial_port_failure_still_records(self, session, mocker):
        r = self._recorder(session, ("Part A", "Part B"))
        port = MagicMock()
        op = mocker.patch.object(
            mc.mido, "open_input",
            side_effect=[port, OSError("busy")],
        )
        r.start_recording(session)
        assert r.active is True
        assert r.capture_session.status == "recording"
        assert op.call_count == 2


class TestMidiCallback:
    def _recorder(self, session):
        _project(session)
        _device(session, "Cb A")
        return MidiRecorder(1, ["Cb A"], "s", session)

    def _file(self, mocker):
        f = MagicMock()
        f.tracks = [[]]
        cls = mocker.patch.object(mc.mido, "MidiFile", return_value=f)
        return f, cls

    def test_inactive_ignored(self, session, mocker):
        r = self._recorder(session)
        msg = MagicMock()
        msg.channel = 3
        r._midi_callback(msg, "Cb A")
        assert r.midi_files == {}

    def test_creates_per_channel_file(self, session, mocker):
        r = self._recorder(session)
        r.active = True
        f, cls = self._file(mocker)
        msg = MagicMock()
        msg.channel = 5
        r._midi_callback(msg, "Cb A")
        cls.assert_called_once_with(type=1)
        f.add_track.assert_called_once_with(name="Cb_A_ch5")
        assert f.tracks[0] == [msg]

    def test_system_channel_named_sys(self, session, mocker):
        r = self._recorder(session)
        r.active = True
        f, _ = self._file(mocker)
        msg = MagicMock(spec=[])  # no channel attr -> -1
        r._midi_callback(msg, "Cb A")
        f.add_track.assert_called_once_with(name="Cb_A_chsys")

    def test_same_channel_reuses_file(self, session, mocker):
        r = self._recorder(session)
        r.active = True
        f, cls = self._file(mocker)
        m1, m2 = MagicMock(), MagicMock()
        m1.channel = m2.channel = 0
        r._midi_callback(m1, "Cb A")
        r._midi_callback(m2, "Cb A")
        cls.assert_called_once()
        assert f.tracks[0] == [m1, m2]


class TestStopRecording:
    def _running(self, session, mocker):
        _project(session)
        _device(session, "Stop A")
        r = MidiRecorder(1, ["Stop A"], "s", session)
        port = MagicMock()
        mocker.patch.object(mc.mido, "open_input", return_value=port)
        r.start_recording(session)
        return r, port

    def test_not_active_noop(self, session):
        _project(session)
        _device(session, "Noop A")
        r = MidiRecorder(1, ["Noop A"], "s", session)
        r.stop_recording(session)  # active False -> no-op, no exception

    def test_saves_base64_files(self, session, mocker):
        r, port = self._running(session, mocker)
        f = MagicMock()
        f.tracks = [[MagicMock()]]
        def save(file):
            file.write(b"MThd-FAKE")
        f.save.side_effect = save
        r.midi_files[("Stop A", 2)] = f
        r.stop_recording(session)

        assert r.active is False
        assert r.capture_session.status == "completed"
        assert r.capture_session.end_time is not None
        port.close.assert_called_once()

        rows = session.query(MidiFileModel).filter_by(
            capture_session_id=r.capture_session.id
        ).all()
        assert len(rows) == 1
        assert rows[0].capture_session_id == r.capture_session.id
        assert rows[0].channel == 2
        assert base64.b64decode(rows[0].file_data) == b"MThd-FAKE"
        assert r.midi_files == {}

    def test_empty_session_marked_completed_empty(self, session, mocker):
        r, _ = self._running(session, mocker)
        r.stop_recording(session)
        assert r.capture_session.status == "completed_empty"
        assert session.query(MidiFileModel).filter_by(
            capture_session_id=r.capture_session.id
        ).count() == 0

    def test_skips_empty_tracks(self, session, mocker):
        r, _ = self._running(session, mocker)
        f = MagicMock()
        f.tracks = [[]]  # track exists but no messages
        r.midi_files[("Stop A", 0)] = f
        r.stop_recording(session)
        assert session.query(MidiFileModel).filter_by(
            capture_session_id=r.capture_session.id
        ).count() == 0
        assert r.capture_session.status == "completed_empty"

    def test_closes_all_ports(self, session, mocker):
        _project(session)
        _device(session, "Ports A")
        _device(session, "Ports B")
        r = MidiRecorder(1, ["Ports A", "Ports B"], "s", session)
        p1, p2 = MagicMock(), MagicMock()
        mocker.patch.object(mc.mido, "open_input", side_effect=[p1, p2])
        r.start_recording(session)
        r.stop_recording(session)
        p1.close.assert_called_once()
        p2.close.assert_called_once()
        assert r.midi_inputs == {}


def _msgs(caplog):
    return [r.getMessage() for r in caplog.records]


class TestExactLogs:
    def test_list_devices_logs(self, session, mocker, caplog):
        mocker.patch.object(
            mc.mido, "get_input_names", return_value=["Log A", "Log B"]
        )
        with caplog.at_level(logging.DEBUG, logger=MOD):
            list_available_midi_devices(session)
        m = _msgs(caplog)
        assert "Listing available MIDI devices." in m
        assert "New MIDI device 'Log A' detected. Adding to database." in m
        assert "New MIDI device 'Log B' detected. Adding to database." in m
        assert (
            "Successfully synchronized 2 MIDI devices with the database." in m
        )

    def test_existing_device_debug_log(self, session, mocker, caplog):
        _device(session, "LogUpd")
        mocker.patch.object(mc.mido, "get_input_names", return_value=["LogUpd"])
        with caplog.at_level(logging.DEBUG, logger=MOD):
            list_available_midi_devices(session)
        assert (
            "MIDI device 'LogUpd' found in database. Updating timestamp."
            in _msgs(caplog)
        )

    def test_mido_error_log(self, session, mocker, caplog):
        mocker.patch.object(
            mc.mido, "get_input_names", side_effect=OSError("dead")
        )
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            OSError
        ):
            list_available_midi_devices(session)
        assert (
            "Error getting MIDI input names from mido: dead"
            in _msgs(caplog)
        )

    def test_db_error_log(self, session, mocker, caplog):
        from sqlalchemy.exc import SQLAlchemyError

        mocker.patch.object(mc.mido, "get_input_names", return_value=["Db1"])
        mocker.patch.object(
            session, "commit", side_effect=SQLAlchemyError("locked")
        )
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            SQLAlchemyError
        ):
            list_available_midi_devices(session)
        assert (
            "Database error while synchronizing MIDI devices: locked"
            in _msgs(caplog)
        )

    def test_generic_error_log(self, session, mocker, caplog):
        mocker.patch.object(mc.mido, "get_input_names", return_value=["Db2"])
        mocker.patch.object(
            session, "commit", side_effect=Exception("weird")
        )
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            Exception
        ):
            list_available_midi_devices(session)
        assert (
            "Unexpected error listing or saving MIDI devices: weird"
            in _msgs(caplog)
        )

    def test_query_device_logs(self, session, mocker, caplog):
        _device(session, "Q1")
        with caplog.at_level(logging.DEBUG, logger=MOD):
            get_midi_device_by_name(session, "Q1")
        assert (
            "Querying for MIDI device by name: 'Q1'" in _msgs(caplog)
        )

    def test_query_device_db_error(self, session, mocker, caplog):
        from sqlalchemy.exc import SQLAlchemyError

        mocker.patch.object(
            session, "query", side_effect=SQLAlchemyError("conn")
        )
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            SQLAlchemyError
        ):
            get_midi_device_by_name(session, "Q1")
        assert (
            "Database error querying for MIDI device 'Q1': conn"
            in _msgs(caplog)
        )

    def test_query_device_generic_error(self, session, mocker, caplog):
        mocker.patch.object(
            session, "query", side_effect=Exception("odd")
        )
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            Exception
        ):
            get_midi_device_by_name(session, "Q1")
        assert (
            "Unexpected error querying for MIDI device 'Q1': odd"
            in _msgs(caplog)
        )


class TestExactErrors:
    def test_project_not_found_exact(self, session):
        try:
            MidiRecorder(888888, ["d"], "s", session)
        except ValueError as e:
            assert str(e) == "Project with ID 888888 not found."

    def test_no_devices_exact(self, session, caplog):
        _project(session, "Exact")
        pid = session.query(ProjectModel).filter_by(name="Exact").one().id
        with caplog.at_level(logging.ERROR, logger=MOD):
            try:
                MidiRecorder(pid, ["ghost"], "s", session)
            except ValueError as e:
                assert str(e) == (
                    "No valid MIDI devices were found or specified for recording."
                )
        assert (
            "No valid MIDI devices were found or specified for recording. "
            "Initialization failed." in _msgs(caplog)
        )

    def test_init_logs(self, session, caplog):
        _project(session, "InitLog")
        pid = session.query(ProjectModel).filter_by(name="InitLog").one().id
        _device(session, "InitLog Dev")
        with caplog.at_level(logging.INFO, logger=MOD):
            MidiRecorder(pid, ["InitLog Dev", "ghost"], "S1", session)
        m = _msgs(caplog)
        assert (
            "Initializing MidiRecorder for project ID "
            f"{pid}, session 'S1'." in m
        )
        assert (
            "MIDI device 'ghost' not found in database. It will be skipped."
            in m
        )
        assert "MidiRecorder initialized successfully." in m

    def test_not_initialized_error_exact(self, session):
        r = MidiRecorder.__new__(MidiRecorder)
        r.active = False
        r.capture_session = None
        try:
            r.start_recording(session)
        except ValueError as e:
            assert str(e) == (
                "MidiRecorder not properly initialized (no capture session)."
            )


class TestStartLogs:
    def _recorder(self, session, mocker, name="StartLog Dev"):
        _project(session, f"P{name}")
        pid = (
            session.query(ProjectModel).filter_by(name=f"P{name}").one().id
        )
        _device(session, name)
        return MidiRecorder(pid, [name], "s", session)

    def test_start_logs(self, session, mocker, caplog):
        r = self._recorder(session, mocker)
        mocker.patch.object(mc.mido, "open_input", return_value=MagicMock())
        with caplog.at_level(logging.INFO, logger=MOD):
            r.start_recording(session)
        m = _msgs(caplog)
        assert (
            f"Starting MIDI recording for session ID: {r.capture_session.id}"
            in m
        )
        assert "Successfully opened MIDI input: StartLog Dev" in m
        r.active = False

    def test_open_error_log(self, session, mocker, caplog):
        r = self._recorder(session, mocker, "OpenErr Dev")
        mocker.patch.object(
            mc.mido, "open_input", side_effect=OSError("denied")
        )
        with caplog.at_level(logging.ERROR, logger=MOD):
            r.start_recording(session)
        assert (
            "Error opening MIDI device OpenErr Dev: denied" in _msgs(caplog)
        )

    def test_already_active_exact(self, session, caplog):
        _project(session, "PWarn")
        pid = session.query(ProjectModel).filter_by(name="PWarn").one().id
        _device(session, "Warn Dev")
        r = MidiRecorder(pid, ["Warn Dev"], "s", session)
        r.active = True
        with caplog.at_level(logging.WARNING, logger=MOD):
            r.start_recording(session)
        assert (
            "Start recording called but recording is already active."
            in _msgs(caplog)
        )

    def test_commit_error_resets_active(self, session, mocker, caplog):
        from sqlalchemy.exc import SQLAlchemyError

        r = self._recorder(session, mocker, "CommitErr Dev")
        mocker.patch.object(mc.mido, "open_input", return_value=MagicMock())
        r.active = True  # will be reset by failure path? start short-circuits
        r.active = False
        mocker.patch.object(
            session, "commit", side_effect=SQLAlchemyError("write fail")
        )
        with pytest.raises(SQLAlchemyError):
            r.start_recording(session)
        assert r.active is False
        assert r.midi_inputs == {}

    def test_generic_error_resets_active(self, session, mocker, caplog):
        r = self._recorder(session, mocker, "GenErr Dev")
        mocker.patch.object(mc.mido, "open_input", return_value=MagicMock())
        mocker.patch.object(
            session, "commit", side_effect=Exception("kaboom")
        )
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            Exception, match="kaboom"
        ):
            r.start_recording(session)
        assert r.active is False
        assert "Error in start_recording" in _msgs(caplog)


class TestCallbackSemantics:
    def _recorder(self, session, name="CbS Dev"):
        _project(session, f"P{name}")
        pid = (
            session.query(ProjectModel).filter_by(name=f"P{name}").one().id
        )
        _device(session, name)
        return MidiRecorder(pid, [name], "s", session)

    def test_open_input_gets_callable_callback(self, session, mocker):
        r = self._recorder(session, "CbCb Dev")
        op = mocker.patch.object(mc.mido, "open_input", return_value=MagicMock())
        r.start_recording(session)
        assert callable(op.call_args.kwargs["callback"])
        r.active = False

    def test_two_channels_two_files(self, session, mocker):
        r = self._recorder(session, "TwoCh Dev")
        r.active = True
        f = MagicMock()
        f.tracks = [[]]
        mocker.patch.object(mc.mido, "MidiFile", return_value=f)
        m1, m2 = MagicMock(), MagicMock()
        m1.channel, m2.channel = 0, 1
        r._midi_callback(m1, "TwoCh Dev")
        r._midi_callback(m2, "TwoCh Dev")
        assert len(r.midi_files) == 2

    def test_channel_zero_named_ch0(self, session, mocker):
        r = self._recorder(session, "Ch0 Dev")
        r.active = True
        f = MagicMock()
        f.tracks = [[]]
        mocker.patch.object(mc.mido, "MidiFile", return_value=f)
        msg = MagicMock()
        msg.channel = 0
        r._midi_callback(msg, "Ch0 Dev")
        f.add_track.assert_called_once_with(name="Ch0_Dev_ch0")

    def test_callback_error_logged(self, session, caplog, mocker):
        r = self._recorder(session, "CbErr Dev")
        r.active = True
        msg = MagicMock()
        msg.channel = [1]  # unhashable -> TypeError inside callback
        with caplog.at_level(logging.ERROR, logger=MOD):
            r._midi_callback(msg, "CbErr Dev")
        assert "Error in _midi_callback" in _msgs(caplog)


class TestStopSemantics:
    def _running(self, session, mocker, name="StopS Dev"):
        _project(session, f"P{name}")
        pid = (
            session.query(ProjectModel).filter_by(name=f"P{name}").one().id
        )
        _device(session, name)
        r = MidiRecorder(pid, [name], "s", session)
        mocker.patch.object(mc.mido, "open_input", return_value=MagicMock())
        r.start_recording(session)
        return r

    def test_stop_log_exact(self, session, mocker, caplog):
        r = self._running(session, mocker, "StopLog Dev")
        with caplog.at_level(logging.INFO, logger=MOD):
            r.stop_recording(session)
        assert (
            f"Stopping MIDI recording for session ID: {r.capture_session.id}"
            in _msgs(caplog)
        )

    def test_system_channel_saved_as_minus1(self, session, mocker):
        """channel -1 (system msgs) must persist as -1, not -2."""
        r = self._running(session, mocker, "SysCh Dev")
        msg = MagicMock(spec=[])  # no channel
        f = MagicMock()
        f.tracks = [[msg]]
        def save(file):
            file.write(b"MThd")
        f.save.side_effect = save
        r.midi_files[("SysCh Dev", -1)] = f
        r.stop_recording(session)
        row = session.query(MidiFileModel).filter_by(
            capture_session_id=r.capture_session.id
        ).one()
        assert row.channel == -1

    def test_unknown_device_skipped_not_crash(self, session, mocker):
        """`or` (not `and`): a file for an unlisted device must be skipped."""
        r = self._running(session, mocker, "SkipD Dev")
        f = MagicMock()
        f.tracks = [[MagicMock()]]
        r.midi_files[("Ghost Dev", 0)] = f
        r.stop_recording(session)  # must not raise
        assert r.capture_session.status == "completed_empty"

    def test_continue_after_skipped_file(self, session, mocker):
        """`continue` (not `break`): later files still save after a skip."""
        r = self._running(session, mocker, "Cont Dev")
        empty = MagicMock()
        empty.tracks = [[]]
        good = MagicMock()
        good.tracks = [[MagicMock()]]
        good.save.side_effect = lambda file: file.write(b"MThd")
        r.midi_files[("Cont Dev", 0)] = empty  # skipped first
        r.midi_files[("Cont Dev", 1)] = good   # must still be saved
        r.stop_recording(session)
        rows = session.query(MidiFileModel).filter_by(
            capture_session_id=r.capture_session.id
        ).all()
        assert len(rows) == 1
        assert rows[0].channel == 1
        assert r.capture_session.status == "completed"

    def test_active_true_session_none_noop(self, session):
        """`or` (not `and`): active with no session must still no-op."""
        r = MidiRecorder.__new__(MidiRecorder)
        r.active = True
        r.capture_session = None
        r.midi_inputs = {}
        r.midi_files = {}
        r.stop_recording(session)  # returns silently, no AttributeError


class TestRemainingMutants:
    def test_project_not_found_log(self, session, caplog):
        with caplog.at_level(logging.ERROR, logger=MOD):
            try:
                MidiRecorder(777777, ["d"], "s", session)
            except ValueError:
                pass
        assert "Project with ID 777777 not found." in _msgs(caplog)

    def test_init_sqlalchemy_error_log(self, session, mocker, caplog):
        from sqlalchemy.exc import SQLAlchemyError

        _project(session, "InitErr1")
        pid = (
            session.query(ProjectModel).filter_by(name="InitErr1").one().id
        )
        _device(session, "InitErr1 Dev")
        mocker.patch.object(
            session, "commit", side_effect=SQLAlchemyError("flush fail")
        )
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            SQLAlchemyError
        ):
            MidiRecorder(pid, ["InitErr1 Dev"], "s", session)
        assert "Error during MidiRecorder initialization" in _msgs(caplog)

    def test_init_generic_error_log(self, session, mocker, caplog):
        _project(session, "InitErr2")
        pid = (
            session.query(ProjectModel).filter_by(name="InitErr2").one().id
        )
        _device(session, "InitErr2 Dev")
        mocker.patch.object(
            session, "commit", side_effect=Exception("odd init")
        )
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            Exception, match="odd init"
        ):
            MidiRecorder(pid, ["InitErr2 Dev"], "s", session)
        assert (
            "Unexpected error during MidiRecorder initialization: odd init"
            in _msgs(caplog)
        )

    def test_callback_actually_invokes_handler(self, session, mocker):
        _project(session, "PCbInv")
        pid = session.query(ProjectModel).filter_by(name="PCbInv").one().id
        _device(session, "CbInv Dev")
        r = MidiRecorder(pid, ["CbInv Dev"], "s", session)
        f = MagicMock()
        f.tracks = [[]]
        mocker.patch.object(mc.mido, "MidiFile", return_value=f)
        mocker.patch.object(mc.mido, "open_input", return_value=MagicMock())
        r.start_recording(session)
        cb = mc.mido.open_input.call_args.kwargs["callback"]
        msg = MagicMock()
        msg.channel = 3
        cb(msg)  # a `lambda: None` mutant would create no file
        assert ("CbInv Dev", 3) in r.midi_files
        r.active = False

    def test_channelless_msg_uses_minus1_key(self, session, mocker):
        _project(session, "PNoCh")
        pid = session.query(ProjectModel).filter_by(name="PNoCh").one().id
        _device(session, "NoCh Dev")
        r = MidiRecorder(pid, ["NoCh Dev"], "s", session)
        r.active = True
        f = MagicMock()
        f.tracks = [[]]
        mocker.patch.object(mc.mido, "MidiFile", return_value=f)
        r._midi_callback(MagicMock(spec=[]), "NoCh Dev")
        assert ("NoCh Dev", -1) in r.midi_files


class TestStopFinalState:
    def _running(self, session, mocker, name="Final Dev"):
        _project(session, f"P{name}")
        pid = (
            session.query(ProjectModel).filter_by(name=f"P{name}").one().id
        )
        _device(session, name)
        r = MidiRecorder(pid, [name], "s", session)
        mocker.patch.object(mc.mido, "open_input", return_value=MagicMock())
        r.start_recording(session)
        return r

    def test_end_time_and_inactive_after_stop(self, session, mocker):
        r = self._running(session, mocker)
        r.stop_recording(session)
        assert r.active is False
        assert r.capture_session.end_time is not None

    def test_generic_error_log(self, session, mocker, caplog):
        r = self._running(session, mocker, "StopErr Dev")
        f = MagicMock()
        f.tracks = [[MagicMock()]]
        f.save.side_effect = Exception("midi write fail")
        r.midi_files[("StopErr Dev", 0)] = f
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            Exception, match="midi write fail"
        ):
            r.stop_recording(session)
        assert "Error in stop_recording" in _msgs(caplog)
        assert r.midi_files == {}  # cleared in finally
