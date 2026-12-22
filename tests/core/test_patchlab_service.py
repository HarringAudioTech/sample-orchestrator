"""Tests for PatchlabService with the patchlab hardware boundary mocked."""

import logging

import pytest

from src.core.patchlab_service import PatchlabService

MOD = "src.core.patchlab_service"


@pytest.fixture
def svc():
    return PatchlabService()


@pytest.fixture
def pl(mocker):
    return mocker.patch(f"{MOD}.patchlab")


class TestInit:
    def test_initial_state(self, svc):
        assert svc.device is None
        assert svc.device_type is None


class TestListPorts:
    def test_returns_ports(self, svc, pl):
        pl.list_output_ports.return_value = ["a", "b"]
        assert svc.list_ports() == ["a", "b"]

    def test_error_returns_empty_and_logs(self, svc, pl, caplog):
        pl.list_output_ports.side_effect = OSError("no midi")
        with caplog.at_level(logging.ERROR, logger=MOD):
            assert svc.list_ports() == []
        assert any(
            r.getMessage() == "Error listing MIDI output ports: no midi"
            for r in caplog.records
        )


class TestConnect:
    def test_success(self, svc, pl, caplog):
        dev = object()
        pl.connect.return_value = dev
        with caplog.at_level(logging.INFO, logger=MOD):
            assert svc.connect("ms2000", "port1", device_id=3, midi_channel=5)
        pl.connect.assert_called_once_with("ms2000", "port1", 3, 5)
        assert svc.device is dev
        assert svc.device_type == "ms2000"
        msgs = [r.getMessage() for r in caplog.records]
        assert "Connecting to ms2000 on port 'port1'..." in msgs
        assert "Connected to ms2000 successfully." in msgs

    def test_defaults(self, svc, pl):
        svc.connect("procussion", "p")
        pl.connect.assert_called_once_with("procussion", "p", 0, 0)

    def test_failure_resets_and_logs(self, svc, pl, caplog):
        svc.device = object()
        svc.device_type = "old"
        pl.connect.side_effect = RuntimeError("midi gone")
        with caplog.at_level(logging.ERROR, logger=MOD):
            assert svc.connect("ms2000", "p") is False
        assert svc.device is None
        assert svc.device_type is None
        assert any(
            r.getMessage() == "Failed to connect to ms2000: midi gone"
            for r in caplog.records
        )


class TestLoadPatch:
    def test_not_connected(self, svc, caplog):
        with caplog.at_level(logging.ERROR, logger=MOD):
            assert svc.load_patch({"a": 1}) is False
        assert any(
            r.getMessage() == "Cannot load patch: Not connected to a device."
            for r in caplog.records
        )

    def test_send_kit_path(self, svc, mocker, caplog):
        dev = mocker.Mock(spec=["send_kit"])
        svc.device = dev
        svc.device_type = "procussion"
        with caplog.at_level(logging.INFO, logger=MOD):
            assert svc.load_patch({"x": 1}, location=7) is True
        dev.send_kit.assert_called_once_with(7, {"x": 1})
        assert any(
            r.getMessage() == "Patch loaded into procussion at location 7."
            for r in caplog.records
        )

    def test_send_patch_path(self, svc, mocker):
        dev = mocker.Mock(spec=["send_patch"])
        svc.device = dev
        svc.device_type = "ms2000"
        assert svc.load_patch({"x": 1}, location=2) is True
        dev.send_patch.assert_called_once_with(2, {"x": 1})

    def test_default_location_zero(self, svc, mocker):
        dev = mocker.Mock(spec=["send_kit"])
        svc.device = dev
        svc.device_type = "procussion"
        svc.load_patch({"x": 1})
        dev.send_kit.assert_called_once_with(0, {"x": 1})

    def test_no_supported_method_warns(self, svc, mocker, caplog):
        dev = mocker.Mock(spec=[])
        svc.device = dev
        svc.device_type = "oddball"
        with caplog.at_level(logging.WARNING, logger=MOD):
            assert svc.load_patch({"x": 1}) is False
        assert any(
            r.getMessage()
            == "Device type 'oddball' may not support bulk patch loading "
            "via this service yet."
            for r in caplog.records
        )

    def test_send_error_logged(self, svc, mocker, caplog):
        dev = mocker.Mock(spec=["send_kit"])
        dev.send_kit.side_effect = OSError("write fail")
        svc.device = dev
        svc.device_type = "procussion"
        with caplog.at_level(logging.ERROR, logger=MOD):
            assert svc.load_patch({"x": 1}) is False
        assert any(
            r.getMessage() == "Error loading patch: write fail"
            for r in caplog.records
        )


class TestSetParameter:
    def test_not_connected(self, svc):
        assert svc.set_parameter(1, 2) is False

    def test_success(self, svc, mocker):
        dev = mocker.Mock(spec=["set_parameter"])
        svc.device = dev
        assert svc.set_parameter(3, 99) is True
        dev.set_parameter.assert_called_once_with(3, 99)

    def test_error_logged(self, svc, mocker, caplog):
        dev = mocker.Mock(spec=["set_parameter"])
        dev.set_parameter.side_effect = RuntimeError("bad param")
        svc.device = dev
        with caplog.at_level(logging.ERROR, logger=MOD):
            assert svc.set_parameter(3, 99) is False
        assert any(
            r.getMessage() == "Error setting parameter: bad param"
            for r in caplog.records
        )


class TestNotes:
    def test_note_on_delegates(self, svc, mocker):
        dev = mocker.Mock(spec=["note_on", "note_off"])
        svc.device = dev
        svc.note_on(1, 60, 100)
        dev.note_on.assert_called_once_with(1, 60, 100)

    def test_note_off_delegates(self, svc, mocker):
        dev = mocker.Mock(spec=["note_on", "note_off"])
        svc.device = dev
        svc.note_off(2, 64, 0)
        dev.note_off.assert_called_once_with(2, 64, 0)

    def test_no_device_noop(self, svc):
        svc.note_on(1, 60, 100)
        svc.note_off(1, 60, 0)
