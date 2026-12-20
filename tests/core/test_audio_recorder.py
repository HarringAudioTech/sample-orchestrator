"""Tests for AudioRecorder — hardware boundary (soundcard) is faked."""

import logging
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.core.audio_recorder import AudioRecorder

MOD = "src.core.audio_recorder"


def _sc(mics=None, default=None, get_microphone=None):
    """Build a fake `soundcard` module."""
    fake = types.SimpleNamespace()
    fake._mics = mics or []
    fake.all_inputs = MagicMock(return_value=list(fake._mics))
    fake.default_input = MagicMock(
        return_value=default or (fake._mics[0] if fake._mics else MagicMock(name="mic"))
    )
    fake.get_microphone = MagicMock(
        side_effect=get_microphone or (lambda name: MagicMock(name=name))
    )
    return fake


def _mic(name="Mic 1"):
    m = MagicMock()
    m.name = name
    return m


@pytest.fixture
def fake_sc(mocker):
    mics = [_mic("USB Mic"), _mic("Built-in")]
    fake = _sc(mics=mics)
    mocker.patch.dict(sys.modules, {"soundcard": fake})
    return fake


class TestInit:
    def test_defaults(self):
        r = AudioRecorder()
        assert r.sample_rate == 44100
        assert r.channels == 2
        assert r.chunk_size == 1024
        assert r.frames == []
        assert r.is_recording is False

    def test_custom(self):
        r = AudioRecorder(sample_rate=48000, channels=1, chunk_size=512)
        assert r.sample_rate == 48000
        assert r.channels == 1
        assert r.chunk_size == 512


class TestListDevices:
    def test_lists_inputs(self, fake_sc):
        devs = AudioRecorder().list_devices()
        assert devs == [
            {
                "index": 0,
                "id": "USB Mic",
                "name": "USB Mic",
                "max_input_channels": 2,
                "default_sample_rate": 44100,
            },
            {
                "index": 1,
                "id": "Built-in",
                "name": "Built-in",
                "max_input_channels": 2,
                "default_sample_rate": 44100,
            },
        ]

    def test_sr_in_devices(self, fake_sc):
        devs = AudioRecorder(sample_rate=48000).list_devices()
        assert devs[0]["default_sample_rate"] == 48000

    def test_error_returns_empty(self, fake_sc, caplog):
        fake_sc.all_inputs.side_effect = OSError("no audio stack")
        with caplog.at_level(logging.ERROR, logger=MOD):
            devs = AudioRecorder().list_devices()
        assert devs == []
        msgs = [r.getMessage() for r in caplog.records]
        assert "Error listing audio devices with SoundCard: no audio stack" in msgs


class TestStartRecording:
    def test_already_recording_warns(self, fake_sc, caplog):
        r = AudioRecorder()
        r.is_recording = True
        with caplog.at_level(logging.WARNING, logger=MOD):
            r.start_recording()
        msgs = [x.getMessage() for x in caplog.records]
        assert "Recording is already in progress." in msgs

    def test_by_name(self, fake_sc):
        r = AudioRecorder()
        r.start_recording(device_name="USB Mic")
        fake_sc.get_microphone.assert_called_once_with("USB Mic")
        assert r.is_recording is True
        r._stop_event.set()

    def test_by_index(self, fake_sc):
        r = AudioRecorder()
        r.start_recording(device_index=1)
        fake_sc.all_inputs.assert_called()
        assert r.is_recording is True
        r._stop_event.set()

    def test_default_device(self, fake_sc):
        r = AudioRecorder()
        r.start_recording()
        fake_sc.default_input.assert_called_once()
        assert r.is_recording is True
        r._stop_event.set()

    def test_thread_is_daemon(self, fake_sc):
        """Recording thread must be daemon so it never blocks shutdown."""
        r = AudioRecorder()
        r.start_recording()
        try:
            assert r._recording_thread is not None
            assert r._recording_thread.daemon is True
        finally:
            r._stop_event.set()

    def test_resets_frames(self, fake_sc):
        r = AudioRecorder()
        r.frames = [np.zeros((4, 2))]
        r.start_recording()
        assert r.is_recording is True
        r._stop_event.set()
        assert r.frames == []

    def test_device_error_reraises(self, fake_sc, caplog):
        fake_sc.default_input.side_effect = RuntimeError("gone")
        r = AudioRecorder()
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            RuntimeError, match="gone"
        ):
            r.start_recording()
        assert r.is_recording is False
        msgs = [x.getMessage() for x in caplog.records]
        assert "Failed to find audio device: gone" in msgs

    def test_start_log(self, fake_sc, caplog):
        r = AudioRecorder()
        with caplog.at_level(logging.INFO, logger=MOD):
            r.start_recording()
        assert r.is_recording is True
        r._stop_event.set()
        msgs = [x.getMessage() for x in caplog.records]
        assert (
            "Audio recording thread started (device: USB Mic, rate: 44100)" in msgs
        )


class TestRecordingLoop:
    def test_loop_captures_and_stops(self):
        r = AudioRecorder()
        data = np.ones((4, 2))
        recorder = MagicMock()
        recorder.record.side_effect = [data, Exception]  # unused; loop via stop
        recorder.record = MagicMock(
            side_effect=lambda numframes: r._stop_event.set() or data
        )
        mic = MagicMock()
        mic.recorder.return_value.__enter__ = MagicMock(return_value=recorder)
        mic.recorder.return_value.__exit__ = MagicMock(return_value=False)
        r._recording_loop(mic)
        assert len(r.frames) == 1
        assert np.array_equal(r.frames[0], data)

    def test_loop_error(self, caplog):
        r = AudioRecorder()
        recorder = MagicMock()
        recorder.record.side_effect = OSError("device lost")
        mic = MagicMock()
        mic.recorder.return_value.__enter__ = MagicMock(return_value=recorder)
        mic.recorder.return_value.__exit__ = MagicMock(return_value=False)
        r.is_recording = True
        with caplog.at_level(logging.ERROR, logger=MOD):
            r._recording_loop(mic)
        assert r.is_recording is False
        msgs = [x.getMessage() for x in caplog.records]
        assert "Error in recording loop: device lost" in msgs


class TestStopRecording:
    def test_not_recording_warns(self, caplog):
        r = AudioRecorder()
        with caplog.at_level(logging.WARNING, logger=MOD):
            out = r.stop_recording(Path("/x.wav"))
        assert out is None
        msgs = [x.getMessage() for x in caplog.records]
        assert "Stop recording called but not recording." in msgs

    def test_no_frames_warns(self, caplog):
        r = AudioRecorder()
        r.is_recording = True
        with caplog.at_level(logging.WARNING, logger=MOD):
            out = r.stop_recording(Path("/x.wav"))
        assert out is None
        msgs = [x.getMessage() for x in caplog.records]
        assert "No audio frames were captured." in msgs
        assert r.is_recording is False

    def test_writes_file(self, tmp_path, caplog):
        r = AudioRecorder()
        r.is_recording = True
        r._stop_event.set()
        frames = [np.ones((3, 2)), np.ones((2, 2)) * 0.5]
        r.frames = frames
        out = tmp_path / "deep" / "nested" / "rec.wav"
        with caplog.at_level(logging.INFO, logger=MOD), patch(
            f"{MOD}.sf.write"
        ) as w:
            result = r.stop_recording(out)
        assert result == out
        args, _ = w.call_args
        assert args[0] == str(out)
        assert args[1].shape == (5, 2)  # concatenated frames
        assert args[2] == 44100
        msgs = [x.getMessage() for x in caplog.records]
        assert f"Audio recording saved to {out} (5 samples)" in msgs

    def test_write_error_reraises(self, tmp_path, caplog):
        r = AudioRecorder()
        r.is_recording = True
        r._stop_event.set()
        r.frames = [np.ones((2, 2))]
        with caplog.at_level(logging.ERROR, logger=MOD), patch(
            f"{MOD}.sf.write", side_effect=OSError("disk full")
        ), pytest.raises(OSError, match="disk full"):
            r.stop_recording(tmp_path / "rec.wav")
        msgs = [x.getMessage() for x in caplog.records]
        assert "Error saving audio recording: disk full" in msgs

    def test_joins_thread(self, tmp_path):
        r = AudioRecorder()
        r.is_recording = True
        t = MagicMock()
        r._recording_thread = t
        r.frames = [np.ones((2, 2))]
        with patch(f"{MOD}.sf.write"):
            r.stop_recording(tmp_path / "rec.wav")
        t.join.assert_called_once_with(timeout=2.0)
        assert r._recording_thread is None
