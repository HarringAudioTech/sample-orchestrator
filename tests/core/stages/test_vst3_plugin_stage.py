"""Tests for VST3PluginStage — pedalboard boundary mocked."""

import logging
from unittest.mock import MagicMock

import numpy as np
import pytest

import src.core.stages.vst3_plugin_stage as mod
from src.core.stages.vst3_plugin_stage import VST3PluginStage

MOD = "src.core.stages.vst3_plugin_stage"


@pytest.fixture
def stage():
    return VST3PluginStage()


class TestMetadata:
    def test_identity(self, stage):
        assert stage.name == "vst3_plugin"
        assert stage.description == (
            "Hosts and processes audio through a VST3 plugin using pedalboard."
        )
        assert stage.input_type == "audio_buffer_mono"
        assert stage.output_type == "audio_buffer_mono"

    def test_default_params_exact(self, stage):
        assert stage.default_params == {"plugin_path": "", "plugin_settings": {}}


class TestGuards:
    def test_non_ndarray_raises(self, stage):
        with pytest.raises(TypeError) as ei:
            stage.process([0.1], {})
        assert str(ei.value) == "Input data for vst3_plugin must be a NumPy array."

    def test_no_plugin_path_passthrough(self, stage, caplog):
        data = np.array([0.1], dtype=np.float32)
        with caplog.at_level(logging.WARNING, logger=MOD):
            out = stage.process(data, {})
        assert out is data
        assert any(
            r.getMessage()
            == "[vst3_plugin] No plugin_path provided. Passing audio through."
            for r in caplog.records
        )

    def test_missing_plugin_path_file(self, stage, caplog):
        data = np.array([0.1], dtype=np.float32)
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            FileNotFoundError
        ) as ei:
            stage.process(data, {"plugin_path": "/no/such.vst3"})
        assert str(ei.value) == "VST3 plugin not found at: /no/such.vst3"
        assert any(
            r.getMessage()
            == "[vst3_plugin] Plugin path does not exist: /no/such.vst3"
            for r in caplog.records
        )


class TestProcessing:
    def _plugin(self):
        p = MagicMock()
        p.plugin_name = "TestFx"
        return p

    def test_load_apply_process(self, stage, mocker, tmp_path):
        plugin_file = tmp_path / "fx.vst3"
        plugin_file.touch()
        plugin = self._plugin()
        vst3 = mocker.patch.object(mod, "VST3Plugin", return_value=plugin)
        board = MagicMock()
        board.__enter__.return_value = board
        board.return_value = np.array([0.2], dtype=np.float32)
        pb = mocker.patch.object(mod, "Pedalboard", return_value=board)
        plugin.existing_param = 0.0

        data = np.array([0.1], dtype=np.float32)
        out = stage.process(
            data,
            {"plugin_path": str(plugin_file), "plugin_settings": {"existing_param": 0.7}},
            {"sample_rate": 48000},
        )
        vst3.assert_called_once_with(str(plugin_file))
        assert plugin.existing_param == 0.7
        pb.assert_called_once_with([plugin])
        board.assert_called_once_with(data, 48000)
        np.testing.assert_array_equal(out, np.array([0.2], dtype=np.float32))

    def test_default_sr_when_no_context(self, stage, mocker, tmp_path):
        plugin_file = tmp_path / "fx.vst3"
        plugin_file.touch()
        plugin = self._plugin()
        mocker.patch.object(mod, "VST3Plugin", return_value=plugin)
        board = MagicMock()
        board.__enter__.return_value = board
        board.return_value = np.zeros(1)
        mocker.patch.object(mod, "Pedalboard", return_value=board)
        stage.process(
            np.zeros(1), {"plugin_path": str(plugin_file)}, None
        )
        assert board.call_args[0][1] == 44100

    def test_unknown_param_warns(self, stage, mocker, tmp_path, caplog):
        plugin_file = tmp_path / "fx.vst3"
        plugin_file.touch()
        plugin = MagicMock(spec=["plugin_name"])  # hasattr is False for params
        plugin.plugin_name = "X"
        mocker.patch.object(mod, "VST3Plugin", return_value=plugin)
        board = MagicMock()
        board.__enter__.return_value = board
        board.return_value = np.zeros(1)
        mocker.patch.object(mod, "Pedalboard", return_value=board)
        with caplog.at_level(logging.WARNING, logger=MOD):
            stage.process(
                np.zeros(1),
                {"plugin_path": str(plugin_file),
                 "plugin_settings": {"nope": 1.0}},
            )
        assert any(
            r.getMessage() == "[vst3_plugin] Plugin does not have parameter: nope"
            for r in caplog.records
        )

    def test_set_param_debug_log(self, stage, mocker, tmp_path, caplog):
        plugin_file = tmp_path / "fx.vst3"
        plugin_file.touch()
        plugin = self._plugin()
        mocker.patch.object(mod, "VST3Plugin", return_value=plugin)
        board = MagicMock()
        board.__enter__.return_value = board
        board.return_value = np.zeros(1)
        mocker.patch.object(mod, "Pedalboard", return_value=board)
        with caplog.at_level(logging.DEBUG, logger=MOD):
            stage.process(
                np.zeros(1),
                {"plugin_path": str(plugin_file),
                 "plugin_settings": {"drive": 0.5}},
            )
        assert any(
            r.getMessage() == "[vst3_plugin] Set plugin parameter 'drive' to 0.5"
            for r in caplog.records
        )

    def test_logs_load_and_success(self, stage, mocker, tmp_path, caplog):
        plugin_file = tmp_path / "fx.vst3"
        plugin_file.touch()
        plugin = self._plugin()
        mocker.patch.object(mod, "VST3Plugin", return_value=plugin)
        board = MagicMock()
        board.__enter__.return_value = board
        board.return_value = np.zeros(1)
        mocker.patch.object(mod, "Pedalboard", return_value=board)
        with caplog.at_level(logging.INFO, logger=MOD):
            stage.process(np.zeros(1), {"plugin_path": str(plugin_file)})
        msgs = [r.getMessage() for r in caplog.records]
        assert f"[vst3_plugin] Loading VST3 plugin: {plugin_file}" in msgs
        assert "[vst3_plugin] Successfully processed audio through TestFx" in msgs

    def test_plugin_error_logs_and_reraises(self, stage, mocker, tmp_path, caplog):
        plugin_file = tmp_path / "fx.vst3"
        plugin_file.touch()
        mocker.patch.object(
            mod, "VST3Plugin", side_effect=RuntimeError("load fail")
        )
        with caplog.at_level(logging.ERROR, logger=MOD), pytest.raises(
            RuntimeError, match="load fail"
        ):
            stage.process(np.zeros(1), {"plugin_path": str(plugin_file)})
        assert any(
            r.getMessage() == "[vst3_plugin] Error during VST3 processing"
            for r in caplog.records
        )
