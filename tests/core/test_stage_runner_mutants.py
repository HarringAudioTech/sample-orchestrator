"""Mutation-hardening tests for src/core/stage_runner.py.

Pins the stage-registry contract, the data-conversion helpers, and the
exact shape/logging of execute_stage_chain results.
"""

import logging
from unittest.mock import patch

import numpy as np
import pytest

from src.core.stage_runner import (
    DATA_TYPE_AUDIO_BUFFER_MONO,
    DATA_TYPE_AUDIO_BUFFER_STEREO,
    DATA_TYPE_FILE_PATH,
    DATA_TYPE_LIST_OF_SAMPLE_DATA,
    DATA_TYPE_METADATA,
    DATA_TYPE_MIDI_DATA,
    STAGE_REGISTRY,
    BaseStage,
    _convert_data_for_stage,
    execute_stage_chain,
    register_stage,
)

MOD = "src.core.stage_runner"


@pytest.fixture
def clear_stage_registry():
    STAGE_REGISTRY.clear()
    yield
    STAGE_REGISTRY.clear()
    from src.core.stages import ensure_all_stages_registered

    ensure_all_stages_registered()


class ClassNameStage:
    """name as a plain class attribute — no instantiation needed."""

    name = "class_name_stage"


class PropNameStage:
    """name as a property — register_stage must instantiate."""

    @property
    def name(self):
        return "prop_name_stage"


class ExplodingStage:
    def __init__(self):
        raise RuntimeError("ctor boom")


class Recorder:
    """Bare stage that records its inputs; input/output types configurable."""

    def __init__(self, in_t=DATA_TYPE_FILE_PATH, out_t=DATA_TYPE_FILE_PATH):
        self._in, self._out = in_t, out_t
        self.calls = []

    @property
    def name(self):
        return self._name

    _name = "recorder_stage"

    @property
    def input_type(self):
        return self._in

    @property
    def output_type(self):
        return self._out

    def process(self, data, params, context):
        self.calls.append((data, params, context))
        return {"sentinel": data}


class TestConstants:
    def test_data_type_values(self):
        assert DATA_TYPE_FILE_PATH == "file_path"
        assert DATA_TYPE_AUDIO_BUFFER_MONO == "audio_buffer_mono"
        assert DATA_TYPE_AUDIO_BUFFER_STEREO == "audio_buffer_stereo"
        assert DATA_TYPE_MIDI_DATA == "midi_data"
        assert DATA_TYPE_METADATA == "metadata"
        assert DATA_TYPE_LIST_OF_SAMPLE_DATA == "list_of_sample_data"


class TestBaseStage:
    def test_abstracts_raise(self):
        s = BaseStage()
        with pytest.raises(NotImplementedError):
            _ = s.name
        with pytest.raises(NotImplementedError):
            _ = s.input_type
        with pytest.raises(NotImplementedError):
            _ = s.output_type
        with pytest.raises(NotImplementedError):
            s.process(None, {}, {})

    def test_description_default_empty(self):
        assert BaseStage().description == ""


class TestRegisterStage:
    def test_class_attr_name_registered(self, clear_stage_registry):
        returned = register_stage(ClassNameStage)
        assert STAGE_REGISTRY["class_name_stage"] is ClassNameStage
        assert returned is ClassNameStage

    def test_property_name_instantiates(self, clear_stage_registry):
        register_stage(PropNameStage)
        assert STAGE_REGISTRY["prop_name_stage"] is PropNameStage

    def test_success_log_exact(self, clear_stage_registry, caplog):
        with caplog.at_level(logging.INFO, logger=MOD):
            register_stage(ClassNameStage)
        assert (
            "Successfully registered stage: 'class_name_stage' from class "
            "'ClassNameStage'."
            in [r.getMessage() for r in caplog.records]
        )

    def test_registration_failure_logged_and_returns_class(
        self, clear_stage_registry, caplog
    ):
        with caplog.at_level(logging.ERROR, logger=MOD):
            returned = register_stage(ExplodingStage)
        assert returned is ExplodingStage
        assert "exploding" not in {k.lower() for k in STAGE_REGISTRY}
        assert (
            "Failed to register stage class 'ExplodingStage': ctor boom"
            in [r.getMessage() for r in caplog.records]
        )


class TestConvertData:
    def test_file_to_mono_default_sr(self):
        ctx = {}
        with patch("librosa.load", return_value=(np.zeros(10), 8000)) as ld:
            out = _convert_data_for_stage(
                "in.wav", DATA_TYPE_FILE_PATH, DATA_TYPE_AUDIO_BUFFER_MONO,
                ctx,
            )
        assert ld.call_args.args[0] == "in.wav"
        assert ld.call_args.kwargs == {"sr": 44100, "mono": True}
        assert ctx["sample_rate"] == 8000
        assert out.shape == (10,)

    def test_file_to_mono_explicit_sr(self):
        ctx = {"sample_rate": 16000}
        with patch(
            "librosa.load", return_value=(np.zeros(5), 16000)
        ) as ld:
            _convert_data_for_stage(
                "in.wav", DATA_TYPE_FILE_PATH, DATA_TYPE_AUDIO_BUFFER_MONO,
                ctx,
            )
        assert ld.call_args.kwargs == {"sr": 16000, "mono": True}
        assert ctx["sample_rate"] == 16000

    def test_mono_to_file_writes_temp(self):
        ctx = {"sample_rate": 22050}
        data = np.array([0.1, -0.1])
        with (
            patch(
                "tempfile.mkstemp",
                return_value=(99, "/tmp/stage_chain_x.wav"),
            ) as mk,
            patch("os.close") as oc,
            patch("soundfile.write") as wr,
        ):
            out = _convert_data_for_stage(
                data, DATA_TYPE_AUDIO_BUFFER_MONO, DATA_TYPE_FILE_PATH, ctx
            )
        assert out == "/tmp/stage_chain_x.wav"
        assert mk.call_args.kwargs == {
            "suffix": ".wav",
            "prefix": "stage_chain_",
        }
        oc.assert_called_once_with(99)
        wr.assert_called_once()
        assert wr.call_args.args[0] == "/tmp/stage_chain_x.wav"
        assert np.array_equal(wr.call_args.args[1], data)
        assert wr.call_args.args[2] == 22050

    def test_mono_to_file_default_sr(self):
        with (
            patch("tempfile.mkstemp", return_value=(1, "/tmp/x.wav")),
            patch("os.close"),
            patch("soundfile.write") as wr,
        ):
            _convert_data_for_stage(
                np.zeros(3), DATA_TYPE_AUDIO_BUFFER_MONO,
                DATA_TYPE_FILE_PATH, {},
            )
        assert wr.call_args.args[2] == 44100

    def test_mono_to_file_non_ndarray_rejected(self):
        with pytest.raises(TypeError, match="Cannot convert stage data"):
            _convert_data_for_stage(
                [0.1], DATA_TYPE_AUDIO_BUFFER_MONO, DATA_TYPE_FILE_PATH, {}
            )

    def test_unsupported_conversion_message(self):
        with pytest.raises(
            TypeError,
            match=r"^Cannot convert stage data from 'midi_data' to 'file_path'$",
        ):
            _convert_data_for_stage(
                "x", DATA_TYPE_MIDI_DATA, DATA_TYPE_FILE_PATH, {}
            )


class TestExecuteStageChain:
    def test_unknown_stage_exact(self, clear_stage_registry, caplog):
        with (
            caplog.at_level(logging.ERROR, logger=MOD),
            pytest.raises(ValueError, match="^Unknown stage: ghost$"),
        ):
            execute_stage_chain("d", DATA_TYPE_FILE_PATH,
                                [{"stage_name": "ghost"}])
        assert "Stage 'ghost' not found in registry." in [
            r.getMessage() for r in caplog.records
        ]

    def test_params_default_empty_dict(self, clear_stage_registry):
        stage = Recorder()
        STAGE_REGISTRY["recorder_stage"] = lambda: stage
        execute_stage_chain(
            "in", DATA_TYPE_FILE_PATH,
            [{"stage_name": "recorder_stage"}],  # no 'params' key
        )
        assert stage.calls[0][1] == {}

    def test_params_forwarded(self, clear_stage_registry):
        stage = Recorder()
        STAGE_REGISTRY["recorder_stage"] = lambda: stage
        execute_stage_chain(
            "in", DATA_TYPE_FILE_PATH,
            [{"stage_name": "recorder_stage", "params": {"a": 1}}],
        )
        assert stage.calls[0][1] == {"a": 1}

    def test_result_shape_success(self, clear_stage_registry):
        stage = Recorder(out_t=DATA_TYPE_METADATA)
        STAGE_REGISTRY["recorder_stage"] = lambda: stage
        r = execute_stage_chain(
            "in", DATA_TYPE_FILE_PATH, [{"stage_name": "recorder_stage"}]
        )
        assert set(r) == {"final_data", "final_type", "stages"}
        assert r["final_type"] == DATA_TYPE_METADATA
        assert r["final_data"] == {"sentinel": "in"}
        assert r["stages"] == [
            {"stage": "recorder_stage", "status": "success"}
        ]

    def test_type_propagation_and_conversion(self, clear_stage_registry):
        # Stage1: file → mono buffer; stage2 expects mono buffer — no convert.
        # Stage3 expects file_path — buffer must be converted via temp file.
        s1 = Recorder(in_t=DATA_TYPE_FILE_PATH, out_t=DATA_TYPE_AUDIO_BUFFER_MONO)
        s2 = Recorder(in_t=DATA_TYPE_AUDIO_BUFFER_MONO,
                      out_t=DATA_TYPE_AUDIO_BUFFER_MONO)
        s1._name = "s1"
        s2._name = "s2"
        STAGE_REGISTRY["s1"] = lambda: s1
        STAGE_REGISTRY["s2"] = lambda: s2
        with patch(
            "librosa.load", return_value=(np.array([0.5]), 44100)
        ):
            execute_stage_chain(
                "in.wav", DATA_TYPE_FILE_PATH,
                [{"stage_name": "s1"}, {"stage_name": "s2"}],
            )
        # s1 got the raw path; s2 got s1's output unconverted (same type)
        assert s1.calls[0][0] == "in.wav"
        assert s2.calls[0][0] == {"sentinel": "in.wav"}

    def test_implicit_conversion_file_to_mono(self, clear_stage_registry):
        stage = Recorder(in_t=DATA_TYPE_AUDIO_BUFFER_MONO,
                         out_t=DATA_TYPE_METADATA)
        STAGE_REGISTRY["conv_stage"] = lambda: stage
        audio = np.array([1.0, 2.0])
        with patch(
            "librosa.load", return_value=(audio, 22050)
        ) as ld:
            execute_stage_chain(
                "in.wav", DATA_TYPE_FILE_PATH, [{"stage_name": "conv_stage"}],
                context={"sample_rate": 22050},
            )
        assert ld.call_args.kwargs == {"sr": 22050, "mono": True}
        assert np.array_equal(stage.calls[0][0], audio)

    def test_type_mismatch_exact_error(self, clear_stage_registry, caplog):
        stage = Recorder(in_t=DATA_TYPE_MIDI_DATA)
        STAGE_REGISTRY["midi_stage"] = lambda: stage
        with (
            caplog.at_level(logging.ERROR, logger=MOD),
            pytest.raises(
                TypeError, match="^Input type mismatch for midi_stage$"
            ),
        ):
            execute_stage_chain(
                "in", DATA_TYPE_FILE_PATH, [{"stage_name": "midi_stage"}]
            )
        assert (
            "Type mismatch for stage 'midi_stage': "
            "expected midi_data, got file_path"
            in [r.getMessage() for r in caplog.records]
        )

    def test_executing_stage_log(self, clear_stage_registry, caplog):
        stage = Recorder()
        STAGE_REGISTRY["recorder_stage"] = lambda: stage
        with caplog.at_level(logging.INFO, logger=MOD):
            execute_stage_chain(
                "in", DATA_TYPE_FILE_PATH, [{"stage_name": "recorder_stage"}]
            )
        assert "Executing stage: 'recorder_stage'" in [
            r.getMessage() for r in caplog.records
        ]

    def test_process_error_recorded_and_reraised(
        self, clear_stage_registry, caplog
    ):
        class Boom:
            name = "boom_stage"
            input_type = DATA_TYPE_FILE_PATH
            output_type = DATA_TYPE_FILE_PATH

            def process(self, data, params, context):
                raise ValueError("kaboom")

        STAGE_REGISTRY["boom_stage"] = Boom
        with (
            caplog.at_level(logging.ERROR, logger=MOD),
            pytest.raises(ValueError, match="kaboom"),
        ):
            try:
                execute_stage_chain(
                    "in", DATA_TYPE_FILE_PATH,
                    [{"stage_name": "boom_stage"}],
                )
            except ValueError:
                raise
        assert "Error in stage 'boom_stage'" in [
            r.getMessage() for r in caplog.records
        ]

    def test_prior_stage_result_retained_until_error(
        self, clear_stage_registry
    ):
        # a good stage runs, then a failing stage raises — chain aborts
        class Boom:
            name = "boom_stage"
            input_type = DATA_TYPE_FILE_PATH
            output_type = DATA_TYPE_FILE_PATH

            def process(self, data, params, context):
                raise ValueError("kaboom")

        good = Recorder()
        STAGE_REGISTRY["good_stage"] = lambda: good
        STAGE_REGISTRY["boom_stage"] = Boom
        with pytest.raises(ValueError, match="kaboom"):
            execute_stage_chain(
                "in", DATA_TYPE_FILE_PATH,
                [{"stage_name": "good_stage"}, {"stage_name": "boom_stage"}],
            )
        assert len(good.calls) == 1

    def test_empty_chain_returns_initial(self):
        r = execute_stage_chain("in", DATA_TYPE_FILE_PATH, [])
        assert r == {
            "final_data": "in",
            "final_type": DATA_TYPE_FILE_PATH,
            "stages": [],
        }

    def test_context_default_none(self, clear_stage_registry):
        # context=None → {} → conversion sees default sample_rate 44100
        stage = Recorder(in_t=DATA_TYPE_AUDIO_BUFFER_MONO)
        STAGE_REGISTRY["conv_stage"] = lambda: stage
        with patch(
            "librosa.load", return_value=(np.zeros(2), 44100)
        ) as ld:
            execute_stage_chain(
                "in.wav", DATA_TYPE_FILE_PATH,
                [{"stage_name": "conv_stage"}], context=None,
            )
        assert ld.call_args.kwargs == {"sr": 44100, "mono": True}


class TestSurvivorKills:
    def test_class_attr_name_skips_instantiation(self, clear_stage_registry):
        # `hasattr(..., "name")` → "XXnameXX" forces instantiation; a class
        # whose ctor needs args fails under the mutant but registers via
        # the class attr under the real code.
        class NeedsArg:
            name = "needs_arg_stage"

            def __init__(self, required):
                pass

        register_stage(NeedsArg)
        assert STAGE_REGISTRY["needs_arg_stage"] is NeedsArg

    def test_convert_debug_log(self, caplog):
        with (
            caplog.at_level(logging.DEBUG, logger=MOD),
            patch("tempfile.mkstemp", return_value=(1, "/tmp/abc.wav")),
            patch("os.close"),
            patch("soundfile.write"),
        ):
            _convert_data_for_stage(
                np.zeros(3), DATA_TYPE_AUDIO_BUFFER_MONO,
                DATA_TYPE_FILE_PATH, {},
            )
        assert "Converted audio buffer to temporary file: /tmp/abc.wav" in [
            r.getMessage() for r in caplog.records
        ]

    def test_current_type_after_conversion(self, clear_stage_registry):
        # After a file→mono conversion, current_type must become mono so the
        # NEXT mono-input stage runs without another conversion attempt.
        # Under the `current_type = None` mutant the second stage sees a
        # mismatch against None and raises TypeError.
        s1 = Recorder(in_t=DATA_TYPE_AUDIO_BUFFER_MONO,
                      out_t=DATA_TYPE_AUDIO_BUFFER_MONO)
        s2 = Recorder(in_t=DATA_TYPE_AUDIO_BUFFER_MONO,
                      out_t=DATA_TYPE_METADATA)
        s1._name = "c1"
        s2._name = "c2"
        STAGE_REGISTRY["c1"] = lambda: s1
        STAGE_REGISTRY["c2"] = lambda: s2
        with patch(
            "librosa.load", return_value=(np.zeros(4), 44100)
        ):
            r = execute_stage_chain(
                "in.wav", DATA_TYPE_FILE_PATH,
                [{"stage_name": "c1"}, {"stage_name": "c2"}],
            )
        assert [x["status"] for x in r["stages"]] == ["success", "success"]
        assert len(s2.calls) == 1
