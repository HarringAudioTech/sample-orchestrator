"""Mutation-hardening tests for src/core/workflows/base.py.

Pins the registry contract (camel→snake derivation, duplicate warnings,
type/empty-name errors), run() context wiring, and the built-in chain
definitions.
"""

import logging
from unittest.mock import patch

import pytest

from src.core.workflows.base import (
    WORKFLOW_REGISTRY,
    BaseWorkflow,
    DecentSamplerCreationWorkflow,
    ExampleSlicingWorkflow,
    _camel_to_snake,
    register_workflow,
)

MOD = "src.core.workflows.base"


@pytest.fixture
def clean_registry():
    saved = dict(WORKFLOW_REGISTRY)
    WORKFLOW_REGISTRY.clear()
    yield
    WORKFLOW_REGISTRY.clear()
    WORKFLOW_REGISTRY.update(saved)


class _Wf(BaseWorkflow):
    @property
    def name(self):
        return "wf"

    @property
    def description(self):
        return "desc"

    @property
    def stages_definition(self):
        return [{"stage_name": "s", "params": {"p": 1}}]


class TestCamelToSnake:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("ExampleSlicingWorkflow", "example_slicing_workflow"),
            ("DecentSamplerCreationWorkflow",
             "decent_sampler_creation_workflow"),
            ("A", "a"),
            ("HTTPRequest", "http_request"),
            ("myWorkflow", "my_workflow"),
            ("ABCDef", "abc_def"),
            ("Work2Flow", "work2_flow"),
            ("Foo__Bar", "foo_bar"),
            ("A__B__C", "a_b_c"),
        ],
    )
    def test_conversions(self, name, expected):
        assert _camel_to_snake(name) == expected


class TestRegisterWorkflow:
    def test_registers_under_snake_key(self, clean_registry):
        class FooBarWf(BaseWorkflow):
            name = "x"
            description = "y"
            stages_definition = []

        register_workflow(FooBarWf)
        assert WORKFLOW_REGISTRY["foo_bar_wf"] is FooBarWf

    def test_non_workflow_typeerror(self, clean_registry):
        with pytest.raises(
            TypeError,
            match="^Workflow class 'NotAWf' must inherit from BaseWorkflow\\.$",
        ):
            register_workflow(type("NotAWf", (), {}))

    def test_duplicate_warns_and_overwrites(self, clean_registry, caplog):
        class FooBarWf1(BaseWorkflow):
            name = "a"
            description = "b"
            stages_definition = []

        class FooBarWf2(BaseWorkflow):
            name = "c"
            description = "d"
            stages_definition = []

        FooBarWf2.__name__ = FooBarWf1.__name__ = "DupWf"
        register_workflow(FooBarWf1)
        with caplog.at_level(logging.WARNING, logger=MOD):
            caplog.clear()  # isolate the second call's records
            register_workflow(FooBarWf2)
        assert WORKFLOW_REGISTRY["dup_wf"] is FooBarWf2
        assert (
            "Workflow registry key 'dup_wf' already registered. "
            "Overwriting with new class 'DupWf'."
            in [r.getMessage() for r in caplog.records]
        )

    def test_registered_info_log(self, clean_registry, caplog):
        class LogWf(BaseWorkflow):
            name = "a"
            description = "b"
            stages_definition = []

        with caplog.at_level(logging.INFO, logger=MOD):
            register_workflow(LogWf)
        assert "Registered workflow: 'log_wf' (class: 'LogWf')" in [
            r.getMessage() for r in caplog.records
        ]

    def test_empty_key_valueerror(self, clean_registry):
        class WeirdWf(BaseWorkflow):
            name = "a"
            description = "b"
            stages_definition = []

        WeirdWf.__name__ = ""
        with pytest.raises(
            ValueError,
            match="^Could not derive a valid registry key name from class "
                  "name ''\\.$",
        ):
            register_workflow(WeirdWf)


class TestAbstractness:
    def test_base_workflow_cannot_be_instantiated(self):
        with pytest.raises(TypeError):
            BaseWorkflow()

    @pytest.mark.parametrize("missing", ["name", "description",
                                         "stages_definition"])
    def test_missing_single_member_still_abstract(self, missing):
        # Each abstract property must individually block instantiation —
        # kills mutants that drop @abstractmethod from a single member.
        members = {
            "name": "x",
            "description": "y",
            "stages_definition": [],
        }
        members.pop(missing)
        for attr, val in members.items():
            assert attr
        cls = type("PartialWf", (BaseWorkflow,), members)
        with pytest.raises(TypeError):
            cls()


class TestRun:
    def test_run_log_and_context(self):
        wf = _Wf()
        sentinel = {"data": 1}
        with (
            patch(f"{MOD}.execute_stage_chain", return_value=sentinel) as esc,
            patch(f"{MOD}.logger") as lg,
        ):
            out = wf.run("in", "file_path", context={"k": "v"})
        assert out is sentinel
        assert esc.call_args.kwargs == {
            "initial_data": "in",
            "initial_data_type": "file_path",
            "chain_definition": [{"stage_name": "s", "params": {"p": 1}}],
            "context": {"k": "v", "current_workflow_name": "wf"},
        }
        lg.info.assert_called_once_with(
            "Running workflow: 'wf' (desc)."
        )

    def test_run_none_context(self):
        wf = _Wf()
        with patch(f"{MOD}.execute_stage_chain", return_value=None) as esc:
            wf.run("in", "t")
        assert esc.call_args.kwargs["context"] == {
            "current_workflow_name": "wf"
        }

    def test_run_does_not_mutate_caller_context(self):
        wf = _Wf()
        ctx = {"k": "v"}
        with patch(f"{MOD}.execute_stage_chain", return_value=None):
            wf.run("in", "t", context=ctx)
        assert ctx == {"k": "v"}


class TestBuiltinChains:
    def test_example_chain_exact(self):
        assert ExampleSlicingWorkflow().stages_definition == [
            {
                "stage_name": "noise_reduction",
                "params": {"amount": 0.3, "aggressiveness": 2},
            },
            {"stage_name": "onset_detection", "params": {}},
            {"stage_name": "slice_planning", "params": {}},
            {"stage_name": "slicing", "params": {}},
        ]

    def test_decent_sampler_chain_exact(self):
        assert DecentSamplerCreationWorkflow().stages_definition == [
            {"stage_name": "onset_detection", "params": {}},
            {"stage_name": "slice_planning", "params": {}},
            {"stage_name": "slicing", "params": {}},
            {
                "stage_name": "decent_sampler_export",
                "params": {
                    "instrument_name": "My New Instrument",
                    "instrument_author": "Orchestrator",
                },
            },
        ]

    def test_names_and_descriptions(self):
        assert ExampleSlicingWorkflow().name == "example_slicing_workflow"
        assert (
            DecentSamplerCreationWorkflow().name
            == "decent_sampler_creation_workflow"
        )
        assert ExampleSlicingWorkflow().description == (
            "A simple example workflow: noise gate, onset detection, "
            "slice planning, then slicing."
        )
        assert DecentSamplerCreationWorkflow().description == (
            "Slices audio and exports to a Decent Sampler (.dspreset) "
            "instrument."
        )

    def test_builtins_registered(self):
        # import-time registration has already run; restore via fixture
        assert WORKFLOW_REGISTRY["example_slicing_workflow"] is (
            ExampleSlicingWorkflow
        )
        assert WORKFLOW_REGISTRY["decent_sampler_creation_workflow"] is (
            DecentSamplerCreationWorkflow
        )
