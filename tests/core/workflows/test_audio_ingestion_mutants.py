"""Mutation-killing tests for AudioIngestionWorkflow metadata/structure."""

from src.core.workflows.audio_ingestion_workflow import AudioIngestionWorkflow
from src.core.workflows.base import WORKFLOW_REGISTRY


class TestMetadata:
    def test_name_exact(self):
        assert AudioIngestionWorkflow().name == "audio_ingestion_workflow"

    def test_description_exact(self):
        assert AudioIngestionWorkflow().description == (
            "Ingests audio files and intelligently slices them into "
            "classified samples with metadata."
        )

    def test_name_is_property_not_method(self):
        # @property mutants: without the decorator wf.name is a bound method
        assert isinstance(AudioIngestionWorkflow().name, str)
        assert isinstance(AudioIngestionWorkflow().description, str)
        assert isinstance(AudioIngestionWorkflow().stages_definition, list)

    def test_stages_definition_structure(self):
        sd = AudioIngestionWorkflow().stages_definition
        assert sd == [{"stage_name": "intelligent_slicing", "params": {}}]

    def test_registered_in_registry(self):
        assert any(
            getattr(c, "__name__", "") == "AudioIngestionWorkflow"
            for c in WORKFLOW_REGISTRY.values()
        )

    def test_module_logger_is_logger(self):
        import logging

        from src.core.workflows import audio_ingestion_workflow as m

        assert isinstance(m.logger, logging.Logger)
        assert m.logger.name == m.__name__

    def test_registration_failure_logged(self, mocker, caplog):
        import importlib
        import logging

        import src.core.workflows.audio_ingestion_workflow as m
        from src.core.workflows import base

        mocker.patch.object(
            base, "register_workflow", side_effect=ValueError("boom")
        )
        with caplog.at_level(logging.CRITICAL):
            importlib.reload(m)
        rec = next(
            r for r in caplog.records
            if "Failed to register AudioIngestionWorkflow" in r.getMessage()
        )
        assert rec.getMessage() == "Failed to register AudioIngestionWorkflow: boom"
        assert rec.exc_info  # truthy only when exc_info=True attaches a traceback
        mocker.stopall()
        importlib.reload(m)
