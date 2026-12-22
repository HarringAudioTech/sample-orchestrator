"""
Base workflow classes and registry for audio processing workflows.

This module provides:
- BaseWorkflow abstract class
- WORKFLOW_REGISTRY for discovering available workflows
- register_workflow function for workflow registration
"""

import logging
import re
from abc import ABC, abstractmethod
from typing import Any

from src.core.stage_runner import execute_stage_chain

logger = logging.getLogger(__name__)

# --- Workflow Registry ---
WORKFLOW_REGISTRY: dict[str, type["BaseWorkflow"]] = (
    {}
)  # pragma: no mutate (annotation never evaluated at runtime)


def _camel_to_snake(name: str) -> str:
    """Converts CamelCase to snake_case."""
    s1 = re.sub(r"([A-Za-z0-9])([A-Z][a-z]+)", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    s3 = re.sub(r"_+", "_", s2)
    return s3.lower()


def register_workflow(workflow_class: type["BaseWorkflow"]) -> None:
    """Registers a workflow class in the global WORKFLOW_REGISTRY."""
    if not issubclass(workflow_class, BaseWorkflow):
        raise TypeError(
            f"Workflow class '{workflow_class.__name__}' must inherit from BaseWorkflow."
        )

    registry_key_name = _camel_to_snake(workflow_class.__name__)
    if not registry_key_name:
        raise ValueError(
            f"Could not derive a valid registry key name from class name '{workflow_class.__name__}'."
        )

    if registry_key_name in WORKFLOW_REGISTRY:
        logger.warning(
            f"Workflow registry key '{registry_key_name}' already registered. "
            f"Overwriting with new class '{workflow_class.__name__}'."
        )
    WORKFLOW_REGISTRY[registry_key_name] = workflow_class
    logger.info(
        f"Registered workflow: '{registry_key_name}' (class: '{workflow_class.__name__}')"
    )


class BaseWorkflow(ABC):
    """
    Abstract Base Class for defining preset audio processing workflows.

    A workflow consists of a defined chain of audio processing stages
    that are executed sequentially. Subclasses must implement the
    name, description, and stages_definition properties.
    """

    @property  # pragma: no mutate (abstract member: overridden identically whether property or plain method)
    @abstractmethod
    def name(self) -> str:
        """The unique and human-readable name of this workflow."""

    @property  # pragma: no mutate
    @abstractmethod
    def description(self) -> str:
        """A brief description of what this workflow does."""

    @property  # pragma: no mutate
    @abstractmethod
    def stages_definition(self) -> list[dict[str, Any]]:
        """Defines the chain of processing stages for this workflow."""

    def _merged_stages_definition(
        self, context: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Return the stage chain with caller-supplied param overrides applied.

        Overrides are read from ``context['stage_param_overrides']`` and keyed
        by the stage's position in the chain (int or string index); each value
        is a dict of parameter names merged over that stage's configured
        params. Unknown indexes and parameter names are passed through
        untouched for the stage to validate.
        """
        overrides = (context or {}).get("stage_param_overrides") or {}
        merged: list[dict[str, Any]] = []
        for idx, stage_info in enumerate(self.stages_definition):
            stage_overrides = overrides.get(str(idx), overrides.get(idx, {}))
            info = dict(stage_info)
            info["params"] = {
                **stage_info.get("params", {}),
                **(stage_overrides or {}),
            }
            merged.append(info)
        return merged

    def run(
        self,
        initial_data: Any,
        initial_data_type: str,
        context: dict[str, Any] | None = None,
    ) -> Any:
        """Executes the workflow's defined chain of processing stages."""
        logger.info(f"Running workflow: '{self.name}' ({self.description}).")

        current_context = context.copy() if context else {}
        current_context["current_workflow_name"] = self.name

        return execute_stage_chain(
            initial_data=initial_data,
            initial_data_type=initial_data_type,
            chain_definition=self._merged_stages_definition(current_context),
            context=current_context,
        )


# --- Built-in Workflows ---


class ExampleSlicingWorkflow(BaseWorkflow):
    """Example workflow: noise reduction then slicing."""

    @property
    def name(self) -> str:
        return "example_slicing_workflow"

    @property
    def description(self) -> str:
        return "A simple example workflow: noise gate, onset detection, slice planning, then slicing."

    @property
    def stages_definition(self) -> list[dict[str, Any]]:
        return [
            {
                "stage_name": "noise_reduction",
                "params": {"amount": 0.3, "aggressiveness": 2},
            },
            {
                "stage_name": "onset_detection",
                "params": {},
            },
            {
                "stage_name": "slice_planning",
                "params": {},
            },
            {
                "stage_name": "slicing",
                "params": {},
            },
        ]


class DecentSamplerCreationWorkflow(BaseWorkflow):
    """Workflow for creating a Decent Sampler instrument from an audio recording."""

    @property
    def name(self) -> str:
        return "decent_sampler_creation_workflow"

    @property
    def description(self) -> str:
        return "Slices audio and exports to a Decent Sampler (.dspreset) instrument."

    @property
    def stages_definition(self) -> list[dict[str, Any]]:
        return [
            {
                "stage_name": "onset_detection",
                "params": {},
            },
            {
                "stage_name": "slice_planning",
                "params": {},
            },
            {
                "stage_name": "slicing",
                "params": {},
            },
            {
                "stage_name": "decent_sampler_export",
                "params": {
                    "instrument_name": "My New Instrument",
                    "instrument_author": "Orchestrator",
                },
            },
        ]


# Register built-in workflows
# Import-time registration: the except path only runs if registration itself
# raises at import time, so mutants on it are unreachable from tests.
try:
    register_workflow(ExampleSlicingWorkflow)  # pragma: no mutate
    register_workflow(DecentSamplerCreationWorkflow)  # pragma: no mutate
except Exception as e:  # pragma: no mutate
    logger.critical(  # pragma: no mutate
        f"Failed to register built-in workflows: {e}",  # pragma: no mutate
        exc_info=True,  # pragma: no mutate
    )
