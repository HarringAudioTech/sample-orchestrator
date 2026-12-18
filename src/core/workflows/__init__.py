"""
Workflows package for the Sample Orchestrator.

This package contains workflow definitions that coordinate multiple processing stages
to achieve complex audio processing tasks.
"""

# Re-export base workflow classes and registry
from .audio_ingestion_workflow import AudioIngestionWorkflow
from .base import (
    WORKFLOW_REGISTRY,
    BaseWorkflow,
    DecentSamplerCreationWorkflow,
    ExampleSlicingWorkflow,
    register_workflow,
)

# Import workflow implementations to trigger their registration
from .sample_pack_workflow import SamplePackWorkflow, create_sample_pack_workflow

__all__ = [
    "WORKFLOW_REGISTRY",
    "AudioIngestionWorkflow",
    "BaseWorkflow",
    "DecentSamplerCreationWorkflow",
    "ExampleSlicingWorkflow",
    "SamplePackWorkflow",
    "create_sample_pack_workflow",
    "register_workflow",
]
