"""
Stage runner infrastructure for the Sample Orchestrator.

This module provides the mechanism to register and execute audio processing stages,
enabling flexible workflow definitions.
"""

import logging
import os
from typing import Any

import numpy as np

# pylint: disable=no-member

logger = logging.getLogger(__name__)

# Constants for data types
DATA_TYPE_FILE_PATH = "file_path"
DATA_TYPE_AUDIO_BUFFER_MONO = "audio_buffer_mono"
DATA_TYPE_AUDIO_BUFFER_STEREO = "audio_buffer_stereo"
DATA_TYPE_MIDI_DATA = "midi_data"
DATA_TYPE_METADATA = "metadata"
DATA_TYPE_LIST_OF_SAMPLE_DATA = "list_of_sample_data"

# Registry for available stages
STAGE_REGISTRY: dict[str, type] = {}

def register_stage(stage_class: type) -> type:
    """Registers a stage class in the registry."""
    try:
        # Try to get name from the class attribute or a property on an instance
        if hasattr(stage_class, "name") and not isinstance(stage_class.name, property):
            stage_name = stage_class.name
        else:
            # Create a dummy instance to get the name
            instance = stage_class()
            stage_name = instance.name
            
        STAGE_REGISTRY[stage_name] = stage_class
        logger.info(f"Successfully registered stage: '{stage_name}' from class '{stage_class.__name__}'.")
    except Exception as e:  # noqa: BLE001 - registry must not crash on a bad stage class
        logger.error(f"Failed to register stage class '{stage_class.__name__}': {e}")
    
    return stage_class

class BaseStage:
    """Base class for all processing stages."""
    
    @property
    def name(self) -> str:
        """Unique identifier for the stage."""
        raise NotImplementedError
        
    @property
    def description(self) -> str:
        """Human-readable description of what the stage does."""
        return ""
        
    @property
    def input_type(self) -> str:
        """The type of data this stage expects as input."""
        raise NotImplementedError
        
    @property
    def output_type(self) -> str:
        """The type of data this stage produces as output."""
        raise NotImplementedError
        
    def process(self, data: Any, params: dict[str, Any], context: dict[str, Any]) -> Any:
        """
        Executes the processing logic for this stage.
        
        Args:
            data: The input data to process
            params: Stage-specific parameters
            context: Shared context for the entire workflow
        """
        raise NotImplementedError

def _convert_data_for_stage(
    data: Any,
    from_type: str,
    to_type: str,
    context: dict[str, Any],
) -> Any:
    """Convert data between compatible stage data types.

    Supports:
    - file_path -> audio_buffer_mono: loads the file as mono at
      context['sample_rate'] (default 44100) and records the rate used.
    - audio_buffer_mono -> file_path: writes the buffer to a temporary WAV
      at context['sample_rate'] (default 44100).

    Raises TypeError for unsupported conversions.
    """
    if from_type == DATA_TYPE_FILE_PATH and to_type == DATA_TYPE_AUDIO_BUFFER_MONO:
        import librosa
        target_sr = context.get("sample_rate", 44100)
        y, sr = librosa.load(data, sr=target_sr, mono=True)
        context["sample_rate"] = sr
        return y

    if (
        from_type == DATA_TYPE_AUDIO_BUFFER_MONO
        and to_type == DATA_TYPE_FILE_PATH
        and isinstance(data, np.ndarray)
    ):
        import tempfile

        import soundfile as sf
        sr = context.get("sample_rate", 44100)
        fd, temp_path = tempfile.mkstemp(suffix=".wav", prefix="stage_chain_")
        os.close(fd)
        sf.write(temp_path, data, sr)
        logger.debug(f"Converted audio buffer to temporary file: {temp_path}")
        return temp_path

    raise TypeError(
        f"Cannot convert stage data from '{from_type}' to '{to_type}'"
    )


def execute_stage_chain(
    initial_data: Any,
    initial_data_type: str,
    chain_definition: list[dict[str, Any]],
    context: dict[str, Any] | None = None
) -> dict[str, Any]:
    """
    Executes a chain of stages sequentially.
    
    Args:
        initial_data: The starting data
        initial_data_type: The type of the starting data
        chain_definition: List of dicts with 'stage_name' and 'params'
        context: Shared context dictionary
    """
    if context is None:
        context = {}
        
    current_data = initial_data
    current_type = initial_data_type
    
    execution_results = []
    
    for stage_info in chain_definition:
        stage_name = stage_info["stage_name"]
        stage_params = stage_info.get("params", {})
        
        if stage_name not in STAGE_REGISTRY:
            logger.error(f"Stage '{stage_name}' not found in registry.")
            raise ValueError(f"Unknown stage: {stage_name}")
            
        stage_class = STAGE_REGISTRY[stage_name]
        stage_instance = stage_class()
        
        # Validate input type, attempting an implicit conversion first
        if current_type != stage_instance.input_type:
            try:
                current_data = _convert_data_for_stage(
                    current_data, current_type, stage_instance.input_type, context
                )
                current_type = stage_instance.input_type
            except TypeError:
                logger.error(
                    f"Type mismatch for stage '{stage_name}': "
                    f"expected {stage_instance.input_type}, got {current_type}"
                )
                raise TypeError(f"Input type mismatch for {stage_name}")
            
        logger.info(f"Executing stage: '{stage_name}'")
        
        try:
            # Process data
            current_data = stage_instance.process(current_data, stage_params, context)
            current_type = stage_instance.output_type
            
            execution_results.append({
                "stage": stage_name,
                "status": "success"
            })
        except Exception as e:
            logger.exception(f"Error in stage '{stage_name}'")
            execution_results.append({
                "stage": stage_name,
                "status": "error",
                "error": str(e)
            })
            raise
            
    return {
        "final_data": current_data,
        "final_type": current_type,
        "stages": execution_results
    }
