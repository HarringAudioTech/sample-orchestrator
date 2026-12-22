"""Audio processing stages package.

Importing this package imports every stage module so that all stages register
themselves in ``STAGE_REGISTRY``. Without this, stages were only registered if
some module happened to import them first, so workflows referencing un-imported
stages (e.g. ``noise_reduction``) failed with "Unknown stage" at runtime.
"""

from src.core.stages import (  # noqa: F401
    decent_sampler_export_stage,
    intelligent_slicing_stage,
    loop_detection_stage,
    noise_reduction_stage,
    onset_detection_stage,
    quality_control_stage,
    segment_classification_stage,
    slice_planning_stage,
    slicing_stage,
    vocal_chop_perfection_stage,
    vst3_plugin_stage,
)


def ensure_all_stages_registered() -> None:
    """Idempotently (re)register every built-in stage in ``STAGE_REGISTRY``.

    Import-time registration only runs once per process; callers that may
    observe a cleared registry (e.g. after another test cleared it) can call
    this to restore the full set.
    """
    from src.core.stage_runner import register_stage
    from src.core.stages.decent_sampler_export_stage import DecentSamplerExportStage
    from src.core.stages.intelligent_slicing_stage import IntelligentSlicingStage
    from src.core.stages.loop_detection_stage import LoopDetectionStage
    from src.core.stages.noise_reduction_stage import NoiseReductionStage
    from src.core.stages.onset_detection_stage import OnsetDetectionStage
    from src.core.stages.quality_control_stage import QualityControlStage
    from src.core.stages.segment_classification_stage import SegmentClassificationStage
    from src.core.stages.slice_planning_stage import SlicePlanningStage
    from src.core.stages.slicing_stage import SlicingStage
    from src.core.stages.vst3_plugin_stage import VST3PluginStage

    for stage_cls in (
        DecentSamplerExportStage,
        IntelligentSlicingStage,
        LoopDetectionStage,
        NoiseReductionStage,
        OnsetDetectionStage,
        QualityControlStage,
        SegmentClassificationStage,
        SlicePlanningStage,
        SlicingStage,
        VST3PluginStage,
    ):
        register_stage(stage_cls)
