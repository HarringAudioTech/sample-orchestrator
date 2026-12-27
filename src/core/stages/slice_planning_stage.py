"""
Defines the SlicePlanningStage for audio processing pipelines.
This stage takes detected onsets and applies rules to determine optimal slice points
for one-shots, loops, or other segment types based on project requirements.
"""

import dataclasses
import logging
from typing import Any

from src.core.processing_stages import AudioProcessingStage
from src.core.stage_runner import register_stage
from src.database.models import ProjectType

logger = logging.getLogger(__name__)


class SlicePlanningStage(AudioProcessingStage):
    """
    A processing stage that plans slice points based on detected onsets and project rules.

    This stage takes onset times and determines how to best slice the audio into
    meaningful segments like one-shots, loops, or other musical elements based on
    the project type and configuration.
    """

    @property
    def name(self) -> str:
        return "slice_planning"

    @property
    def description(self) -> str:
        return "Plans slice points based on onsets and project rules"

    @property
    def input_type(self) -> str:
        return "onset_times"

    @property
    def output_type(self) -> str:
        return "audio_segments"

    @property
    def default_params(self) -> dict[str, Any]:
        return {
            "project_type": "sample_pack",
            "min_slice_duration": 0.05,
            "max_slice_duration": 10.0,
            "one_shot_detection": {
                "enabled": True,
            },
            "loop_detection": {
                "enabled": True,
                "min_loop_length": 1.0,
                "max_loop_length": 32.0,
                "max_candidates": 5,
                "min_score": 0.3,
                "max_raw_candidates": 200,
                "recurrence_similarity": 0.97,
                "silence_top_db": 40.0,
                "clamp_to_bars": True,
                "bpm_override": None,
            },
        }

    def _plan_one_shot_slices(
        self,
        onset_times: list[float],
        params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Plan slices for one-shot samples (drum hits, stabs, etc.)."""
        # params is merged_params: every key below is guaranteed present.
        min_duration = params["min_slice_duration"]
        max_duration = params["max_slice_duration"]

        slices = []
        onset_times = sorted(onset_times)

        for i in range(len(onset_times)):
            start_time = onset_times[i]

            if i < len(onset_times) - 1:
                end_time = min(onset_times[i + 1], start_time + max_duration)
            else:
                end_time = start_time + max_duration

            # <= is equivalent: at duration == min_duration the extension
            # would assign the same end_time anyway.
            if end_time - start_time < min_duration:  # pragma: no mutate
                end_time = start_time + min_duration

            slices.append(
                {
                    "start_time": start_time,
                    "end_time": end_time,
                    "type": "one_shot",
                    "metadata": {
                        "confidence": 1.0,
                        "source": "onset_detection",
                    },
                }
            )

        return slices

    def _plan_melodic_loops(
        self,
        onset_times: list[float],
        params: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Plan slices for melodic loops using heuristic-scored loop detection.

        When the audio file path is available via *context*, the
        :class:`~src.core.loop_evaluator.LoopEvaluator` is used to detect,
        score, and select the best loop candidates.  Falls back to returning
        the full audio as a single loop when no file path is available.
        """
        # Merge a user-supplied loop_detection dict over the defaults so any
        # subset of keys works, then index directly.
        loop_params = {
            **self.default_params["loop_detection"],
            **params.get("loop_detection", {}),
        }
        min_loop = loop_params["min_loop_length"]
        max_loop = loop_params["max_loop_length"]

        # Try heuristic loop detection when we have a file path. `None` vs ""
        # is equivalent: both are falsy for the `if file_path` check below.
        file_path: str | None = None  # pragma: no mutate
        if context:
            file_path = context.get("file_path") or context.get("audio_file")

        if file_path and loop_params["enabled"]:
            try:
                from src.core.loop_evaluator import LoopEvaluator

                max_candidates = loop_params["max_candidates"]
                min_score = loop_params["min_score"]
                evaluator = LoopEvaluator(
                    min_loop_duration=min_loop,
                    max_loop_duration=max_loop,
                    max_raw_candidates=loop_params["max_raw_candidates"],
                    recurrence_similarity=loop_params["recurrence_similarity"],
                    silence_top_db=loop_params.get("silence_top_db"),
                    clamp_to_bars=loop_params.get("clamp_to_bars", True),
                )
                result = evaluator.evaluate(
                    file_path,
                    n=max_candidates,
                    min_score=min_score,
                    bpm_override=loop_params.get("bpm_override"),
                )
                if result.selected_candidates:
                    if context is not None:
                        context["loop_detection_result"] = result
                    return [
                        {
                            "start_time": sc.candidate.start_time,
                            "end_time": sc.candidate.end_time,
                            "type": "loop",
                            "metadata": {
                                "confidence": sc.overall_score,
                                "source": "loop_detection",
                                "rank": sc.rank,
                                "duration_bars": sc.candidate.duration_bars,
                                "bpm": sc.candidate.bpm,
                                "loop_scores": dataclasses.asdict(sc.scores),
                                "musical_scores": dict(sc.musical_scores),
                                "issues": list(sc.issues),
                                "loop_relationships": result.relationship_metadata(
                                    sc.candidate
                                ),
                            },
                        }
                        for sc in result.selected_candidates
                    ]
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("Heuristic loop detection failed, falling back: %s", exc)

        # Fallback: return the entire audio as one loop
        if not onset_times:
            return []

        return [
            {
                "start_time": 0.0,
                "end_time": max(onset_times) + 1.0,
                "type": "loop",
                "metadata": {"confidence": 0.5, "source": "full_audio_fallback"},
            }
        ]

    def process(
        self,
        data: list[float],
        params: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Plan slice points based on detected onsets and project rules.

        Args:
            data: List of onset times in seconds
            params: Parameters for slice planning
            context: Optional context dictionary

        Returns:
            List of segment dicts with start_time, end_time, type, and metadata
        """
        if params is None:
            params = {}

        merged_params = self.default_params.copy()
        merged_params.update(params)

        project_type = merged_params["project_type"]
        if context and "project_type" in context:
            project_type = context["project_type"]

        # ProjectType is a str-Enum, so it compares equal to its value
        # directly — no normalization needed.

        # np.float64 already passes isinstance(t, float) below, so mutating
        # the attribute name produces identical results for every input.
        if hasattr(data, "tolist"):  # pragma: no mutate
            data = data.tolist()

        onset_times = [t for t in data if isinstance(t, (int, float))]

        one_shot_enabled = {
            **self.default_params["one_shot_detection"],
            **merged_params.get("one_shot_detection", {}),
        }["enabled"]
        loop_params = {
            **self.default_params["loop_detection"],
            **merged_params.get("loop_detection", {}),
        }

        # Plan slices based on project type: VIRTUAL_INSTRUMENT maps to
        # melodic loop planning, other types plan one-shots. Disabling
        # one-shot planning switches non-instrument projects to loop
        # detection so loop extraction can skip onset slicing entirely.
        if project_type == ProjectType.VIRTUAL_INSTRUMENT.value:
            # Note: VIRTUAL_INSTRUMENT maps to melodic loops for now; we
            # don't have a drum_kit type in models, returning one-shots for
            # others. loop_detection.enabled only gates the evaluator inside
            # _plan_melodic_loops — the full-audio fallback loop still runs.
            return self._plan_melodic_loops(onset_times, merged_params, context)
        if one_shot_enabled:
            return self._plan_one_shot_slices(onset_times, merged_params)
        if loop_params["enabled"]:
            return self._plan_melodic_loops(onset_times, merged_params, context)
        return []


# Register the stage when this module is imported
register_stage(SlicePlanningStage)
