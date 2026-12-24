"""Mutation-hardening tests for src/core/loop_evaluator.py.

librosa boundaries are mocked where exact arithmetic/args matter; real
synthetic audio exercises end-to-end detection, scoring, and selection.
"""

import dataclasses
import json
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import get_type_hints
from unittest.mock import patch

import numpy as np
import pytest

from src.core.loop_evaluator import (
    DEFAULT_WEIGHTS,
    LoopCandidate,
    LoopDetectionResult,
    LoopEvaluator,
    LoopFamily,
    LoopHeuristicScores,
    ScoredLoopCandidate,
    _BoundedLoopHeap,
    _clamp,
    _cosine_similarity,
    _LoopCandidatePool,
    _LoopProposal,
    _LoopSearchFeatures,
    _matching_family,
    _RecurrenceBucket,
)

MOD = "src.core.loop_evaluator"
SR = 22050


def _cand(start, end, bpm=120.0, bars=None):
    return LoopCandidate(
        start_sample=int(start * SR),
        end_sample=int(end * SR),
        start_time=start,
        end_time=end,
        duration=end - start,
        duration_bars=bars if bars is not None else (end - start) / 2.0,
        bpm=bpm,
    )


def _sc(start, end, score):
    return ScoredLoopCandidate(
        candidate=_cand(start, end),
        scores=LoopHeuristicScores(),
        overall_score=score,
    )


def _proposal(
    start: float,
    score: float = 0.9,
    duration: float = 2.0,
    descriptor: tuple[float, ...] = (1.0, 0.0),
    tier: int = 1,
    region: int = 0,
) -> _LoopProposal:
    """Build a normalized search proposal independently of audio feature extraction."""
    return _LoopProposal(
        LoopEvaluator._make_candidate(start, start + duration, 100, 120, 2),
        np.array(descriptor),
        score,
        tier,
        region,
    )


class TestStaticAnnotations:
    """Validate non-executed annotations with an installed static checker."""

    @pytest.mark.skipif(
        shutil.which("pyright") is None,
        reason="Static mutation validation requires a preinstalled Pyright executable",
    )
    def test_static_annotations_are_valid(self) -> None:
        """Check the actual evaluator source, including function-local annotations."""
        root = Path(__file__).resolve().parents[2]
        result = subprocess.run(
            [
                "pyright",
                "--pythonpath",
                sys.executable,
                "--pythonversion",
                "3.12",
                "--level",
                "error",
                str(root / "src/core/loop_evaluator.py"),
            ],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr


class TestSearchMutationContracts:
    """Assert search policy and arithmetic, not merely output shape or mock calls."""

    def test_fallback_progresses_strictly_within_every_duration_scale(self) -> None:
        """Observe real search offers so broken loop increments fail assertions, not timeouts."""
        starts: dict[float, list[float]] = {}

        def describe(candidate: LoopCandidate) -> tuple[np.ndarray, float]:
            """The DSP boundary observes source-order and bounds invariants for each offer."""
            previous = starts.setdefault(candidate.duration, [])
            assert candidate.start_time >= 0
            assert candidate.end_time <= 32
            assert not previous or candidate.start_time > previous[-1]
            previous.append(candidate.start_time)
            return np.array([1.0, 0.0]), 1.0

        evaluator = LoopEvaluator()
        with (
            patch.object(evaluator, "_get_beat_times", return_value=np.array([])),
            patch(f"{MOD}._LoopSearchFeatures") as features,
        ):
            features.return_value.describe.side_effect = describe
            evaluator.detect_candidates(np.zeros(3200), 100, 120)
        assert set(starts) == {2, 4, 8, 16, 32}
        assert starts[2] == list(range(0, 32, 2))

    def test_candidate_identity_and_relationship_defaults(self) -> None:
        """IDs use sample bounds; relationship collections belong to each instance."""
        candidate = LoopCandidate(41, 97, 1.0, 3.0, 2.0, 1.0, 120.0)
        assert candidate.candidate_id == "loop:41:97"
        assert candidate.family_id is None
        assert candidate.family_anchor_id is None
        assert candidate.family_similarity is None
        first = LoopDetectionResult("a.wav", 100, 10, 120)
        second = LoopDetectionResult("b.wav", 100, 10, 120)
        assert first.families == first.containments == []
        first.families.append(LoopFamily("f", "a", "a"))
        assert second.families == second.containments == []
        family = LoopFamily("g", "b", "b")
        first.families[0].member_candidate_ids.append("a")
        assert family.member_candidate_ids == []

    def test_public_relationship_annotations_are_resolvable(self) -> None:
        """Deferred annotations remain valid for API schema and serialization tools."""
        hints = get_type_hints(LoopCandidate)
        assert hints["family_id"] == str | None
        assert hints["family_anchor_id"] == str | None
        assert hints["family_similarity"] == float | None
        assert get_type_hints(LoopFamily)["member_candidate_ids"] == list[str]
        result_hints = get_type_hints(LoopDetectionResult)
        assert result_hints["families"] == list[LoopFamily]
        for function in (
            LoopEvaluator.__init__,
            LoopEvaluator.detect_candidates,
            LoopEvaluator.select_best,
            LoopEvaluator._relationships,
            _matching_family,
        ):
            assert get_type_hints(function)

    @pytest.mark.parametrize("similarity", [1.0, 0.97, 1e-20])
    def test_constructor_accepts_inclusive_budget_and_similarity_limits(
        self, similarity: float
    ) -> None:
        """One retained candidate and exact unit similarity are valid configurations."""
        evaluator = LoopEvaluator(
            max_raw_candidates=1, recurrence_similarity=similarity
        )
        assert evaluator.max_raw_candidates == 1
        assert evaluator.recurrence_similarity == similarity

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"max_raw_candidates": 0}, "max_raw_candidates must be positive"),
            ({"recurrence_similarity": 0}, "recurrence_similarity must be in (0, 1]"),
        ],
    )
    def test_configuration_errors_have_exact_actionable_messages(
        self, kwargs: dict[str, float], message: str
    ) -> None:
        """Invalid user configuration reports the violated public bound clearly."""
        with pytest.raises(ValueError) as error:
            LoopEvaluator(**kwargs)
        assert str(error.value) == message

    def test_priority_breaks_both_position_ties(self) -> None:
        """Earlier starts, then earlier ends, win equal-quality heap ties."""
        short = _proposal(1, duration=2)
        long = _proposal(1, duration=4)
        later = _proposal(2, duration=1)
        assert short.priority == (0.9, -100, -300)
        for proposals in ([long, later, short], [short, later, long]):
            heap = _BoundedLoopHeap(2)
            for proposal in proposals:
                heap.add(proposal)
            assert [p.candidate.candidate_id for p in heap.best()] == [
                short.candidate.candidate_id,
                long.candidate.candidate_id,
            ]

    def test_identical_priorities_do_not_compare_array_payloads(self) -> None:
        """Duplicate intervals must never invoke NumPy array ordering."""
        heap = _BoundedLoopHeap(3)
        proposals = [_proposal(0, descriptor=(float(i), 1.0)) for i in range(3)]
        for proposal in proposals:
            heap.add(proposal)
        assert heap.best() == list(reversed(proposals))
        assert proposals[0] != proposals[1]
        occurrences = _BoundedLoopHeap(3)
        assert _RecurrenceBucket(proposals[0], occurrences) != _RecurrenceBucket(
            proposals[0], occurrences
        )

    @pytest.mark.parametrize(
        "duration, tier, matches",
        [
            (20.0, 1, True),
            (20.9, 1, True),
            (19.1, 1, True),
            (21.1, 1, False),
            (18.9, 1, False),
            (20.0, 2, False),
        ],
    )
    def test_family_duration_and_tier_guards(
        self, duration: float, tier: int, matches: bool
    ) -> None:
        """Nearly equal durations can recur, but different musical scales cannot."""
        anchor = _RecurrenceBucket(_proposal(0, duration=20), _BoundedLoopHeap(3))
        family, similarity = _matching_family(
            _proposal(40, duration=duration, tier=tier),
            [anchor],
            0.97,
        )
        assert (family is anchor) is matches
        assert similarity == (1.0 if matches else None)

    @pytest.mark.parametrize(
        "samples, matches",
        [
            (1899, False),
            (1900, True),
            (1901, True),
            (2099, True),
            (2100, True),
            (2101, False),
        ],
    )
    def test_family_duration_tolerance_is_inclusive_in_source_samples(
        self, samples: int, matches: bool
    ) -> None:
        """Include exact five-percent endpoints and reject the next sample outside."""
        anchor = _RecurrenceBucket(_proposal(0, duration=20), _BoundedLoopHeap(3))
        query = _proposal(40, duration=samples / 100)
        query.candidate.end_sample = query.candidate.start_sample + samples
        family, similarity = _matching_family(query, [anchor], 0.97)
        assert (family is anchor) is matches
        assert similarity == (1.0 if matches else None)

    def test_family_threshold_is_inclusive_and_chooses_closest(self) -> None:
        """Matching uses the strongest eligible anchor, including exact thresholds."""
        first = _RecurrenceBucket(_proposal(0), _BoundedLoopHeap(3))
        query = _proposal(4, descriptor=(0.75, np.sqrt(7) / 4))
        assert _matching_family(query, [first], 0.75) == (first, 0.75)
        assert _matching_family(query, [first], 0.751) == (None, None)
        closer = _RecurrenceBucket(query, _BoundedLoopHeap(3))
        family, similarity = _matching_family(query, [closer, first], 0.7)
        assert family is closer
        assert similarity == pytest.approx(1.0)
        assert _matching_family(_proposal(8, descriptor=(0.0, 0.0)), [first], 0.1) == (
            None,
            None,
        )
        assert _matching_family(query, [], 0.7) == (None, None)

    def test_equal_priority_order_survives_replacement_and_rejected_offers(
        self,
    ) -> None:
        """Preserve newest-first ties and oldest-first eviction without inspecting counters."""
        heap = _BoundedLoopHeap(3)
        ties = [_proposal(0, 0.4, descriptor=(float(i), 1.0)) for i in range(3)]
        for proposal in ties:
            heap.add(proposal)
        best = _proposal(2, 0.95)
        heap.add(best)
        heap.add(_proposal(0, 0.4, descriptor=(4.0, 1.0)))
        heap.add(_proposal(4, 0.1))
        assert heap.best() == [best, ties[2], ties[1]]

    def test_equal_priority_offers_do_not_churn_retained_objects(self) -> None:
        """An equal-quality duplicate neither beats the heap minimum nor replaces a family anchor."""
        first = _proposal(0, descriptor=(0.0, 0.0))
        duplicate = _proposal(0, descriptor=(0.0, 0.0))
        heap = _BoundedLoopHeap(1)
        heap.add(first)
        heap.add(duplicate)
        assert heap.best()[0] is first
        pool = _LoopCandidatePool(1, 0.97)
        pool.add(first)
        pool.add(duplicate)
        assert pool.families[0].anchor is first
        assert pool.families[0].occurrences.best() == [first]

    def test_family_registry_evicts_by_best_occurrence_not_old_anchor(self) -> None:
        """A strong recurrence protects its original anchor when the registry fills."""
        pool = _LoopCandidatePool(2, 0.97)
        anchor = _proposal(0, 0.2, descriptor=(1.0, 0.0, 0.0))
        better_copy = _proposal(2, 0.95, descriptor=(1.0, 0.0, 0.0))
        weak = _proposal(4, 0.4, descriptor=(0.0, 1.0, 0.0))
        replacement = _proposal(6, 0.8, descriptor=(0.0, 0.0, 1.0))
        for item in (anchor, better_copy, weak, replacement):
            pool.add(item)
        assert [f.anchor for f in pool.families] == [anchor, replacement]
        assert pool.families[0].occurrences.best()[0] is better_copy
        pool.add(_proposal(8, 0.1, descriptor=(0.0, 1.0, 0.0)))
        assert [f.anchor for f in pool.families] == [anchor, replacement]

    def test_family_occurrences_keep_best_three_with_immutable_anchor(self) -> None:
        """A recurring family's queue is bounded independently of the global heap."""
        pool = _LoopCandidatePool(12, 0.97)
        proposals = [_proposal(i * 2, i / 10) for i in range(7)]
        for proposal in proposals:
            pool.add(proposal)
        assert len(pool.families) == 1
        family = pool.families[0]
        assert family.anchor is proposals[0]
        assert family.occurrences.best() == list(reversed(proposals[-3:]))
        retained = pool.retained()
        anchor_id = proposals[-1].candidate.candidate_id
        assert all(c.family_anchor_id == anchor_id for c in retained)
        assert all(c.family_id == f"family:{anchor_id}" for c in retained)
        assert all(c.family_similarity == 1.0 for c in retained)

    @pytest.mark.parametrize("budget", [1, 2])
    def test_small_budget_preserves_global_best_before_duration_seeds(
        self, budget: int
    ) -> None:
        """Even a tiny scoring budget must retain the strongest late proposal."""
        pool = _LoopCandidatePool(budget, 0.97)
        early = _proposal(0, 0.4, tier=1)
        middle = _proposal(2, 0.7, tier=2)
        late = _proposal(4, 0.99, tier=4)
        for proposal in (early, middle, late):
            pool.add(proposal)
        assert [c.candidate_id for c in pool.retained()] == [
            p.candidate.candidate_id for p in ([late] if budget == 1 else [late, early])
        ]
        assert _LoopCandidatePool(budget, 0.97).retained() == []

    @pytest.mark.parametrize("budget", [1, 5, 8, 10, 13, 16])
    def test_duration_and_timeline_tiers_use_balanced_budget_ceilings(
        self, budget: int
    ) -> None:
        """Five duration scales and eight regions each receive a bounded equal share."""
        pool = _LoopCandidatePool(budget, 0.97)
        index = 0
        for tier in (1, 2, 4, 8, 16):
            for region in range(8):
                for quality in range(5):
                    pool.add(
                        _proposal(index * 2, quality / 10, tier=tier, region=region)
                    )
                    index += 1
        duration_ceiling = len(range(0, budget, 5))
        region_ceiling = len(range(0, budget, 8))
        assert {len(heap.best()) for heap in pool.durations.values()} == {
            duration_ceiling
        }
        assert {len(heap.best()) for heap in pool.regions.values()} == {region_ceiling}
        assert len(pool.global_heap.best()) == len(pool.retained()) == budget
        heaps = [pool.global_heap, *pool.durations.values(), *pool.regions.values()]
        heaps += [family.occurrences for family in pool.families]
        assert sum(len(heap.best()) for heap in heaps) <= 6 * budget + 13

    def test_search_describes_only_source_contained_intervals(self) -> None:
        """Reject out-of-source beat pairs instead of clamping them into edge regions."""
        evaluator = LoopEvaluator(min_loop_duration=2, max_loop_duration=2)
        with (
            patch.object(
                evaluator, "_get_beat_times", return_value=np.array([-2, 0, 2, 4, 6, 8])
            ),
            patch(f"{MOD}._LoopSearchFeatures") as features,
        ):
            features.return_value.describe.return_value = (np.array([1.0, 0.0]), 1.0)
            retained = evaluator.detect_candidates(np.zeros(400), 100, 120)
        assert {(c.start_sample, c.end_sample) for c in retained} == {
            (0, 200),
            (200, 400),
        }
        assert features.return_value.describe.call_count == 2

    @pytest.mark.parametrize(
        "beats",
        [
            [-6.0, -4.0, -2.0, 0.0],
            [4.0, 6.0, 8.0, 10.0],
            [float("nan")] * 4,
            [float("inf")] * 4,
        ],
    )
    def test_invalid_beat_intervals_never_allocate_features(
        self, beats: list[float]
    ) -> None:
        """Entirely invalid timelines return an empty inventory without running DSP."""
        evaluator = LoopEvaluator(min_loop_duration=2, max_loop_duration=2)
        with (
            patch.object(evaluator, "_get_beat_times", return_value=np.array(beats)),
            patch(f"{MOD}._LoopSearchFeatures") as features,
        ):
            features.return_value.describe.return_value = (np.array([1.0, 0.0]), 1.0)
            assert evaluator.detect_candidates(np.zeros(400), 100, 120) == []
        features.assert_not_called()

    def test_subsample_intervals_are_not_retained_as_empty_loops(self) -> None:
        """Positive time intervals still need at least one rounded source sample."""
        evaluator = LoopEvaluator(min_loop_duration=0.0005, max_loop_duration=0.0005)
        with (
            patch.object(
                evaluator,
                "_get_beat_times",
                return_value=np.array([0, 0.0005, 0.001, 0.0015, 0.002]),
            ),
            patch(f"{MOD}._LoopSearchFeatures") as features,
        ):
            features.return_value.describe.return_value = (np.array([1.0, 0.0]), 1.0)
            retained = evaluator.detect_candidates(np.zeros(2), 1000, 480000)
        assert retained == []
        assert features.return_value.describe.call_count == 0

        # Exact 1-sample intervals at 1 kHz are retained without dropping samples.
        evaluator_1s = LoopEvaluator(min_loop_duration=0.001, max_loop_duration=0.001)
        with (
            patch.object(
                evaluator_1s,
                "_get_beat_times",
                return_value=np.array([0.0, 0.0005, 0.001, 0.0015, 0.002]),
            ),
            patch(f"{MOD}._LoopSearchFeatures") as features_1s,
        ):
            features_1s.return_value.describe.return_value = (np.array([1.0, 0.0]), 1.0)
            retained_1s = evaluator_1s.detect_candidates(np.zeros(2), 1000, 240000)
        assert {(c.start_sample, c.end_sample) for c in retained_1s} == {(0, 1), (1, 2)}
        assert features_1s.return_value.describe.call_count == 3

    @pytest.mark.parametrize("sample_rate", [0, -1])
    def test_search_rejects_nonpositive_sample_rates_before_dsp(
        self, sample_rate: int
    ) -> None:
        """Invalid rate units fail explicitly before beat or feature extraction."""
        evaluator = LoopEvaluator()
        with patch.object(evaluator, "_get_beat_times") as beats:
            with pytest.raises(ValueError, match="^sr must be positive$"):
                evaluator.detect_candidates(np.zeros(16), sample_rate, 120)
        beats.assert_not_called()

    def test_search_accepts_the_smallest_positive_integer_sample_rate(self) -> None:
        """A one-hertz source remains valid for sample-index timeline partitioning."""
        evaluator = LoopEvaluator(min_loop_duration=2, max_loop_duration=2)
        with (
            patch.object(evaluator, "_get_beat_times", return_value=np.array([])),
            patch(f"{MOD}._LoopSearchFeatures") as features,
        ):
            features.return_value.describe.return_value = (np.array([1.0, 0.0]), 1.0)
            retained = evaluator.detect_candidates(np.zeros(2), 1, 120)
        assert [(c.start_sample, c.end_sample) for c in retained] == [(0, 2)]

    @pytest.mark.parametrize("sample_rate", [1024, 2**31])
    def test_source_sample_regions_have_no_artificial_time_floor(
        self, sample_rate: int
    ) -> None:
        """The same sample intervals occupy the same eight regions at any valid rate."""
        bar_duration = 2 / sample_rate
        evaluator = LoopEvaluator(
            min_loop_duration=bar_duration,
            max_loop_duration=bar_duration,
            max_raw_candidates=16,
        )
        pool = _LoopCandidatePool(16, 0.97)
        with (
            patch.object(
                evaluator, "_get_beat_times", return_value=np.arange(9) * bar_duration
            ),
            patch(f"{MOD}._LoopSearchFeatures") as features,
            patch(f"{MOD}._LoopCandidatePool", return_value=pool),
        ):
            features.return_value.describe.return_value = (np.array([1.0, 0.0]), 1.0)
            retained = evaluator.detect_candidates(
                np.zeros(16), sample_rate, 240 / bar_duration
            )
        assert len(retained) == 8
        assert set(pool.regions) == set(range(8))
        assert {
            (p.candidate.start_sample, p.region)
            for heap in pool.regions.values()
            for p in heap.best()
        } == {(i * 2, i) for i in range(8)}

    def test_source_timeline_is_partitioned_into_eight_equal_regions(self) -> None:
        """Source positions, rather than encounter order or loop length, choose regions."""
        evaluator = LoopEvaluator(
            min_loop_duration=2, max_loop_duration=2, max_raw_candidates=16
        )
        pool = _LoopCandidatePool(16, 0.97)
        with (
            patch.object(evaluator, "_get_beat_times", return_value=np.array([])),
            patch(f"{MOD}._LoopSearchFeatures") as features,
            patch(f"{MOD}._LoopCandidatePool", return_value=pool),
        ):
            features.return_value.describe.return_value = (np.array([1.0, 0.0]), 1.0)
            evaluator.detect_candidates(np.zeros(3200), 100, 120)
        assert set(pool.regions) == set(range(8))
        for region, heap in pool.regions.items():
            assert sorted(p.candidate.start_time for p in heap.best()) == [
                region * 4,
                region * 4 + 2,
            ]

    @pytest.mark.parametrize(
        "budget, expected",
        [
            (1, [(6, 6)]),
            (2, [(6, 6), (1, 1)]),
            (3, [(6, 6), (1, 1), (8, 8)]),
            (4, [(6, 6), (1, 1), (3, 3), (8, 8)]),
            (5, [(6, 6), (1, 1), (10, 10), (3, 3), (8, 8)]),
            (6, [(6, 6), (1, 1), (10, 10), (3, 3), (8, 8), (11, 11)]),
            (7, [(6, 6), (1, 1), (10, 10), (3, 3), (8, 8), (11, 11), (0, 6)]),
            (8, [(6, 6), (1, 1), (10, 10), (3, 3), (8, 8), (11, 11), (0, 6), (7, 1)]),
            (
                16,
                [
                    (6, 6),
                    (1, 1),
                    (10, 10),
                    (3, 3),
                    (8, 8),
                    (4, 10),
                    (11, 11),
                    (5, 11),
                    (0, 6),
                    (9, 3),
                    (7, 1),
                    (2, 8),
                ],
            ),
        ],
    )
    def test_retention_matches_pre_cleanup_inventory_and_anchors(
        self, budget: int, expected: list[tuple[int, int]]
    ) -> None:
        """Preserve recorded pre-refactor selection across mixed scales, regions, and motifs."""
        scores = [
            0.61,
            0.95,
            0.48,
            0.83,
            0.72,
            0.64,
            0.98,
            0.52,
            0.79,
            0.56,
            0.91,
            0.67,
        ]
        pool = _LoopCandidatePool(budget, 0.97)
        proposals = [
            _proposal(
                i * 2,
                score,
                duration=(1 + i % 2) * 2,
                descriptor=tuple(float(j == i % 3) for j in range(3)),
                tier=1 + i % 2,
                region=i % 4,
            )
            for i, score in enumerate(scores)
        ]
        for proposal in proposals:
            pool.add(proposal)
        retained = pool.retained()
        assert [(c.candidate_id, c.family_anchor_id) for c in retained] == [
            (
                proposals[i].candidate.candidate_id,
                proposals[anchor].candidate.candidate_id,
            )
            for i, anchor in expected
        ]
        assert all(c.family_id == f"family:{c.family_anchor_id}" for c in retained)
        assert all(c.family_similarity == 1.0 for c in retained)

    @pytest.mark.parametrize("budget", [16, 200])
    def test_sparse_inventory_work_depends_on_queue_depth_not_unused_budget(
        self, budget: int
    ) -> None:
        """Large scoring budgets must not cause scans beyond available queue entries."""

        class ObservedQueue(list[_LoopProposal]):
            """Observe queue occupancy checks without substituting retention logic."""

            length_checks: int = 0

            def __len__(self) -> int:
                """Count accesses to the queue's size during the real merge."""
                self.length_checks += 1
                return super().__len__()

        pool = _LoopCandidatePool(budget, 0.97)
        for i in range(3):
            pool.add(_proposal(i * 2))
        entries = ObservedQueue(pool.global_heap.best())
        with patch.object(pool.global_heap, "best", return_value=entries):
            retained = pool.retained()
        assert len(retained) == 3
        assert entries.length_checks <= 6

    @pytest.mark.parametrize("budget", [3, 5])
    def test_full_budget_stops_depth_traversal_after_coverage_seeding(
        self, budget: int
    ) -> None:
        """A full inventory exits immediately instead of scanning remaining merge depths."""
        pool = _LoopCandidatePool(budget, 0.97)
        proposals = [
            _proposal(i * 40, 0.5 + i / 100, duration=2 * tier, tier=tier)
            for i, tier in enumerate((1, 2, 4, 8, 16)[:budget])
        ]
        for proposal in proposals:
            pool.add(proposal)
        stops: list[int] = []
        visited: list[int] = []

        def observed_depths(stop: int) -> Iterator[int]:
            """Yield the real depth range while observing actual iteration work."""
            stops.append(stop)
            for depth in range(stop):
                visited.append(depth)
                yield depth

        with patch(f"{MOD}.range", observed_depths, create=True):
            retained = pool.retained()
        assert {c.candidate_id for c in retained} == {
            p.candidate.candidate_id for p in proposals
        }
        assert stops == [budget]
        assert len(visited) <= 1, "Traversal continued after coverage filled the budget"

    def test_final_family_labeling_allocates_no_occurrence_heaps(self) -> None:
        """Regroup retained anchors without allocating unused recurrence storage."""
        pool = _LoopCandidatePool(4, 0.97)
        for i in range(4):
            pool.add(_proposal(i * 2, tier=1 + i % 2))
        with patch(f"{MOD}._BoundedLoopHeap", wraps=_BoundedLoopHeap) as heaps:
            retained = pool.retained()
        assert len(retained) == 4
        assert len({c.family_id for c in retained}) == 2
        heaps.assert_not_called()

    def test_family_quality_wins_after_a_regional_seed_uses_budget(self) -> None:
        """Mandatory regional coverage must not make low-quality families crowd out better ones."""
        pool = _LoopCandidatePool(4, 0.97)
        proposals = [
            _proposal(
                i * 2,
                score,
                descriptor=tuple(float(i == j) for j in range(5)),
                region=int(i == 0),
            )
            for i, score in enumerate((0.1, 0.99, 0.9, 0.8, 0.7))
        ]
        for proposal in proposals:
            pool.add(proposal)
        assert [c.candidate_id for c in pool.retained()] == [
            proposals[i].candidate.candidate_id for i in (1, 2, 3, 0)
        ]

    def test_sparse_beat_grid_does_not_skip_adjacent_whole_bar_pairs(self) -> None:
        """Missing quarter-beat detections do not make the next detected beat ineligible."""
        evaluator = LoopEvaluator(min_loop_duration=2, max_loop_duration=2)
        with (
            patch.object(
                evaluator,
                "_get_beat_times",
                return_value=np.array([0.0, 2.0, 4.0, 6.0]),
            ),
            patch(f"{MOD}._LoopSearchFeatures") as features,
        ):
            features.return_value.describe.return_value = (np.array([1.0, 0.0]), 1.0)
            retained = evaluator.detect_candidates(np.zeros(600), 100, 120)
        assert {(c.start_time, c.end_time) for c in retained} == {
            (0, 2),
            (2, 4),
            (4, 6),
        }

    def test_offer_uses_shared_features_real_heaps_and_coarse_weights(self) -> None:
        """Only the expensive DSP boundary is substituted; retention runs for real."""
        audio = np.zeros(400)
        evaluator = LoopEvaluator(max_raw_candidates=5, recurrence_similarity=0.9)
        pool = _LoopCandidatePool(5, 0.9)
        with (
            patch.object(evaluator, "_get_beat_times", return_value=np.array([])),
            patch.object(evaluator, "_score_duration_quantization", return_value=0.8),
            patch(f"{MOD}._LoopSearchFeatures") as features,
            patch(f"{MOD}._LoopCandidatePool", return_value=pool) as pool_class,
        ):
            features.return_value.describe.return_value = (np.array([1.0, 0.0]), 0.2)
            retained = evaluator.detect_candidates(audio, 100, 120)
        features.assert_called_once_with(audio, 100)
        pool_class.assert_called_once_with(5, 0.9)
        assert features.return_value.describe.call_count == 3
        proposals = pool.global_heap.best()
        assert len(retained) == len(proposals) == 3
        assert all(p.coarse_score == pytest.approx(0.38) for p in proposals)
        assert {
            (p.candidate.start_time, p.duration_tier, p.region) for p in proposals
        } == {
            (0.0, 1, 0),
            (2.0, 1, 4),
            (0.0, 2, 0),
        }


class TestSearchFeatureMutationContracts:
    """Compare prefix-sum descriptors against direct slicing and averaging."""

    @pytest.mark.parametrize("reverse_frames", [False, True])
    @pytest.mark.parametrize(
        "start, end", [(0, 8192), (133, 4567), (10239, 10240), (10750, 10751)]
    )
    def test_descriptor_matches_direct_phase_means(
        self, start: int, end: int, reverse_frames: bool
    ) -> None:
        """The oracle averages original amplitudes, without using prefix sums."""
        amplitudes = np.arange(1, 337, dtype=np.float64).reshape(16, 21)
        if reverse_frames:
            amplitudes = amplitudes[:, ::-1]
        audio = np.zeros(max(10240, end))
        with patch(
            f"{MOD}.librosa.feature.melspectrogram", return_value=amplitudes**2
        ) as mel:
            features = _LoopSearchFeatures(audio, 8000)
        mel.assert_called_once_with(y=audio, sr=8000, n_mels=16)
        assert features.prefix.shape == (16, 22)
        np.testing.assert_array_equal(features.prefix[:, 0], np.zeros(16))
        candidate = LoopEvaluator._make_candidate(
            start / 8000, end / 8000, 8000, 120, 2
        )
        descriptor, score = features.describe(candidate)
        edges = (
            np.linspace(candidate.start_sample, candidate.end_sample, 17) // 512
        ).astype(int)
        means = np.column_stack(
            [
                amplitudes[:, min(left, 20) : max(right, min(left, 20) + 1)].mean(
                    axis=1
                )
                for left, right in zip(edges[:-1], edges[1:], strict=True)
            ]
        )
        expected = means.flatten()
        expected /= np.sqrt(sum(float(x) ** 2 for x in expected))
        np.testing.assert_allclose(descriptor, expected, rtol=1e-13, atol=1e-15)
        first, last = means[:, 0], means[:, -1]
        expected_score = sum(float(a * b) for a, b in zip(first, last, strict=True))
        expected_score /= np.sqrt(
            sum(float(a) ** 2 for a in first) * sum(float(b) ** 2 for b in last)
        )
        assert score == pytest.approx(expected_score, abs=1e-14)

    @pytest.mark.parametrize(
        "amplitude, nonzero", [(0.0, False), (1e-11, False), (1e-9, True), (1e-5, True)]
    )
    def test_negligible_energy_is_not_normalized_into_false_recurrence(
        self, amplitude: float, nonzero: bool
    ) -> None:
        """Near-silence has no descriptor evidence; audible constant energy is unit norm."""
        with patch(
            f"{MOD}.librosa.feature.melspectrogram",
            return_value=np.full((16, 21), amplitude**2),
        ):
            features = _LoopSearchFeatures(np.zeros(10240), 8000)
        candidate = LoopEvaluator._make_candidate(0, 1, 8000, 120, 2)
        descriptor, _ = features.describe(candidate)
        assert np.linalg.norm(descriptor) == pytest.approx(1.0 if nonzero else 0.0)
        assert descriptor.shape == (256,)

    def test_prefix_accumulates_float32_input_in_double_precision(self) -> None:
        """Long recordings must not lose low-order energy through float32 accumulation."""
        power = np.full((16, 4097), 0.1, dtype=np.float32)
        with patch(f"{MOD}.librosa.feature.melspectrogram", return_value=power):
            features = _LoopSearchFeatures(np.zeros(1), 8000)
        expected = float(np.sqrt(power[0, 0])) * 4097
        assert features.prefix.dtype == np.float64
        np.testing.assert_allclose(features.prefix[:, -1], expected, atol=1e-9, rtol=0)

    def test_exact_descriptor_noise_floor_is_neutral(self) -> None:
        """A single energy bin exactly at the noise floor is not normalized into a motif."""
        power = np.zeros((16, 17))
        power[0, 0] = 1e-16
        with patch(f"{MOD}.librosa.feature.melspectrogram", return_value=power):
            features = _LoopSearchFeatures(np.zeros(8192), 8000)
        descriptor, score = features.describe(
            LoopEvaluator._make_candidate(0, 1.024, 8000, 120, 2)
        )
        np.testing.assert_array_equal(descriptor, np.zeros(256))
        assert score == 0.0


class TestRelationshipMutationContracts:
    """Specify relationship semantics, deterministic tie handling, and JSON output."""

    @pytest.mark.parametrize(
        "parent, child, expected",
        [
            ((1, 4), (1, 3), True),
            ((0, 3), (1, 3), True),
            ((0, 2.99), (1, 3), False),
            ((1.01, 4.1), (1, 3), False),
            ((0, 2.9), (0, 2), False),
            ((0, 3), (0, 2), True),
            ((0, 3), (1, 1), False),
            ((0, 2), (0, 2), False),
            ((0, 1.5), (0, 0.75), True),
        ],
    )
    def test_containment_edges_and_scale_threshold(
        self, parent: tuple[float, float], child: tuple[float, float], expected: bool
    ) -> None:
        """Containment includes shared boundaries but excludes partial overlap and peers."""
        assert LoopEvaluator._contains(_cand(*parent), _cand(*child)) is expected

    def test_representative_and_parent_ties_are_deterministic(self) -> None:
        """Final score selects representatives; the nearest then earliest container wins."""
        evaluator = LoopEvaluator()
        first, late, best = _sc(2, 4, 0.8), _sc(8, 10, 0.9), _sc(4, 6, 0.9)
        for item in (first, late, best):
            item.candidate.family_id = "motif"
            item.candidate.family_anchor_id = first.candidate.candidate_id
        parents = [_sc(1, 7, 0.5), _sc(0, 6, 0.5), _sc(0, 12, 0.5)]
        families, edges = evaluator._relationships([late, *parents, best, first])
        assert len(families) == 1
        assert families[0] == LoopFamily(
            "motif",
            first.candidate.candidate_id,
            best.candidate.candidate_id,
            [s.candidate.candidate_id for s in (first, best, late)],
        )
        edge = next(
            e for e in edges if e.child_candidate_id == first.candidate.candidate_id
        )
        assert edge.parent_candidate_id == parents[1].candidate.candidate_id
        assert edge.offset_seconds == 2.0
        assert edge.duration_ratio == 3.0
        first.candidate.family_anchor_id = None
        assert (
            evaluator._relationships([first])[0][0].anchor_candidate_id
            == first.candidate.candidate_id
        )
        assert evaluator._relationships([]) == ([], [])

    def test_acoustic_anchor_and_fully_scored_representative_are_distinct(self) -> None:
        """A late coarse-search anchor must not be silently replaced by the first member."""
        early, late = _sc(0, 2, 0.99), _sc(8, 10, 0.9)
        for item in (early, late):
            item.candidate.family_id = "motif"
            item.candidate.family_anchor_id = late.candidate.candidate_id
        family = LoopEvaluator()._relationships([early, late])[0][0]
        assert family.anchor_candidate_id == late.candidate.candidate_id
        assert family.representative_candidate_id == early.candidate.candidate_id

    @pytest.mark.parametrize("inside", [True, False])
    def test_diversity_quality_window_includes_its_exact_boundary(
        self, inside: bool
    ) -> None:
        """The final representable score inside the diversity window is still eligible."""
        first, copy = _sc(0, 2, 0.95), _sc(4, 6, 0.94)
        first.candidate.family_id = copy.candidate.family_id = "same"
        boundary = copy.overall_score - 0.05
        score = boundary if inside else float(np.nextafter(boundary, -np.inf))
        other = _sc(8, 10, score)
        other.candidate.family_id = "other"
        selected = LoopEvaluator().select_best([first, copy, other], n=2)
        assert selected == [first, other if inside else copy]

    def test_metadata_exact_payload_for_child_parent_and_unknown_candidate(
        self,
    ) -> None:
        """Assert every persisted field using nonzero offsets and distinct scores."""
        evaluator = LoopEvaluator()
        child, copy, parent = _sc(2, 4, 0.9), _sc(8, 10, 0.8), _sc(1, 7, 0.7)
        for item, similarity in ((child, 1.0), (copy, 0.98)):
            item.candidate.family_id = "motif"
            item.candidate.family_anchor_id = child.candidate.candidate_id
            item.candidate.family_similarity = similarity
        families, edges = evaluator._relationships([copy, parent, child])
        result = LoopDetectionResult(
            "source.wav",
            SR,
            12,
            120,
            [copy, parent, child],
            [child],
            [],
            families,
            edges,
        )

        def summary(item: ScoredLoopCandidate) -> dict:
            """State the public occurrence schema independently of its resolver."""
            c = item.candidate
            return {
                "candidate_id": c.candidate_id,
                "family_id": c.family_id,
                "start_time": c.start_time,
                "end_time": c.end_time,
                "confidence": item.overall_score,
                "similarity_to_anchor": c.family_similarity,
            }

        expected = {
            "schema_version": 1,
            "scope": "retained_candidates",
            "interval_basis": "analysis_source",
            "audio_path": "source.wav",
            "sample_rate": SR,
            "candidate_id": child.candidate.candidate_id,
            "family_id": "motif",
            "family": dataclasses.asdict(families[0]),
            "occurrences": [summary(child), summary(copy)],
            "parent": {**summary(parent), "offset_seconds": 1.0, "duration_ratio": 3.0},
            "children": [],
        }
        assert result.relationship_metadata(child.candidate) == expected
        assert json.loads(json.dumps(expected)) == expected
        parent_metadata = result.relationship_metadata(parent.candidate)
        assert parent_metadata["parent"] is None
        assert parent_metadata["occurrences"] == []
        assert parent_metadata["children"] == [
            {
                **summary(child),
                "offset_seconds": 1.0,
                "duration_ratio": 3.0,
            }
        ]
        unknown = result.relationship_metadata(_cand(20, 22))
        assert unknown["family"] is None
        assert unknown["occurrences"] == unknown["children"] == []
        assert unknown["parent"] is None

    def test_nms_stops_work_when_no_candidate_remains_eligible(self) -> None:
        """Exhausted overlap suppression must not rescan the same rejected inventory."""
        evaluator = LoopEvaluator()
        scored = [_sc(i / 100, 2 + i / 100, 0.99 - i / 100) for i in range(10)]
        with patch.object(
            evaluator, "_overlap_ratio", wraps=evaluator._overlap_ratio
        ) as overlap:
            selected = evaluator.select_best(scored, n=10)
        assert selected == [scored[0]]
        assert overlap.call_count == 9

    def test_reselection_resets_ranks_and_keeps_return_value_sorted(self) -> None:
        """Choosing a family alternative does not leave stale ranks or priority ordering."""
        evaluator = LoopEvaluator()
        first, copy, alternative = _sc(0, 2, 0.99), _sc(4, 6, 0.98), _sc(8, 10, 0.94)
        first.candidate.family_id = copy.candidate.family_id = "same"
        alternative.candidate.family_id = "other"
        items = [copy, alternative, first]
        assert evaluator.select_best(items, n=3) == [first, copy, alternative]
        assert [s.rank for s in (first, copy, alternative)] == [1, 2, 3]
        assert evaluator.select_best(items, n=1) == [first]
        assert [s.rank for s in (first, copy, alternative)] == [1, 0, 0]
        assert evaluator.select_best(items, n=0) == []
        assert all(s.rank == 0 for s in items)


class TestSeamScoreMutationContracts:
    """Use analytical seam examples and explicit failure fallbacks, without changing DSP."""

    @pytest.mark.parametrize(
        "audio, window_ms, expected",
        [
            ([1.0, 2.0, 4.0, -1.0], 2.0, 143 / 7195),
            ([1.0, 2.0, 4.0, -1.0], 20.0, 55 / 2813),
            ([1e-10, 2e-10, 4e-10, -1e-10], 2.0, 2500 / 2573),
        ],
    )
    def test_value_and_slope_penalties_against_hand_calculated_examples(
        self, audio: list[float], window_ms: float, expected: float
    ) -> None:
        """Nonzero signed slopes distinguish subtraction, averaging, scaling, and squaring."""
        y = np.array([99.0, *audio, -99.0])
        actual = LoopEvaluator()._score_zero_crossings(
            y, 1, len(y) - 1, 1000, window_ms
        )
        assert actual == pytest.approx(expected, rel=1e-12)

    def test_two_samples_are_sufficient_for_value_and_slope_measurement(self) -> None:
        """The minimum supported constant loop has a perfectly continuous seam."""
        assert LoopEvaluator()._score_zero_crossings(np.ones(2), 0, 2, 1000) == 1.0

    def test_default_seam_window_has_an_observable_five_millisecond_extent(
        self,
    ) -> None:
        """Unequal interior energy distinguishes the default from a six-frame window."""
        y = np.array([1.0, 2.0, 4.0, -1.0, 3.0, 6.0, -2.0])
        assert LoopEvaluator()._score_zero_crossings(y, 0, 7, 1000) == pytest.approx(
            1940 / 144997
        )

    @pytest.mark.parametrize(
        "envelope, expected", [([1.0, 0, 0, 0], 1.0), ([0.0, 1, 0, 0], 0.2)]
    )
    def test_four_frames_and_one_edge_frame_are_sufficient_for_masking(
        self, envelope: list[float], expected: float
    ) -> None:
        """The shortest measurable envelope and rounded-zero edge width remain useful."""
        with patch(
            f"{MOD}.librosa.onset.onset_strength", return_value=np.array(envelope)
        ):
            assert LoopEvaluator()._score_boundary_masking(
                np.ones(64), 1000
            ) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "sample_rate, envelope, expected",
        [
            (12810, [0.2, 0.4, 1.0, 0.1, 0.2, 0.1], 0.92),
            (12800, [0.2, 0.4, 1.0, 0.1, 0.2, 0.1, 0.05], 0.48),
        ],
    )
    def test_masking_distinguishes_rounding_and_the_actual_trailing_edge(
        self, sample_rate: int, envelope: list[float], expected: float
    ) -> None:
        """A loud interior onset is not a truncated tail, even near a rounding boundary."""
        with patch(
            f"{MOD}.librosa.onset.onset_strength", return_value=np.array(envelope)
        ):
            assert LoopEvaluator()._score_boundary_masking(
                np.ones(64), sample_rate
            ) == pytest.approx(expected)

    @pytest.mark.parametrize("peak", [8.0, 1e-8, 2e-8])
    def test_masking_normalizes_energy_and_uses_exact_edge_windows(
        self, peak: float
    ) -> None:
        """An asymmetric envelope exposes truncation penalties and rounding at 2.5 frames."""
        y = np.ones(64)
        envelope = np.array([0.25, 0.375, 0.5, 0.625, 1.0, 0.875]) * peak
        with patch(
            f"{MOD}.librosa.onset.onset_strength", return_value=envelope
        ) as onset:
            actual = LoopEvaluator()._score_boundary_masking(y, 12800)
        onset.assert_called_once_with(y=y, sr=12800, hop_length=512)
        assert actual == pytest.approx(0.1)

    @pytest.mark.parametrize(
        "amplitude, expected", [(0.0, 0.3), (0.5e-10, 0.3), (1e-10, 1.0), (2e-10, 1.0)]
    )
    def test_rms_silence_floor_has_a_reachable_exact_boundary(
        self, amplitude: float, expected: float
    ) -> None:
        """Constant one-sample frames distinguish the inclusive noise-floor boundary."""
        assert LoopEvaluator()._score_rms_consistency(
            np.full(16, amplitude)
        ) == pytest.approx(expected)

    @pytest.mark.parametrize("error", [RuntimeError, ValueError])
    def test_masking_measurement_failures_are_neutral(
        self, error: type[Exception]
    ) -> None:
        """Unsupported or failed onset analysis must not reject the whole loop."""
        with patch(
            f"{MOD}.librosa.onset.onset_strength", side_effect=error("analysis failed")
        ):
            assert LoopEvaluator()._score_boundary_masking(np.ones(64), 8000) == 0.3


class TestConstants:
    def test_default_weights_exact(self):
        assert DEFAULT_WEIGHTS == {
            "beat_alignment": 0.12,
            "spectral_similarity": 0.08,
            "duration_quantization": 0.06,
            "zero_crossing_cleanliness": 0.05,
            "rms_energy_consistency": 0.08,
            "onset_regularity": 0.05,
            "spectral_stability": 0.08,
            "boundary_masking": 0.08,
            "repetition_support": 0.09,
            "periodic_recurrence": 0.09,
            "harmonic_similarity": 0.12,
            "musical_coherence": 0.10,
        }

    def test_heuristic_scores_defaults_zero(self):
        s = LoopHeuristicScores()
        for v in s.__dict__.values():
            assert v == 0.0

    def test_scored_candidate_defaults(self):
        sc = ScoredLoopCandidate(candidate=_cand(0, 1), scores=LoopHeuristicScores())
        assert sc.overall_score == 0.0
        assert sc.issues == []
        assert sc.rank == 0

    def test_result_defaults(self):
        r = LoopDetectionResult("x", 44100, 1.0, 120.0)
        assert r.all_candidates == []
        assert r.selected_candidates == []
        assert r.issues == []

    def test_init_defaults(self):
        ev = LoopEvaluator()
        assert ev.min_loop_duration == 0.5
        assert ev.max_loop_duration == 32.0
        assert ev.max_raw_candidates == 200

    def test_weights_update(self):
        ev = LoopEvaluator(weights={"beat_alignment": 0.99})
        assert ev.weights["beat_alignment"] == 0.99
        assert ev.weights["spectral_similarity"] == 0.08


class TestCosineSimilarity:
    def test_unit_norm_nonzero_dot(self):
        # norm_b == 1 must NOT take the zero-vector early return
        a = np.array([1.0, 0.0])
        assert _cosine_similarity(a, a.copy()) == pytest.approx(1.0)

    def test_negative_dot_clamps_to_zero(self):
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        assert _cosine_similarity(a, b) == 0.0


class TestDetectCandidates:
    def test_bar_duration_4_4(self):
        # 120 BPM → 2 s per bar; 4 beats → beat-grid path
        beats = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
        ev = LoopEvaluator()
        y = np.zeros(int(SR * 4))
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(y, SR, bpm=120.0)
        durs = {round(c.duration, 3) for c in cands}
        # 1-bar (2s) and 2-bar (4s) candidates must exist
        assert 2.0 in durs
        assert 4.0 in durs

    def test_exactly_4_beats_uses_grid(self):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.5, 1.0, 2.0])
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 4)), SR, 120.0)
        # grid path: only the (0→2.0) pair is 1 bar; the fallback grid would
        # also emit a 2.0→4.0 candidate, so the exact start set distinguishes
        starts = {c.start_time for c in cands}
        assert starts == {0.0}

    def test_3_beats_uses_fallback(self):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.5, 1.0])
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 6)), SR, 120.0)
        # fallback grid: starts at 0.0 stepping by bar_duration=2.0
        starts = sorted(c.start_time for c in cands if c.duration == 2.0)
        assert starts[:3] == [0.0, 2.0, 4.0]

    def test_fallback_first_candidate_starts_at_zero(self):
        ev = LoopEvaluator()
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 6)), SR, 120.0)
        assert min(c.start_time for c in cands) == 0.0

    def test_fallback_boundary_audio_exactly_target(self):
        # audio_duration == target_dur → `<=` includes it; `<` drops it
        ev = LoopEvaluator()
        y = np.zeros(int(SR * 2.0))  # exactly one bar @120bpm
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(y, SR, 120.0)
        assert any(round(c.duration, 3) == 2.0 for c in cands)

    def test_duration_bounds_skip_bar_counts(self):
        # min=2.5s → 1-bar (2s) skipped, 2-bar (4s) allowed; `or`→`and`
        # never skips, `continue`→`break` skips all later counts too
        ev = LoopEvaluator(min_loop_duration=2.5)
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 40)), SR, 120.0)
        durs = {round(c.duration, 3) for c in cands}
        assert 2.0 not in durs
        assert 4.0 in durs
        assert 8.0 in durs

    def test_max_duration_bound(self):
        ev = LoopEvaluator(max_loop_duration=3.0)
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 40)), SR, 120.0)
        durs = {round(c.duration, 3) for c in cands}
        assert 2.0 in durs
        assert 4.0 not in durs

    def test_exact_min_duration_included(self):
        # target_dur == min_loop_duration must be included (`<` not `<=`)
        ev = LoopEvaluator(min_loop_duration=2.0)
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 8)), SR, 120.0)
        assert any(round(c.duration, 3) == 2.0 for c in cands)

    def test_exact_max_duration_included(self):
        ev = LoopEvaluator(max_loop_duration=4.0)
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 20)), SR, 120.0)
        assert any(round(c.duration, 3) == 4.0 for c in cands)

    def test_bpm_zero_fallback_bar(self):
        ev = LoopEvaluator()
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 5)), SR, 0.0)
        # fallback bar_duration is 2.0
        assert any(round(c.duration, 3) == 2.0 for c in cands)

    def test_grid_tolerance_edge(self):
        # 120bpm bar=2s, tol=0.3. dur=1.7 (target-tol edge) accepted and
        # clamped to exact 2.0s by default; dur=1.6 rejected.
        beats = np.array([0.0, 0.5, 1.7, 2.2, 4.0])
        ev = LoopEvaluator()
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 6)), SR, 120.0)
        assert any(
            c.start_time == 0.0 and c.duration == pytest.approx(2.0) for c in cands
        )
        assert not any(
            c.start_time == 0.0 and c.duration == pytest.approx(1.7) for c in cands
        )

        # With clamp_to_bars=False, raw beat-pair dur=1.7 is kept and 1.6 rejected.
        ev_raw = LoopEvaluator(clamp_to_bars=False)
        with patch.object(ev_raw, "_get_beat_times", return_value=beats):
            raw_cands = ev_raw.detect_candidates(np.zeros(int(SR * 6)), SR, 120.0)
        durs = [round(c.duration, 3) for c in raw_cands]
        assert 1.7 in durs
        assert 1.6 not in durs

    def test_grid_stops_scanning_past_upper_tol(self):
        # break-on-exceed: j=4.0 for a 1-bar target must end the inner loop,
        # not continue scanning
        beats = np.array([0.0, 0.5, 1.0, 1.5, 10.0])
        ev = LoopEvaluator()
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 20)), SR, 120.0)
        # no 10s candidate for the 1-bar target
        assert not any(c.start_time == 0.0 and c.end_time == 10.0 for c in cands)

    def test_max_raw_candidates_boundary(self):
        ev = LoopEvaluator(max_raw_candidates=2)
        beats = np.arange(0.0, 5.0, 0.5)
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 10)), SR, 120.0)
        assert len(cands) <= 2

    def test_fallback_logs_message(self, caplog):
        ev = LoopEvaluator()
        import logging

        with (
            caplog.at_level(logging.INFO, logger=MOD),
            patch.object(ev, "_get_beat_times", return_value=np.array([])),
        ):
            ev.detect_candidates(np.zeros(int(SR * 6)), SR, 120.0)
        assert any(
            r.getMessage() == "Fewer than 4 beats detected; using fixed-interval grid"
            for r in caplog.records
        )


class TestScoreCandidate:
    def test_empty_audio_issue(self):
        ev = LoopEvaluator()
        y = np.zeros(100)
        c = _cand(0.0, 0.0001)  # 2 samples? force empty via direct candidate
        c.start_sample, c.end_sample = 5, 5  # empty slice
        out = ev.score_candidate(c, y, SR, np.array([]))
        assert out.issues == ["Empty loop audio"]
        assert out.overall_score == 0.0

    def test_one_sample_not_empty(self):
        ev = LoopEvaluator()
        y = np.zeros(100)
        c = _cand(0.0, 0.0001)
        c.start_sample, c.end_sample = 5, 6  # exactly 1 sample
        out = ev.score_candidate(c, y, SR, np.array([]))
        assert "Empty loop audio" not in out.issues


class TestSelectBest:
    def test_defaults_select_at_most_5(self):
        ev = LoopEvaluator()
        scored = [_sc(i * 4, i * 4 + 2, 0.8) for i in range(8)]
        selected = ev.select_best(scored)
        assert len(selected) == 5

    def test_min_score_boundary(self):
        ev = LoopEvaluator()
        scored = [_sc(0, 2, 0.3), _sc(4, 6, 0.29)]
        selected = ev.select_best(scored, min_score=0.3)
        assert len(selected) == 1
        assert selected[0].overall_score == 0.3

    def test_overlap_exactly_threshold_allowed(self):
        ev = LoopEvaluator()
        # overlap ratio exactly 0.5: `>` keeps, `>=` suppresses
        scored = [_sc(0, 4, 0.9), _sc(2, 6, 0.8)]
        selected = ev.select_best(scored, overlap_threshold=0.5)
        assert len(selected) == 2

    def test_overlap_above_threshold_suppresses_and_continues(self):
        ev = LoopEvaluator()
        # b overlaps a (suppressed), c is separate and must still be selected —
        # kills `continue`→`break`
        scored = [_sc(0, 4, 0.9), _sc(1, 5, 0.8), _sc(10, 12, 0.7)]
        selected = ev.select_best(scored, overlap_threshold=0.5)
        assert len(selected) == 2
        assert selected[1].overall_score == 0.7

    def test_partial_overlap_under_threshold_allowed(self):
        ev = LoopEvaluator()
        scored = [_sc(0, 4, 0.9), _sc(3, 7, 0.8)]  # 25% overlap
        selected = ev.select_best(scored, overlap_threshold=0.5)
        assert len(selected) == 2


class TestEvaluate:
    def test_loaded_integral_float_sample_rate_is_normalized(self) -> None:
        """Keep the public sample-rate field integral when the loader returns a float."""
        evaluator = LoopEvaluator()
        with (
            patch(f"{MOD}.librosa.load", return_value=(np.zeros(100), 8000.0)),
            patch.object(evaluator, "_detect_bpm", return_value=120.0),
            patch.object(evaluator, "detect_candidates", return_value=[]),
        ):
            result = evaluator.evaluate("source.wav")
        assert type(result.sample_rate) is int
        assert result.sample_rate == 8000
        assert result.duration == 0.0125

    def test_load_failure_fields(self):
        ev = LoopEvaluator()
        r = ev.evaluate("/nonexistent/x.wav")
        assert r.sample_rate == 0
        assert r.duration == 0.0
        assert r.detected_bpm == 0.0
        assert r.issues == [
            "Failed to load audio: [Errno 2] No such file or directory: '/nonexistent/x.wav'"
        ] or r.issues[0].startswith("Failed to load audio:")

    def test_load_failure_message_prefix(self):
        ev = LoopEvaluator()
        r = ev.evaluate("/nonexistent/x.wav")
        assert r.issues[0].startswith("Failed to load audio:")

    def test_bpm_failure_uses_120_fallback(self):
        ev = LoopEvaluator()
        y = np.zeros(int(SR * 4))
        with (
            patch(f"{MOD}.librosa.load", return_value=(y, SR)),
            patch.object(LoopEvaluator, "_detect_bpm", return_value=0.0),
            patch.object(LoopEvaluator, "_get_beat_times", return_value=np.array([])),
        ):
            r = ev.evaluate("x.wav")
        assert r.detected_bpm == 120.0
        assert "BPM detection failed; using 120 BPM fallback" in r.issues

    def test_no_candidates_issue(self):
        ev = LoopEvaluator()
        y = np.zeros(int(SR * 4))
        with (
            patch(f"{MOD}.librosa.load", return_value=(y, SR)),
            patch.object(LoopEvaluator, "detect_candidates", return_value=[]),
            patch.object(LoopEvaluator, "_detect_bpm", return_value=120.0),
        ):
            r = ev.evaluate("x.wav")
        assert "No loop candidates detected" in r.issues
        assert r.all_candidates == []


class TestBeatAlignment:
    def test_no_beats_neutral(self):
        ev = LoopEvaluator()
        assert ev._score_beat_alignment(_cand(0, 2), np.array([])) == 0.3

    def test_single_beat_period(self):
        # len(beat_times)==1 → beat_period 0.5 default
        ev = LoopEvaluator()
        beats = np.array([0.0])
        score = ev._score_beat_alignment(_cand(0.0, 0.0), beats)
        # start_dist=0 → 1.0; end_dist=0 → 1.0 → 1.0
        assert score == pytest.approx(1.0)

    def test_two_beats_uses_median(self):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.4])  # period 0.4
        score = ev._score_beat_alignment(_cand(0.0, 0.4), beats)
        assert score == pytest.approx(1.0)

    def test_distance_math(self):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.5])
        # start 0.1 off → 1 - 0.1/0.5 = 0.8; end on beat → 1.0 → 0.9
        score = ev._score_beat_alignment(_cand(0.1, 0.5), beats)
        assert score == pytest.approx(0.9)


class TestSpectralSimilarity:
    def test_window_samples_floor_512(self):
        ev = LoopEvaluator()
        y = np.random.RandomState(0).rand(3000) * 0.01
        captured = {}

        def fake_mfcc(y=None, sr=None, n_mfcc=None):
            captured.setdefault("lens", []).append(len(y))
            return np.zeros((13, 1))

        with patch(f"{MOD}.librosa.feature.mfcc", side_effect=fake_mfcc):
            ev._score_spectral_similarity(y, SR)
        assert captured["lens"] == [1102, 1102]  # 50ms @22050 > 512

    def test_short_audio_returns_zero(self):
        ev = LoopEvaluator()
        # window = 1102; len < 2*1102 → 0.0 (2203 < 2204)
        assert ev._score_spectral_similarity(np.zeros(2203), SR) == 0.0

    def test_exactly_two_windows_computes(self):
        ev = LoopEvaluator()
        y = np.random.RandomState(0).rand(2204) * 0.01
        with patch(
            f"{MOD}.librosa.feature.mfcc",
            return_value=np.ones((13, 1)),
        ) as m:
            score = ev._score_spectral_similarity(y, SR)
        assert m.call_count == 2
        assert score == pytest.approx(1.0)

    def test_mfcc_failure_returns_zero(self):
        ev = LoopEvaluator()
        y = np.zeros(2204)
        with patch(f"{MOD}.librosa.feature.mfcc", side_effect=ValueError("bad")):
            assert ev._score_spectral_similarity(y, SR) == 0.0

    def test_mfcc_call_params(self):
        ev = LoopEvaluator()
        y = np.zeros(2204)
        with patch(
            f"{MOD}.librosa.feature.mfcc",
            return_value=np.zeros((13, 1)),
        ) as m:
            ev._score_spectral_similarity(y, SR)
        for call in m.call_args_list:
            assert call.kwargs["n_mfcc"] == 13
            assert call.kwargs["sr"] == SR


class TestDurationQuantization:
    def test_exact_bars_score_one(self):
        ev = LoopEvaluator()
        assert ev._score_duration_quantization(
            _cand(0, 8.0, bpm=120.0)
        ) == pytest.approx(1.0)

    def test_zero_bpm_neutral(self):
        ev = LoopEvaluator()
        assert ev._score_duration_quantization(_cand(0, 2, bpm=0.0)) == 0.3

    def test_fractional_bars_value(self):
        # 3.5 bars @120: bars_float=3.5, best_dist=0.5 → 1 - 0.5/3.5
        ev = LoopEvaluator()
        score = ev._score_duration_quantization(_cand(0, 7.0, bpm=120.0))
        assert score == pytest.approx(1.0 - 0.5 / 3.5)

    def test_sub_bar_uses_max_bars_1(self):
        # 0.5 bars: best_dist=0.5 → 1 - 0.5/max(0.5,1)=0.5
        ev = LoopEvaluator()
        score = ev._score_duration_quantization(_cand(0, 1.0, bpm=120.0))
        assert score == pytest.approx(0.5)


class TestZeroCrossings:
    def test_window_and_slices(self):
        """Only the selected boundaries determine continuity."""
        ev = LoopEvaluator()
        y = np.ones(1000)
        assert ev._score_zero_crossings(y, 200, 800, SR) == 1.0
        y[:200] = -10
        y[800:] = 10
        assert ev._score_zero_crossings(y, 200, 800, SR) == 1.0

    @pytest.mark.parametrize("start,end", [(-1, 100), (0, 101), (50, 0)])
    def test_rejects_invalid_bounds(self, start: int, end: int):
        """Invalid intervals cannot establish continuity."""
        assert LoopEvaluator()._score_zero_crossings(np.ones(100), start, end, SR) == 0

    def test_constant_without_crossing_is_continuous(self):
        """A constant waveform has no join discontinuity."""
        ev = LoopEvaluator()
        y = np.ones(1000)
        assert ev._score_zero_crossings(y, 200, 800, SR) == 1.0

    def test_only_end_crossing_half(self):
        ev = LoopEvaluator()
        y = np.ones(1000)
        y[790:810] = -1.0  # crossing near end only
        score = ev._score_zero_crossings(y, 200, 800, SR)
        assert score < 0.1


class TestRmsConsistency:
    def test_short_returns_neutral(self):
        ev = LoopEvaluator()
        assert ev._score_rms_consistency(np.zeros(15)) == 0.3

    def test_exactly_n_frames_computes(self):
        ev = LoopEvaluator()
        # len == n_frames → computes (frame_len=1)
        y = np.ones(16) * 0.5
        assert ev._score_rms_consistency(y) == pytest.approx(1.0)

    def test_silence_neutral(self):
        ev = LoopEvaluator()
        assert ev._score_rms_consistency(np.zeros(1000)) == 0.3

    def test_cv_math(self):
        ev = LoopEvaluator()
        # 16 frames of 100 samples: half 1.0, half 0.0
        y = np.concatenate([np.ones(800), np.zeros(800)])
        rms = np.array([1.0] * 8 + [0.0] * 8)
        cv = np.std(rms) / np.mean(rms)
        assert ev._score_rms_consistency(y) == pytest.approx(_clamp(1.0 - cv))

    def test_frame_partition(self):
        # (i+1)*len → (i+2)*len overlap changes cv on varied signal
        ev = LoopEvaluator()
        rng = np.random.RandomState(1)
        y = rng.rand(1600)
        score = ev._score_rms_consistency(y)
        fl = 100
        rms = np.array(
            [np.sqrt(np.mean(y[i * fl : (i + 1) * fl] ** 2)) for i in range(16)]
        )
        assert score == pytest.approx(_clamp(1.0 - np.std(rms) / np.mean(rms)))


class TestOnsetRegularity:
    def test_backtrack_false(self):
        ev = LoopEvaluator()
        with patch(
            f"{MOD}.librosa.onset.onset_detect",
            return_value=np.array([0.1, 0.2]),
        ) as m:
            ev._score_onset_regularity(np.zeros(1000), SR)
        assert m.call_args.kwargs["backtrack"] is False
        assert m.call_args.kwargs["units"] == "time"

    def test_error_neutral(self):
        ev = LoopEvaluator()
        with patch(
            f"{MOD}.librosa.onset.onset_detect",
            side_effect=ValueError("bad"),
        ):
            assert ev._score_onset_regularity(np.zeros(100), SR) == 0.3

    def test_two_onsets_computed(self):
        ev = LoopEvaluator()
        with patch(
            f"{MOD}.librosa.onset.onset_detect",
            return_value=np.array([0.1, 0.3]),
        ):
            # iois=[0.2], mean=0.2, std=0 → cv=0 → 1.0
            assert ev._score_onset_regularity(np.zeros(100), SR) == 1.0

    def test_irregular_onsets_value(self):
        ev = LoopEvaluator()
        onsets = np.array([0.0, 0.1, 0.4])
        iois = np.diff(onsets)
        cv = np.std(iois) / np.mean(iois)
        with patch(f"{MOD}.librosa.onset.onset_detect", return_value=onsets):
            assert ev._score_onset_regularity(np.zeros(100), SR) == pytest.approx(
                _clamp(1.0 - cv)
            )


class TestSpectralStability:
    def test_n_mels_64(self):
        ev = LoopEvaluator()
        with patch(
            f"{MOD}.librosa.feature.melspectrogram",
            return_value=np.ones((64, 4)),
        ) as m:
            ev._score_spectral_stability(np.zeros(100), SR)
        assert m.call_args.kwargs["n_mels"] == 64

    def test_error_neutral(self):
        ev = LoopEvaluator()
        with patch(
            f"{MOD}.librosa.feature.melspectrogram",
            side_effect=ValueError("bad"),
        ):
            assert ev._score_spectral_stability(np.zeros(100), SR) == 0.3

    def test_single_frame_neutral(self):
        ev = LoopEvaluator()
        with patch(
            f"{MOD}.librosa.feature.melspectrogram",
            return_value=np.ones((64, 1)),
        ):
            assert ev._score_spectral_stability(np.zeros(100), SR) == 0.3

    def test_two_frames_computed(self):
        ev = LoopEvaluator()
        S = np.ones((64, 2)) * 0.5
        # flux=0 → normalised_flux=0 → score 1.0
        with patch(f"{MOD}.librosa.feature.melspectrogram", return_value=S):
            assert ev._score_spectral_stability(np.zeros(100), SR) == 1.0

    def test_flux_math(self):
        ev = LoopEvaluator()
        S = np.tile(np.array([[0.5], [1.0]]), (1, 4))
        S[:, 1::2] = 0.5  # alternate columns: 1.0-ish then 0.5
        flux = np.mean(np.abs(np.diff(S, axis=1)))
        mean_e = np.mean(S) + 1e-10
        expected = _clamp(1.0 - flux / mean_e)
        with patch(f"{MOD}.librosa.feature.melspectrogram", return_value=S):
            assert ev._score_spectral_stability(np.zeros(100), SR) == pytest.approx(
                expected
            )


class TestDetectBpm:
    @pytest.mark.parametrize(
        "reported,expected",
        [
            (120.0, 120.0),
            (40.0, 40.0),
            (39.9, 79.8),
            (200.0, 200.0),
            (200.1, 100.05),
        ],
    )
    def test_boundaries(self, reported, expected):
        with patch(
            f"{MOD}.librosa.beat.beat_track",
            return_value=(np.array([reported]), None),
        ):
            assert LoopEvaluator._detect_bpm(np.zeros(100), SR) == pytest.approx(
                expected
            )

    def test_error_zero(self):
        with patch(f"{MOD}.librosa.beat.beat_track", side_effect=ValueError("x")):
            assert LoopEvaluator._detect_bpm(np.zeros(100), SR) == 0.0


class TestGetBeatTimes:
    def test_returns_seconds(self):
        with (
            patch(
                f"{MOD}.librosa.beat.beat_track",
                return_value=(120.0, np.array([1, 2])),
            ),
            patch(
                f"{MOD}.librosa.frames_to_time",
                return_value=np.array([0.05, 0.1]),
            ) as f2t,
        ):
            out = LoopEvaluator()._get_beat_times(np.zeros(100), SR)
        f2t.assert_called_once()
        assert list(out) == [0.05, 0.1]

    def test_error_returns_empty(self):
        with patch(f"{MOD}.librosa.beat.beat_track", side_effect=RuntimeError("x")):
            assert len(LoopEvaluator()._get_beat_times(np.zeros(10), SR)) == 0


class TestMakeCandidate:
    def test_fields(self):
        c = LoopEvaluator._make_candidate(1.0, 3.0, 44100, 120.0, 2.0)
        assert c.start_sample == 44100
        assert c.end_sample == 3 * 44100
        assert c.duration == pytest.approx(2.0)
        assert c.duration_bars == pytest.approx(1.0)
        assert c.bpm == 120.0

    def test_zero_bar_duration(self):
        c = LoopEvaluator._make_candidate(0.0, 2.0, 44100, 0.0, 0.0)
        assert c.duration_bars == 0.0


class TestOverlapRatio:
    def test_partial(self):
        a, b = _sc(0, 4, 0.9), _sc(2, 6, 0.8)
        assert LoopEvaluator._overlap_ratio(a, b) == pytest.approx(0.5)

    def test_zero_duration_candidate(self):
        a = ScoredLoopCandidate(
            candidate=LoopCandidate(0, 0, 0.0, 0.0, 0.0, 0.0, 120.0),
            scores=LoopHeuristicScores(),
        )
        assert LoopEvaluator._overlap_ratio(a, _sc(0, 2, 0.5)) == 0.0


class TestSurvivorKillsRound2:
    """Targeted kills for the 46-mutant survivor set."""

    # --- 689: `bpm > 0` → `> 1` in detect_candidates -----------------------
    def test_sub_one_bpm_uses_real_bar_duration(self):
        # bpm=0.5 → bar_duration=480s → every target exceeds max → no cands;
        # mutant `>1` falls back to 2.0 and generates candidates
        ev = LoopEvaluator()
        with patch.object(ev, "_get_beat_times", return_value=np.array([])):
            cands = ev.detect_candidates(np.zeros(int(SR * 5)), SR, 0.5)
        assert cands == []

    # --- 699/700: bar_counts 8→9, 16→17 ------------------------------------
    def test_eight_and_sixteen_bar_candidates_exist(self):
        ev = LoopEvaluator(max_raw_candidates=10000)
        beats = np.arange(0.0, 35.0, 0.5)
        y = np.zeros(int(SR * 34))
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(y, SR, 120.0)
        durs = {round(c.duration, 3) for c in cands}
        assert 16.0 in durs  # 8 bars @120bpm
        assert 32.0 in durs  # 16 bars @120bpm

    # --- 706-709: grid-path duration bounds --------------------------------
    def test_grid_min_bound_skips_only_under(self):
        # min=2.5: 1-bar (2s) skipped, 2-bar (4s) kept. `or`→`and` never
        # skips; `continue`→`break` drops everything after the skip.
        ev = LoopEvaluator(min_loop_duration=2.5)
        beats = np.arange(0.0, 6.0, 0.5)
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 8)), SR, 120.0)
        durs = {round(c.duration, 3) for c in cands}
        assert 2.0 not in durs
        assert 4.0 in durs

    def test_grid_exact_min_included(self):
        ev = LoopEvaluator(min_loop_duration=2.0)
        beats = np.arange(0.0, 4.0, 0.5)
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 6)), SR, 120.0)
        assert any(round(c.duration, 3) == 2.0 for c in cands)

    def test_grid_exact_max_included(self):
        ev = LoopEvaluator(max_loop_duration=4.0)
        beats = np.arange(0.0, 6.0, 0.5)
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 8)), SR, 120.0)
        assert any(round(c.duration, 3) == 4.0 for c in cands)

    # --- 713/714/715: inner-range and dur arithmetic ------------------------
    def test_grid_pair_arithmetic(self):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.5, 1.0, 2.0])
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 4)), SR, 120.0)
        pairs = {(c.start_time, c.end_time) for c in cands}
        assert pairs == {(0.0, 2.0)}  # only exact-1-bar pair within tol
        for c in cands:
            assert c.duration == pytest.approx(2.0)

    # --- 717/720: dur-vs-tol edges ------------------------------------------
    def test_upper_tol_edge_included(self):
        # dur = target + tol exactly (2.3) → accepted under `>` (dropped `>=`)
        # and clamped to exact 2.0s by default.
        beats = np.array([0.0, 0.5, 1.0, 1.5, 2.3])
        ev = LoopEvaluator()
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 4)), SR, 120.0)
        assert any(
            c.start_time == 0.0 and c.end_time == pytest.approx(2.0) for c in cands
        )
        # With clamp_to_bars=False, exact 2.3s upper-tol pair is preserved.
        ev_raw = LoopEvaluator(clamp_to_bars=False)
        with patch.object(ev_raw, "_get_beat_times", return_value=beats):
            raw_cands = ev_raw.detect_candidates(np.zeros(int(SR * 4)), SR, 120.0)
        assert any(
            c.start_time == 0.0 and c.end_time == pytest.approx(2.3) for c in raw_cands
        )

    # --- 725: `n_bars * bar_duration` → `/` ----------------------------------
    def test_grid_targets_are_bar_multiples(self):
        ev = LoopEvaluator()
        beats = np.arange(0.0, 10.0, 0.25)
        with patch.object(ev, "_get_beat_times", return_value=beats):
            cands = ev.detect_candidates(np.zeros(int(SR * 12)), SR, 120.0)
        for c in cands:
            # every candidate must be a 1/2/4/8/16-bar duration ±tol
            assert any(
                abs(c.duration - n * 2.0) <= 0.31 for n in (1, 2, 4, 8, 16)
            ), c.duration
        # mutant `/` yields target 0.5 for n_bars=1 → 0.5s candidates appear
        assert not any(abs(c.duration - 0.5) < 0.2 for c in cands)

    # --- 761/776: overlap_threshold default ---------------------------------
    def test_select_best_default_overlap_threshold(self):
        ev = LoopEvaluator()
        # 75% overlap: suppressed under default 0.5, kept under mutant 1.5
        scored = [_sc(0, 4, 0.9), _sc(1, 5, 0.8)]
        assert len(ev.select_best(scored)) == 1

    def test_evaluate_forwards_default_overlap_threshold(self):
        ev = LoopEvaluator()
        y = np.zeros(int(SR * 4))
        fake_scored = [_sc(0, 2, 0.9)]
        with (
            patch(f"{MOD}.librosa.load", return_value=(y, SR)),
            patch.object(LoopEvaluator, "_detect_bpm", return_value=120.0),
            patch.object(
                LoopEvaluator, "detect_candidates", return_value=[_cand(0, 2)]
            ),
            patch.object(LoopEvaluator, "score_candidates", return_value=fake_scored),
            patch.object(LoopEvaluator, "select_best", return_value=fake_scored) as sb,
        ):
            ev.evaluate("x.wav")
        assert sb.call_args.kwargs["overlap_threshold"] == 0.5
        assert sb.call_args.kwargs["n"] == 5
        assert sb.call_args.kwargs["min_score"] == 0.3

    # --- 790: `bpm <= 0` → `<= 1` in evaluate --------------------------------
    def test_evaluate_low_positive_bpm_kept(self):
        ev = LoopEvaluator()
        y = np.zeros(int(SR * 4))
        with (
            patch(f"{MOD}.librosa.load", return_value=(y, SR)),
            patch.object(LoopEvaluator, "_detect_bpm", return_value=0.5),
            patch.object(LoopEvaluator, "detect_candidates", return_value=[]),
        ):
            r = ev.evaluate("x.wav")
        assert r.detected_bpm == 0.5
        assert "BPM detection failed; using 120 BPM fallback" not in r.issues

    # --- 802-804: beat_period guard and fallback ----------------------------
    def test_two_beat_median_not_fallback(self):
        # len==2: median diff 0.4 used; `>2` mutant falls back to 0.5
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.4])
        score = ev._score_beat_alignment(_cand(0.1, 0.4), beats)
        # real: start 1-0.1/0.4=0.75, end 1.0 → 0.875
        assert score == pytest.approx(0.875)

    def test_single_beat_fallback_period_value(self):
        # len==1 → period 0.5; `>=1` yields median([])=nan; `1.5` shifts score
        ev = LoopEvaluator()
        beats = np.array([0.0])
        score = ev._score_beat_alignment(_cand(0.1, 0.0), beats)
        # start: 1-0.1/0.5=0.8; end 1.0 → 0.9
        assert score == pytest.approx(0.9)

    # --- 806: `beat_times - start` → `+` -------------------------------------
    def test_beat_alignment_nonzero_start(self):
        ev = LoopEvaluator()
        beats = np.array([1.0, 1.5])
        # start on beat → dist 0; `+` gives min|beats+1.0|=2.0
        score = ev._score_beat_alignment(_cand(1.0, 1.5), beats)
        assert score == pytest.approx(1.0)

    # --- 814-816: end_score arithmetic ----------------------------------------
    def test_end_score_partial_distance(self):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.5])
        # end 0.1 off the 0.5 beat → end_dist 0.1, period 0.5 → 0.8
        score = ev._score_beat_alignment(_cand(0.0, 0.6), beats)
        # start 1.0; end 0.8 → 0.9. Mutants: 2-0.2→1.0, 1+0.2→1.0, 1-0.05→0.975
        assert score == pytest.approx(0.9)

    # --- 825: window floor 512 ------------------------------------------------
    def test_window_floor_512_at_low_sr(self):
        # sr=8000: int(0.05*8000)=400 → floor 512; mutant 513 needs len≥1026
        ev = LoopEvaluator()
        y = np.random.RandomState(0).rand(1024) * 0.01
        with patch(
            f"{MOD}.librosa.feature.mfcc",
            return_value=np.ones((13, 1)),
        ) as m:
            score = ev._score_spectral_similarity(y, 8000)
        assert m.call_count == 2
        assert all(c.kwargs["y"].shape == (512,) for c in m.call_args_list)
        assert score == pytest.approx(1.0)

    # --- 842: `candidate.bpm <= 0` → `<= 1` ------------------------------------
    def test_duration_quantization_low_positive_bpm(self):
        ev = LoopEvaluator()
        # bpm=0.5: bar=480s, duration 1s → bars_float≈0.002 → score≈0.998
        score = ev._score_duration_quantization(_cand(0, 1.0, bpm=0.5))
        assert score != 0.3

    # --- 857/859/860: n_bars list in duration_quantization --------------------
    @pytest.mark.parametrize(
        "bars,seconds",
        [(2, 4.0), (8, 16.0), (16, 32.0)],
    )
    def test_exact_bar_counts_score_one(self, bars, seconds):
        ev = LoopEvaluator()
        assert ev._score_duration_quantization(
            _cand(0, seconds, bpm=120.0)
        ) == pytest.approx(1.0)

    # --- 870/872: zero-crossing window arithmetic ------------------------------
    def test_window_exact_boundary_arithmetic(self):
        # sr=400: int(0.005*400)=2 (mutant /1001 → int(1.998)=1)
        ev = LoopEvaluator()
        y = np.ones(100)
        assert ev._score_zero_crossings(y, 50, 90, 400) == 1.0
        y[50] = -1
        assert ev._score_zero_crossings(y, 50, 90, 400) < 0.1

    def test_window_floor_one(self):
        # sr=200: int(1.0)=1 → window 1; mutant max(...,2) → window 2
        ev = LoopEvaluator()
        y = np.ones(100)
        assert ev._score_zero_crossings(y, 50, 90, 200) == 1.0
        assert ev._score_zero_crossings(y, 50, 90, 200, window_ms=0) == 1.0

    # --- 888: `score += 0.5` → `score =` ---------------------------------------
    def test_both_crossings_sum_to_one(self):
        ev = LoopEvaluator()
        y = np.ones(1000)
        y[190:210] = -1.0  # crossing near start
        y[790:810] = -1.0  # crossing near end
        assert ev._score_zero_crossings(y, 200, 800, SR) == pytest.approx(1.0)

    # --- 891: `e_lo = max(0, …)` → `max(1, …)` ----------------------------------
    def test_end_lo_clamps_to_zero(self):
        ev = LoopEvaluator()
        y = np.ones(100)
        assert ev._score_zero_crossings(y, 50, 0, SR) == 0.0
        assert ev._score_zero_crossings(y, 0, 100, SR) == 1.0

    # --- 921/922: mean_rms boundary -------------------------------------------
    def test_mean_rms_exactly_threshold_computes(self):
        # mean_rms ≈ 1e-10 boundary band: computing (not 0.3) pins `<`
        ev = LoopEvaluator()
        y = np.ones(1600) * 1.1e-10
        assert ev._score_rms_consistency(y) == pytest.approx(1.0)

    def test_mean_rms_above_threshold_computes(self):
        # mean_rms = 1.5e-10 ∈ [1e-10, 2e-10): real computes; `<2e-10` → 0.3
        ev = LoopEvaluator()
        y = np.ones(1600) * 1.5e-10
        assert ev._score_rms_consistency(y) == pytest.approx(1.0)

    # --- 937/938/939: mean_ioi boundary + return ------------------------------
    def test_mean_ioi_exactly_threshold_computes(self):
        ev = LoopEvaluator()
        onsets = np.array([0.0, 1e-10])
        with patch(f"{MOD}.librosa.onset.onset_detect", return_value=onsets):
            # mean_ioi=1e-10: real computes cv=0 → 1.0; `<=` → 0.3
            assert ev._score_onset_regularity(np.zeros(100), SR) == 1.0

    def test_mean_ioi_below_threshold_returns_neutral(self):
        ev = LoopEvaluator()
        onsets = np.array([0.0, 5e-11])
        with patch(f"{MOD}.librosa.onset.onset_detect", return_value=onsets):
            assert ev._score_onset_regularity(np.zeros(100), SR) == 0.3

    def test_mean_ioi_in_boundary_band(self):
        ev = LoopEvaluator()
        onsets = np.array([0.0, 1.5e-10])
        with patch(f"{MOD}.librosa.onset.onset_detect", return_value=onsets):
            # mean_ioi=1.5e-10 ≥1e-10 → computes; `<2e-10` mutant → 0.3
            assert ev._score_onset_regularity(np.zeros(100), SR) == 1.0

    # --- 942/943: `1.0 - cv` in onset_regularity -------------------------------
    def test_onset_cv_arithmetic(self):
        ev = LoopEvaluator()
        onsets = np.array([0.0, 1.0, 3.0])  # iois [1,2], cv = 0.5/1.5
        cv = np.std([1.0, 2.0]) / np.mean([1.0, 2.0])
        with patch(f"{MOD}.librosa.onset.onset_detect", return_value=onsets):
            assert ev._score_onset_regularity(np.zeros(100), SR) == pytest.approx(
                _clamp(1.0 - cv)
            )

    # --- 953/954: `+ 1e-10` epsilon sign/magnitude ------------------------------
    def test_spectral_stability_epsilon_sign(self):
        # Near-zero energy with nonzero flux: `-1e-10` makes the denominator
        # negative → ratio flips sign → clamped score differs
        ev = LoopEvaluator()
        S = np.array([[1e-10, 0.0], [1e-10, 0.0]])
        with patch(f"{MOD}.librosa.feature.melspectrogram", return_value=S):
            score = ev._score_spectral_stability(np.zeros(100), SR)
        # mean=5e-11 → mean_energy=1.5e-10; flux=5e-11 → ratio≈0.333
        flux = np.mean(np.abs(np.diff(S, axis=1)))
        expected = _clamp(1.0 - flux / (np.mean(S) + 1e-10))
        assert score == pytest.approx(expected)

    # --- 984: `bar_duration > 0` → `> 1` in _make_candidate --------------------
    def test_make_candidate_sub_one_bar_duration(self):
        c = LoopEvaluator._make_candidate(0.0, 0.8, SR, 300.0, 0.8)
        assert c.duration_bars == pytest.approx(1.0)

    # --- 995: `shorter <= 0` → `<= 1` -------------------------------------------
    def test_overlap_ratio_short_durations(self):
        # shorter=0.5 ∈ (0,1]: real computes ratio; `<=1` returns 0.0
        a, b = _sc(0, 0.5, 0.9), _sc(0, 0.5, 0.8)
        assert LoopEvaluator._overlap_ratio(a, b) == pytest.approx(1.0)


class TestSurvivorKillsRound3:
    def test_clamp_hi_default_is_one(self):
        assert _clamp(1.5) == 1.0
        assert _clamp(-0.5) == 0.0

    def test_cosine_zero_norm_a_returns_zero(self):
        a = np.zeros(4)
        b = np.array([1.0, 2.0, 3.0, 4.0])
        assert _cosine_similarity(a, b) == 0.0

    def test_cosine_zero_norm_b_returns_zero(self):
        a = np.array([1.0, 2.0])
        b = np.zeros(2)
        assert _cosine_similarity(a, b) == 0.0

    def test_cosine_non_unit_vectors(self):
        a2 = np.array([1.0, 1.0])
        b2 = np.array([2.0, 0.0])
        # dot=2, |a|=√2, |b|=2 → 2/(2√2)=0.7071
        assert _cosine_similarity(a2, b2) == pytest.approx(2 / (2 * 2**0.5))
        # norm_a/norm_b mutant: 2/(√2/2)=2.828→clamp 1.0 — use orthogonal-ish pair
        a3 = np.array([3.0, 0.0])
        b3 = np.array([1.0, 4.0])
        # dot=3, |a|=3, |b|=√17 → 3/(3√17)=0.2425
        assert _cosine_similarity(a3, b3) == pytest.approx(3 / (3 * 17**0.5))

    def test_detect_pairs_start_at_i_plus_1(self, mocker):
        ev = LoopEvaluator()
        # 8 beats 0.5s apart (120bpm): 1-bar=2s pairs are 4 beats apart
        beats = np.arange(16) * 0.5
        mocker.patch.object(ev, "_get_beat_times", return_value=beats)
        cands = ev.detect_candidates(np.zeros(int(beats[-1] * SR) + 1), SR, 120.0)
        # i+2 mutant drops all j=i+1 pairs; assert adjacent-beat durations exist
        durs = {round(c.duration, 3) for c in cands}
        assert 2.0 in durs  # 4-beat gap = 1 bar at 120bpm
        # no candidate should have j < i (i-1 mutant gives negative/zero dur)
        assert all(c.duration > 0 for c in cands)

    def test_detect_exact_lower_tol_boundary(self, mocker):
        ev = LoopEvaluator()
        beats = np.array([0.0, 0.5, 1.0, 1.5, 1.7, 2.0, 2.5, 3.0])
        # 120bpm → bar 2s; tol=0.3 → lower bound 1.7; pair (0.0,1.7) dur==1.7
        # is accepted and clamped to exact 2.0s by default.
        mocker.patch.object(ev, "_get_beat_times", return_value=beats)
        cands = ev.detect_candidates(np.zeros(int(beats[-1] * SR) + 1), SR, 120.0)
        assert any(c.start_time == 0.0 and c.end_time == 2.0 for c in cands)
        # With clamp_to_bars=False, exact 1.7s lower-tol pair is preserved.
        ev_raw = LoopEvaluator(clamp_to_bars=False)
        mocker.patch.object(ev_raw, "_get_beat_times", return_value=beats)
        raw_cands = ev_raw.detect_candidates(
            np.zeros(int(beats[-1] * SR) + 1), SR, 120.0
        )
        assert any(c.start_time == 0.0 and c.end_time == 1.7 for c in raw_cands)

    def test_detect_target_dur_is_bar_multiple(self, mocker):
        ev = LoopEvaluator()
        beats = np.arange(20) * 0.5
        mocker.patch.object(ev, "_get_beat_times", return_value=beats)
        cands = ev.detect_candidates(np.zeros(int(beats[-1] * SR) + 1), SR, 120.0)
        # 1-bar target is 2.0s; `n_bars / bar_duration` mutant = 0.5s pairs
        pairs = {(c.start_time, c.end_time) for c in cands}
        assert (0.0, 2.0) in pairs
        durs = {c.duration for c in cands}
        assert 0.5 not in durs and 1.0 not in durs  # `/` mutant targets

    def test_max_raw_candidates_boundary(self, mocker):
        ev = LoopEvaluator(max_raw_candidates=2)
        beats = np.arange(40) * 0.5
        mocker.patch.object(ev, "_get_beat_times", return_value=beats)
        cands = ev.detect_candidates(np.zeros(int(beats[-1] * SR) + 1), SR, 120.0)
        assert len(cands) == 2  # `>=` stops at exactly 2; `>` lets a third in

    def test_max_raw_candidates_boundary_fallback_grid(self, mocker):
        ev = LoopEvaluator(max_raw_candidates=2)
        mocker.patch.object(ev, "_get_beat_times", return_value=np.array([0.0, 0.5]))
        # <4 beats → fixed-grid path; 10s audio fits >2 two-second candidates
        cands = ev.detect_candidates(np.zeros(10 * SR), SR, 120.0)
        assert len(cands) == 2

    def test_fallback_grid_targets_are_bar_multiples(self, mocker):
        ev = LoopEvaluator()
        mocker.patch.object(ev, "_get_beat_times", return_value=np.array([0.0, 0.5]))
        cands = ev.detect_candidates(np.zeros(10 * SR), SR, 120.0)
        # 120bpm → bar 2s; targets 2/4/8 (16 exceeds 10s audio)
        # `n_bars / bar_duration` mutant → 0.5/1/2/4/8 targets
        assert {c.duration for c in cands} == {2.0, 4.0, 8.0}

    def test_select_best_ranks_one_based(self):
        ev = LoopEvaluator()

        def mk(score, start):
            return ScoredLoopCandidate(
                candidate=LoopCandidate(
                    start_sample=0,
                    end_sample=1,
                    start_time=start,
                    end_time=start + 1,
                    duration=1.0,
                    duration_bars=1.0,
                    bpm=120.0,
                ),
                scores=LoopHeuristicScores(),
                overall_score=score,
            )

        # non-overlapping candidates so NMS keeps all three
        sel = ev.select_best([mk(0.9, 0), mk(0.8, 10), mk(0.7, 20)], n=3)
        assert [s.rank for s in sel] == [1, 2, 3]

    def test_evaluate_loads_mono(self, mocker):
        ev = LoopEvaluator()
        load = mocker.patch(
            "src.core.loop_evaluator.librosa.load",
            return_value=(np.zeros(100), 22050),
        )
        ev.evaluate("x.wav")
        load.assert_called_once_with("x.wav", sr=None, mono=True)

    def test_evaluate_duration_is_seconds(self, mocker):
        ev = LoopEvaluator()
        mocker.patch(
            "src.core.loop_evaluator.librosa.load",
            return_value=(np.zeros(44100), 22050),
        )
        r = ev.evaluate("x.wav")
        assert r.duration == pytest.approx(2.0)

    def test_onset_regularity_neutral_below_two_onsets(self, mocker):
        ev = LoopEvaluator()
        mocker.patch(
            "src.core.loop_evaluator.librosa.onset.onset_detect",
            return_value=np.array([0.5]),
        )
        assert ev._score_onset_regularity(np.zeros(44100), SR) == pytest.approx(0.3)

    def test_detect_bpm_callable_on_class(self, mocker):
        # @staticmethod removal → instance becomes `y` and crashes differently
        mocker.patch(
            "src.core.loop_evaluator.librosa.beat.beat_track",
            return_value=(np.array([120.0]), np.array([1])),
        )
        assert LoopEvaluator._detect_bpm(np.zeros(100), 22050) == 120.0
