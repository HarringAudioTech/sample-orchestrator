"""Unit tests for LoopWeave-style harmonic similarity and musical heuristics."""

import numpy as np
import pytest

from src.core.loop_evaluator import LoopEvaluator
from src.core.musical_heuristics import (
    DEFAULT_MUSICAL_HEURISTICS,
    HarmonicProfile,
    MusicalRule,
    MusicalRuleResult,
    evaluate_musical_coherence,
    score_harmonic_similarity,
)

SR = 22050

# Equal-temperament frequencies (A4 = 440 Hz)
_NOTE_FREQ = {
    "C": 261.63,
    "D": 293.66,
    "E": 329.63,
    "F": 349.23,
    "F#": 369.99,
    "G": 392.00,
    "A": 440.00,
    "B": 493.88,
}


def _chord(roots: list[str], duration: float, sr: int = SR) -> np.ndarray:
    """Synthesize a clean harmonic chord/tone with gentle overtones."""
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    sig = np.zeros_like(t, dtype=np.float32)
    for name in roots:
        f = _NOTE_FREQ[name]
        sig += 0.35 * np.sin(2 * np.pi * f * t)
        sig += 0.12 * np.sin(2 * np.pi * 2 * f * t)
        sig += 0.05 * np.sin(2 * np.pi * 3 * f * t)
    return sig / max(len(roots), 1)


def _tone_seq(segments: list[tuple[list[str], float]], sr: int = SR) -> np.ndarray:
    return np.concatenate([_chord(notes, dur, sr=sr) for notes, dur in segments])


class TestHarmonicProfileAndSimilarity:
    def test_pure_repeating_tone_scores_high_with_no_issues(self):
        y = _chord(["C", "E", "G"], 4.0)
        profile = HarmonicProfile(y, SR)
        ctx = profile.build_context(0, len(y), duration_bars=2.0)
        assert ctx.is_measurable
        assert ctx.tonality > 0.7

        h_sim = score_harmonic_similarity(ctx)
        m_score, per_rule, issues = evaluate_musical_coherence(ctx)
        assert h_sim > 0.85
        assert m_score > 0.85
        assert set(per_rule) == {r.name for r in DEFAULT_MUSICAL_HEURISTICS}
        assert issues == []

    def test_repeating_chord_progression_benefits_from_post_chroma(self):
        # C - G - Am - F repeated twice; slicing the first 4-chord cycle has
        # post_chroma == C matching head_chroma == C.
        prog = [
            (["C", "E", "G"], 1.0),
            (["G", "B", "D"], 1.0),
            (["A", "C", "E"], 1.0),
            (["F", "A", "C"], 1.0),
        ]
        y = _tone_seq(prog + prog)
        profile = HarmonicProfile(y, SR)
        loop_end = int(4.0 * SR)
        ctx_with_post = profile.build_context(0, loop_end, duration_bars=2.0)
        assert ctx_with_post.post_chroma is not None
        score_with_post = score_harmonic_similarity(ctx_with_post)
        ctx_with_post.post_chroma = None
        score_without_post = score_harmonic_similarity(ctx_with_post)
        assert score_with_post > 0.60
        assert score_with_post > score_without_post + 0.10

    def test_cadence_at_seam_outscores_tritone_seam(self):
        # V -> I (G -> C) and IV -> I (F -> C) vs jarring tritone (F# -> C).
        v_to_i = _tone_seq([(["C"], 2.0), (["G"], 2.0)])
        iv_to_i = _tone_seq([(["C"], 2.0), (["F"], 2.0)])
        tritone = _tone_seq([(["C"], 2.0), (["F#"], 2.0)])

        def _eval_seam(audio: np.ndarray) -> tuple[float, list[str]]:
            ctx = HarmonicProfile(audio, SR).build_context(
                0, len(audio), duration_bars=2.0
            )
            _, per_rule, issues = evaluate_musical_coherence(ctx)
            return per_rule["seam_interval_resolution"], issues

        v_score, v_issues = _eval_seam(v_to_i)
        iv_score, iv_issues = _eval_seam(iv_to_i)
        tri_score, tri_issues = _eval_seam(tritone)

        assert v_score > tri_score + 0.2
        assert iv_score > tri_score + 0.2
        assert "Jarring harmonic interval at loop seam" not in v_issues
        assert "Jarring harmonic interval at loop seam" not in iv_issues
        assert "Jarring harmonic interval at loop seam" in tri_issues

    def test_mid_loop_tritone_splice_penalizes_internal_and_tonal_rules(self):
        # First half pure C, second half pure F#, then back to C (end) so
        # internal motion and tonal center stability are tested sharply.
        y = _tone_seq([(["C"], 2.0), (["F#"], 2.0)])
        ctx = HarmonicProfile(y, SR).build_context(0, len(y), duration_bars=2.0)
        _, per_rule, issues = evaluate_musical_coherence(ctx)
        assert per_rule["internal_interval_coherence"] < 0.7
        assert "Jarring harmonic jump in middle of loop" in issues
        assert per_rule["tonal_center_stability"] < 0.75

    def test_intruding_chord_at_boundary_triggers_phrase_issue(self):
        # Stable C major body with a sudden F# intrusion in the last 150ms.
        y = _tone_seq([(["C", "E", "G"], 3.85), (["F#"], 0.15)])
        ctx = HarmonicProfile(y, SR).build_context(0, len(y), duration_bars=2.0)
        _, per_rule, issues = evaluate_musical_coherence(ctx)
        assert per_rule["phrase_boundary_harmony"] < 0.65
        assert "Harmonic change cut mid-transition at loop boundary" in issues

    def test_noise_attenuates_toward_neutral_without_false_issues(self):
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 0.25, SR * 4).astype(np.float32)
        ctx = HarmonicProfile(noise, SR).build_context(0, len(noise), duration_bars=2.0)
        assert ctx.tonality < 0.2
        h_sim = score_harmonic_similarity(ctx)
        m_score, _, issues = evaluate_musical_coherence(ctx)
        assert h_sim == pytest.approx(0.5, abs=0.1)
        assert m_score == pytest.approx(0.5, abs=0.1)
        assert issues == []

    @pytest.mark.parametrize(
        "y,sr",
        [
            (np.zeros(SR * 2, dtype=np.float32), SR),
            (np.array([], dtype=np.float32), SR),
            (np.ones(100, dtype=np.float32), SR),
            (np.sin(2 * np.pi * 10 * np.arange(500) / 100), 100),
            (np.ones(512, dtype=np.float32), 0),
        ],
    )
    def test_degenerate_inputs_are_safe_and_neutral(self, y: np.ndarray, sr: int):
        profile = HarmonicProfile(y, sr)
        ctx = profile.build_context(0, len(y), duration_bars=1.0)
        assert score_harmonic_similarity(ctx) == pytest.approx(0.5)
        m_score, per_rule, issues = evaluate_musical_coherence(ctx)
        assert m_score == pytest.approx(0.5)
        assert all(v == pytest.approx(0.5) for v in per_rule.values())
        assert issues == []

    def test_custom_musical_rule_plugs_into_evaluator(self):
        custom = MusicalRule(
            name="always_flag_test",
            weight=1.0,
            evaluator=lambda _ctx: MusicalRuleResult(
                name="always_flag_test", score=0.25, issue="Custom musical warning"
            ),
        )
        y = _chord(["C", "E", "G"], 4.0)
        ev = LoopEvaluator(musical_heuristics=[custom])
        cand = ev._make_candidate(0.0, 4.0, SR, 120.0, 2.0)
        scored = ev.score_candidate(cand, y, SR, np.array([0.0, 0.5, 1.0, 2.0, 4.0]))
        assert "always_flag_test" in scored.musical_scores
        assert scored.scores.musical_coherence < 0.4
        assert "Custom musical warning" in scored.issues
