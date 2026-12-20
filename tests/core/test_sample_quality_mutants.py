"""Boundary and behavioral tests for SampleQualityAnalyzer.

These tests exist to kill surviving mutmut mutants. Each test asserts an
exact value or branch outcome so a one-token change (>= -> >, +120 -> -120,
+= -> -=, dropped abs, wrong channel aggregation) fails the suite.
"""

import numpy as np
import pytest

from src.core.sample_quality import SampleQualityAnalyzer, SampleQualityReport

SR = 44100


@pytest.fixture
def analyzer() -> SampleQualityAnalyzer:
    """Return an analyzer with default thresholds."""
    return SampleQualityAnalyzer()


class TestReportDefaults:
    """Pin every dataclass default — a changed default must fail."""

    def test_defaults(self) -> None:
        report = SampleQualityReport()
        assert report.clipping_detected is False
        assert report.clipped_sample_count == 0
        assert report.clipped_sample_ratio == 0.0
        assert report.dc_offset == 0.0
        assert report.dc_offset_significant is False
        assert report.is_silent is False
        assert report.rms_level_db == -120.0
        assert report.peak_level_db == -120.0
        assert report.noise_floor_db == -120.0
        assert report.dynamic_range_db == 0.0
        assert report.estimated_snr_db == 0.0
        assert report.zero_crossing_rate == 0.0
        assert report.quality_score == 0.0
        assert report.issues == []

    def test_to_dict_keys_and_types(self) -> None:
        report = SampleQualityReport()
        report.dc_offset = 0.0123456789
        report.dynamic_range_db = 12.345678
        report.estimated_snr_db = 45.678
        d = report.to_dict()
        assert set(d) == {
            "clipping_detected",
            "clipped_sample_count",
            "clipped_sample_ratio",
            "dc_offset",
            "dc_offset_significant",
            "is_silent",
            "rms_level_db",
            "peak_level_db",
            "noise_floor_db",
            "dynamic_range_db",
            "estimated_snr_db",
            "zero_crossing_rate",
            "quality_score",
            "issues",
        }
        assert d["dc_offset"] == round(0.0123456789, 6)
        assert d["dynamic_range_db"] == round(12.345678, 2)
        assert d["estimated_snr_db"] == round(45.678, 2)
        assert d["issues"] == []

    def test_to_dict_rounding_precision(self) -> None:
        # Values whose 2/3/4-decimal roundings all differ — catches a
        # mutated round() argument.
        report = SampleQualityReport(
            rms_level_db=-31.2345,
            peak_level_db=-1.2345,
            noise_floor_db=-80.9876,
            dynamic_range_db=12.3456,
            estimated_snr_db=23.4567,
            zero_crossing_rate=0.123456,
            quality_score=0.87654,
        )
        d = report.to_dict()
        assert d["rms_level_db"] == -31.23
        assert d["peak_level_db"] == -1.23
        assert d["noise_floor_db"] == -80.99
        assert d["dynamic_range_db"] == 12.35
        assert d["estimated_snr_db"] == 23.46
        assert d["zero_crossing_rate"] == 0.1235
        assert d["quality_score"] == 0.877


class TestThresholdBoundaries:
    """Exactly-at-threshold inputs distinguish < from <= and > from >=."""

    def test_silence_at_exact_threshold_is_not_silent(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        # Constant 1e-3 -> RMS exactly -60.0 dB == silence_threshold_db.
        audio = np.full(4096, 1e-3)
        report = analyzer.analyze(audio, SR)
        assert report.rms_level_db == pytest.approx(-60.0, abs=1e-6)
        assert report.is_silent is False

    def test_default_threshold_values(self) -> None:
        analyzer = SampleQualityAnalyzer()
        assert analyzer.silence_threshold_db == -60.0
        assert analyzer.dc_offset_threshold == 0.01
        assert analyzer.clipping_threshold == 0.99
        assert analyzer.min_dynamic_range_db == 6.0
        assert analyzer.min_snr_db == 10.0

    def test_silence_just_below_threshold_is_silent(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        audio = np.full(4096, 9e-4)  # -60.9 dB
        report = analyzer.analyze(audio, SR)
        assert report.is_silent is True
        assert report.issues == [
            f"Sample is silent or noise-only (RMS: {report.rms_level_db:.1f} dB)"
        ]
        # A silent report must not also accuse low dynamic range / SNR —
        # the `and not report.is_silent` guard suppresses them.
        assert not any("dynamic range" in i for i in report.issues)
        assert not any("SNR" in i for i in report.issues)

    def test_clipping_at_exact_threshold_detected(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        audio = np.full(4096, 0.5)
        audio[0] = 0.99  # == clipping_threshold
        report = analyzer.analyze(audio, SR)
        assert report.clipping_detected is True
        assert report.clipped_sample_count == 1
        assert (
            f"Clipping detected: 1 samples ({(1 / 4096) * 100:.2f}%)"
            in report.issues
        )

    def test_clipping_just_below_threshold_not_detected(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        audio = np.full(4096, 0.5)
        audio[0] = 0.989
        report = analyzer.analyze(audio, SR)
        assert report.clipping_detected is False
        assert report.clipped_sample_count == 0

    def test_dc_offset_at_exact_threshold_not_significant(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        audio = np.full(4096, 0.01)  # == dc_offset_threshold
        report = analyzer.analyze(audio, SR)
        assert report.dc_offset == pytest.approx(0.01)
        assert report.dc_offset_significant is False

    def test_dc_offset_negative_sign_still_detected(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        audio = np.full(4096, -0.02)
        report = analyzer.analyze(audio, SR)
        assert report.dc_offset == pytest.approx(-0.02)
        assert report.dc_offset_significant is True
        assert f"Significant DC offset: {report.dc_offset:.4f}" in report.issues


class TestSignalMetrics:
    """Exact-value assertions on peak, RMS, ratio, ZCR, SNR."""

    def test_zero_buffer_metrics(self, analyzer: SampleQualityAnalyzer) -> None:
        report = analyzer.analyze(np.zeros(2048), SR)
        assert report.peak_level_db == -120.0
        assert report.rms_level_db == -120.0
        assert report.is_silent is True
        assert report.estimated_snr_db == 0.0
        # Silence loses the 30-point term; no clip/DC keeps 35 of 100.
        assert report.quality_score == 0.35

    def test_empty_buffer_short_circuits(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        report = analyzer.analyze(np.array([]), SR)
        assert report.is_silent is True
        assert report.quality_score == 0.0
        assert report.issues == ["Audio buffer is empty"]

    def test_peak_db_exact(self, analyzer: SampleQualityAnalyzer) -> None:
        audio = np.full(512, 0.5)
        report = analyzer.analyze(audio, SR)
        assert report.peak_level_db == pytest.approx(20.0 * np.log10(0.5))

    def test_clipped_sample_ratio_exact(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        audio = np.full(200, 0.5)
        audio[:8] = 1.0
        report = analyzer.analyze(audio, SR)
        assert report.clipped_sample_count == 8
        assert report.clipped_sample_ratio == pytest.approx(8 / 200)
        assert any("Clipping detected" in issue for issue in report.issues)

    def test_single_channel_clip_detected_in_multichannel(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        # Channel 1 holds a single >threshold sample; the mono mix would
        # bring it back under the threshold, so detection requires
        # per-channel abs measurement.
        audio = np.zeros((2, 2048))
        audio[0, :] = 0.3
        audio[1, :] = 0.3
        audio[1, 100] = 1.05
        report = analyzer.analyze(audio, SR)
        assert report.clipping_detected is True
        assert report.clipped_sample_count == 1
        assert report.clipped_sample_ratio == pytest.approx(1 / (2 * 2048))

    def test_zero_crossing_rate_bounds(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        alternating = np.tile([0.5, -0.5], 500)
        report = analyzer.analyze(alternating, SR)
        assert report.zero_crossing_rate == pytest.approx(999 / 1000)

        constant = analyzer.analyze(np.full(1000, 0.5), SR)
        assert constant.zero_crossing_rate == 0.0

    def test_snr_constant_signal_is_zero(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        report = analyzer.analyze(np.full(2048, 0.5), SR)
        assert report.estimated_snr_db == 0.0
        assert any("Low SNR" in issue for issue in report.issues)

    def test_snr_signal_with_silent_frames_is_clean(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        audio = np.zeros(2048)
        audio[1024:] = 0.5
        report = analyzer.analyze(audio, SR)
        assert report.estimated_snr_db == 96.0

    def test_dynamic_range_value(self, analyzer: SampleQualityAnalyzer) -> None:
        audio = np.full(2048, 0.5)
        report = analyzer.analyze(audio, SR)
        assert report.dynamic_range_db == pytest.approx(
            report.peak_level_db - report.noise_floor_db
        )
        assert any("Low dynamic range" in issue for issue in report.issues)

    def test_noise_floor_exact_and_zero(self, analyzer: SampleQualityAnalyzer) -> None:
        audio = np.full(2048, 0.5)
        report = analyzer.analyze(audio, SR)
        assert report.noise_floor_db == pytest.approx(20.0 * np.log10(0.5))

        silent = analyzer.analyze(np.zeros(2048), SR)
        assert silent.noise_floor_db == -120.0

    def test_multichannel_zero_crossing_uses_mono_mix(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        # Channel 0 alternates sign, channel 1 is constant zero. The mono
        # mix still alternates (halved), so every adjacent pair crosses.
        audio = np.zeros((2, 1000))
        audio[0, :] = np.tile([0.5, -0.5], 500)
        report = analyzer.analyze(audio, SR)
        assert report.zero_crossing_rate == pytest.approx(999 / 1000)

    def test_clipping_percent_in_issue_text(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        # 10% clipped — *100 vs *101 diverges at two decimals.
        audio = np.full(100, 0.5)
        audio[:10] = 1.0
        report = analyzer.analyze(audio, SR)
        assert "Clipping detected: 10 samples (10.00%)" in report.issues

    def test_noise_floor_uses_fifth_percentile(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        # 5th vs 6th percentile diverge on a non-uniform distribution:
        # the 5th-percentile index (~100 of 2000) sits on the 1e-3 shelf,
        # the 6th (~120) lands in the 0.5 region.
        audio = np.full(2000, 0.5)
        audio[:110] = 1e-3
        report = analyzer.analyze(audio, SR)
        assert report.noise_floor_db == pytest.approx(
            20.0 * np.log10(1e-3), abs=1e-6
        )

    def test_low_dynamic_range_issue_text(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        audio = np.full(2048, 0.5)
        report = analyzer.analyze(audio, SR)
        assert (
            f"Low dynamic range: {report.dynamic_range_db:.1f} dB "
            f"(minimum: {analyzer.min_dynamic_range_db:.1f} dB)"
        ) in report.issues

    def test_low_snr_issue_text(self, analyzer: SampleQualityAnalyzer) -> None:
        report = analyzer.analyze(np.full(2048, 0.5), SR)
        assert (
            f"Low SNR: {report.estimated_snr_db:.1f} dB "
            f"(minimum: {analyzer.min_snr_db:.1f} dB)"
        ) in report.issues

    def test_snr_computed_at_minimum_length(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        # Exactly 1024 samples — the >= 1024 guard must include this.
        audio = np.zeros(1024)
        audio[512:] = 0.5
        report = analyzer.analyze(audio, SR)
        assert report.estimated_snr_db == 96.0

    def test_zero_crossing_rate_two_samples(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        report = analyzer.analyze(np.array([0.5, -0.5]), SR)
        assert report.zero_crossing_rate == 0.5

    def test_snr_ignores_sign_of_signal(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        # Half silence, half negative-valued signal: frame energies are
        # 0 vs 0.25, so the estimate must behave like the positive case.
        audio = np.zeros(2048)
        audio[1024:] = -0.5
        report = analyzer.analyze(audio, SR)
        assert report.estimated_snr_db == 96.0

    def test_snr_frame_levels_exact(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        # 4 frames of 512 samples with distinct RMS levels. Real code:
        # frame_size = 512, n_frames = 4, noise = bottom decile (1 frame,
        # RMS 0.1), signal = top half mean (0.6 + 0.9) / 2 = 0.75.
        audio = np.concatenate(
            [np.full(512, amp) for amp in (0.9, 0.6, 0.3, 0.1)]
        )
        report = analyzer.analyze(audio, SR)
        assert report.estimated_snr_db == pytest.approx(
            20.0 * np.log10(0.75 / 0.1), abs=1e-6
        )

    def test_snr_many_frames_exact(self, analyzer: SampleQualityAnalyzer) -> None:
        # 20 frames of 1024 samples with distinct RMS levels 0.02..0.40.
        # noise = mean of lowest 20//10 = 2 frames (0.02, 0.04) = 0.03.
        # signal = mean of top 20//2 = 10 frames (0.22..0.40) = 0.31.
        audio = np.concatenate(
            [np.full(1024, i * 0.02) for i in range(1, 21)]
        )
        report = analyzer.analyze(audio, SR)
        assert report.estimated_snr_db == pytest.approx(
            20.0 * np.log10(0.31 / 0.03), abs=1e-6
        )

    def test_dynamic_range_issue_suppressed_at_boundary(self) -> None:
        # Threshold set to exactly the measured range — `>=` means no issue.
        base = SampleQualityAnalyzer()
        audio = np.full(2048, 0.5)
        measured = base.analyze(audio, SR).dynamic_range_db
        analyzer = SampleQualityAnalyzer(min_dynamic_range_db=measured)
        report = analyzer.analyze(audio, SR)
        assert not any("dynamic range" in i for i in report.issues)

    def test_snr_issue_suppressed_at_boundary(self) -> None:
        base = SampleQualityAnalyzer()
        audio = np.concatenate(
            [np.full(512, amp) for amp in (0.9, 0.6, 0.3, 0.1)]
        )
        measured = base.analyze(audio, SR).estimated_snr_db
        analyzer = SampleQualityAnalyzer(min_snr_db=measured)
        report = analyzer.analyze(audio, SR)
        assert not any("SNR" in i for i in report.issues)

    def test_module_logger_exists(self) -> None:
        import src.core.sample_quality as module

        assert module.logger is not None


class TestQualityScoreArithmetic:
    """Drive _compute_quality_score directly — kills +=/-= and boundary mutants."""

    def _report(self, **kwargs: object) -> SampleQualityReport:
        report = SampleQualityReport()
        for key, value in kwargs.items():
            setattr(report, key, value)
        return report

    def test_perfect_score(self, analyzer: SampleQualityAnalyzer) -> None:
        report = self._report(
            dynamic_range_db=12.0, estimated_snr_db=40.0
        )
        assert analyzer._compute_quality_score(report) == 1.0

    def test_silence_costs_30(self, analyzer: SampleQualityAnalyzer) -> None:
        report = self._report(
            is_silent=True, dynamic_range_db=12.0, estimated_snr_db=40.0
        )
        assert analyzer._compute_quality_score(report) == 0.70

    def test_minor_clipping_awards_15(self, analyzer: SampleQualityAnalyzer) -> None:
        report = self._report(
            clipping_detected=True,
            clipped_sample_ratio=0.0009,
            dynamic_range_db=12.0,
            estimated_snr_db=40.0,
        )
        assert analyzer._compute_quality_score(report) == 0.90

    def test_moderate_clipping_awards_5(self, analyzer: SampleQualityAnalyzer) -> None:
        report = self._report(
            clipping_detected=True,
            clipped_sample_ratio=0.005,
            dynamic_range_db=12.0,
            estimated_snr_db=40.0,
        )
        assert analyzer._compute_quality_score(report) == 0.80

    def test_severe_clipping_awards_0(self, analyzer: SampleQualityAnalyzer) -> None:
        report = self._report(
            clipping_detected=True,
            clipped_sample_ratio=0.02,
            dynamic_range_db=12.0,
            estimated_snr_db=40.0,
        )
        assert analyzer._compute_quality_score(report) == 0.75

    def test_dc_offset_partial_credit(self, analyzer: SampleQualityAnalyzer) -> None:
        report = self._report(
            dc_offset_significant=True,
            dc_offset=0.02,
            dynamic_range_db=12.0,
            estimated_snr_db=40.0,
        )
        assert analyzer._compute_quality_score(report) == 0.95

    def test_dc_offset_above_5x_no_credit(self, analyzer: SampleQualityAnalyzer) -> None:
        report = self._report(
            dc_offset_significant=True,
            dc_offset=0.06,
            dynamic_range_db=12.0,
            estimated_snr_db=40.0,
        )
        assert analyzer._compute_quality_score(report) == 0.90

    def test_half_dynamic_range_awards_10(self, analyzer: SampleQualityAnalyzer) -> None:
        report = self._report(dynamic_range_db=4.0, estimated_snr_db=40.0)
        assert analyzer._compute_quality_score(report) == 0.90

    def test_half_snr_awards_7(self, analyzer: SampleQualityAnalyzer) -> None:
        report = self._report(dynamic_range_db=12.0, estimated_snr_db=7.0)
        assert analyzer._compute_quality_score(report) == 0.92

    def test_clipping_ratio_boundary_0001(self, analyzer: SampleQualityAnalyzer) -> None:
        # ratio == 0.001 falls to the moderate branch (5 points), not minor.
        report = self._report(
            clipping_detected=True,
            clipped_sample_ratio=0.001,
            dynamic_range_db=12.0,
            estimated_snr_db=40.0,
        )
        assert analyzer._compute_quality_score(report) == 0.80

    def test_clipping_ratio_boundary_001(self, analyzer: SampleQualityAnalyzer) -> None:
        report = self._report(
            clipping_detected=True,
            clipped_sample_ratio=0.01,
            dynamic_range_db=12.0,
            estimated_snr_db=40.0,
        )
        assert analyzer._compute_quality_score(report) == 0.75

    def test_dc_offset_5x_boundary(self, analyzer: SampleQualityAnalyzer) -> None:
        # |dc| == 5 * threshold gets no partial credit; just under does.
        report = self._report(
            dc_offset_significant=True,
            dc_offset=0.05,
            dynamic_range_db=12.0,
            estimated_snr_db=40.0,
        )
        assert analyzer._compute_quality_score(report) == 0.90

        report.dc_offset = 0.049
        assert analyzer._compute_quality_score(report) == 0.95

    def test_dynamic_range_boundary_full_credit(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        report = self._report(dynamic_range_db=6.0, estimated_snr_db=40.0)
        assert analyzer._compute_quality_score(report) == 1.0

    def test_dynamic_range_boundary_half_credit(
        self, analyzer: SampleQualityAnalyzer
    ) -> None:
        report = self._report(dynamic_range_db=3.0, estimated_snr_db=40.0)
        assert analyzer._compute_quality_score(report) == 0.90

    def test_snr_boundary_full_credit(self, analyzer: SampleQualityAnalyzer) -> None:
        report = self._report(dynamic_range_db=12.0, estimated_snr_db=10.0)
        assert analyzer._compute_quality_score(report) == 1.0

    def test_snr_boundary_half_credit(self, analyzer: SampleQualityAnalyzer) -> None:
        report = self._report(dynamic_range_db=12.0, estimated_snr_db=5.0)
        assert analyzer._compute_quality_score(report) == 0.92

    def test_worst_case_score_is_zero(self, analyzer: SampleQualityAnalyzer) -> None:
        report = self._report(
            is_silent=True,
            clipping_detected=True,
            clipped_sample_ratio=0.5,
            dc_offset_significant=True,
            dc_offset=0.5,
            dynamic_range_db=1.0,
            estimated_snr_db=2.0,
        )
        assert analyzer._compute_quality_score(report) == 0.0


class TestAnalyzeFileErrors:
    """Cover the exception path mutmut reported as untested."""

    def test_missing_file_returns_failed_report(
        self, analyzer: SampleQualityAnalyzer, tmp_path
    ) -> None:
        report = analyzer.analyze_file(str(tmp_path / "missing.wav"))
        assert report.quality_score == 0.0
        assert len(report.issues) == 1
        assert report.issues[0].startswith("Failed to load audio file: ")

    def test_stereo_clip_in_one_channel_detected(
        self, analyzer: SampleQualityAnalyzer, tmp_path
    ) -> None:
        # Regression for analyze_file(mono=False): a clip confined to the
        # right channel survives a mono mixdown under threshold.
        import soundfile as sf

        path = tmp_path / "stereo.wav"
        audio = np.full((2, 2048), 0.3)
        audio[1, 100] = 1.05
        sf.write(str(path), audio.T, SR)
        report = analyzer.analyze_file(str(path))
        assert report.clipping_detected is True
        assert report.clipped_sample_count >= 1
