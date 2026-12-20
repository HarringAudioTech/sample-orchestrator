"""Mutation-hardening tests for src/core/audio_analysis.py.

librosa/soundfile boundaries are mocked where exact arithmetic boundaries
matter; the real fixture file is used for end-to-end metadata extraction.
"""

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.core import audio_analysis as aa

FIXTURE_WAV = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_audio.wav"
MOD = "src.core.audio_analysis"


def _msgs(caplog):
    return [r.getMessage() for r in caplog.records]


class TestDetectBpm:
    @pytest.mark.parametrize(
        "reported,expected",
        [
            (120.0, 120.0),   # in-range: untouched
            (40.0, 40.0),     # boundary: NOT doubled (< 40 is)
            (39.9, 79.8),     # below: doubled
            (200.0, 200.0),   # boundary: NOT halved (> 200 is)
            (200.1, 100.05),  # above: halved
        ],
    )
    def test_tempo_range_adjustments(self, reported, expected):
        with (
            patch(
                f"{MOD}.librosa.load", return_value=(np.zeros(100), 22050)
            ),
            patch(
                f"{MOD}.librosa.beat.beat_track",
                return_value=(np.array([reported]), None),
            ),
        ):
            assert aa.detect_bpm("x.wav") == pytest.approx(expected)

    def test_scalar_tempo(self):
        with (
            patch(
                f"{MOD}.librosa.load", return_value=(np.zeros(100), 22050)
            ),
            patch(
                f"{MOD}.librosa.beat.beat_track",
                return_value=(120.0, None),
            ),
        ):
            assert aa.detect_bpm("x.wav") == 120.0

    def test_load_is_mono(self):
        with patch(
            f"{MOD}.librosa.load",
            return_value=(np.zeros(100), 22050),
        ) as mock_load:
            aa.detect_bpm("x.wav")
        mock_load.assert_called_once_with("x.wav", sr=None, mono=True)

    def test_error_returns_zero(self, caplog):
        with (
            caplog.at_level(logging.WARNING),
            patch(
                f"{MOD}.librosa.load", side_effect=OSError("unreadable")
            ),
        ):
            assert aa.detect_bpm("x.wav") == 0.0
        assert any(
            m.startswith("BPM detection failed:") for m in _msgs(caplog)
        )


class TestDetectKey:
    def _run(self, chroma_avg):
        chroma = np.tile(chroma_avg.reshape(12, 1), (1, 4))
        with (
            patch(
                f"{MOD}.librosa.load", return_value=(np.zeros(100), 22050)
            ),
            patch(f"{MOD}.librosa.cqt", return_value=np.zeros((1, 1))),
            patch(
                f"{MOD}.librosa.feature.chroma_cqt", return_value=chroma
            ),
        ):
            return aa.detect_key("x.wav")

    def test_major_when_major_third_stronger(self):
        chroma = np.zeros(12)
        chroma[0] = 10.0    # C is the pitch class
        chroma[4] = 5.0     # major third (E)
        chroma[3] = 1.0     # minor third (D#)
        assert self._run(chroma) == "C"

    def test_minor_when_minor_third_stronger(self):
        chroma = np.zeros(12)
        chroma[9] = 10.0    # A is the pitch class
        chroma[0] = 5.0     # A + 3 = 0 (C) minor third
        chroma[1] = 1.0     # A + 4 = 1 (C#) major third
        assert self._run(chroma) == "Am"

    def test_tie_goes_minor(self):
        chroma = np.zeros(12)
        chroma[0] = 10.0
        chroma[4] = 5.0
        chroma[3] = 5.0  # equal thirds -> `>` is False -> minor
        assert self._run(chroma) == "Cm"

    def test_error_returns_empty(self, caplog):
        with (
            caplog.at_level(logging.WARNING),
            patch(f"{MOD}.librosa.load", side_effect=ValueError("bad")),
        ):
            assert aa.detect_key("x.wav") == ""
        assert any(
            m.startswith("Key detection failed:") for m in _msgs(caplog)
        )

    def test_load_is_mono(self):
        chroma = np.zeros((12, 4))
        chroma[0] = 10.0
        chroma[4] = 5.0
        with (
            patch(
                f"{MOD}.librosa.load",
                return_value=(np.zeros(100), 22050),
            ) as mock_load,
            patch(f"{MOD}.librosa.cqt", return_value=np.zeros((1, 1))),
            patch(
                f"{MOD}.librosa.feature.chroma_cqt", return_value=chroma
            ),
        ):
            aa.detect_key("x.wav")
        mock_load.assert_called_once_with("x.wav", sr=None, mono=True)

    @pytest.mark.parametrize(
        "pitch_class,expected",
        [
            (0, "C"), (1, "C#"), (2, "D"), (3, "D#"), (4, "E"), (5, "F"),
            (6, "F#"), (7, "G"), (8, "G#"), (9, "A"), (10, "A#"), (11, "B"),
        ],
    )
    def test_full_note_table(self, pitch_class, expected):
        chroma = np.zeros(12)
        chroma[pitch_class] = 10.0
        chroma[(pitch_class + 4) % 12] = 5.0  # major third -> major mode
        assert self._run(chroma) == expected

    def test_major_mode_at_high_pitch_class(self):
        # pc=9 (A): with %12 major_third=1, minor_third=0. A %13 mutation
        # changes the compared indices and must flip the result.
        chroma = np.zeros(12)
        chroma[9] = 10.0
        chroma[1] = 5.0   # major third of A
        chroma[0] = 1.0   # minor third of A
        assert self._run(chroma) == "A"


def _sc(start, end, score):
    c = MagicMock(
        start_sample=start,
        end_sample=end,
        start_time=start / 44100.0,
        end_time=end / 44100.0,
        duration_bars=4.0,
        bpm=120.0,
    )
    s = MagicMock(candidate=c, overall_score=score)
    s.candidate = c
    s.overall_score = score
    return s


class TestDetectLoopPoints:
    def test_maps_candidates(self):
        result = MagicMock(
            selected_candidates=[_sc(0, 44100, 0.9), _sc(100, 200, 0.5)]
        )
        with patch(
            "src.core.loop_evaluator.LoopEvaluator"
        ) as cls:
            cls.return_value.evaluate.return_value = result
            loops = aa.detect_loop_points("x.wav", sr=22050, n=5, min_score=0.3)
        cls.return_value.evaluate.assert_called_once_with(
            "x.wav", sr=22050, n=5, min_score=0.3
        )
        assert loops == [
            {
                "loop_start": 0,
                "loop_end": 44100,
                "confidence": 0.9,
                "start_time": 0.0,
                "end_time": 1.0,
                "duration_bars": 4.0,
                "bpm": 120.0,
            },
            {
                "loop_start": 100,
                "loop_end": 200,
                "confidence": 0.5,
                "start_time": 100 / 44100.0,
                "end_time": 200 / 44100.0,
                "duration_bars": 4.0,
                "bpm": 120.0,
            },
        ]

    def test_defaults_forwarded(self):
        with patch("src.core.loop_evaluator.LoopEvaluator") as cls:
            cls.return_value.evaluate.return_value = MagicMock(
                selected_candidates=[]
            )
            aa.detect_loop_points("x.wav")
        cls.return_value.evaluate.assert_called_once_with(
            "x.wav", sr=None, n=5, min_score=0.3
        )

    def test_error_returns_empty_list(self, caplog):
        with (
            caplog.at_level(logging.WARNING),
            patch("src.core.loop_evaluator.LoopEvaluator") as cls,
        ):
            cls.return_value.evaluate.side_effect = RuntimeError("boom")
            assert aa.detect_loop_points("x.wav") == []
        assert any(
            m.startswith("Loop detection failed:") for m in _msgs(caplog)
        )


class TestDetectBestLoopPoint:
    def test_returns_first(self):
        with patch.object(
            aa, "detect_loop_points", return_value=[{"a": 1}, {"b": 2}]
        ) as m:
            assert aa.detect_best_loop_point("x.wav") == {"a": 1}
        m.assert_called_once_with("x.wav", sr=None, n=1)

    def test_empty(self):
        with patch.object(aa, "detect_loop_points", return_value=[]):
            assert aa.detect_best_loop_point("x.wav") == {}


class TestParseBitDepth:
    @pytest.mark.parametrize(
        "subtype,expected",
        [
            ("PCM_16", 16),
            ("PCM_24", 24),
            ("FLOAT", 32),
            ("DOUBLE", None),   # digits? none; FLOAT not present
            ("", None),
        ],
    )
    def test_parse(self, subtype, expected):
        assert aa._parse_bit_depth(subtype) == expected


class TestNormalizeAudio:
    def test_scale_to_target(self):
        y = np.array([0.5, -0.5])
        out = aa.normalize_audio(y, target_lufs=-20.0)
        gain = 10 ** (-20.0 / 20.0)
        assert np.allclose(out, y * gain / 0.5)
        assert np.max(np.abs(out)) == pytest.approx(gain)

    def test_zero_peak_unchanged(self):
        y = np.zeros(10)
        assert aa.normalize_audio(y) is y

    def test_zero_target_is_identity_scale(self):
        y = np.array([0.25, -0.25])
        out = aa.normalize_audio(y, target_lufs=0.0)
        assert np.allclose(out, y / 0.25)

    def test_default_target_is_minus_14_lufs(self):
        y = np.array([0.4, -0.4])
        out = aa.normalize_audio(y)
        assert np.max(np.abs(out)) == pytest.approx(10 ** (-14.0 / 20.0))


class TestAnalyzeAudioMetadata:
    def test_real_fixture_metadata(self):
        out = aa.analyze_audio_metadata(str(FIXTURE_WAV))
        assert out["duration"] == pytest.approx(1.0, abs=0.01)
        assert out["sample_rate"] == 44100
        assert out["channels"] == 1
        assert out["bit_depth"] == 16
        assert isinstance(out["bpm"], float)
        assert isinstance(out["key"], str)
        assert isinstance(out["loudness"], float)
        assert isinstance(out["dynamic_range"], float)
        assert isinstance(out["transient_positions"], list)
        assert isinstance(out["is_loop"], bool)
        assert isinstance(out["loop_candidates"], list)

    def test_loudness_and_dynamic_range_math(self):
        y = np.linspace(0.01, 1.0, 2000)  # nonzero noise floor
        with (
            patch(f"{MOD}.sf.info") as info,
            patch(
                f"{MOD}.librosa.load", return_value=(y, 44100)
            ) as mock_load,
            patch.object(aa, "detect_bpm", return_value=100.0),
            patch.object(aa, "detect_key", return_value="C"),
            patch.object(aa, "detect_loop_points", return_value=[]),
            patch(
                f"{MOD}.librosa.onset.onset_detect",
                return_value=np.array([0.1]),
            ),
        ):
            info.return_value = MagicMock(
                duration=1.0, samplerate=44100, channels=1, subtype="PCM_16"
            )
            out = aa.analyze_audio_metadata("x.wav")
        mock_load.assert_called_once_with("x.wav", sr=None, mono=True)
        rms = np.sqrt(np.mean(y**2))
        assert out["loudness"] == pytest.approx(20 * np.log10(rms))
        peak = np.max(np.abs(y))
        nf = np.percentile(np.abs(y), 5)
        assert out["dynamic_range"] == pytest.approx(
            20 * np.log10(peak / nf)
        )
        assert out["is_loop"] is False
        assert out["loop_points"] is None
        assert out["transient_positions"] == [0.1]

    def test_is_loop_confidence_threshold(self):
        for best, expected in [
            ({"loop_start": 0, "loop_end": 10, "confidence": 0.7}, False),
            ({"loop_start": 0, "loop_end": 10, "confidence": 0.71}, True),
            ({"loop_start": 0, "loop_end": 10}, False),  # missing confidence
        ]:
            with (
                patch(f"{MOD}.sf.info") as info,
                patch(
                    f"{MOD}.librosa.load",
                    return_value=(np.ones(100), 44100),
                ),
                patch.object(aa, "detect_bpm", return_value=100.0),
                patch.object(aa, "detect_key", return_value="C"),
                patch.object(
                    aa, "detect_loop_points", return_value=[best]
                ),
                patch(
                    f"{MOD}.librosa.onset.onset_detect",
                    return_value=np.array([]),
                ),
            ):
                info.return_value = MagicMock(
                    duration=1.0, samplerate=44100,
                    channels=1, subtype="PCM_16",
                )
                out = aa.analyze_audio_metadata("x.wav")
            assert out["is_loop"] is expected
            assert out["loop_points"] == best

    def test_silent_audio_loudness_floor(self):
        with (
            patch(f"{MOD}.sf.info") as info,
            patch(
                f"{MOD}.librosa.load",
                return_value=(np.zeros(100), 44100),
            ),
            patch.object(aa, "detect_bpm", return_value=0.0),
            patch.object(aa, "detect_key", return_value=""),
            patch.object(aa, "detect_loop_points", return_value=[]),
            patch(
                f"{MOD}.librosa.onset.onset_detect",
                return_value=np.array([]),
            ),
        ):
            info.return_value = MagicMock(
                duration=1.0, samplerate=44100, channels=1, subtype="PCM_16"
            )
            out = aa.analyze_audio_metadata("x.wav")
        assert out["loudness"] == -120
        assert out["dynamic_range"] == 0

    def test_error_propagates_and_logs(self, caplog):
        with (
            caplog.at_level(logging.ERROR),
            patch(f"{MOD}.sf.info", side_effect=OSError("gone")),
            pytest.raises(OSError),
        ):
            aa.analyze_audio_metadata("x.wav")
        assert "Audio analysis failed" in _msgs(caplog)
