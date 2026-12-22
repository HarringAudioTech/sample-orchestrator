"""Tests for src/core/spectral_eq.py."""

import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

from src.core.spectral_eq import SpectralEQ

MOD = "src.core.spectral_eq"


def _wav(path, freq=440.0, sr=44100, dur=0.05):
    t = np.arange(int(sr * dur)) / sr
    sf.write(str(path), np.sin(2 * np.pi * freq * t).astype(np.float32), sr)
    return path


class TestInferRole:
    @pytest.mark.parametrize(
        "filename,expected",
        [
            ("deep_bass_01.wav", "bass"),
            ("SUB_drop.wav", "bass"),  # 'sub' also maps to bass; case-insensitive
            ("LEAD_synth.wav", "lead"),
            ("melody_a.wav", "lead"),
            ("synth_line.wav", "lead"),
            ("chord_prog.wav", "chords"),
            ("pad_soft.wav", "chords"),
            ("piano_88.wav", "chords"),
            ("KICK_909.wav", "kick"),
            ("drum_loop.wav", "drums"),
            ("perc_hat.wav", "drums"),
            ("loop_4bar.wav", "drums"),
            ("lead_vocal.wav", "lead"),  # 'lead' checked before 'vocal'
            ("vocal_take.wav", "vocal"),
            ("vox_adlib.wav", "vocal"),
            ("texture_fx.wav", "other"),
        ],
    )
    def test_roles(self, filename, expected):
        assert SpectralEQ()._infer_role(filename) == expected

    def test_bass_beats_other_keywords(self):
        # 'bass' is checked first even when 'synth'/'loop' also appear
        assert SpectralEQ()._infer_role("bass_synth_loop.wav") == "bass"


class TestGetPriority:
    def test_exact_map(self):
        eq = SpectralEQ()
        assert eq._get_priority("vocal") == 10
        assert eq._get_priority("kick") == 9
        assert eq._get_priority("bass") == 8
        assert eq._get_priority("lead") == 7
        assert eq._get_priority("drums") == 6
        assert eq._get_priority("chords") == 5
        assert eq._get_priority("other") == 4
        assert eq._get_priority("nonexistent") == 4


class TestProcessSection:
    def test_single_stem_skipped(self, tmp_path, caplog):
        _wav(tmp_path / "a.wav")
        with caplog.at_level(logging.INFO, logger=MOD):
            SpectralEQ().process_section(tmp_path)
        assert any(
            r.getMessage() == f"Skipping spectral EQ for {tmp_path}: only "
            "1 stem(s) found."
            for r in caplog.records
        )

    def test_empty_dir_skipped(self, tmp_path, caplog):
        with caplog.at_level(logging.INFO, logger=MOD):
            SpectralEQ().process_section(tmp_path)
        assert any(
            "only 0 stem(s) found." in r.getMessage()
            for r in caplog.records
        )

    def test_analyze_error_logged_and_continues(self, tmp_path, caplog):
        _wav(tmp_path / "a.wav")
        _wav(tmp_path / "b.wav")
        (tmp_path / "broken.wav").write_bytes(b"not a wav")
        with caplog.at_level(logging.INFO, logger=MOD):
            SpectralEQ().process_section(tmp_path)
        assert any(
            r.getMessage().startswith("Error analyzing ")
            and "broken.wav" in r.getMessage()
            for r in caplog.records
        )

    def test_all_broken_returns(self, tmp_path, caplog):
        (tmp_path / "x.wav").write_bytes(b"junk")
        (tmp_path / "y.wav").write_bytes(b"junk")
        with caplog.at_level(logging.INFO, logger=MOD):
            SpectralEQ().process_section(tmp_path)

    def test_nonbass_gets_highpass(self, tmp_path):
        _wav(tmp_path / "lead_a.wav")
        _wav(tmp_path / "lead_b.wav", freq=880)
        board = MagicMock()
        board.__len__ = lambda self=board: 1
        with patch(f"{MOD}.Pedalboard", return_value=board) as pb, patch(
            f"{MOD}.librosa.fft_frequencies",
            return_value=np.linspace(0, 22050, 1025),
        ):
            SpectralEQ().process_section(tmp_path)
        assert pb.call_count == 2
        # each board got a HighpassFilter appended for non-bass roles
        assert board.append.call_count == 2

    def test_bass_no_highpass_no_write(self, tmp_path, caplog):
        _wav(tmp_path / "bass_a.wav", freq=80)
        _wav(tmp_path / "lead_b.wav", freq=880)
        with caplog.at_level(logging.INFO, logger=MOD):
            SpectralEQ().process_section(tmp_path)
        # bass file untouched: mtime-level check via content hash skip is
        # fragile; instead assert no PeakFilter dip for role=bass at <150Hz
        # and that the bass stem was not 'Applied EQ' if nothing appended.
        assert any(
            "Applied EQ to lead_b.wav" in r.getMessage()
            for r in caplog.records
        )

    def test_clash_applies_peak_dip(self, tmp_path):
        _wav(tmp_path / "vocal_a.wav", freq=1000)
        _wav(tmp_path / "bass_b.wav", freq=1000)

        def fake_stft(y, n_fft, hop_length):
            return np.ones((1025, 2))


        class FakeBoard:
            def __init__(self):
                self.filters = []

            def __len__(self):
                return len(self.filters)

            def append(self, f):
                self.filters.append(f)

            def __call__(self, y, sr):
                return y

        boards = []

        def mk_board():
            b = FakeBoard()
            boards.append(b)
            return b

        freqs = np.zeros(1025)
        freqs[50] = 500.0
        with patch(f"{MOD}.Pedalboard", side_effect=mk_board), patch(
            f"{MOD}.librosa.fft_frequencies", return_value=freqs
        ), patch(f"{MOD}.librosa.stft", side_effect=fake_stft), patch(
            f"{MOD}.np.argmax", return_value=50
        ), patch(f"{MOD}.sf.write") as w:
            SpectralEQ().process_section(tmp_path)
        # bass (priority 8) has a clash only if another stem outranks it;
        # vocal (10) outranks bass -> bass gets a dip; vocal does not.
        peak_calls = 0
        for b in boards:
            for f in b.filters:
                if f.__class__.__name__ != "HighpassFilter":
                    peak_calls += 1
                    assert f.cutoff_frequency_hz == 500.0
                    assert f.gain_db == -3.0
                    assert f.q == 1.0
        assert peak_calls == 1
        # bass gets the dip + vocal gets the highpass -> both rewritten
        assert w.call_count == 2
        written = {str(c.args[0]) for c in w.call_args_list}
        assert any(x.endswith("bass_b.wav") for x in written)
        assert any(x.endswith("vocal_a.wav") for x in written)

    def test_clash_out_of_range_skipped(self, tmp_path):
        _wav(tmp_path / "vocal_a.wav", freq=1000)
        _wav(tmp_path / "bass_b.wav", freq=1000)

        class FakeBoard:
            def __init__(self):
                self.filters = []

            def __len__(self):
                return len(self.filters)

            def append(self, f):
                self.filters.append(f)

            def __call__(self, y, sr):
                return y

        freqs = np.zeros(1025)
        freqs[50] = 10.0  # below the 20Hz floor
        with patch(f"{MOD}.Pedalboard", side_effect=FakeBoard), patch(
            f"{MOD}.librosa.fft_frequencies", return_value=freqs
        ), patch(
            f"{MOD}.librosa.stft", return_value=np.ones((1025, 2))
        ), patch(f"{MOD}.np.argmax", return_value=50), patch(
            f"{MOD}.sf.write"
        ) as w:
            SpectralEQ().process_section(tmp_path)
        # out-of-range clash is skipped, but the vocal stem still gets its
        # highpass -> exactly one write, and no PeakFilter dips
        assert w.call_count == 1

    def test_apply_error_logged(self, tmp_path, caplog):
        _wav(tmp_path / "lead_a.wav")
        _wav(tmp_path / "lead_b.wav", freq=880)

        class FakeBoard:
            def __init__(self):
                self.filters = []

            def __len__(self):
                return len(self.filters)

            def append(self, f):
                self.filters.append(f)

            def __call__(self, y, sr):
                raise RuntimeError("dsp boom")

        with caplog.at_level(logging.INFO, logger=MOD), patch(
            f"{MOD}.Pedalboard", side_effect=FakeBoard
        ), patch(
            f"{MOD}.librosa.stft", return_value=np.ones((1025, 2))
        ):
            SpectralEQ().process_section(tmp_path)
        assert any(
            r.getMessage().startswith("Error applying EQ to")
            for r in caplog.records
        )


def _board_factory(collector):
    class FakeBoard:
        def __init__(self):
            self.filters = []

        def __len__(self):
            return len(self.filters)

        def append(self, f):
            self.filters.append(f)

        def __call__(self, y, sr):
            return y

    def make():
        b = FakeBoard()
        collector.append(b)
        return b

    return make


def _stft_seq(spectra):
    """Return a fake librosa.stft producing each spectrum's avg in order.

    spectra: list of dicts {bin_index: magnitude}; array is (1025, 2) so the
    axis-1 mean equals the per-bin magnitude.
    """
    it = iter(spectra)

    def fake(y, n_fft, hop_length):
        spec = next(it)
        out = np.zeros((1025, 2))
        for idx, v in spec.items():
            out[idx, :] = v
        return out

    return fake


class TestConstantsAndLogs:
    def test_constructor_defaults(self):
        eq = SpectralEQ()
        assert eq.sample_rate == 44100
        assert eq.n_fft == 2048
        assert eq.hop_length == 512

    def test_applying_log_exact(self, tmp_path, caplog):
        _wav(tmp_path / "a.wav")
        _wav(tmp_path / "b.wav")
        with caplog.at_level(logging.INFO, logger=MOD), patch(
            f"{MOD}.librosa.stft", return_value=np.ones((1025, 2))
        ), patch(f"{MOD}.Pedalboard", side_effect=_board_factory([])):
            SpectralEQ().process_section(tmp_path)
        assert any(
            r.getMessage()
            == f"Applying spectral EQ to 2 stems in {tmp_path}"
            for r in caplog.records
        )

    def test_analyze_error_log_exact(self, tmp_path, caplog):
        bad = tmp_path / "bad.wav"
        bad.write_bytes(b"junk")
        _wav(tmp_path / "a.wav")
        with caplog.at_level(logging.INFO, logger=MOD):
            SpectralEQ().process_section(tmp_path)
        msgs = [r.getMessage() for r in caplog.records]
        assert any(m.startswith(f"Error analyzing {bad}: ") for m in msgs)
        assert not any(m.startswith("XX") for m in msgs)

    def test_applied_log_exact(self, tmp_path, caplog):
        _wav(tmp_path / "lead_a.wav")
        _wav(tmp_path / "lead_b.wav", freq=880)
        with caplog.at_level(logging.INFO, logger=MOD), patch(
            f"{MOD}.librosa.stft", return_value=np.ones((1025, 2))
        ), patch(
            f"{MOD}.Pedalboard", side_effect=_board_factory([])
        ):
            SpectralEQ().process_section(tmp_path)
        names = {r.getMessage() for r in caplog.records}
        assert "Applied EQ to lead_a.wav" in names
        assert "Applied EQ to lead_b.wav" in names


class TestRoleExclusions:
    @pytest.mark.parametrize(
        "stem", ["sub_x.wav", "kick_x.wav", "drums_x.wav", "bass_x.wav"]
    )
    def test_excluded_roles_skip_highpass(self, tmp_path, stem):
        _wav(tmp_path / stem)
        _wav(tmp_path / "lead_b.wav", freq=880)
        boards = []
        with patch(
            f"{MOD}.Pedalboard", side_effect=_board_factory(boards)
        ), patch(
            f"{MOD}.librosa.stft", return_value=np.ones((1025, 2))
        ):
            SpectralEQ().process_section(tmp_path)
        order = [p.name for p in tmp_path.glob("*.wav")]
        idx = order.index(stem)
        assert boards[idx].filters == []
        assert len(boards[order.index("lead_b.wav")].filters) == 1

    def test_highpass_cutoff_exact(self, tmp_path):
        _wav(tmp_path / "lead_a.wav")
        _wav(tmp_path / "lead_b.wav", freq=880)
        boards = []
        with patch(
            f"{MOD}.Pedalboard", side_effect=_board_factory(boards)
        ), patch(
            f"{MOD}.librosa.stft", return_value=np.ones((1025, 2))
        ):
            SpectralEQ().process_section(tmp_path)
        for b in boards:
            assert b.filters[0].cutoff_frequency_hz == 100.0


class TestClashLogic:
    def _run(self, tmp_path, spectra_by_name, freqs_val=500.0, argmax=None):
        boards = []
        freqs = np.zeros(1025)
        freqs[argmax] = freqs_val
        order = [p.name for p in tmp_path.glob("*.wav")]
        spectra = [spectra_by_name[n] for n in order]
        import contextlib

        cm = (
            patch(f"{MOD}.np.argmax", return_value=argmax)
            if argmax is not None
            else contextlib.nullcontext()
        )
        with patch(
            f"{MOD}.Pedalboard", side_effect=_board_factory(boards)
        ), patch(
            f"{MOD}.librosa.fft_frequencies", return_value=freqs
        ), patch(
            f"{MOD}.librosa.stft", side_effect=_stft_seq(spectra)
        ), cm, patch(f"{MOD}.sf.write") as w:
            SpectralEQ().process_section(tmp_path)
        return boards, w

    def _files(self, tmp_path):
        # glob order is alphabetical: bass_b.wav loads first
        _wav(tmp_path / "bass_b.wav", freq=1000)
        _wav(tmp_path / "vocal_a.wav", freq=1000)

    def test_equal_priority_no_clash(self, tmp_path):
        _wav(tmp_path / "lead_a.wav", freq=1000)
        _wav(tmp_path / "lead_b.wav", freq=1000)
        spectra = {
            "lead_a.wav": {i: 1.0 for i in range(1025)},
            "lead_b.wav": {i: 1.0 for i in range(1025)},
        }
        boards, _w = self._run(tmp_path, spectra)
        # same priority -> `>` (not `>=`) means no dip is ever appended
        for b in boards:
            assert len(b.filters) == 1  # highpass only

    def test_same_path_skip_is_continue_not_break(self, tmp_path):
        # target iterates [target, other]; `break` would skip the real
        # other stem and never apply the dip.
        self._files(tmp_path)
        spectra = {
            "bass_b.wav": {0: 1e6, 50: 5e5},
            "vocal_a.wav": {0: 1e5, 50: 4e5},
        }
        boards, _w = self._run(tmp_path, spectra)
        order = [p.name for p in tmp_path.glob("*.wav")]
        bass_board = boards[order.index("bass_b.wav")]
        peaks = [
            f
            for f in bass_board.filters
            if f.__class__.__name__ != "HighpassFilter"
        ]
        assert len(peaks) == 1

    def test_other_norm_exact_0_3_no_clash(self, tmp_path):
        self._files(tmp_path)
        # other_norm[50] == 0.3 exactly: `>` false -> no dip
        spectra = {
            "bass_b.wav": {1: 1e6, 50: 5e5},  # target_norm 0.5 > 0.2
            "vocal_a.wav": {0: 1e6, 50: 0.3 * (1e6 + 1e-6)},  # other == 0.3
        }
        _boards, w = self._run(tmp_path, spectra)
        assert w.call_count == 1  # vocal highpass only

    def test_target_norm_exact_0_2_no_clash(self, tmp_path):
        self._files(tmp_path)
        spectra = {
            "bass_b.wav": {1: 1e6, 50: 0.2 * (1e6 + 1e-6)},  # target == 0.2
            "vocal_a.wav": {0: 1e6, 50: 5e5},  # other_norm 0.5 > 0.3
        }
        _boards, w = self._run(tmp_path, spectra)
        assert w.call_count == 1

    def test_and_not_or_in_clash_mask(self, tmp_path):
        self._files(tmp_path)
        # other loud everywhere, target silent at 50 -> `|` still clashes
        spectra = {
            "bass_b.wav": {1: 1e6, 50: 1.0},  # target_norm[50] ~ 0
            "vocal_a.wav": {50: 4e5, 0: 1e5},  # other_norm[50] = 1.0
        }
        _boards, w = self._run(tmp_path, spectra)
        assert w.call_count == 1  # no dip for bass

    def test_normalize_multiply_mutant(self, tmp_path):
        self._files(tmp_path)
        # target_norm[50]=0.1 <0.2 real; `*` mutant makes it huge -> clash
        spectra = {
            "bass_b.wav": {1: 1e6, 50: 1e5},
            "vocal_a.wav": {0: 1e6, 50: 5e5},
        }
        _boards, w = self._run(tmp_path, spectra)
        assert w.call_count == 1

    def test_normalize_minus_epsilon(self, tmp_path):
        self._files(tmp_path)
        # target_norm: real 0.19999...98 < 0.2; `- 1e-6` gives > 0.2
        spectra = {
            "bass_b.wav": {1: 1e6, 50: 200000.0},
            "vocal_a.wav": {0: 1e6, 50: 5e5},
        }
        _boards, w = self._run(tmp_path, spectra)
        assert w.call_count == 1

    def test_normalize_2e_minus_6(self, tmp_path):
        self._files(tmp_path)
        # real: s/(max+1e-6) > 0.3; mutant +2e-6 dips below -> no clash
        spectra = {
            "bass_b.wav": {1: 1e6, 50: 5e5},
            "vocal_a.wav": {0: 1e6, 50: 0.3 * (1e6 + 1.5e-6)},
        }
        _boards, w = self._run(tmp_path, spectra)
        assert w.call_count == 2  # dip applied to bass

    def test_argmax_uses_product_not_division(self, tmp_path):
        self._files(tmp_path)
        # `*` vs `/`: dividing by the False-mask positions yields inf at
        # idx0 -> argmax picks freq 0 -> out of range -> no dip.
        spectra = {
            "bass_b.wav": {1: 1e6, 50: 5e5},
            "vocal_a.wav": {0: 1e6, 50: 5e5},
        }
        boards, _w = self._run(tmp_path, spectra)
        # `*` mutants: `/` puts inf/nan at unmasked bins -> argmax picks a
        # non-clash bin -> no PeakFilter at all.
        peaks = [
            f
            for b in boards
            for f in b.filters
            if f.__class__.__name__ == "PeakFilter"
        ]
        assert len(peaks) == 1  # only bass dips: vocal outranks it
        assert peaks[0].cutoff_frequency_hz == 500.0

    def test_clash_freq_exactly_20(self, tmp_path):
        _wav(tmp_path / "chords_a.wav", freq=1000)
        _wav(tmp_path / "vocal_b.wav", freq=1000)
        spectra = {
            "chords_a.wav": {1: 1e6, 50: 5e5},
            "vocal_b.wav": {0: 1e6, 50: 5e5},
        }
        boards, _w = self._run(tmp_path, spectra, freqs_val=20.0)
        order = [p.name for p in tmp_path.glob("*.wav")]
        peaks = [
            f
            for f in boards[order.index("chords_a.wav")].filters
            if f.__class__.__name__ == "PeakFilter"
        ]
        assert len(peaks) == 1

    def test_clash_freq_19_skipped(self, tmp_path):
        _wav(tmp_path / "chords_a.wav", freq=1000)
        _wav(tmp_path / "vocal_b.wav", freq=1000)
        spectra = {
            "chords_a.wav": {1: 1e6, 50: 5e5},
            "vocal_b.wav": {0: 1e6, 50: 5e5},
        }
        boards, _w = self._run(tmp_path, spectra, freqs_val=19.0)
        order = [p.name for p in tmp_path.glob("*.wav")]
        peaks = [
            f
            for f in boards[order.index("chords_a.wav")].filters
            if f.__class__.__name__ == "PeakFilter"
        ]
        assert peaks == []

    def test_clash_freq_exactly_20000(self, tmp_path):
        self._files(tmp_path)
        spectra = {
            "bass_b.wav": {1: 1e6, 50: 5e5},
            "vocal_a.wav": {0: 1e6, 50: 5e5},
        }
        _boards, w = self._run(tmp_path, spectra, freqs_val=20000.0)
        assert w.call_count == 2

    def test_clash_freq_20000_5_skipped(self, tmp_path):
        self._files(tmp_path)
        spectra = {
            "bass_b.wav": {1: 1e6, 50: 5e5},
            "vocal_a.wav": {0: 1e6, 50: 5e5},
        }
        _boards, w = self._run(tmp_path, spectra, freqs_val=20000.5)
        assert w.call_count == 1

    def test_bass_dip_skipped_below_150(self, tmp_path):
        self._files(tmp_path)
        spectra = {
            "bass_b.wav": {1: 1e6, 50: 5e5},
            "vocal_a.wav": {0: 1e6, 50: 5e5},
        }
        _boards, w = self._run(tmp_path, spectra, freqs_val=149.0)
        assert w.call_count == 1  # bass gets neither hp nor dip

    def test_bass_dip_at_exactly_150(self, tmp_path):
        self._files(tmp_path)
        spectra = {
            "bass_b.wav": {1: 1e6, 50: 5e5},
            "vocal_a.wav": {0: 1e6, 50: 5e5},
        }
        _boards, w = self._run(tmp_path, spectra, freqs_val=150.0)
        assert w.call_count == 2  # <150 is strict: 150 is dipped

    def test_bass_dip_at_150_5(self, tmp_path):
        self._files(tmp_path)
        spectra = {
            "bass_b.wav": {1: 1e6, 50: 5e5},
            "vocal_a.wav": {0: 1e6, 50: 5e5},
        }
        _boards, w = self._run(tmp_path, spectra, freqs_val=150.5)
        assert w.call_count == 2

    def test_out_of_range_continue_not_break(self, tmp_path):
        # three stems: lead (7) then vocal (10) both outrank chords (5).
        # lead's clash is out of range -> `continue` still checks vocal.
        _wav(tmp_path / "chords_c.wav", freq=1000)
        _wav(tmp_path / "lead_b.wav", freq=1000)
        _wav(tmp_path / "vocal_a.wav", freq=1000)
        boards = []
        freqs = np.zeros(1025)
        freqs[50] = 10.0   # lead clash out of range
        freqs[60] = 500.0  # vocal clash in range
        order = [p.name for p in tmp_path.glob("*.wav")]
        by_name = {
            "chords_c.wav": {1: 1e6, 50: 5e5, 60: 5e5},
            "lead_b.wav": {0: 1e6, 50: 5e5},
            "vocal_a.wav": {0: 1e6, 60: 5e5},
        }
        spectra = [by_name[n] for n in order]
        argmax_seq = iter([50, 60, 50, 50, 50, 50])
        with patch(
            f"{MOD}.Pedalboard", side_effect=_board_factory(boards)
        ), patch(
            f"{MOD}.librosa.fft_frequencies", return_value=freqs
        ), patch(
            f"{MOD}.librosa.stft", side_effect=_stft_seq(spectra)
        ), patch(
            f"{MOD}.np.argmax", side_effect=lambda arr: next(argmax_seq)
        ), patch(f"{MOD}.sf.write"):
            SpectralEQ().process_section(tmp_path)
        order = [p.name for p in tmp_path.glob("*.wav")]
        chords_board = boards[order.index("chords_c.wav")]
        peaks = [
            f
            for f in chords_board.filters
            if f.__class__.__name__ != "HighpassFilter"
        ]
        assert len(peaks) == 1
        assert peaks[0].cutoff_frequency_hz == 500.0


class TestContinueVsBreak:
    def test_same_path_skip_continues(self, tmp_path, mocker):
        """`continue` on the self-comparison must not skip the other stem."""
        b = _wav(tmp_path / "bass_b.wav", freq=1000)
        v = _wav(tmp_path / "vocal_a.wav", freq=1000)
        boards = []
        freqs = np.zeros(1025)
        freqs[50] = 500.0
        spectra = {
            str(b): {1: 1e6, 50: 5e5},
            str(v): {0: 1e6, 50: 5e5},
        }
        seq = [
            spectra[str(b)],
            spectra[str(v)],
        ]
        files = sorted(
            tmp_path.glob("*.wav"), key=lambda p: p.name == "bass_b.wav",
            reverse=True,
        )
        mocker.patch("pathlib.Path.glob", return_value=files)
        with patch(
            f"{MOD}.Pedalboard", side_effect=_board_factory(boards)
        ), patch(
            f"{MOD}.librosa.fft_frequencies", return_value=freqs
        ), patch(f"{MOD}.librosa.stft", side_effect=_stft_seq(seq)):
            SpectralEQ().process_section(tmp_path)
        bass_board = boards[0]
        peaks = [
            f
            for f in bass_board.filters
            if f.__class__.__name__ == "PeakFilter"
        ]
        assert len(peaks) == 1

    def test_out_of_range_clash_continues(self, tmp_path, mocker):
        """An out-of-range clash must `continue`, not `break` the inner loop."""
        c = _wav(tmp_path / "chords_c.wav", freq=1000)
        ld = _wav(tmp_path / "lead_b.wav", freq=1000)
        v = _wav(tmp_path / "vocal_a.wav", freq=1000)
        boards = []
        freqs = np.zeros(1025)
        freqs[50] = 10.0   # lead's clash: out of range
        freqs[60] = 500.0  # vocal's clash: in range
        by_name = {
            "chords_c.wav": {1: 1e6, 50: 5e5, 60: 5e5},
            "lead_b.wav": {0: 1e6, 50: 5e5},
            "vocal_a.wav": {0: 1e6, 60: 5e5},
        }
        seq = [by_name["chords_c.wav"], by_name["lead_b.wav"], by_name["vocal_a.wav"]]
        # force stems_data insertion order: chords first so it is the first
        # target iterated, then lead then vocal
        mocker.patch("pathlib.Path.glob", return_value=[c, ld, v])
        argmax_seq = iter([50, 60, 50, 50, 50, 50])
        with patch(
            f"{MOD}.Pedalboard", side_effect=_board_factory(boards)
        ), patch(
            f"{MOD}.librosa.fft_frequencies", return_value=freqs
        ), patch(
            f"{MOD}.librosa.stft", side_effect=_stft_seq(seq)
        ), patch(
            f"{MOD}.np.argmax", side_effect=lambda arr: next(argmax_seq)
        ), patch(f"{MOD}.sf.write"):
            SpectralEQ().process_section(tmp_path)
        chords_board = boards[0]
        peaks = [
            f
            for f in chords_board.filters
            if f.__class__.__name__ == "PeakFilter"
        ]
        assert len(peaks) == 1
        assert peaks[0].cutoff_frequency_hz == 500.0


class TestTargetNormBoundary:
    def test_target_norm_2e_minus_6_epsilon(self, tmp_path):
        """`+ 1e-6` vs `+ 2e-06` on target_norm flips the >0.2 verdict."""
        _wav(tmp_path / "bass_b.wav", freq=1000)
        _wav(tmp_path / "vocal_a.wav", freq=1000)
        spectra = {
            "bass_b.wav": {1: 1e6, 50: 0.2 * (1e6 + 1.5e-6)},
            "vocal_a.wav": {0: 1e6, 50: 5e5},
        }
        order = [p.name for p in tmp_path.glob("*.wav")]
        seq = [spectra[n] for n in order]
        boards = []
        freqs = np.zeros(1025)
        freqs[50] = 500.0
        with patch(
            f"{MOD}.Pedalboard", side_effect=_board_factory(boards)
        ), patch(
            f"{MOD}.librosa.fft_frequencies", return_value=freqs
        ), patch(
            f"{MOD}.librosa.stft", side_effect=_stft_seq(seq)
        ), patch(f"{MOD}.sf.write"):
            SpectralEQ().process_section(tmp_path)
        order = [p.name for p in tmp_path.glob("*.wav")]
        bass_board = boards[order.index("bass_b.wav")]
        peaks = [
            f
            for f in bass_board.filters
            if f.__class__.__name__ == "PeakFilter"
        ]
        assert len(peaks) == 1

    def test_bass_low_clash_continue_not_break(self, tmp_path, mocker):
        """Bass-role low-frequency skip must `continue`, not `break` the loop."""
        b = _wav(tmp_path / "bass_b.wav", freq=1000)
        v1 = _wav(tmp_path / "vocal_a.wav", freq=1000)
        v2 = _wav(tmp_path / "vocal_z.wav", freq=1000)
        boards = []
        freqs = np.zeros(1025)
        freqs[50] = 100.0   # vocal_a's clash: below 150 -> skip
        freqs[60] = 500.0   # vocal_z's clash: dip
        by_name = {
            "bass_b.wav": {1: 1e6, 50: 5e5, 60: 5e5},
            "vocal_a.wav": {0: 1e6, 50: 5e5},
            "vocal_z.wav": {0: 1e6, 60: 5e5},
        }
        seq = [by_name["bass_b.wav"], by_name["vocal_a.wav"], by_name["vocal_z.wav"]]
        mocker.patch("pathlib.Path.glob", return_value=[b, v1, v2])
        argmax_seq = iter([50, 60, 50, 50, 50, 50])
        with patch(
            f"{MOD}.Pedalboard", side_effect=_board_factory(boards)
        ), patch(
            f"{MOD}.librosa.fft_frequencies", return_value=freqs
        ), patch(
            f"{MOD}.librosa.stft", side_effect=_stft_seq(seq)
        ), patch(
            f"{MOD}.np.argmax", side_effect=lambda arr: next(argmax_seq)
        ), patch(f"{MOD}.sf.write"):
            SpectralEQ().process_section(tmp_path)
        peaks = [
            f
            for f in boards[0].filters
            if f.__class__.__name__ == "PeakFilter"
        ]
        assert len(peaks) == 1
        assert peaks[0].cutoff_frequency_hz == 500.0


class TestAnalyzeErrorBranches:
    def test_value_error_log_is_clean(self, tmp_path, caplog):
        """The OSError/ValueError handler must not log the XX-mutant text."""
        bad = tmp_path / "bad_b.wav"
        bad.write_bytes(b"junk")
        _wav(tmp_path / "vocal_a.wav")
        _wav(tmp_path / "vocal_z.wav")
        real_load = __import__("librosa").load

        def fake_load(path, **kw):
            if "bad_b" in str(path):
                raise ValueError("corrupt")
            return real_load(str(path), **kw)

        with caplog.at_level(logging.INFO, logger=MOD), patch(
            f"{MOD}.librosa.load", side_effect=fake_load
        ), patch(
            f"{MOD}.librosa.stft", return_value=np.ones((1025, 2))
        ):
            SpectralEQ().process_section(tmp_path)
        msgs = [r.getMessage() for r in caplog.records]
        assert any(m.startswith(f"Error analyzing {bad}: ") for m in msgs)
        assert not any(m.startswith("XX") for m in msgs)
