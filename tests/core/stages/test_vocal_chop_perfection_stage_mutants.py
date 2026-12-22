"""Mutation-hardening tests for vocal_chop_perfection_stage.py.

Covers the ProcessingStage helpers (_save_intermediate/_copy_with_suffix),
_find_closest_zero_crossing, VST3-mocked denoise/click paths, the
silence/stab adjustment arithmetic, metadata comment construction, and
the workflow orchestration contract.
"""

import os
from unittest.mock import patch

import numpy as np
import pytest
import soundfile

from src.core.stages.vocal_chop_perfection_stage import (
    ClickPopRemovalStage,
    DenoisingStage,
    MetadataUpdateStage,
    ProcessingStage,
    SilenceAndStabAdjustmentStage,
    VocalChopPerfectionWorkflow,
)
from src.core.vocal_chop_evaluator import (
    AnalyzedVocalStab,
    VocalChopEvaluationResult,
)

MOD = "src.core.stages.vocal_chop_perfection_stage"
SR = 44100


def _wav(tmp_path, y, sr=SR, name="in.wav"):
    p = tmp_path / name
    soundfile.write(str(p), np.asarray(y, dtype=np.float32), sr)
    return str(p)


def _eval(file_path="x.wav", stabs=None):
    r = VocalChopEvaluationResult(file_path=file_path)
    if stabs is not None:
        r.stabs = stabs
    return r


class _Stage(ProcessingStage):
    def process(self, input_file_path, evaluation_result):
        return input_file_path


class TestSaveIntermediate:
    def test_naming_and_write(self, tmp_path):
        wd = tmp_path / "wd"
        st = _Stage(working_dir=str(wd))
        y = np.zeros(100)
        out = st._save_intermediate(y, SR, "/a/b/orig_denoised.wav", "adjusted")
        assert out == str(wd / "orig_adjusted.wav")
        written, sr = soundfile.read(out)
        assert sr == SR and len(written) == 100

    def test_suffix_stripping_all(self, tmp_path):
        st = _Stage(working_dir=str(tmp_path))
        for sfx in ("_denoised", "_click_removed", "_adjusted",
                    "_meta_updated", "_perfected"):
            out = st._save_intermediate(
                np.zeros(10), SR, f"/x/base{sfx}.wav", "next"
            )
            assert os.path.basename(out) == "base_next.wav"

    def test_save_error_falls_back_to_copy(self, tmp_path):
        src = _wav(tmp_path, np.zeros(50), name="src.wav")
        st = _Stage(working_dir=str(tmp_path / "wd"))
        with patch(
            f"{MOD}.soundfile.write", side_effect=OSError("disk full")
        ):
            out = st._save_intermediate(np.zeros(10), SR, src, "adjusted")
        # original copied to the would-be output path
        assert os.path.basename(out) == "src_adjusted.wav"
        data, _ = soundfile.read(out)
        assert len(data) == 50


class TestCopyWithSuffix:
    def test_copy_naming(self, tmp_path):
        src = _wav(tmp_path, np.zeros(50))
        st = _Stage(working_dir=str(tmp_path / "wd"))
        out = st._copy_with_suffix(src, "adjusted_no_stabs")
        assert os.path.basename(out) == "in_adjusted_no_stabs.wav"
        assert os.path.exists(out)
        assert out != src

    def test_identical_path_returns_input(self, tmp_path):
        src = _wav(tmp_path, np.zeros(50), name="x_adjusted.wav")
        st = _Stage(working_dir=str(tmp_path))
        out = st._copy_with_suffix(src, "adjusted")
        assert out == src

    def test_copy_error_returns_input(self, tmp_path):
        st = _Stage(working_dir=str(tmp_path / "wd"))
        out = st._copy_with_suffix("/nonexistent/in.wav", "adjusted")
        assert out == "/nonexistent/in.wav"


class TestFindClosestZeroCrossing:
    def test_empty_segment_returns_center(self, tmp_path):
        st = SilenceAndStabAdjustmentStage(working_dir=str(tmp_path))
        assert st._find_closest_zero_crossing(np.array([]), 5, 10) == 5

    def test_picks_closest(self, tmp_path):
        st = SilenceAndStabAdjustmentStage(working_dir=str(tmp_path))
        # crossings at indices where sign changes: place sign changes at 2 and 8
        seg = np.ones(20)
        seg[3:] = -1
        seg[9:] = 1  # crossings at 3 and 9
        # center 5 -> closer to crossing at 3
        assert st._find_closest_zero_crossing(seg, 5, 20) in (3, 4)

    def test_no_crossing_returns_center(self, tmp_path):
        st = SilenceAndStabAdjustmentStage(working_dir=str(tmp_path))
        assert (
            st._find_closest_zero_crossing(np.ones(20), 5, 20) == 5
        )


class TestDenoisingVst3:
    def test_vst3_chain_called(self, tmp_path):
        src = _wav(tmp_path, np.zeros(1000))
        ev = _eval()
        ev.denoising_recommended = True
        stage = DenoisingStage(
            working_dir=str(tmp_path / "wd"),
            config={"vst3_path": "/p.vst3", "vst3_settings": {"a": 1}},
        )
        with patch(
            f"{MOD}.execute_stage_chain",
            return_value=np.zeros(1000),
        ) as esc:
            out = stage.process(src, ev)
        chain = esc.call_args.kwargs["chain_definition"]
        assert chain == [
            {
                "stage_name": "vst3_plugin",
                "params": {
                    "plugin_path": "/p.vst3",
                    "plugin_settings": {"a": 1},
                },
            }
        ]
        assert esc.call_args.kwargs["context"] == {"sample_rate": SR}
        assert esc.call_args.kwargs["initial_data_type"] == "audio_buffer_mono"
        assert os.path.basename(out) == "in_denoised_vst.wav"
        assert os.path.exists(out)

    def test_vst3_failure_falls_back(self, tmp_path):
        src = _wav(tmp_path, np.zeros(1000))
        ev = _eval()
        ev.denoising_recommended = True
        stage = DenoisingStage(
            working_dir=str(tmp_path / "wd"),
            config={"vst3_path": "/p.vst3"},
        )
        with patch(
            f"{MOD}.execute_stage_chain", side_effect=RuntimeError("vst boom")
        ):
            out = stage.process(src, ev)
        assert os.path.basename(out) == "in_denoised_failed.wav"
        assert os.path.exists(out)


class TestClickPopVst3:
    def test_vst3_chain_called(self, tmp_path):
        src = _wav(tmp_path, np.zeros(1000))
        ev = _eval()
        ev.click_pop_detected = True
        stage = ClickPopRemovalStage(
            working_dir=str(tmp_path / "wd"),
            config={"vst3_path": "/p.vst3", "vst3_settings": {"a": 1}},
        )
        with patch(
            f"{MOD}.execute_stage_chain", return_value=np.zeros(1000)
        ) as esc:
            out = stage.process(src, ev)
        assert esc.call_args.kwargs["chain_definition"] == [
            {
                "stage_name": "vst3_plugin",
                "params": {
                    "plugin_path": "/p.vst3",
                    "plugin_settings": {"a": 1},
                },
            }
        ]
        assert esc.call_args.kwargs["initial_data_type"] == "audio_buffer_mono"
        assert esc.call_args.kwargs["context"] == {"sample_rate": SR}
        assert os.path.basename(out) == "in_clickremoved_vst.wav"

    def test_vst3_failure_falls_back(self, tmp_path):
        src = _wav(tmp_path, np.zeros(1000))
        ev = _eval()
        ev.click_pop_detected = True
        stage = ClickPopRemovalStage(
            working_dir=str(tmp_path / "wd"),
            config={"vst3_path": "/p.vst3"},
        )
        with patch(
            f"{MOD}.execute_stage_chain", side_effect=RuntimeError("vst boom")
        ):
            out = stage.process(src, ev)
        assert os.path.basename(out) == "in_clickremoved_failed.wav"


class TestSilenceAdjustment:
    def test_read_error_falls_back(self, tmp_path):
        src = _wav(tmp_path, np.zeros(100))
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        with patch(
            f"{MOD}.soundfile.read", side_effect=OSError("bad wav")
        ):
            out = stage.process(src, _eval())
        assert os.path.basename(out) == "in_adjustment_failed_load.wav"

    def test_no_stabs_copies(self, tmp_path):
        src = _wav(tmp_path, np.zeros(100))
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        out = stage.process(src, _eval(stabs=[]))
        assert os.path.basename(out) == "in_adjusted_no_stabs.wav"

    def test_single_stab_no_silence(self, tmp_path):
        src = _wav(tmp_path, np.zeros(SR))
        stabs = [AnalyzedVocalStab(start_sample=0, end_sample=1000)]
        ev = _eval(stabs=stabs)
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        out = stage.process(src, ev)
        y, _ = soundfile.read(out)
        assert ev.average_silence_between_stabs_ms is None
        # exactly the stab samples; no appended silence
        assert len(y) == 1000

    def test_zero_length_stab_skipped(self, tmp_path):
        src = _wav(tmp_path, np.zeros(SR))
        stabs = [
            AnalyzedVocalStab(start_sample=500, end_sample=500),  # zero len
            AnalyzedVocalStab(start_sample=0, end_sample=100),
        ]
        ev = _eval(stabs=stabs)
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        out = stage.process(src, ev)
        y, _ = soundfile.read(out)
        # only the valid stab is kept
        assert len(ev.stabs) == 1
        assert len(y) == 100

    def test_offsets_are_contiguous(self, tmp_path):
        src = _wav(tmp_path, np.zeros(SR))
        stabs = [
            AnalyzedVocalStab(start_sample=0, end_sample=100),
            AnalyzedVocalStab(start_sample=200, end_sample=400),
        ]
        ev = _eval(stabs=stabs)
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        stage.process(src, ev)
        s = ev.stabs
        assert s[0].start_sample == 0
        assert s[0].end_sample == 100
        silence = int((75.0 / 1000.0) * SR)
        assert s[1].start_sample == 100 + silence
        assert s[1].end_sample == 100 + silence + 200
        assert ev.average_silence_between_stabs_ms == 75.0

    def test_issues_and_flags(self, tmp_path):
        src = _wav(tmp_path, np.zeros(SR))
        stabs = [AnalyzedVocalStab(start_sample=0, end_sample=100)]
        ev = _eval(stabs=stabs)
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        stage.process(src, ev)
        assert ev.stabs[0].has_clean_start_zero_crossing is True
        assert ev.stabs[0].has_clean_end_zero_crossing is True
        assert (
            "[SilenceAndStabAdjustmentStage] Stabs adjusted and silences "
            "enforced." in ev.issues
        )


class TestMetadataComment:
    def _run(self, tmp_path, ev):
        src = _wav(tmp_path, np.zeros(1000))
        stage = MetadataUpdateStage(working_dir=str(tmp_path / "wd"))
        out = stage.process(src, ev)
        from src.utils import soundfile_utils

        return soundfile_utils.read_standard_metadata(out)["comment"]

    def test_no_tempo_no_key_no_stabs(self, tmp_path):
        c = self._run(tmp_path, _eval())
        assert "Tempo: Not estimated or found in source metadata." in c
        assert "Key: Not estimated or found in source metadata." in c
        assert "  No stab information available or processed." in c
        assert "Evaluation Issues:" not in c

    def test_issue_truncated_at_100(self, tmp_path):
        ev = _eval()
        ev.issues.append("x" * 150)
        c = self._run(tmp_path, ev)
        assert "  - " + "x" * 100 + "..." in c
        assert "x" * 101 not in c

    def test_stab_label_none_shows_na(self, tmp_path):
        ev = _eval(stabs=[AnalyzedVocalStab(start_sample=1, end_sample=2)])
        c = self._run(tmp_path, ev)
        assert "Label='N/A'" in c

    def test_metadata_write_failure_adds_issue(self, tmp_path):
        src = _wav(tmp_path, np.zeros(1000))
        ev = _eval()
        stage = MetadataUpdateStage(working_dir=str(tmp_path / "wd"))
        with patch(
            f"{MOD}.soundfile_utils.write_standard_metadata",
            return_value=False,
        ):
            stage.process(src, ev)
        assert (
            "[MetadataUpdateStage] Failed to write all standard "
            "metadata tags." in ev.issues
        )


class TestWorkflow:
    def test_missing_input_raises(self, tmp_path):
        wf = VocalChopPerfectionWorkflow(
            "/nonexistent/x.wav", _eval()
        )
        with pytest.raises(FileNotFoundError):
            wf.run(str(tmp_path))

    def test_stage_config_routing(self, tmp_path, mocker):
        src = _wav(tmp_path, np.zeros(100))
        cfg = {"DenoisingStage": {"vst3_path": "/p.vst3"}}
        wf = VocalChopPerfectionWorkflow(src, _eval(), config=cfg)
        seen = {}
        real_init = DenoisingStage.__init__

        def spy(self, working_dir, config=None):
            seen["config"] = config
            return real_init(self, working_dir, config=config)

        mocker.patch.object(DenoisingStage, "__init__", spy)
        mocker.patch.object(
            DenoisingStage, "process", return_value=src
        )
        mocker.patch.object(
            ClickPopRemovalStage, "process", return_value=src
        )
        mocker.patch.object(
            SilenceAndStabAdjustmentStage, "process", return_value=src
        )
        mocker.patch.object(
            MetadataUpdateStage, "process", return_value=src
        )
        wf.run(str(tmp_path))
        assert seen["config"] == {"vst3_path": "/p.vst3"}

    def test_stage_error_halts(self, tmp_path, mocker):
        src = _wav(tmp_path, np.zeros(100))
        wf = VocalChopPerfectionWorkflow(src, _eval())
        mocker.patch.object(
            DenoisingStage, "process", return_value=src
        )
        mocker.patch.object(
            ClickPopRemovalStage,
            "process",
            side_effect=RuntimeError("boom"),
        )
        md = mocker.patch.object(MetadataUpdateStage, "process")
        out, _wdir = wf.run(str(tmp_path))
        # halted: returns last good path, later stages never ran
        assert out == src
        md.assert_not_called()

    def test_final_copy_error_returns_intermediate(self, tmp_path, mocker):
        src = _wav(tmp_path, np.zeros(100))
        wf = VocalChopPerfectionWorkflow(src, _eval())
        for cls in (
            DenoisingStage,
            ClickPopRemovalStage,
            SilenceAndStabAdjustmentStage,
            MetadataUpdateStage,
        ):
            mocker.patch.object(cls, "process", return_value=src)
        mocker.patch(
            f"{MOD}.shutil.copy", side_effect=OSError("copy fail")
        )
        out, _wdir = wf.run(str(tmp_path))
        assert out == src  # returns last stage output, not perfected path


class TestAbstractAndNaming:
    def test_processing_stage_is_abstract(self, tmp_path):
        with pytest.raises(TypeError):
            ProcessingStage(working_dir=str(tmp_path))

    def test_stage_names(self, tmp_path):
        assert (
            DenoisingStage(working_dir=str(tmp_path)).stage_name
            == "DenoisingStage"
        )
        assert (
            ClickPopRemovalStage(working_dir=str(tmp_path)).stage_name
            == "ClickPopRemovalStage"
        )
        assert (
            SilenceAndStabAdjustmentStage(
                working_dir=str(tmp_path)
            ).stage_name
            == "SilenceAndStabAdjustmentStage"
        )
        assert (
            MetadataUpdateStage(working_dir=str(tmp_path)).stage_name
            == "MetadataUpdateStage"
        )

    def test_default_stage_name_is_classname(self, tmp_path):
        assert _Stage(working_dir=str(tmp_path)).stage_name == "_Stage"
        assert (
            _Stage(working_dir=str(tmp_path), stage_name="custom").stage_name
            == "custom"
        )

    def test_working_dir_created(self, tmp_path):
        wd = tmp_path / "deep" / "wd"
        _Stage(working_dir=str(wd))
        assert wd.is_dir()


class TestLogText:
    def test_save_and_fallback_logs(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(50), name="src.wav")
        st = _Stage(working_dir=str(tmp_path / "wd"))
        with caplog.at_level(logging.INFO, logger=MOD):
            st._save_intermediate(np.zeros(10), SR, src, "adjusted")
        assert any(
            r.getMessage().startswith("[_Stage] Saved intermediate file:")
            for r in caplog.records
        )
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=MOD), patch(
            f"{MOD}.soundfile.write", side_effect=OSError("disk full")
        ):
            st._save_intermediate(np.zeros(10), SR, src, "adjusted")
        assert any(
            r.getMessage().startswith("[_Stage] Error saving intermediate file")
            for r in caplog.records
        )
        assert any(
            r.getMessage().startswith("[_Stage] Copied original to")
            and r.getMessage().endswith("as fallback.")
            for r in caplog.records
        )

    def test_copy_logs(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(50))
        st = _Stage(working_dir=str(tmp_path / "wd"))
        with caplog.at_level(logging.INFO, logger=MOD):
            st._copy_with_suffix(src, "adjusted")
        assert any(
            r.getMessage().startswith("[_Stage] Copied file to:")
            for r in caplog.records
        )
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=MOD):
            st._copy_with_suffix("/nope/x.wav", "adjusted")
        assert any(
            r.getMessage().startswith("[_Stage] Error copying file")
            for r in caplog.records
        )
        caplog.clear()
        wd = tmp_path / "wd2"
        wd.mkdir()
        same = _wav(wd, np.zeros(5), name="z_adjusted.wav")
        st2 = _Stage(working_dir=str(wd))
        with caplog.at_level(logging.DEBUG, logger=MOD):
            st2._copy_with_suffix(same, "adjusted")
        assert any(
            "no copy needed" in r.getMessage() and r.getMessage().startswith("[_Stage]")
            for r in caplog.records
        )

    def test_processing_and_recommendation_logs(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        ev = _eval()
        st = DenoisingStage(working_dir=str(tmp_path / "wd"))
        with caplog.at_level(logging.INFO, logger=MOD):
            st.process(src, ev)
        assert any(
            r.getMessage().startswith("[DenoisingStage] Processing")
            for r in caplog.records
        )
        assert any(
            r.getMessage().startswith("[DenoisingStage] Denoising not recommended")
            for r in caplog.records
        )
        caplog.clear()
        ev.denoising_recommended = True
        with caplog.at_level(logging.INFO, logger=MOD):
            st.process(src, ev)
        assert any(
            r.getMessage().startswith("[DenoisingStage] Denoising recommended for")
            for r in caplog.records
        )
        assert any(
            r.getMessage().startswith("[DenoisingStage] Denoising recommended but no VST3 plugin configured")
            for r in caplog.records
        )

    def test_clickpop_logs(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        ev = _eval()
        st = ClickPopRemovalStage(working_dir=str(tmp_path / "wd"))
        with caplog.at_level(logging.INFO, logger=MOD):
            st.process(src, ev)
        assert any(
            r.getMessage().startswith("[ClickPopRemovalStage] No clicks/pops detected")
            for r in caplog.records
        )
        caplog.clear()
        ev.click_pop_detected = True
        with caplog.at_level(logging.INFO, logger=MOD):
            st.process(src, ev)
        assert any(
            r.getMessage()
            == f"[ClickPopRemovalStage] Click/pop removal recommended for {src}."
            for r in caplog.records
        )
        assert any(
            r.getMessage().startswith("[ClickPopRemovalStage] Click/pop removal recommended but no VST3 plugin configured")
            for r in caplog.records
        )

    def test_vst3_logs(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        ev = _eval()
        ev.denoising_recommended = True
        st = DenoisingStage(
            working_dir=str(tmp_path / "wd"),
            config={"vst3_path": "/p.vst3"},
        )
        with caplog.at_level(logging.INFO, logger=MOD), patch(
            f"{MOD}.execute_stage_chain", return_value=np.zeros(100)
        ):
            st.process(src, ev)
        assert any(
            r.getMessage() == "[DenoisingStage] Using VST3 plugin for denoising: /p.vst3"
            for r in caplog.records
        )
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=MOD), patch(
            f"{MOD}.execute_stage_chain", side_effect=RuntimeError("x")
        ):
            st.process(src, ev)
        assert any(
            r.getMessage().startswith("[DenoisingStage] VST3 denoising failed")
            for r in caplog.records
        )


class TestStereoMonoConversion:
    def test_denoise_converts_stereo_to_mono(self, tmp_path):
        stereo = np.stack(
            [np.ones(500) * 0.5, np.ones(500) * 0.25], axis=1
        )
        p = tmp_path / "stereo.wav"
        soundfile.write(str(p), stereo.astype(np.float32), SR)
        ev = _eval()
        ev.denoising_recommended = True
        st = DenoisingStage(
            working_dir=str(tmp_path / "wd"),
            config={"vst3_path": "/p.vst3"},
        )
        with patch(
            f"{MOD}.execute_stage_chain", return_value=np.zeros(500)
        ) as esc:
            st.process(str(p), ev)
        sent = esc.call_args.kwargs["initial_data"]
        assert sent.ndim == 1
        assert np.allclose(sent, 0.375)  # mean of 0.5 and 0.25

    def test_clickpop_converts_stereo_to_mono(self, tmp_path):
        stereo = np.stack(
            [np.ones(500) * 0.5, np.ones(500) * 0.25], axis=1
        )
        p = tmp_path / "stereo.wav"
        soundfile.write(str(p), stereo.astype(np.float32), SR)
        ev = _eval()
        ev.click_pop_detected = True
        st = ClickPopRemovalStage(
            working_dir=str(tmp_path / "wd"),
            config={"vst3_path": "/p.vst3"},
        )
        with patch(
            f"{MOD}.execute_stage_chain", return_value=np.zeros(500)
        ) as esc:
            st.process(str(p), ev)
        sent = esc.call_args.kwargs["initial_data"]
        assert sent.ndim == 1
        assert np.allclose(sent, 0.375)


class TestZCFindBoundaries:
    def _st(self, tmp_path):
        return SilenceAndStabAdjustmentStage(working_dir=str(tmp_path))

    def test_window_bounds_start_exact(self, tmp_path):
        # crossing strictly at index 0: `max(0,` -> `max(1,` clips it out.
        st = self._st(tmp_path)
        seg = np.ones(30)
        seg[0] = -1  # sign change between 0 and 1 -> zc[0]
        assert st._find_closest_zero_crossing(seg, 2, 10) == 1

    def test_window_start_half_width_exact(self, tmp_path):
        # crossing at 45/46 inside real window [45,60) but outside the
        # mutant //3 window [47,60).
        st = self._st(tmp_path)
        seg = np.ones(100)
        seg[45] = -1
        assert st._find_closest_zero_crossing(seg, 50, 10) == 46

    def test_window_end_plus_not_minus(self, tmp_path):
        # crossing past center: `+` -> `-` makes the window empty.
        st = self._st(tmp_path)
        seg = np.ones(100)
        seg[52] = -1
        assert st._find_closest_zero_crossing(seg, 50, 10) == 52

    def test_window_end_half_width_exact(self, tmp_path):
        # crossing at 54/55: inside real end c+5=55, outside mutant c+3=53.
        st = self._st(tmp_path)
        seg = np.ones(100)
        seg[54] = -1
        assert st._find_closest_zero_crossing(seg, 50, 10) == 54

    def test_center_arithmetic_exact(self, tmp_path):
        # `center - start` vs `center + start`: pick the crossing nearest
        # the true center among several in the window.
        st = self._st(tmp_path)
        seg = np.array(
            [1.0] * 20 + [-1.0] * 20 + [1.0] * 20
        )  # sign changes at 19->20 and 39->40
        assert st._find_closest_zero_crossing(seg, 40, 40) == 40

    def test_suffix_stripping_copy(self, tmp_path):
        src = _wav(tmp_path, np.zeros(10), name="base_denoised.wav")
        st = _Stage(working_dir=str(tmp_path / "wd"))
        out = st._copy_with_suffix(src, "next")
        assert os.path.basename(out) == "base_next.wav"

    def test_recreate_working_dir(self, tmp_path):
        wd = tmp_path / "wd"
        _Stage(working_dir=str(wd))
        _Stage(working_dir=str(wd))  # exist_ok=True must hold

    def test_clickpop_processing_and_vst3_logs(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        ev = _eval()
        ev.click_pop_detected = True
        st = ClickPopRemovalStage(
            working_dir=str(tmp_path / "wd"),
            config={"vst3_path": "/p.vst3"},
        )
        with caplog.at_level(logging.INFO, logger=MOD), patch(
            f"{MOD}.execute_stage_chain", return_value=np.zeros(100)
        ):
            st.process(src, ev)
        assert any(
            r.getMessage().startswith("[ClickPopRemovalStage] Processing")
            for r in caplog.records
        )
        assert any(
            r.getMessage()
            == "[ClickPopRemovalStage] Using VST3 plugin for click removal: /p.vst3"
            for r in caplog.records
        )
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=MOD), patch(
            f"{MOD}.execute_stage_chain", side_effect=RuntimeError("x")
        ):
            st.process(src, ev)
        assert any(
            r.getMessage().startswith(
                "[ClickPopRemovalStage] VST3 click removal failed"
            )
            for r in caplog.records
        )


class TestClickPopVst3Chain:
    """Pin the exact stage-chain contract for ClickPopRemovalStage."""

    def _run(self, tmp_path, ev, config, side_effect=None, stereo=False):
        src = _wav(
            tmp_path,
            np.zeros((100, 2)) if stereo else np.zeros(100),
            name="in.wav",
        )
        st = ClickPopRemovalStage(
            working_dir=str(tmp_path / "wd"), config=config
        )
        with patch(
            f"{MOD}.execute_stage_chain",
            return_value=np.zeros(50),
            side_effect=side_effect,
        ) as chain:
            out = st.process(src, ev)
        return out, chain

    def test_chain_kwargs_exact(self, tmp_path):
        ev = _eval()
        ev.click_pop_detected = True
        out, chain = self._run(
            tmp_path,
            ev,
            {"vst3_path": "/p.vst3", "vst3_settings": {"mix": 0.5}},
        )
        kwargs = chain.call_args.kwargs
        assert kwargs["initial_data_type"] == "audio_buffer_mono"
        assert kwargs["context"] == {"sample_rate": SR}
        assert kwargs["chain_definition"] == [
            {
                "stage_name": "vst3_plugin",
                "params": {
                    "plugin_path": "/p.vst3",
                    "plugin_settings": {"mix": 0.5},
                },
            }
        ]
        assert os.path.basename(out) == "in_clickremoved_vst.wav"

    def test_chain_default_settings_empty_dict(self, tmp_path):
        ev = _eval()
        ev.click_pop_detected = True
        _, chain = self._run(tmp_path, ev, {"vst3_path": "/p.vst3"})
        assert chain.call_args.kwargs["chain_definition"][0]["params"][
            "plugin_settings"
        ] == {}

    def test_chain_gets_mono_mean(self, tmp_path):
        ev = _eval()
        ev.click_pop_detected = True
        _, chain = self._run(
            tmp_path, ev, {"vst3_path": "/p.vst3"}, stereo=True
        )
        data = chain.call_args.kwargs["initial_data"]
        assert data.ndim == 1

    def test_vst3_failure_copies_failed_suffix(self, tmp_path, caplog):
        import logging

        ev = _eval()
        ev.click_pop_detected = True
        with caplog.at_level(logging.INFO, logger=MOD):
            out, _ = self._run(
                tmp_path,
                ev,
                {"vst3_path": "/p.vst3"},
                side_effect=RuntimeError("vst boom"),
            )
        assert os.path.basename(out) == "in_clickremoved_failed.wav"
        assert any(
            r.getMessage()
            == "[ClickPopRemovalStage] VST3 click removal failed: vst boom"
            for r in caplog.records
        )

    def test_detected_no_vst3_returns_input(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        ev = _eval()
        ev.click_pop_detected = True
        st = ClickPopRemovalStage(working_dir=str(tmp_path / "wd"))
        with caplog.at_level(logging.WARNING, logger=MOD):
            out = st.process(src, ev)
        assert out == src
        assert any(
            r.getMessage()
            == "[ClickPopRemovalStage] Click/pop removal recommended but no "
            "VST3 plugin configured; leaving " + src + " unchanged."
            for r in caplog.records
        )

    def test_not_detected_returns_input(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        ev = _eval()
        st = ClickPopRemovalStage(working_dir=str(tmp_path / "wd"))
        with caplog.at_level(logging.INFO, logger=MOD):
            out = st.process(src, ev)
        assert out == src
        assert any(
            r.getMessage()
            == "[ClickPopRemovalStage] No clicks/pops detected or "
            "recommendation for " + src + ". Skipping."
            for r in caplog.records
        )


class TestDenoiseVst3Chain:
    """Pin the exact stage-chain contract for DenoisingStage."""

    def test_chain_kwargs_exact(self, tmp_path):
        src = _wav(tmp_path, np.zeros(100))
        ev = _eval()
        ev.denoising_recommended = True
        st = DenoisingStage(
            working_dir=str(tmp_path / "wd"),
            config={"vst3_path": "/d.vst3", "vst3_settings": {"strength": 2}},
        )
        with patch(
            f"{MOD}.execute_stage_chain", return_value=np.zeros(50)
        ) as chain:
            out = st.process(src, ev)
        kwargs = chain.call_args.kwargs
        assert kwargs["initial_data_type"] == "audio_buffer_mono"
        assert kwargs["context"] == {"sample_rate": SR}
        assert kwargs["chain_definition"] == [
            {
                "stage_name": "vst3_plugin",
                "params": {
                    "plugin_path": "/d.vst3",
                    "plugin_settings": {"strength": 2},
                },
            }
        ]
        assert os.path.basename(out) == "in_denoised_vst.wav"

    def test_no_vst3_warning_exact(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        ev = _eval()
        ev.denoising_recommended = True
        st = DenoisingStage(working_dir=str(tmp_path / "wd"))
        with caplog.at_level(logging.WARNING, logger=MOD):
            out = st.process(src, ev)
        assert out == src
        assert any(
            r.getMessage()
            == "[DenoisingStage] Denoising recommended but no VST3 plugin "
            "configured; leaving " + src + " unchanged."
            for r in caplog.records
        )

    def test_not_recommended_returns_input(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        st = DenoisingStage(working_dir=str(tmp_path / "wd"))
        with caplog.at_level(logging.INFO, logger=MOD):
            out = st.process(src, _eval())
        assert out == src
        assert any(
            r.getMessage()
            == "[DenoisingStage] Denoising not recommended for "
            + src
            + ". Skipping."
            for r in caplog.records
        )


class TestSilenceAdjustmentInternals:
    """Pin ZC-search window bounds, boundary clamps, and recovery math."""

    def _stage(self, tmp_path):
        return SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )

    def test_zc_window_bounds_exact(self, tmp_path, mocker):
        src = _wav(tmp_path, np.zeros(1000))
        stabs = [AnalyzedVocalStab(start_sample=400, end_sample=500)]
        ev = _eval(stabs=stabs)
        stage = self._stage(tmp_path)
        audio, _ = soundfile.read(src, dtype="float64")
        spy = mocker.patch.object(
            stage,
            "_find_closest_zero_crossing",
            side_effect=lambda seg, center, w: center,
        )
        stage.process(src, ev)
        assert spy.call_count == 2
        # zc_search_samples = int(10/1000 * 44100) = 441; half = 220
        c1 = spy.call_args_list[0].args
        np.testing.assert_array_equal(c1[0], audio[180:620])
        assert c1[1] == 220 and c1[2] == 441
        c2 = spy.call_args_list[1].args
        np.testing.assert_array_equal(c2[0], audio[280:720])
        assert c2[1] == 220 and c2[2] == 441

    def test_stab_clamped_to_audio_bounds(self, tmp_path, mocker):
        src = _wav(tmp_path, np.zeros(1000))
        stabs = [AnalyzedVocalStab(start_sample=-50, end_sample=5000)]
        ev = _eval(stabs=stabs)
        stage = self._stage(tmp_path)
        mocker.patch.object(
            stage,
            "_find_closest_zero_crossing",
            side_effect=lambda seg, center, w: center,
        )
        out = stage.process(src, ev)
        y, _ = soundfile.read(out)
        assert len(y) == 1000  # clamped to [0, 1000]

    def test_zc_adjustment_moves_boundaries(self, tmp_path, mocker):
        src = _wav(tmp_path, np.zeros(1000))
        stabs = [AnalyzedVocalStab(start_sample=400, end_sample=500)]
        ev = _eval(stabs=stabs)
        stage = self._stage(tmp_path)
        mocker.patch.object(
            stage, "_find_closest_zero_crossing", side_effect=[10, 20]
        )
        out = stage.process(src, ev)
        y, _ = soundfile.read(out)
        # start = 180+10 = 190, end = 280+20 = 300
        assert len(y) == 110
        assert ev.stabs[0].duration_ms == pytest.approx(
            (300 - 190) / SR * 1000
        )

    def test_collapse_recovers_with_1pct_sr(self, tmp_path, mocker):
        src = _wav(tmp_path, np.zeros(50000))
        stabs = [AnalyzedVocalStab(start_sample=40000, end_sample=40010)]
        ev = _eval(stabs=stabs)
        stage = self._stage(tmp_path)
        # start window begin=39780 -> +440 => start=40220
        # end window begin=39790 -> +0 => end=39790 (collapsed)
        mocker.patch.object(
            stage, "_find_closest_zero_crossing", side_effect=[440, 0]
        )
        out = stage.process(src, ev)
        y, _ = soundfile.read(out)
        assert len(y) == int(0.01 * SR)

    def test_unrecoverable_collapse_skips_only_that_stab(
        self, tmp_path, mocker, caplog
    ):
        import logging

        src = _wav(tmp_path, np.zeros(50), sr=1000)
        stabs = [
            AnalyzedVocalStab(start_sample=48, end_sample=49),
            AnalyzedVocalStab(start_sample=0, end_sample=10),
        ]
        ev = _eval(stabs=stabs)
        stage = self._stage(tmp_path)
        # zc_search_samples = int(10/1000*1000) = 10, half = 5
        # stab0: start_win [43,50) c=5 -> return 10 => start=53
        #        end_win [44,50) c=5 -> return 0 => end=44 (collapsed)
        #        recovery: end = min(53 + int(0.01*1000), 50) = 50 <= 53
        mocker.patch.object(
            stage, "_find_closest_zero_crossing", side_effect=[10, 0, 0, 5]
        )
        with caplog.at_level(logging.WARNING, logger=MOD):
            out = stage.process(src, ev)
        assert any(
            r.getMessage()
            == "[SilenceAndStabAdjustmentStage] Stab 1 collapsed or invalid "
            "after ZC adjustment. Skipping."
            for r in caplog.records
        )
        y, _ = soundfile.read(out)
        assert len(ev.stabs) == 1
        assert len(y) == 10

    def test_all_stabs_skipped_copies_input(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(200))
        stabs = [AnalyzedVocalStab(start_sample=50, end_sample=50)]
        ev = _eval(stabs=stabs)
        stage = self._stage(tmp_path)
        with caplog.at_level(logging.INFO, logger=MOD):
            out = stage.process(src, ev)
        y, _ = soundfile.read(out)
        assert len(y) == 200  # plain copy of the input
        assert ev.stabs == []
        assert ev.average_silence_between_stabs_ms is None
        assert any(
            r.getMessage()
            == "[SilenceAndStabAdjustmentStage] No segments processed. "
            "Output is copy of input."
            for r in caplog.records
        )

    def test_zero_length_warning_text_exact(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(200))
        stabs = [AnalyzedVocalStab(start_sample=60, end_sample=60)]
        ev = _eval(stabs=stabs)
        stage = self._stage(tmp_path)
        with caplog.at_level(logging.WARNING, logger=MOD):
            stage.process(src, ev)
        assert any(
            r.getMessage()
            == "[SilenceAndStabAdjustmentStage] Stab 1 has zero or negative "
            "length after boundary correction. Original start: 60, end: 60. "
            "Skipping."
            for r in caplog.records
        )

    def test_exact_output_length_two_stabs(self, tmp_path, mocker):
        src = _wav(tmp_path, np.zeros(SR))
        stabs = [
            AnalyzedVocalStab(start_sample=0, end_sample=100),
            AnalyzedVocalStab(start_sample=200, end_sample=400),
        ]
        ev = _eval(stabs=stabs)
        stage = self._stage(tmp_path)
        mocker.patch.object(
            stage,
            "_find_closest_zero_crossing",
            side_effect=lambda seg, center, w: center,
        )
        out = stage.process(src, ev)
        y, _ = soundfile.read(out)
        silence = int(75.0 / 1000.0 * SR)
        assert len(y) == 100 + silence + 200  # no trailing silence

    def test_updated_stab_fields_exact(self, tmp_path, mocker):
        src = _wav(tmp_path, np.zeros(SR))
        stab = AnalyzedVocalStab(
            start_sample=0, end_sample=200, label="kick", issues=["clipped"]
        )
        ev = _eval(stabs=[stab])
        stage = self._stage(tmp_path)
        mocker.patch.object(
            stage,
            "_find_closest_zero_crossing",
            side_effect=lambda seg, center, w: center,
        )
        stage.process(src, ev)
        s = ev.stabs[0]
        assert s.label == "kick"
        assert s.issues == ["clipped"]
        assert s.duration_ms == pytest.approx(200 / SR * 1000)

    def test_read_dtype_float64_and_mono(self, tmp_path):
        src = _wav(tmp_path, np.zeros((200, 2)))
        stabs = [AnalyzedVocalStab(start_sample=0, end_sample=200)]
        ev = _eval(stabs=stabs)
        stage = self._stage(tmp_path)
        out = stage.process(src, ev)
        y, _ = soundfile.read(out)
        assert len(y) == 200

    def test_processing_log_exact(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        stage = self._stage(tmp_path)
        with caplog.at_level(logging.INFO, logger=MOD):
            stage.process(src, _eval())
        assert any(
            r.getMessage()
            == f"[SilenceAndStabAdjustmentStage] Processing {src}..."
            for r in caplog.records
        )

    def test_error_log_exact(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        stage = self._stage(tmp_path)
        with caplog.at_level(logging.INFO, logger=MOD), patch(
            f"{MOD}.soundfile.read", side_effect=OSError("bad wav")
        ):
            stage.process(src, _eval())
        assert any(
            r.getMessage()
            == "[SilenceAndStabAdjustmentStage] Error reading audio file "
            + src
            + ": bad wav"
            for r in caplog.records
        )


class TestMetadataExact:
    """Pin the exact metadata call contract."""

    def _capture(self, tmp_path, ev):
        src = _wav(tmp_path, np.zeros(100))
        stage = MetadataUpdateStage(working_dir=str(tmp_path / "wd"))
        with patch(
            f"{MOD}.soundfile_utils.write_standard_metadata",
            return_value=True,
        ) as w:
            out = stage.process(src, ev)
        return out, w.call_args.kwargs

    def test_output_name_and_call_kwargs(self, tmp_path):
        out, kwargs = self._capture(tmp_path, _eval())
        assert os.path.basename(out) == "in_meta_updated.wav"
        assert kwargs["file_path"] == out
        assert kwargs["software"] == "Vocal Chop Perfectioner v0.1"
        assert "Processed by VocalChopPerfectionWorkflow." in kwargs[
            "comment"
        ]

    def test_comment_full_text(self, tmp_path):
        ev = _eval(
            stabs=[
                AnalyzedVocalStab(
                    start_sample=0,
                    end_sample=441,
                    duration_ms=10.0,
                    label="kick",
                )
            ]
        )
        ev.tempo = 120.5
        ev.key = "Am"
        _, kwargs = self._capture(tmp_path, ev)
        c = kwargs["comment"]
        assert "Estimated Tempo: 120.50 BPM" in c
        assert "Key: Am" in c
        assert (
            "  Stab 1: Start=0, End=441, Duration=10.00ms, Label='kick'" in c
        )

    def test_issue_exactly_100_no_ellipsis(self, tmp_path):
        ev = _eval()
        ev.issues.append("x" * 100)
        _, kwargs = self._capture(tmp_path, ev)
        assert "  - " + "x" * 100 + "\n" in kwargs["comment"] + "\n" or (
            kwargs["comment"].endswith("x" * 100)
        )
        assert "x" * 100 + "..." not in kwargs["comment"]

    def test_success_log_exact(self, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.INFO, logger=MOD):
            out, _ = self._capture(tmp_path, _eval())
        assert any(
            r.getMessage()
            == "[MetadataUpdateStage] Standard metadata (comment, software) "
            "written to " + out + "."
            for r in caplog.records
        )

    def test_failure_warning_exact(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        stage = MetadataUpdateStage(working_dir=str(tmp_path / "wd"))
        with caplog.at_level(logging.WARNING, logger=MOD), patch(
            f"{MOD}.soundfile_utils.write_standard_metadata",
            return_value=False,
        ):
            out = stage.process(src, _eval())
        assert any(
            r.getMessage()
            == "[MetadataUpdateStage] Failed to write some or all standard "
            "metadata to " + out + "."
            for r in caplog.records
        )


class TestWorkflowInternals:
    """Pin VocalChopPerfectionWorkflow.run's orchestration contract."""

    def _stub_all(self, mocker, ret="x"):
        for cls in (
            DenoisingStage,
            ClickPopRemovalStage,
            SilenceAndStabAdjustmentStage,
            MetadataUpdateStage,
        ):
            mocker.patch.object(cls, "process", return_value=ret)

    def test_missing_input_message(self, tmp_path):
        wf = VocalChopPerfectionWorkflow("/nonexistent/x.wav", _eval())
        with pytest.raises(
            FileNotFoundError,
            match=r"Initial file not found: /nonexistent/x\.wav",
        ):
            wf.run(str(tmp_path))

    def test_working_dir_and_final_name(self, tmp_path, mocker, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        wf = VocalChopPerfectionWorkflow(src, _eval())
        self._stub_all(mocker, ret=src)
        with caplog.at_level(logging.INFO, logger=MOD):
            out, wdir = wf.run(str(tmp_path))
        assert wdir == str(tmp_path / "in_processing_intermediates")
        assert os.path.isdir(wdir)
        assert out == str(tmp_path / "in_perfected.wav")
        msgs = [r.getMessage() for r in caplog.records]
        assert (
            f"Starting Vocal Chop Perfection Workflow for: {src}" in msgs
        )
        assert (
            f"Intermediate files will be stored in: {wdir}" in msgs
        )
        assert (
            f"Successfully perfected vocal chop. Final output: {out}"
            in msgs
        )
        assert msgs.count("Finished stage: DenoisingStage, output: " + src)

    def test_stage_gets_default_empty_config(self, tmp_path, mocker):
        src = _wav(tmp_path, np.zeros(100))
        wf = VocalChopPerfectionWorkflow(src, _eval())
        seen = {}

        real_init = ClickPopRemovalStage.__init__

        def spy(self, working_dir, config=None):
            seen["config"] = config
            seen["working_dir"] = working_dir
            return real_init(self, working_dir, config=config)

        mocker.patch.object(ClickPopRemovalStage, "__init__", spy)
        self._stub_all(mocker, ret=src)
        _out, wdir = wf.run(str(tmp_path))
        assert seen["config"] == {}
        assert seen["working_dir"] == wdir

    def test_halt_logs_exact(self, tmp_path, mocker, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        wf = VocalChopPerfectionWorkflow(src, _eval())
        mocker.patch.object(
            DenoisingStage, "process", side_effect=RuntimeError("kaboom")
        )
        with caplog.at_level(logging.INFO, logger=MOD):
            _out, _wdir = wf.run(str(tmp_path))
        msgs = [r.getMessage() for r in caplog.records]
        assert "Error during stage DenoisingStage: kaboom" in msgs
        assert (
            "Workflow halted due to error in stage DenoisingStage." in msgs
        )
        assert _out == src

    def test_final_copy_error_log_exact(self, tmp_path, mocker, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        wf = VocalChopPerfectionWorkflow(src, _eval())
        self._stub_all(mocker, ret=src)
        mocker.patch(
            f"{MOD}.shutil.copy", side_effect=OSError("copy fail")
        )
        with caplog.at_level(logging.INFO, logger=MOD):
            _out, _wdir = wf.run(str(tmp_path))
        msgs = [r.getMessage() for r in caplog.records]
        assert (
            "Error copying final perfected file from "
            + src
            + " to "
            + str(tmp_path / "in_perfected.wav")
            + ": copy fail"
            in msgs
        )
        assert _out == src


class TestSurvivorKills:
    """Targeted kills for mutants that survived earlier rounds."""

    def test_zc_crossing_beyond_window_ignored(self, tmp_path):
        # Crossing at 60 is outside center=50 +/- 5; `end` -> None would
        # extend the window and wrongly pick it.
        st = SilenceAndStabAdjustmentStage(working_dir=str(tmp_path))
        seg = np.ones(100)
        seg[60] = -1.0
        seg[61] = 1.0  # crossing reported at 61
        assert st._find_closest_zero_crossing(seg, 50, 10) == 50

    def test_zc_argmin_picks_nearest_not_smallest(self, tmp_path):
        # `zc - center` -> `zc + center` picks the smallest zc index.
        st = SilenceAndStabAdjustmentStage(working_dir=str(tmp_path))
        seg = np.array([1.0] * 6 + [-1.0] * 13 + [1.0] * 11)
        # crossings reported at 6 and 19; center 13 -> nearest is 19
        assert st._find_closest_zero_crossing(seg, 13, 60) == 19

    def test_adjustment_output_is_mono(self, tmp_path):
        src = _wav(tmp_path, np.zeros((300, 2)))
        stabs = [AnalyzedVocalStab(start_sample=0, end_sample=300)]
        ev = _eval(stabs=stabs)
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        out = stage.process(src, ev)
        y, _ = soundfile.read(out)
        assert y.ndim == 1
        assert len(y) == 300

    def test_no_stabs_log_exact(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        with caplog.at_level(logging.INFO, logger=MOD):
            stage.process(src, _eval(stabs=[]))
        assert any(
            r.getMessage()
            == "[SilenceAndStabAdjustmentStage] No stabs in "
            "evaluation_result. Skipping adjustment."
            for r in caplog.records
        )

    def test_stab_start_beyond_eof_clamped(self, tmp_path, mocker):
        src = _wav(tmp_path, np.zeros(1000))
        stabs = [AnalyzedVocalStab(start_sample=2000, end_sample=3000)]
        ev = _eval(stabs=stabs)
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        mocker.patch.object(
            stage,
            "_find_closest_zero_crossing",
            side_effect=lambda seg, center, w: center,
        )
        out = stage.process(src, ev)
        y, _ = soundfile.read(out)
        # start clamps to len-1 = 999, end to len = 1000 -> 1 sample
        assert len(y) == 1

    def test_zc_end_window_begin_at_zero(self, tmp_path, mocker):
        # `max(0,` -> `max(1,` on search_end_begin shifts the window by 1
        # when end_sample - w//2 < 0.
        src = _wav(tmp_path, np.zeros(1000))
        stabs = [AnalyzedVocalStab(start_sample=50, end_sample=200)]
        ev = _eval(stabs=stabs)
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        audio, _ = soundfile.read(src, dtype="float64")
        spy = mocker.patch.object(
            stage,
            "_find_closest_zero_crossing",
            side_effect=lambda seg, center, w: center,
        )
        stage.process(src, ev)
        end_call = spy.call_args_list[1].args
        np.testing.assert_array_equal(end_call[0], audio[0:420])
        assert end_call[1] == 200  # center = end - begin

    def test_post_zc_exact_collapse_skipped(self, tmp_path, mocker):
        # `<` vs `<=` after recovery: recovery end lands exactly on start
        # (start pushed to len(audio_data)); `<=` must still skip.
        src = _wav(tmp_path, np.zeros(1000))
        stabs = [AnalyzedVocalStab(start_sample=400, end_sample=500)]
        ev = _eval(stabs=stabs)
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        mocker.patch.object(
            stage, "_find_closest_zero_crossing", side_effect=[820, 0]
        )
        stage.process(src, ev)
        assert ev.stabs == []

    def test_second_stab_duration_exact(self, tmp_path, mocker):
        # `(end - start)` -> `(end + start)` only differs once the
        # running offset is nonzero.
        src = _wav(tmp_path, np.zeros(SR))
        stabs = [
            AnalyzedVocalStab(start_sample=0, end_sample=100),
            AnalyzedVocalStab(start_sample=200, end_sample=400),
        ]
        ev = _eval(stabs=stabs)
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        mocker.patch.object(
            stage,
            "_find_closest_zero_crossing",
            side_effect=lambda seg, center, w: center,
        )
        stage.process(src, ev)
        assert ev.stabs[1].duration_ms == pytest.approx(200 / SR * 1000)

    def test_single_stab_preserves_existing_avg(self, tmp_path, mocker):
        # `elif not updated_stabs_info` -> `elif updated_stabs_info`
        # would clobber a preset average for the single-stab path.
        src = _wav(tmp_path, np.zeros(SR))
        stabs = [AnalyzedVocalStab(start_sample=0, end_sample=100)]
        ev = _eval(stabs=stabs)
        ev.average_silence_between_stabs_ms = 42.0
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        mocker.patch.object(
            stage,
            "_find_closest_zero_crossing",
            side_effect=lambda seg, center, w: center,
        )
        stage.process(src, ev)
        assert ev.average_silence_between_stabs_ms == 42.0

    def test_adjusted_output_basename(self, tmp_path, mocker):
        src = _wav(tmp_path, np.zeros(SR))
        stabs = [AnalyzedVocalStab(start_sample=0, end_sample=100)]
        ev = _eval(stabs=stabs)
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        mocker.patch.object(
            stage,
            "_find_closest_zero_crossing",
            side_effect=lambda seg, center, w: center,
        )
        out = stage.process(src, ev)
        assert os.path.basename(out) == "in_adjusted.wav"

    def test_metadata_processing_log_exact(self, tmp_path, caplog):
        import logging

        src = _wav(tmp_path, np.zeros(100))
        stage = MetadataUpdateStage(working_dir=str(tmp_path / "wd"))
        with caplog.at_level(logging.INFO, logger=MOD):
            stage.process(src, _eval())
        assert any(
            r.getMessage()
            == f"[MetadataUpdateStage] Processing {src}..."
            for r in caplog.records
        )

    def test_comment_exact_full_text(self, tmp_path):
        ev = _eval(
            stabs=[
                AnalyzedVocalStab(
                    start_sample=0,
                    end_sample=441,
                    duration_ms=10.0,
                    label="kick",
                )
            ]
        )
        ev.tempo = 120.5
        ev.key = "Am"
        ev.issues.append("minor clip")
        src = _wav(tmp_path, np.zeros(100))
        stage = MetadataUpdateStage(working_dir=str(tmp_path / "wd"))
        with patch(
            f"{MOD}.soundfile_utils.write_standard_metadata",
            return_value=True,
        ) as w:
            stage.process(src, ev)
        expected = (
            "Processed by VocalChopPerfectionWorkflow.\n"
            "Estimated Tempo: 120.50 BPM\n"
            "Key: Am\n"
            "\nStab Information:\n"
            "  Stab 1: Start=0, End=441, Duration=10.00ms, Label='kick'\n"
            "\nEvaluation Issues:\n"
            "  - minor clip"
        )
        assert w.call_args.kwargs["comment"] == expected

    def test_issue_len_101_truncated(self, tmp_path):
        ev = _eval()
        ev.issues.append("x" * 101)
        src = _wav(tmp_path, np.zeros(100))
        stage = MetadataUpdateStage(working_dir=str(tmp_path / "wd"))
        with patch(
            f"{MOD}.soundfile_utils.write_standard_metadata",
            return_value=True,
        ) as w:
            stage.process(src, ev)
        c = w.call_args.kwargs["comment"]
        assert "  - " + "x" * 100 + "..." in c
        assert "x" * 101 not in c

    def test_missing_input_error_message_exact(self, tmp_path):
        wf = VocalChopPerfectionWorkflow("/nonexistent/x.wav", _eval())
        with pytest.raises(FileNotFoundError) as exc_info:
            wf.run(str(tmp_path))
        assert (
            str(exc_info.value)
            == "Initial file not found: /nonexistent/x.wav"
        )

    def test_zc_equal_boundaries_recover(self, tmp_path, mocker):
        # end == start after ZC (`<=` -> `<` would skip recovery and emit
        # a zero-length segment instead of the 1%-of-sr floor).
        src = _wav(tmp_path, np.zeros(44100))
        stabs = [AnalyzedVocalStab(start_sample=400, end_sample=500)]
        ev = _eval(stabs=stabs)
        stage = SilenceAndStabAdjustmentStage(
            working_dir=str(tmp_path / "wd")
        )
        # start_win begin=180 -> +220 => start=400; end_win begin=280 ->
        # +120 => end=400 (exactly equal).
        mocker.patch.object(
            stage, "_find_closest_zero_crossing", side_effect=[220, 120]
        )
        out = stage.process(src, ev)
        y, _ = soundfile.read(out)
        assert len(y) == int(0.01 * SR)

    def test_comment_default_exact_full_text(self, tmp_path):
        src = _wav(tmp_path, np.zeros(100))
        stage = MetadataUpdateStage(working_dir=str(tmp_path / "wd"))
        with patch(
            f"{MOD}.soundfile_utils.write_standard_metadata",
            return_value=True,
        ) as w:
            stage.process(src, _eval())
        expected = (
            "Processed by VocalChopPerfectionWorkflow.\n"
            "Tempo: Not estimated or found in source metadata.\n"
            "Key: Not estimated or found in source metadata.\n"
            "\nStab Information:\n"
            "  No stab information available or processed."
        )
        assert w.call_args.kwargs["comment"] == expected
