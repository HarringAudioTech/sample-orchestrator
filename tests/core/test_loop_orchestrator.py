"""Tests for src/core/loop_orchestrator.py.

Hardware boundaries (Amanuensis, Patchlab, AudioRecorder, mido) are
mocked; DB writes go to the real in-memory session.
"""

import json
from unittest.mock import MagicMock, call, patch

import pytest

from src.core.loop_orchestrator import LoopOrchestrator
from src.database.models import (
    LoopGenerationConfigModel,
    LoopRenderingConfigModel,
    ManifestModel,
    ManifestRuleModel,
    ProjectModel,
    ProjectType,
    RecordingModel,
    SampleModel,
    SampleStatus,
    SampleType,
)

MOD = "src.core.loop_orchestrator"


@pytest.fixture
def orch(session):
    """LoopOrchestrator with all hardware services mocked."""
    with patch(f"{MOD}.AmanuensisService") as am, patch(
        f"{MOD}.AudioRecorder"
    ) as rec, patch(f"{MOD}.PatchlabService") as pl:
        o = LoopOrchestrator(session)
        yield o, am.return_value, rec.return_value, pl.return_value


def _midi_meta(tmp_path):
    p = tmp_path / "loop.mid"
    p.write_bytes(b"MThd")
    return {
        "file_path": str(p),
        "tempo": 120.0,
        "key": "C",
        "meter": "4/4",
        "midi_file_id": 7,
        "duration_beats": 8,
        "bars": 2,
    }


def _patch_mido():
    """Patch mido so playback yields two messages instantly."""
    mid = MagicMock()
    mid.play.return_value = iter(["m1", "m2"])
    return patch(f"{MOD}.mido.MidiFile", return_value=mid), patch(
        f"{MOD}.mido.open_output"
    ), patch(f"{MOD}.time.sleep")


def _project(session):
    p = ProjectModel(name="p", project_type=ProjectType.SAMPLE_PACK)
    session.add(p)
    session.commit()
    return p


class TestCaptureSingleLoop:
    def test_happy_path_contract(self, session, orch, tmp_path):
        o, am, rec, pl = orch
        proj = _project(session)
        meta = _midi_meta(tmp_path)
        am.generate_monophonic_loop.return_value = meta
        m_mid, m_out, m_sleep = _patch_mido()

        with m_mid as mmid, m_out as mout, m_sleep:
            out = o.capture_single_loop(
                project_id=proj.id,
                label="bass1",
                engine_id="bass",
                midi_port="IAC",
                audio_device_index=3,
                capture_tail_seconds=2.0,
                tags={"kind": "bass"},
                seed=42,
            )

        am.generate_monophonic_loop.assert_called_once_with(
            proj.id, "bass1", "bass", seed=42
        )
        pl.load_patch.assert_not_called()
        rec.start_recording.assert_called_once_with(device_index=3)
        mmid.assert_called_once_with(meta["file_path"])
        mout.assert_called_once_with("IAC")
        port = mout.return_value.__enter__.return_value
        assert port.send.call_args_list == [call("m1"), call("m2")]
        rec.stop_recording.assert_called_once()
        wav = str(tmp_path / "loop.wav")
        assert rec.stop_recording.call_args.args[0].as_posix() == wav

        assert out["midi"] == meta
        assert out["audio_file"] == wav
        assert out["label"] == "bass1"
        assert out["project_id"] == proj.id

        recording = session.get(RecordingModel, out["recording_id"])
        assert recording.name == "bass1"
        assert recording.file_path == wav
        assert json.loads(recording.metadata_json) == {
            "tempo": 120.0,
            "key": "C",
            "meter": "4/4",
            "engine": "bass",
            "midi_file_id": 7,
            "source": "amanuensis_loop",
            "kind": "bass",
        }

        sample = session.get(SampleModel, out["sample_id"])
        assert sample.recording_id == recording.id
        assert sample.sample_type == SampleType.LOOP.value
        assert sample.status == SampleStatus.PROCESSED.value
        assert sample.start_time == 0.0
        assert sample.duration == pytest.approx(8 * 60.0 / 120.0 + 2.0)
        assert json.loads(sample.metadata_json) == {
            "tempo": 120.0,
            "key": "C",
            "bars": 2,
            "kind": "bass",
        }

    def test_patch_data_loads_patch(self, session, orch, tmp_path):
        o, am, _, pl = orch
        proj = _project(session)
        am.generate_monophonic_loop.return_value = _midi_meta(tmp_path)
        m_mid, m_out, m_sleep = _patch_mido()
        with m_mid, m_out, m_sleep:
            o.capture_single_loop(
                proj.id, "x", "bass", "port", patch_data={"cutoff": 64}
            )
        pl.load_patch.assert_called_once_with({"cutoff": 64})

    def test_playback_error_still_stops_and_registers(
        self, session, orch, tmp_path
    ):
        o, am, rec, _ = orch
        proj = _project(session)
        am.generate_monophonic_loop.return_value = _midi_meta(tmp_path)
        m_mid, _, m_sleep = _patch_mido()
        with m_mid, patch(
            f"{MOD}.mido.open_output", side_effect=OSError("no port")
        ), m_sleep:
            out = o.capture_single_loop(proj.id, "x", "bass", "port")
        rec.stop_recording.assert_called_once()
        assert out["audio_file"].endswith("loop.wav")
        assert session.get(SampleModel, out["sample_id"]) is not None

    def test_db_failure_rolls_back_and_raises(
        self, session, orch, tmp_path
    ):
        o, am, _rec, _ = orch
        proj = _project(session)
        am.generate_monophonic_loop.return_value = _midi_meta(tmp_path)
        m_mid, m_out, m_sleep = _patch_mido()
        with m_mid, m_out, m_sleep, patch.object(
            session, "commit", side_effect=RuntimeError("db boom")
        ), patch.object(session, "rollback") as rb, pytest.raises(
            RuntimeError, match="db boom"
        ):
            o.capture_single_loop(proj.id, "x", "bass", "port")
        rb.assert_called_once()

    def test_no_tags_meta_omits_extras(self, session, orch, tmp_path):
        o, am, _rec2, _ = orch
        proj = _project(session)
        am.generate_monophonic_loop.return_value = _midi_meta(tmp_path)
        m_mid, m_out, m_sleep = _patch_mido()
        with m_mid, m_out, m_sleep:
            out = o.capture_single_loop(proj.id, "x", "bass", "port")
        recording = session.get(RecordingModel, out["recording_id"])
        meta = json.loads(recording.metadata_json)
        assert "kind" not in meta
        sample = session.get(SampleModel, out["sample_id"])
        assert "kind" not in json.loads(sample.metadata_json)


class TestFulfillManifestRule:
    def _setup(self, session):
        proj = _project(session)
        m = ManifestModel(project_id=proj.id)
        session.add(m)
        session.commit()
        rule = ManifestRuleModel(
            manifest_id=m.id,
            name="Bass Loops",
            target_count=3,
            required_tags_json=json.dumps(
                {"instrument": "lead", "key": "Am", "tempo": "140"}
            ),
        )
        rc = LoopRenderingConfigModel(
            name="rc",
            midi_port="IAC",
            audio_device_index=5,
            patch_data_json=json.dumps({"p": 1}),
            capture_tail_seconds=1.5,
        )
        session.add(rule)
        session.add(rc)
        session.commit()
        return proj, rule, rc

    def test_invalid_ids_raise(self, session, orch):
        o, *_ = orch
        with pytest.raises(ValueError, match="Invalid rule"):
            o.fulfill_manifest_rule(1, 999, 888)

    def test_delegates_per_target(self, session, orch):
        o, *_ = orch
        proj, rule, rc = self._setup(session)
        with patch.object(
            o, "capture_single_loop", return_value={"ok": True}
        ) as cap:
            out = o.fulfill_manifest_rule(
                proj.id, rule.id, rc.id, base_seed=10
            )
        assert out == [{"ok": True}] * 3
        for i, c in enumerate(cap.call_args_list):
            kw = c.kwargs
            assert kw["project_id"] == proj.id
            assert kw["label"] == f"Bass_Loops_v{i + 1}"
            assert kw["engine_id"] == "lead"
            assert kw["midi_port"] == "IAC"
            assert kw["audio_device_index"] == 5
            assert kw["patch_data"] == {"p": 1}
            assert kw["capture_tail_seconds"] == 1.5
            assert kw["tags"] == {
                "instrument": "lead",
                "key": "Am",
                "tempo": "140",
            }
            assert kw["seed"] == 10 + i
            assert kw["key"] == "Am"
            assert kw["tempo"] == 140.0

    def test_defaults(self, session, orch):
        o, *_ = orch
        proj = _project(session)
        m = ManifestModel(project_id=proj.id)
        session.add(m)
        session.commit()
        rule = ManifestRuleModel(
            manifest_id=m.id,
            name="r",
            target_count=1,
            required_tags_json=json.dumps({}),
        )
        rc = LoopRenderingConfigModel(
            name="rc", midi_port="P", capture_tail_seconds=1.0
        )
        session.add(rule)
        session.add(rc)
        session.commit()
        with patch.object(
            o, "capture_single_loop", return_value={}
        ) as cap:
            o.fulfill_manifest_rule(proj.id, rule.id, rc.id)
        kw = cap.call_args.kwargs
        assert kw["engine_id"] == "bass"
        assert kw["seed"] == 42
        assert kw["key"] == "C"
        assert kw["tempo"] == 120.0
        assert kw["label"] == "r_v1"


class TestCaptureLoopBatch:
    def test_batch_calls_and_labels(self, session, orch):
        o, *_ = orch
        with patch.object(
            o, "capture_single_loop", return_value={"x": 1}
        ) as cap:
            out = o.capture_loop_batch(
                5, "groove", "bass", 2, "IAC", 4, seed=9
            )
        assert out == [{"x": 1}, {"x": 1}]
        assert cap.call_count == 2
        assert cap.call_args_list[0].args == (5, "groove_v1", "bass", "IAC", 4)
        assert cap.call_args_list[1].args == (5, "groove_v2", "bass", "IAC", 4)
        assert cap.call_args_list[0].kwargs == {"seed": 9}


class TestCaptureLoopBatchWithConfig:
    def test_invalid_config_raises(self, session, orch):
        o, *_ = orch
        with pytest.raises(ValueError, match="Invalid configuration IDs"):
            o.capture_loop_batch_with_config(1, "b", 1, 999, 888)

    def test_delegates_with_config(self, session, orch):
        o, *_ = orch
        proj = _project(session)
        gen = LoopGenerationConfigModel(
            name="g",
            engine_id="keys",
            key="Dm",
            meter="6/8",
            tempo=90.0,
            bars=4,
            seed=7,
            chords_json=json.dumps(["Dm", "G"]),
            engine_options_json=json.dumps({"o": 1}),
        )
        rc = LoopRenderingConfigModel(
            name="rc",
            midi_port="IAC",
            audio_device_index=2,
            patch_data_json=json.dumps({"p": 9}),
            capture_tail_seconds=3.0,
        )
        session.add(gen)
        session.add(rc)
        session.commit()
        with patch.object(
            o, "capture_single_loop", return_value={"ok": 1}
        ) as cap:
            out = o.capture_loop_batch_with_config(
                proj.id, "kit", 2, gen.id, rc.id
            )
        assert out == [{"ok": 1}, {"ok": 1}]
        for i, c in enumerate(cap.call_args_list):
            kw = c.kwargs
            assert kw["project_id"] == proj.id
            assert kw["label"] == f"kit_v{i + 1}"
            assert kw["midi_port"] == "IAC"
            assert kw["audio_device_index"] == 2
            assert kw["patch_data"] == {"p": 9}
            assert kw["capture_tail_seconds"] == 3.0
            assert kw["engine_id"] == "keys"
            assert kw["key"] == "Dm"
            assert kw["meter"] == "6/8"
            assert kw["tempo"] == 90.0
            assert kw["bars"] == 4
            assert kw["seed"] == 7 + i
            assert kw["chords"] == ["Dm", "G"]
            assert kw["engine_options"] == {"o": 1}

    def test_base_seed_overrides_config(self, session, orch):
        o, *_ = orch
        proj = _project(session)
        gen = LoopGenerationConfigModel(name="g", seed=7)
        rc = LoopRenderingConfigModel(
            name="rc", midi_port="P", capture_tail_seconds=1.0
        )
        session.add(gen)
        session.add(rc)
        session.commit()
        with patch.object(
            o, "capture_single_loop", return_value={}
        ) as cap:
            o.capture_loop_batch_with_config(
                proj.id, "b", 1, gen.id, rc.id, base_seed=100
            )
        assert cap.call_args.kwargs["seed"] == 100


class TestLogTextAndDefaults:
    def test_capture_log_texts_exact(
        self, session, orch, tmp_path, caplog
    ):
        import logging

        o, am, _, _ = orch
        proj = _project(session)
        am.generate_monophonic_loop.return_value = _midi_meta(tmp_path)
        m_mid, m_out, m_sleep = _patch_mido()
        with caplog.at_level(logging.INFO, logger=MOD), m_mid, m_out, m_sleep:
            o.capture_single_loop(proj.id, "bass1", "bass", "IAC")
        msgs = [r.getMessage() for r in caplog.records]
        assert "Starting audio capture for 'bass1'..." in msgs
        assert "Playing MIDI to 'IAC'..." in msgs
        assert "MIDI finished. Capturing tail for 2.0s..." in msgs
        assert any(
            m.startswith("Registered loop 'bass1' in DB (Sample ID:")
            and m.endswith(")")
            for m in msgs
        )

    def test_sleep_durations_exact(self, session, orch, tmp_path):
        o, am, _, _ = orch
        proj = _project(session)
        am.generate_monophonic_loop.return_value = _midi_meta(tmp_path)
        m_mid, m_out, m_sleep = _patch_mido()
        with m_mid, m_out, m_sleep as slp:
            o.capture_single_loop(proj.id, "x", "bass", "port")
        # pre-roll 0.5s then tail capture (default 2.0s)
        assert slp.call_args_list == [call(0.5), call(2.0)]

    def test_playback_error_log_exact(
        self, session, orch, tmp_path, caplog
    ):
        import logging

        o, am, _, _ = orch
        proj = _project(session)
        am.generate_monophonic_loop.return_value = _midi_meta(tmp_path)
        m_mid, _, m_sleep = _patch_mido()
        with caplog.at_level(logging.INFO, logger=MOD), m_mid, patch(
            f"{MOD}.mido.open_output", side_effect=OSError("no port")
        ), m_sleep:
            o.capture_single_loop(proj.id, "x", "bass", "port")
        assert any(
            r.getMessage()
            == "Error during MIDI playback or capture: no port"
            for r in caplog.records
        )

    def test_db_failure_log_exact(self, session, orch, tmp_path, caplog):
        import logging

        o, am, _, _ = orch
        proj = _project(session)
        am.generate_monophonic_loop.return_value = _midi_meta(tmp_path)
        m_mid, m_out, m_sleep = _patch_mido()
        with caplog.at_level(logging.INFO, logger=MOD), m_mid, m_out, m_sleep, patch.object(
            session, "commit", side_effect=RuntimeError("db boom")
        ), pytest.raises(RuntimeError):
            o.capture_single_loop(proj.id, "x", "bass", "port")
        assert any(
            r.getMessage() == "Failed to register loop in DB: db boom"
            for r in caplog.records
        )


class TestGuardClauses:
    def test_fulfill_missing_rule_only(self, session, orch):
        o, *_ = orch
        rc = LoopRenderingConfigModel(
            name="rc", midi_port="P", capture_tail_seconds=1.0
        )
        session.add(rc)
        session.commit()
        with pytest.raises(ValueError) as exc:
            o.fulfill_manifest_rule(1, 999, rc.id)
        assert str(exc.value) == "Invalid rule or configuration ID."

    def test_fulfill_missing_config_only(self, session, orch):
        o, *_ = orch
        proj = _project(session)
        m = ManifestModel(project_id=proj.id)
        session.add(m)
        session.commit()
        rule = ManifestRuleModel(
            manifest_id=m.id, name="r", target_count=1,
            required_tags_json="{}",
        )
        session.add(rule)
        session.commit()
        with pytest.raises(ValueError) as exc:
            o.fulfill_manifest_rule(proj.id, rule.id, 999)
        assert str(exc.value) == "Invalid rule or configuration ID."

    def test_batch_config_missing_gen_only(self, session, orch):
        o, *_ = orch
        rc = LoopRenderingConfigModel(
            name="rc", midi_port="P", capture_tail_seconds=1.0
        )
        session.add(rc)
        session.commit()
        with pytest.raises(ValueError) as exc:
            o.capture_loop_batch_with_config(1, "b", 1, 999, rc.id)
        assert str(exc.value) == "Invalid configuration IDs provided."

    def test_batch_config_missing_render_only(self, session, orch):
        o, *_ = orch
        gen = LoopGenerationConfigModel(name="g", seed=1)
        session.add(gen)
        session.commit()
        with pytest.raises(ValueError) as exc:
            o.capture_loop_batch_with_config(1, "b", 1, gen.id, 999)
        assert str(exc.value) == "Invalid configuration IDs provided."
