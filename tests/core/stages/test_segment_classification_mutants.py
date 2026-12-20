"""Mutation-targeted tests for SegmentClassificationStage."""

import json
import logging
from unittest.mock import MagicMock

import numpy as np
import pytest

import src.core.stages.segment_classification_stage as mod
from src.core.stages.segment_classification_stage import (
    SegmentClassificationStage,
)

MOD = "src.core.stages.segment_classification_stage"


@pytest.fixture
def stage():
    return SegmentClassificationStage()


def _seg(start=0.0, end=1.0, **kw):
    s = {"start_time": start, "end_time": end}
    s.update(kw)
    return s


def _spectral(mocker, centroid=1000.0, flatness=0.001, rms=0.2):
    mocker.patch.object(
        mod.librosa.feature,
        "spectral_centroid",
        return_value=np.array([centroid]),
    )
    mocker.patch.object(
        mod.librosa.feature, "spectral_flatness", return_value=np.array([flatness])
    )
    mocker.patch.object(
        mod.librosa.feature, "rms", return_value=np.array([rms])
    )


class TestMetadata:
    def test_identity(self, stage):
        assert stage.name == "segment_classification"
        assert stage.description == (
            "Classifies audio segments into types (one-shots, loops, etc.)"
        )
        assert stage.input_type == "audio_segments"
        assert stage.output_type == "audio_segments"

    def test_default_params_exact(self, stage):
        p = stage.default_params
        assert p["project_type"] == "sample_pack"
        assert p["confidence_threshold"] == 0.7
        assert p["enable_spectral_analysis"] is True
        assert p["classification_rules"] == {
            "max_one_shot_duration": 2.0,
            "min_loop_duration": 0.5,
            "max_loop_duration": 32.0,
            "min_loop_repetitions": 2,
            "ambient_min_duration": 5.0,
            "kick_max_centroid": 1800,
            "hat_min_centroid": 5000,
            "snare_min_flatness": 0.01,
            "tom_max_flatness": 0.01,
        }


class TestSpectralFeatures:
    def test_empty_returns_zeros(self, stage):
        assert stage._analyze_spectral_features(np.array([]), 44100) == {
            "centroid": 0.0, "flatness": 0.0, "rms": 0.0, "peak": 0.0
        }

    def test_means_and_peak(self, stage, mocker):
        _spectral(mocker, centroid=2000.0, flatness=0.02, rms=0.3)
        y = np.array([0.1, -0.7, 0.4])
        f = stage._analyze_spectral_features(y, 22050)
        assert f == {
            "centroid": 2000.0, "flatness": 0.02, "rms": 0.3, "peak": 0.7
        }
        assert isinstance(f["centroid"], float)
        mod.librosa.feature.spectral_centroid.assert_called_once()
        assert mod.librosa.feature.spectral_centroid.call_args.kwargs["sr"] == 22050


class TestDurationClassification:
    def test_ambient(self, stage):
        s = stage._classify_segment(_seg(0, 10.0), stage.default_params)
        assert s["type"] == "ambient"
        assert s["metadata"]["classification_confidence"] == 0.85
        assert s["metadata"]["classification_reason"] == (
            "Long duration suggests ambient"
        )

    def test_ambient_boundary(self, stage):
        s = stage._classify_segment(_seg(0, 5.0), stage.default_params)
        assert s["type"] == "ambient"  # >= not >

    def test_one_shot(self, stage):
        s = stage._classify_segment(_seg(0, 1.0), stage.default_params)
        assert s["type"] == "one_shot"
        assert s["metadata"]["classification_confidence"] == 0.9
        assert s["metadata"]["classification_reason"] == "Short duration"

    def test_one_shot_boundary(self, stage):
        s = stage._classify_segment(_seg(0, 2.0), stage.default_params)
        assert s["type"] == "one_shot"  # <= not <

    def test_loop(self, stage):
        s = stage._classify_segment(_seg(0, 3.0), stage.default_params)
        assert s["type"] == "loop"
        assert s["metadata"]["classification_confidence"] == 0.8
        assert s["metadata"]["classification_reason"] == "Duration suggests loop"

    def test_unknown_with_custom_rules(self, stage):
        params = stage.default_params
        params["classification_rules"] = {
            "max_one_shot_duration": 0.1,
            "min_loop_duration": 5.0,
            "max_loop_duration": 10.0,
            "ambient_min_duration": 20.0,
        }
        s = stage._classify_segment(_seg(0, 3.0), params)
        assert s["type"] == "unknown"
        assert s["metadata"]["classification_confidence"] == 0.5
        assert s["metadata"]["classification_reason"] == (
            "No specific classification matched"
        )

    def test_preclassified_loop_kept(self, stage):
        s = _seg(
            0, 10.0, type="loop",
            metadata={"source": "loop_detection", "confidence": 0.77},
        )
        out = stage._classify_segment(s, stage.default_params)
        assert out["type"] == "loop"  # not reclassified to ambient
        assert out["metadata"]["classification_confidence"] == 0.77
        assert out["metadata"]["classification_reason"] == (
            "Pre-classified by loop detection"
        )

    def test_preclassified_default_confidence(self, stage):
        s = _seg(0, 10.0, type="loop", metadata={"source": "loop_detection"})
        out = stage._classify_segment(s, stage.default_params)
        assert out["metadata"]["classification_confidence"] == 0.8

    def test_metadata_created_when_missing(self, stage):
        s = _seg(0, 1.0)
        out = stage._classify_segment(s, stage.default_params)
        assert "metadata" in out


class TestDrumTags:
    def _run(self, stage, mocker, seg_kw=None, **feat):
        _spectral(mocker, **feat)
        s = _seg(0, seg_kw.pop("end", 1.0) if seg_kw else 1.0, **(seg_kw or {}))
        y = np.zeros(44100 * 2)
        return stage._classify_segment(
            s, stage.default_params, audio_data=y, sr=44100
        )

    def test_kick(self, stage, mocker):
        out = self._run(stage, mocker, centroid=1000.0, flatness=0.001)
        m = out["metadata"]
        assert m["instrument_type"] == "kick"
        assert m["tags"] == ["one_shot", "drum", "kick", "tonal", "high_energy"]

    def test_hihat_closed(self, stage, mocker):
        out = self._run(stage, mocker, {"end": 0.2}, centroid=6000.0, flatness=0.001)
        m = out["metadata"]
        assert m["instrument_type"] == "hihat"
        assert "closed_hat" in m["tags"]
        assert "open_hat" not in m["tags"]

    def test_hihat_open_boundary(self, stage, mocker):
        out = self._run(stage, mocker, {"end": 0.5}, centroid=6000.0, flatness=0.001)
        m = out["metadata"]
        assert "open_hat" in m["tags"]

    def test_snare(self, stage, mocker):
        out = self._run(stage, mocker, centroid=2500.0, flatness=0.02)
        m = out["metadata"]
        assert m["instrument_type"] == "snare"
        assert "drum" in m["tags"] and "snare" in m["tags"]

    def test_tom(self, stage, mocker):
        # centroid between kick_max and hat_min, flatness < tom_max
        out = self._run(stage, mocker, centroid=2500.0, flatness=0.005)
        m = out["metadata"]
        assert m["instrument_type"] == "tom"

    def test_perc(self, stage, mocker):
        # between kick/hat centroid, flatness == snare_min exactly (not >), not < tom
        out = self._run(stage, mocker, centroid=2500.0, flatness=0.01)
        m = out["metadata"]
        assert m["instrument_type"] == "perc"
        assert "perc" in m["tags"]

    def test_kick_flatness_boundary(self, stage, mocker):
        # flatness == tom_max (0.01) → not < → not kick; = snare_min → not > → not snare
        # flatness < tom_max false → not tom → perc
        out = self._run(stage, mocker, centroid=1000.0, flatness=0.01)
        assert out["metadata"]["instrument_type"] == "perc"

    def test_character_tonal(self, stage, mocker):
        out = self._run(stage, mocker, flatness=0.004)
        assert out["metadata"]["character"] == "tonal"
        assert "tonal" in out["metadata"]["tags"]

    def test_character_noisy(self, stage, mocker):
        out = self._run(stage, mocker, centroid=2500.0, flatness=0.06)
        assert out["metadata"]["character"] == "noisy"
        assert "noisy" in out["metadata"]["tags"]

    def test_character_hybrid(self, stage, mocker):
        out = self._run(stage, mocker, centroid=2500.0, flatness=0.02)
        assert out["metadata"]["character"] == "hybrid"

    def test_energy_high(self, stage, mocker):
        out = self._run(stage, mocker, rms=0.11)
        assert "high_energy" in out["metadata"]["tags"]

    def test_energy_low(self, stage, mocker):
        out = self._run(stage, mocker, centroid=2500.0, flatness=0.02, rms=0.005)
        assert "low_energy" in out["metadata"]["tags"]

    def test_energy_mid_none(self, stage, mocker):
        out = self._run(stage, mocker, centroid=2500.0, flatness=0.02, rms=0.05)
        tags = out["metadata"]["tags"]
        assert "high_energy" not in tags and "low_energy" not in tags

    def test_spectral_features_recorded(self, stage, mocker):
        out = self._run(stage, mocker, centroid=1234.0, flatness=0.02, rms=0.3)
        m = out["metadata"]
        assert m["spectral_centroid"] == 1234.0
        assert m["spectral_flatness"] == 0.02
        assert m["rms_energy"] == 0.3
        assert m["peak_amplitude"] == 0.0

    def test_spectral_disabled(self, stage, mocker):
        params = stage.default_params
        params["enable_spectral_analysis"] = False
        s = stage._classify_segment(
            _seg(0, 1.0), params, audio_data=np.zeros(100), sr=44100
        )
        assert "spectral_centroid" not in s["metadata"]

    def test_empty_segment_audio_no_tags(self, stage, mocker):
        # segment maps to zero samples → spectral block skipped
        s = _seg(10.0, 10.0)  # start == end → empty slice
        out = stage._classify_segment(
            s, stage.default_params, audio_data=np.zeros(100), sr=44100
        )
        assert "tags" not in out["metadata"]


class TestProcess:
    def test_process_classifies_all(self, stage):
        out = stage.process([_seg(0, 1.0), _seg(0, 10.0)], None, None)
        assert [s["type"] for s in out] == ["one_shot", "ambient"]

    def test_enum_project_type_unwrapped(self, stage, mocker):
        import enum

        class PT(str, enum.Enum):
            SAMPLE_PACK = "sample_pack"

        out = stage.process([_seg(0, 1.0)], {"project_type": PT.SAMPLE_PACK}, None)
        assert out[0]["type"] == "one_shot"

    def test_context_project_type_wins(self, stage):
        out = stage.process(
            [_seg(0, 1.0)],
            {"project_type": "vi"},
            {"project_type": "sample_pack"},
        )
        assert out[0]["type"] == "one_shot"

    def test_audio_loaded_from_context_path(self, stage, mocker):
        load = mocker.patch.object(
            mod.librosa, "load", return_value=(np.zeros(44100), 22050)
        )
        stage.process([_seg(0, 1.0)], {}, {"file_path": "/a.wav"})
        load.assert_called_once_with("/a.wav", sr=None, mono=True)

    def test_audio_file_key_fallback(self, stage, mocker):
        load = mocker.patch.object(
            mod.librosa, "load", return_value=(np.zeros(44100), 22050)
        )
        stage.process([_seg(0, 1.0)], {}, {"audio_file": "/b.wav"})
        load.assert_called_once_with("/b.wav", sr=None, mono=True)

    def test_context_audio_data_used(self, stage, mocker):
        load = mocker.patch.object(mod.librosa, "load")
        _spectral(mocker)
        out = stage.process(
            [_seg(0, 1.0)],
            {},
            {"audio_data": np.zeros(44100), "sample_rate": 22050},
        )
        load.assert_not_called()
        assert "spectral_centroid" in out[0]["metadata"]

    def test_load_failure_warns(self, stage, mocker, caplog):
        mocker.patch.object(mod.librosa, "load", side_effect=OSError("nope"))
        with caplog.at_level(logging.WARNING, logger=MOD):
            out = stage.process([_seg(0, 1.0)], {}, {"file_path": "/x.wav"})
        assert any(
            r.getMessage() == "Failed to load audio for spectral analysis: nope"
            for r in caplog.records
        )
        assert "spectral_centroid" not in out[0]["metadata"]

    def test_spectral_disabled_no_load(self, stage, mocker):
        load = mocker.patch.object(mod.librosa, "load")
        stage.process([_seg(0, 1.0)], {"enable_spectral_analysis": False},
                      {"file_path": "/a.wav"})
        load.assert_not_called()


class TestDbPersistence:
    def _db_with_sample(self, meta=None):
        db = MagicMock()
        row = MagicMock()
        row.metadata_json = json.dumps(meta) if meta else None
        q = db.query.return_value
        q.filter.return_value.first.return_value = row
        return db, row

    def test_updates_sample(self, stage):
        db, row = self._db_with_sample({"keep": 1})
        out = stage.process(
            [_seg(0, 1.0, id=5)], {}, {"db_session": db}
        )
        assert row.sample_type == "one_shot"
        meta = json.loads(row.metadata_json)
        assert meta["keep"] == 1
        assert meta["classification_confidence"] == 0.9
        db.add.assert_called_once_with(row)
        db.flush.assert_called_once()
        assert out[0]["type"] == "one_shot"

    def test_sample_id_key_fallback(self, stage):
        db, row = self._db_with_sample()
        stage.process([_seg(0, 1.0, sample_id=7)], {}, {"db_session": db})
        assert row.sample_type == "one_shot"

    def test_sample_not_found_no_add(self, stage):
        db, _ = self._db_with_sample()
        db.query.return_value.filter.return_value.first.return_value = None
        stage.process([_seg(0, 1.0, id=5)], {}, {"db_session": db})
        db.add.assert_not_called()
        db.flush.assert_called_once()  # final flush still runs

    def test_no_id_no_query(self, stage):
        db, _ = self._db_with_sample()
        stage.process([_seg(0, 1.0)], {}, {"db_session": db})
        db.query.assert_not_called()

    def test_no_db_no_flush(self, stage, mocker):
        out = stage.process([_seg(0, 1.0, id=5)], {}, None)
        assert out[0]["type"] == "one_shot"

    def test_query_error_logged(self, stage, caplog):
        from sqlalchemy.exc import SQLAlchemyError

        db = MagicMock()
        db.query.side_effect = SQLAlchemyError("conn")
        with caplog.at_level(logging.ERROR, logger=MOD):
            stage.process([_seg(0, 1.0, id=5)], {}, {"db_session": db})
        assert any(
            r.getMessage() == "Failed to update sample 5 in database: conn"
            for r in caplog.records
        )

    def test_flush_error_rolls_back(self, stage, caplog):
        from sqlalchemy.exc import SQLAlchemyError

        db, _ = self._db_with_sample()
        db.flush.side_effect = SQLAlchemyError("write fail")
        with caplog.at_level(logging.ERROR, logger=MOD):
            stage.process([_seg(0, 1.0)], {}, {"db_session": db})
        db.rollback.assert_called_once()
        assert any(
            r.getMessage() == "Failed to commit classification updates: write fail"
            for r in caplog.records
        )

    def test_success_logs(self, stage, caplog):
        db, _ = self._db_with_sample()
        with caplog.at_level(logging.INFO, logger=MOD):
            stage.process([_seg(0, 1.0, id=5)], {}, {"db_session": db})
        msgs = [r.getMessage() for r in caplog.records]
        assert "Updated sample 5 with classification: one_shot" in msgs
        assert "Flushed classification updates to database." in msgs


class TestDurationEdgeCases:
    def test_nonzero_start_duration(self, stage):
        # duration must be end - start (not end + start)
        s = stage._classify_segment(
            _seg(9.0, 10.0), stage.default_params
        )
        assert s["type"] == "one_shot"  # duration 1; mutant + → 19 → ambient

    def test_missing_start_time_defaults_zero(self, stage):
        s = stage._classify_segment(
            {"end_time": 10.0}, stage.default_params
        )
        assert s["type"] == "ambient"  # duration 10 - 0; default-1 mutant → 9 → ambient too...
        s2 = stage._classify_segment(
            {"end_time": 5.5}, stage.default_params
        )
        # 5.5-0=5.5 ambient; start-default-1 mutant → 4.5 → loop
        assert s2["type"] == "ambient"

    def test_missing_end_time_defaults_zero(self, stage):
        s = stage._classify_segment(
            {"start_time": 0.3}, stage.default_params
        )
        # real: 0 - 0.3 = -0.3 → one_shot; end-default-1 mutant → 0.7 → loop
        assert s["type"] == "one_shot"

    def test_missing_end_time_zero(self, stage):
        s = stage._classify_segment({}, stage.default_params)
        assert s["type"] == "one_shot"  # 0-0=0 → one_shot; end=1 mutant → 1s still one_shot
        # use start only case above for discrimination

    def test_loop_detection_source_requires_loop_type(self, stage):
        s = _seg(0, 10.0, type="one_shot",
                 metadata={"source": "loop_detection", "confidence": 0.9})
        out = stage._classify_segment(s, stage.default_params)
        # `and` — not a loop-typed preclassification → duration rules apply
        assert out["type"] == "ambient"
        assert out["metadata"]["classification_confidence"] == 0.85

    def test_partial_rules_use_defaults(self, stage):
        # .get defaults: rules dict missing keys falls back to defaults
        params = stage.default_params
        params["classification_rules"] = {"ambient_min_duration": 100.0}
        s = stage._classify_segment(_seg(0, 1.5), params)
        assert s["type"] == "one_shot"  # default max_one_shot 2.0, not 3.0

    def test_rule_key_consumed(self, stage):
        params = stage.default_params
        params["classification_rules"] = {
            "max_one_shot_duration": 5.0,
            "ambient_min_duration": 6.0,
        }
        s = stage._classify_segment(_seg(0, 4.0), params)
        assert s["type"] == "one_shot"  # 4<=5; XX-key mutant → default 2 → not one_shot

    def test_loop_boundaries_with_custom_rules(self, stage):
        params = stage.default_params
        params["classification_rules"] = {
            "max_one_shot_duration": 0.4,
            "min_loop_duration": 0.5,
            "max_loop_duration": 10.0,
            "ambient_min_duration": 40.0,
        }
        lo = stage._classify_segment(_seg(0, 0.5), params)
        assert lo["type"] == "loop"  # <= boundary
        hi = stage._classify_segment(_seg(0, 10.0), params)
        assert hi["type"] == "loop"  # <= boundary

    def test_one_sample_segment_gets_tags(self, stage, mocker):
        _spectral(mocker)
        s = _seg(0, 1 / 44100)
        out = stage._classify_segment(
            s, stage.default_params, audio_data=np.zeros(44100), sr=44100
        )
        assert "spectral_centroid" in out["metadata"]  # len>0, not >1

    def test_end_sample_bounds_audio(self, stage, mocker):
        _spectral(mocker)
        s = _seg(0, 0.5)
        y = np.zeros(44100)
        stage._classify_segment(
            s, stage.default_params, audio_data=y, sr=44100
        )
        seen_y = mod.librosa.feature.spectral_centroid.call_args.kwargs["y"]
        assert len(seen_y) == int(0.5 * 44100)  # not the whole array


class TestRuleKeyReads:
    def _run(self, stage, mocker, rules, centroid, flatness):
        _spectral(mocker, centroid=centroid, flatness=flatness)
        params = stage.default_params
        params["classification_rules"] = rules
        return stage._classify_segment(
            _seg(0, 1.0), params,
            audio_data=np.zeros(44100), sr=44100,
        )

    def test_custom_kick_max(self, stage, mocker):
        out = self._run(stage, mocker, {"kick_max_centroid": 3000}, 2500.0, 0.001)
        assert out["metadata"]["instrument_type"] == "kick"

    def test_kick_boundary_exact(self, stage, mocker):
        # centroid == kick_max → `<` real → not kick; `<=` mutant → kick
        out = self._run(stage, mocker, {}, 1800.0, 0.001)
        assert out["metadata"]["instrument_type"] == "tom"

    def test_hat_boundary_exact(self, stage, mocker):
        # centroid == hat_min → `>` real → falls through; `>=` mutant → hihat
        out = self._run(stage, mocker, {}, 5000.0, 0.02)
        assert out["metadata"]["instrument_type"] == "snare"

    def test_custom_hat_min(self, stage, mocker):
        out = self._run(stage, mocker, {"hat_min_centroid": 4000}, 4500.0, 0.001)
        assert out["metadata"]["instrument_type"] == "hihat"

    def test_custom_snare_flatness(self, stage, mocker):
        out = self._run(
            stage, mocker, {"snare_min_flatness": 0.001}, 2500.0, 0.005
        )
        assert out["metadata"]["instrument_type"] == "snare"

    def test_custom_tom_flatness(self, stage, mocker):
        # kick branch: flatness < custom tom_max(0.5) & centroid < 1800 → kick
        out = self._run(
            stage, mocker, {"tom_max_flatness": 0.5}, 1000.0, 0.3
        )
        assert out["metadata"]["instrument_type"] == "kick"

    def test_hihat_full_tags(self, stage, mocker):
        out = self._run(stage, mocker, {}, 6000.0, 0.001)
        assert out["metadata"]["tags"] == [
            "one_shot", "drum", "hihat", "open_hat", "tonal", "high_energy"
        ]

    def test_tom_full_tags(self, stage, mocker):
        out = self._run(stage, mocker, {}, 2500.0, 0.005)
        assert out["metadata"]["tags"] == [
            "one_shot", "drum", "tom", "high_energy"
        ]

    def test_open_hat_boundary(self, stage, mocker):
        # duration exactly 0.3 → `>` real → closed; `>=` mutant → open
        _spectral(mocker, centroid=6000.0)
        s = _seg(0, 0.3)
        out = stage._classify_segment(
            s, stage.default_params,
            audio_data=np.zeros(44100), sr=44100,
        )
        assert "closed_hat" in out["metadata"]["tags"]
        assert "open_hat" not in out["metadata"]["tags"]


class TestRemainingBoundaries:
    def test_end_default_distinguishes(self, stage):
        # missing end_time, negative start: real 0-(-4)=4 → loop;
        # end=1 mutant → 5 → ambient
        s = stage._classify_segment(
            {"start_time": -4.0}, stage.default_params
        )
        assert s["type"] == "loop"

    def test_one_shot_default_boundary(self, stage):
        # rules missing max_one_shot → default 2.0; mutant default 3.0
        params = stage.default_params
        params["classification_rules"] = {"ambient_min_duration": 100.0}
        s = stage._classify_segment(_seg(0, 2.5), params)
        assert s["type"] == "loop"  # 2.5 > 2.0

    def test_min_loop_default_boundary(self, stage):
        params = stage.default_params
        params["classification_rules"] = {
            "max_one_shot_duration": 0.4,
            "ambient_min_duration": 100.0,
        }
        s = stage._classify_segment(_seg(0, 1.0), params)
        assert s["type"] == "loop"  # 0.5 <= 1.0; mutant default 1.5 → unknown

    def test_max_loop_custom_rule(self, stage):
        params = stage.default_params
        params["classification_rules"] = {
            "max_one_shot_duration": 0.4,
            "min_loop_duration": 5.0,
            "max_loop_duration": 40.0,
            "ambient_min_duration": 50.0,
        }
        s = stage._classify_segment(_seg(0, 35.0), params)
        assert s["type"] == "loop"  # XX-key mutant misses 40 → 35 > 32 → unknown

    def test_max_loop_default_boundary(self, stage):
        params = stage.default_params
        params["classification_rules"] = {
            "max_one_shot_duration": 0.4,
            "min_loop_duration": 5.0,
            "ambient_min_duration": 50.0,
        }
        s = stage._classify_segment(_seg(0, 32.5), params)
        assert s["type"] == "unknown"  # > 32 default; mutant 33 → loop

    def test_ambient_min_default_boundary(self, stage):
        params = stage.default_params
        params["classification_rules"] = {}
        s = stage._classify_segment(_seg(0, 5.5), params)
        assert s["type"] == "ambient"  # >= 5.0 default; mutant 6.0 → loop

    def test_hat_min_default_boundary(self, stage, mocker):
        _spectral(mocker, centroid=5000.5, flatness=0.02)
        params = stage.default_params
        params["classification_rules"] = {}
        out = stage._classify_segment(
            _seg(0, 1.0), params,
            audio_data=np.zeros(44100), sr=44100,
        )
        assert out["metadata"]["instrument_type"] == "hihat"

    def test_tom_max_default_boundary(self, stage, mocker):
        _spectral(mocker, centroid=1000.0, flatness=0.5)
        params = stage.default_params
        params["classification_rules"] = {}
        out = stage._classify_segment(
            _seg(0, 1.0), params,
            audio_data=np.zeros(44100), sr=44100,
        )
        # real: flatness 0.5 not < 0.01 → falls to snare (0.5 > 0.01)
        # mutant tom_max 1.01 → kick branch takes it
        assert out["metadata"]["instrument_type"] == "snare"


class TestExactBoundariesAndFilter:
    def test_flatness_exactly_noisy_boundary_is_hybrid(self, stage, mocker):
        # flatness == 0.05: real `> 0.05` → hybrid; `>=` mutant → noisy
        _spectral(mocker, centroid=1000.0, flatness=0.05)
        out = stage._classify_segment(
            _seg(0, 10.0), stage.default_params,
            audio_data=np.zeros(44100 * 11), sr=44100,
        )
        assert out["metadata"]["character"] == "hybrid"

    def test_rms_exactly_high_boundary_no_tag(self, stage, mocker):
        # rms == 0.1: real `> 0.1` False → no high_energy; `>=` mutant tags it
        _spectral(mocker, centroid=1000.0, flatness=0.001, rms=0.1)
        out = stage._classify_segment(
            _seg(0, 10.0), stage.default_params,
            audio_data=np.zeros(44100 * 11), sr=44100,
        )
        assert "high_energy" not in out["metadata"]["tags"]
        assert "low_energy" not in out["metadata"]["tags"]

    def test_rms_exactly_low_boundary_no_tag(self, stage, mocker):
        # rms == 0.01: real `< 0.01` False → no low_energy; `<=` mutant tags it
        _spectral(mocker, centroid=1000.0, flatness=0.001, rms=0.01)
        out = stage._classify_segment(
            _seg(0, 10.0), stage.default_params,
            audio_data=np.zeros(44100 * 11), sr=44100,
        )
        assert "low_energy" not in out["metadata"]["tags"]

    def test_db_filter_matches_sample_id(self, stage):
        from src.database.models import SampleModel

        db = MagicMock()
        row = MagicMock()
        row.metadata_json = None
        q = db.query.return_value
        q.filter.return_value.first.return_value = row
        stage.process([_seg(0, 1.0, id=5)], {}, {"db_session": db})
        clause = q.filter.call_args[0][0]
        assert clause.compare(SampleModel.id == 5)
