"""Mutation-targeted tests for QualityControlStage."""

import json
import logging
from unittest.mock import MagicMock

import pytest

import src.core.stages.quality_control_stage as mod
from src.core.sample_quality import SampleQualityReport
from src.core.stages.quality_control_stage import QualityControlStage
from src.database.models import SampleStatus

MOD = "src.core.stages.quality_control_stage"


@pytest.fixture
def stage():
    return QualityControlStage()


def _report(score=0.8, issues=None):
    r = SampleQualityReport()
    r.quality_score = score
    r.issues = issues or []
    return r


def _mock_analyzer(mocker, report):
    inst = MagicMock()
    inst.analyze_file.return_value = report
    cls = mocker.patch.object(mod, "SampleQualityAnalyzer", return_value=inst)
    return cls, inst


class TestMetadataAndParams:
    def test_identity(self, stage):
        assert stage.name == "quality_control"
        assert stage.description == (
            "Evaluates sample quality and filters out low-quality samples."
        )
        assert stage.input_type == "list_of_sample_data"
        assert stage.output_type == "list_of_sample_data"

    def test_default_params_exact(self, stage):
        assert stage.default_params == {
            "min_quality_score": 0.5,
            "reject_below_threshold": True,
            "silence_threshold_db": -60.0,
            "dc_offset_threshold": 0.01,
            "clipping_threshold": 0.99,
            "min_dynamic_range_db": 6.0,
            "min_snr_db": 10.0,
            "target_sr": 44100,
        }

    def test_analyzer_ctor_kwargs(self, stage, mocker):
        cls, _ = _mock_analyzer(mocker, _report())
        stage.process([], {})
        assert cls.call_args.kwargs == {
            "silence_threshold_db": -60.0,
            "dc_offset_threshold": 0.01,
            "clipping_threshold": 0.99,
            "min_dynamic_range_db": 6.0,
            "min_snr_db": 10.0,
        }

    def test_params_none_ok(self, stage, mocker):
        _mock_analyzer(mocker, _report())
        out = stage.process([{}], None)  # no file_path → passthrough
        assert out == [{}]

    def test_target_sr_passed(self, stage, mocker):
        _, inst = _mock_analyzer(mocker, _report())
        stage.process([{"file_path": "/a.wav"}], {})
        inst.analyze_file.assert_called_once_with("/a.wav", 44100)


class TestRejection:
    def test_score_below_min_rejected(self, stage, mocker, caplog):
        _mock_analyzer(mocker, _report(score=0.4))
        data = [{"file_path": "/a.wav", "id": 1}]
        with caplog.at_level(logging.INFO, logger=MOD):
            out = stage.process(data, {})
        assert out == []
        s = data[0]
        assert s["status"] == "failed"
        assert s["quality_rejected"] is True
        assert s["quality_score"] == 0.4
        assert any(
            r.getMessage() == "Rejected sample /a.wav: quality=0.400 < 0.5"
            for r in caplog.records
        )

    def test_score_equal_min_passes(self, stage, mocker):
        _mock_analyzer(mocker, _report(score=0.5))
        data = [{"file_path": "/a.wav"}]
        out = stage.process(data, {})
        assert len(out) == 1
        assert data[0]["quality_rejected"] is False

    def test_reject_disabled_keeps_low_scores(self, stage, mocker):
        _mock_analyzer(mocker, _report(score=0.1))
        data = [{"file_path": "/a.wav"}]
        out = stage.process(data, {"reject_below_threshold": False})
        assert len(out) == 1
        assert data[0]["quality_rejected"] is False

    def test_rejected_count_in_log(self, stage, mocker, caplog):
        _mock_analyzer(mocker, _report(score=0.1))
        data = [{"file_path": "/a.wav"}, {"file_path": "/b.wav"}]
        with caplog.at_level(logging.INFO, logger=MOD):
            stage.process(data, {})
        assert any(
            r.getMessage()
            == "Quality control: 0/2 samples passed (2 rejected)"
            for r in caplog.records
        )

    def test_missing_filepath_passthrough(self, stage, mocker, caplog):
        _, inst = _mock_analyzer(mocker, _report())
        data = [{"note": "no path"}, {"file_path": "/ok.wav"}]
        with caplog.at_level(logging.WARNING, logger=MOD):
            out = stage.process(data, {})
        inst.analyze_file.assert_called_once()  # continue, not break
        assert len(out) == 2
        assert any(
            r.getMessage() == "Sample data missing file_path, skipping QC"
            for r in caplog.records
        )

    def test_passed_with_issues_debug(self, stage, mocker, caplog):
        _mock_analyzer(mocker, _report(score=0.9, issues=["clip", "dc"]))
        with caplog.at_level(logging.DEBUG, logger=MOD):
            stage.process([{"file_path": "/a.wav"}], {})
        assert any(
            r.getMessage()
            == "Sample /a.wav passed QC (score=0.900) with 2 warnings"
            for r in caplog.records
        )


class TestAnalysisFailure:
    def test_failed_analysis_zero_score(self, stage, mocker, caplog):
        _, inst = _mock_analyzer(mocker, _report())
        inst.analyze_file.side_effect = OSError("corrupt")
        data = [{"file_path": "/a.wav"}]
        with caplog.at_level(logging.ERROR, logger=MOD):
            out = stage.process(data, {})
        assert data[0]["quality_score"] == 0.0
        assert data[0]["quality_report"]["issues"] == ["Analysis failed: corrupt"]
        assert out == []  # rejected (score 0 < 0.5)
        assert any(
            r.getMessage() == "QC analysis failed for /a.wav: corrupt"
            for r in caplog.records
        )

    def test_summary_counts_exact(self, stage, mocker, caplog):
        _, inst = _mock_analyzer(mocker, _report())
        inst.analyze_file.side_effect = [
            _report(score=0.9), _report(score=0.1), _report(score=0.9)
        ]
        data = [{"file_path": f"/{c}.wav"} for c in "abc"]
        with caplog.at_level(logging.INFO, logger=MOD):
            out = stage.process(data, {})
        assert len(out) == 2
        assert any(
            r.getMessage() == "Quality control: 2/3 samples passed (1 rejected)"
            for r in caplog.records
        )


class TestDbUpdates:
    def _sample(self, mocker):
        s = MagicMock()
        s.metadata_json = None
        s.status = "pending"
        return s

    def test_failed_sample_db_update(self, stage, mocker):
        _mock_analyzer(mocker, _report(score=0.1))
        db = MagicMock()
        row = self._sample(mocker)
        db.get.return_value = row
        stage.process(
            [{"file_path": "/a.wav", "id": 5}], {}, {"db_session": db}
        )
        db.get.assert_called_once_with(mod.SampleModel, 5)
        assert row.status == SampleStatus.FAILED.value
        meta = json.loads(row.metadata_json)
        assert meta["quality_report"]["quality_score"] == 0.1
        db.flush.assert_called_once()

    def test_passed_sample_metadata_update(self, stage, mocker):
        _mock_analyzer(mocker, _report(score=0.9))
        db = MagicMock()
        row = self._sample(mocker)
        db.get.return_value = row
        stage.process(
            [{"file_path": "/a.wav", "id": 5}], {}, {"db_session": db}
        )
        meta = json.loads(row.metadata_json)
        assert meta["quality_report"]["quality_score"] == 0.9
        db.flush.assert_called_once()

    def test_merges_existing_metadata(self, stage, mocker):
        _mock_analyzer(mocker, _report(score=0.9))
        db = MagicMock()
        row = self._sample(mocker)
        row.metadata_json = json.dumps({"existing": "keep"})
        db.get.return_value = row
        stage.process(
            [{"file_path": "/a.wav", "id": 5}], {}, {"db_session": db}
        )
        meta = json.loads(row.metadata_json)
        assert meta["existing"] == "keep"
        assert "quality_report" in meta

    def test_bad_existing_metadata_recovered(self, stage, mocker):
        _mock_analyzer(mocker, _report(score=0.9))
        db = MagicMock()
        row = self._sample(mocker)
        row.metadata_json = "{not json"
        db.get.return_value = row
        stage.process(
            [{"file_path": "/a.wav", "id": 5}], {}, {"db_session": db}
        )
        meta = json.loads(row.metadata_json)
        assert "quality_report" in meta

    def test_no_db_session_no_update(self, stage, mocker):
        _mock_analyzer(mocker, _report(score=0.1))
        # context without db_session must not crash or update
        out = stage.process(
            [{"file_path": "/a.wav", "id": 5}], {}, {}
        )
        assert out == []

    def test_no_sample_id_no_db_get(self, stage, mocker):
        _mock_analyzer(mocker, _report(score=0.1))
        db = MagicMock()
        stage.process(
            [{"file_path": "/a.wav"}], {}, {"db_session": db}
        )
        db.get.assert_not_called()

    def test_sample_row_missing_noop(self, stage, mocker):
        _mock_analyzer(mocker, _report(score=0.1))
        db = MagicMock()
        db.get.return_value = None
        stage.process(
            [{"file_path": "/a.wav", "id": 9}], {}, {"db_session": db}
        )
        db.get.assert_called_once_with(mod.SampleModel, 9)
        db.flush.assert_not_called()

    def test_sqlalchemy_error_logged_and_rolledback(self, stage, mocker, caplog):
        from sqlalchemy.exc import SQLAlchemyError

        _mock_analyzer(mocker, _report(score=0.1))
        db = MagicMock()
        db.get.side_effect = SQLAlchemyError("conn lost")
        with caplog.at_level(logging.ERROR, logger=MOD):
            stage.process(
                [{"file_path": "/a.wav", "id": 5}], {}, {"db_session": db}
            )
        assert any(
            r.getMessage() == "Failed to update sample 5 status: conn lost"
            for r in caplog.records
        )
        db.rollback.assert_called_once()

    def test_rollback_failure_logged(self, stage, mocker, caplog):
        from sqlalchemy.exc import SQLAlchemyError

        _mock_analyzer(mocker, _report(score=0.1))
        db = MagicMock()
        db.get.side_effect = SQLAlchemyError("boom")
        db.rollback.side_effect = SQLAlchemyError("no rollback")
        with caplog.at_level(logging.DEBUG, logger=MOD):
            stage.process(
                [{"file_path": "/a.wav", "id": 7}], {}, {"db_session": db}
            )
        assert any(
            r.getMessage() == "Rollback also failed for sample 7"
            for r in caplog.records
        )

    def test_metadata_update_error_logged(self, stage, mocker, caplog):
        from sqlalchemy.exc import SQLAlchemyError

        _mock_analyzer(mocker, _report(score=0.9))
        db = MagicMock()
        db.get.side_effect = SQLAlchemyError("db gone")
        with caplog.at_level(logging.ERROR, logger=MOD):
            stage.process(
                [{"file_path": "/a.wav", "id": 6}], {}, {"db_session": db}
            )
        assert any(
            r.getMessage() == "Failed to update sample 6 metadata: db gone"
            for r in caplog.records
        )

    def test_metadata_rollback_failure_logged(self, stage, mocker, caplog):
        from sqlalchemy.exc import SQLAlchemyError

        _mock_analyzer(mocker, _report(score=0.9))  # passes → metadata path
        db = MagicMock()
        db.get.side_effect = SQLAlchemyError("boom")
        db.rollback.side_effect = SQLAlchemyError("no rollback")
        with caplog.at_level(logging.DEBUG, logger=MOD):
            stage.process(
                [{"file_path": "/a.wav", "id": 8}], {}, {"db_session": db}
            )
        assert any(
            r.getMessage() == "Rollback also failed for sample 8"
            for r in caplog.records
        )
