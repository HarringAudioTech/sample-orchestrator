"""Mutation-focused tests for src.database.utils."""

import logging
from unittest.mock import MagicMock

import pytest
from sqlmodel import Session, SQLModel

from src.database import utils


@pytest.fixture(autouse=True)
def _reset_engine():
    """Each test gets a fresh global engine; the conftest engine is restored."""
    original = utils.engine
    utils.engine = None
    yield
    utils.engine = original


class TestModuleInit:
    def test_engine_starts_as_none(self):
        """Fresh module state must allow lazy init (None, not a falsy stand-in)."""
        import subprocess
        import sys

        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from src.database import utils; "
                "assert utils.engine is None, utils.engine",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


class TestGetEngine:
    def test_creates_engine_with_sqlite_url(self, monkeypatch, tmp_path):
        db = tmp_path / "sub" / "t.db"
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db}")
        eng = utils.get_engine()
        assert eng is utils.engine
        assert eng.echo is False  # a real Engine, not a falsy stand-in
        assert db.parent.is_dir()  # missing dir was created

    def test_existing_db_dir_ok(self, monkeypatch, tmp_path):
        """makedirs must be exist_ok=True: a pre-existing dir is fine."""
        db = tmp_path / "exists" / "t.db"
        db.parent.mkdir()
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db}")
        assert utils.get_engine() is not None

    def test_default_url_used_when_env_missing(self, monkeypatch, tmp_path):
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.chdir(tmp_path)
        eng = utils.get_engine()
        assert eng.url.database.endswith("orchestrator.db")
        assert (tmp_path / "data").is_dir()

    def test_query_string_stripped_from_sqlite_path(self, monkeypatch, tmp_path):
        """'?query' must not leak into the directory name."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DATABASE_URL", "sqlite:///bare.db?x=q/y")
        utils.get_engine()
        assert not (tmp_path / "bare.db?x=q").exists()
        assert not (tmp_path / "bare.db?x").exists()

    def test_sqlite_check_same_thread_disabled(self, monkeypatch, mocker):
        monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
        ce = mocker.patch.object(utils, "create_engine", return_value=MagicMock())
        utils.get_engine()
        assert ce.call_args.kwargs["connect_args"] == {
            "check_same_thread": False,
            "timeout": 30,
        }

    def test_bare_filename_sqlite_url(self, monkeypatch, tmp_path):
        """sqlite:///file.db (no dir component) must not crash on makedirs('')."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DATABASE_URL", "sqlite:///bare.db")
        eng = utils.get_engine()
        assert eng is not None

    def test_memory_sqlite_skips_makedirs(self, monkeypatch, mocker):
        monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
        mkdir = mocker.patch.object(utils.os, "makedirs")
        utils.get_engine()
        mkdir.assert_not_called()

    def test_non_sqlite_url_no_makedirs(self, monkeypatch, mocker):
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h/db")
        mkdir = mocker.patch.object(utils.os, "makedirs")
        mocker.patch.object(utils, "create_engine", return_value=MagicMock())
        utils.get_engine()
        mkdir.assert_not_called()

    def test_caches_engine(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
        assert utils.get_engine() is utils.get_engine()

    def test_sql_echo_flag(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
        monkeypatch.setenv("SQL_ECHO", "true")
        assert utils.get_engine().echo is True
        utils.engine = None
        monkeypatch.setenv("SQL_ECHO", "false")
        assert utils.get_engine().echo is False


class TestGetDb:
    def test_commits_on_success(self, mocker):
        session = MagicMock(spec=Session)
        session.__enter__.return_value = session
        session.__exit__.return_value = False
        mocker.patch.object(utils, "Session", return_value=session)
        mocker.patch.object(utils, "get_engine", return_value=MagicMock())
        gen = utils.get_db()
        assert next(gen) is session
        with pytest.raises(StopIteration):
            next(gen)
        session.commit.assert_called_once()
        session.rollback.assert_not_called()

    def test_rolls_back_and_reraises_on_error(self, mocker, caplog):
        session = MagicMock(spec=Session)
        session.__enter__.return_value = session
        session.__exit__.return_value = False
        session.commit.side_effect = ValueError("commit boom")
        mocker.patch.object(utils, "Session", return_value=session)
        mocker.patch.object(utils, "get_engine", return_value=MagicMock())
        gen = utils.get_db()
        next(gen)
        with caplog.at_level(logging.ERROR, logger="src.database.utils"):
            with pytest.raises(ValueError, match="commit boom"):
                next(gen)
        session.rollback.assert_called_once()
        assert any(r.message == "Database session error" for r in caplog.records)

    def test_rolls_back_when_body_raises(self, mocker):
        session = MagicMock(spec=Session)
        session.__enter__.return_value = session
        session.__exit__.return_value = False
        mocker.patch.object(utils, "Session", return_value=session)
        mocker.patch.object(utils, "get_engine", return_value=MagicMock())
        gen = utils.get_db()
        next(gen)
        with pytest.raises(RuntimeError, match="body fail"):
            gen.throw(RuntimeError("body fail"))
        session.rollback.assert_called_once()


class TestSessionScope:
    def test_context_manager_commits(self, mocker):
        session = MagicMock(spec=Session)
        session.__enter__.return_value = session
        session.__exit__.return_value = False
        mocker.patch.object(utils, "Session", return_value=session)
        mocker.patch.object(utils, "get_engine", return_value=MagicMock())
        with utils.session_scope() as s:
            assert s is session
        session.commit.assert_called_once()


class TestInitDb:
    def test_creates_tables(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
        utils.init_db()
        eng = utils.get_engine()
        tables = set(SQLModel.metadata.tables)
        assert "projects" in tables
        with Session(eng) as s:
            assert s.get_bind() is eng

    def test_logs_creation(self, monkeypatch, caplog):
        monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
        with caplog.at_level(logging.INFO, logger="src.database.utils"):
            utils.init_db()
        assert any(
            r.message == "Database tables created or verified" for r in caplog.records
        )
