"""
Database utilities for sample-orchestrator using SQLModel.

This module provides database connection and session management functions.
The get_db function is a context manager that yields a SQLModel session.
"""

import contextlib
import json
import logging
import os
from collections.abc import Generator

from sqlalchemy import text
from sqlmodel import Session, SQLModel, create_engine, select

# Configure logging
logger = logging.getLogger(__name__)

# Global variables for engine
engine = None


def get_engine():
    """Returns the SQLModel engine, initializing it if necessary."""
    global engine
    if engine is None:
        # Get database URL from environment variable or default
        DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./data/orchestrator.db")

        # Ensure the directory exists for SQLite
        if DATABASE_URL.startswith("sqlite:///"):
            db_path = DATABASE_URL.replace("sqlite:///", "").split("?")[0]
            db_dir = os.path.dirname(db_path)
            if db_dir:
                os.makedirs(db_dir, exist_ok=True)

        # Create engine with connection pool settings
        engine = create_engine(
            DATABASE_URL,
            connect_args={"check_same_thread": False, "timeout": 30},
            echo=os.getenv("SQL_ECHO", "false").lower() == "true",
        )
    return engine


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a SQLModel session.

    Commits on success, rolls back on error, always closes the session.
    For non-request code paths that need a context manager, use
    :func:`session_scope` instead.

    Yields:
        Session: SQLModel session object
    """
    with Session(get_engine()) as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            logger.exception("Database session error")
            raise


@contextlib.contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Context-manager variant of :func:`get_db` for use with 'with'."""
    yield from get_db()


def _configure_sqlite_wal(engine) -> None:
    """Enable WAL mode and busy timeout for file-backed SQLite databases."""
    if engine.dialect.name != "sqlite":
        return
    db_name = engine.url.database
    if db_name in (None, "", ":memory:"):
        return
    with engine.begin() as conn:
        conn.execute(text("PRAGMA journal_mode=WAL"))
        conn.execute(text("PRAGMA synchronous=NORMAL"))
        conn.execute(text("PRAGMA busy_timeout=30000"))


def _ensure_recording_provenance_columns(engine) -> None:
    """Safely add provenance columns to legacy SQLite recordings tables."""
    if engine.dialect.name != "sqlite":
        return
    columns = (
        ("parent_recording_id", "INTEGER REFERENCES recordings(id)"),
        ("chunk_index", "INTEGER"),
        ("source_start_time", "REAL"),
        ("source_end_time", "REAL"),
        ("recording_role", "VARCHAR(32) DEFAULT 'upload'"),
    )
    with engine.begin() as conn:
        rows = conn.execute(text("PRAGMA table_info(recordings)")).fetchall()
        existing = {row[1] for row in rows}
        for col_name, ddl in columns:
            if col_name not in existing:
                conn.execute(
                    text(f"ALTER TABLE recordings ADD COLUMN {col_name} {ddl}")
                )
                logger.info("Added column '%s' to recordings table", col_name)


def _ensure_phase_b_columns(engine) -> None:
    """Safely add Phase B columns to legacy SQLite recordings and processing_jobs tables."""
    if engine.dialect.name != "sqlite":
        return
    table_columns = {
        "recordings": (
            ("is_materialized", "BOOLEAN DEFAULT 1"),
            ("padded_start_time", "REAL"),
            ("padded_end_time", "REAL"),
            ("bpm_confidence", "REAL"),
            ("bpm_override", "REAL"),
            ("needs_bpm_review", "BOOLEAN DEFAULT 0"),
        ),
        "processing_jobs": (
            ("parent_job_id", "INTEGER REFERENCES processing_jobs(id)"),
            ("stage_name", "VARCHAR(64)"),
            ("profile_id", "INTEGER REFERENCES pipeline_profiles(id)"),
            ("worker_pid", "INTEGER"),
        ),
    }
    with engine.begin() as conn:
        for table_name, columns in table_columns.items():
            rows = conn.execute(text(f"PRAGMA table_info({table_name})")).fetchall()
            if not rows:
                continue
            existing = {row[1] for row in rows}
            for col_name, ddl in columns:
                if col_name not in existing:
                    conn.execute(
                        text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {ddl}")
                    )
                    logger.info("Added column '%s' to %s table", col_name, table_name)


def _ensure_default_pipeline_profile(engine) -> None:
    """Seed one editable Default pipeline profile if none is marked default."""
    from src.database.models import PipelineProfileModel

    with Session(engine) as session:
        existing = session.exec(
            select(PipelineProfileModel).where(
                PipelineProfileModel.is_default == True  # noqa: E712
            )
        ).first()
        if existing is not None:
            return
        by_name = session.exec(
            select(PipelineProfileModel).where(PipelineProfileModel.name == "Default")
        ).first()
        if by_name is not None:
            by_name.is_default = True
            session.add(by_name)
            session.commit()
            return
        profile = PipelineProfileModel(
            name="Default",
            is_default=True,
            description=(
                "Default unattended pipeline profile: virtual silence-split passages, "
                "exhaustive Pass-1 + Pass-2 loop extraction, and upload-wide grouping."
            ),
            chunking_config_json=json.dumps(
                {
                    "min_silence_seconds": 2.0,
                    "min_chunk_seconds": 1.5,
                    "pad_seconds": 0.25,
                    "fixed_threshold_db": None,
                    "materialize_wavs": False,
                }
            ),
            extraction_config_json=json.dumps(
                {
                    "bar_counts": [1, 2, 4, 8],
                    "min_score": 0.25,
                    "run_pass2_fragments": True,
                    "allow_marginal_stretch": False,
                    "micro_jitter_ms": 75.0,
                }
            ),
            grouping_config_json=json.dumps(
                {
                    "scope": "upload",
                    "detectors": [
                        "exact_repeat",
                        "beat_rotation",
                        "octave_transposition",
                        "rotated_octave",
                        "scale_containment",
                    ],
                }
            ),
        )
        session.add(profile)
        session.commit()
        logger.info("Seeded default pipeline profile")


def init_db() -> None:
    """
    Initialize the database by creating all tables.
    """
    # Import models here to register them with SQLModel metadata
    from src.database import models  # noqa: F401

    engine = get_engine()
    _configure_sqlite_wal(engine)
    SQLModel.metadata.create_all(engine)
    _ensure_recording_provenance_columns(engine)
    _ensure_phase_b_columns(engine)
    _ensure_default_pipeline_profile(engine)
    logger.info("Database tables created or verified")
