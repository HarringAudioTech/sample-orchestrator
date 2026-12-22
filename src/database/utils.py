"""
Database utilities for sample-orchestrator using SQLModel.

This module provides database connection and session management functions.
The get_db function is a context manager that yields a SQLModel session.
"""

import contextlib
import logging
import os
from collections.abc import Generator

from sqlmodel import Session, SQLModel, create_engine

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
            connect_args={"check_same_thread": False},  # Needed for SQLite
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


def init_db() -> None:
    """
    Initialize the database by creating all tables.
    """
    # Import models here to register them with SQLModel metadata
    from src.database import models  # noqa: F401
    
    engine = get_engine()
    SQLModel.metadata.create_all(engine)
    logger.info("Database tables created or verified")
