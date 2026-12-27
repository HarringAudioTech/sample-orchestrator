"""Standalone subprocess entry point for background silence passage chunking."""

from __future__ import annotations

import sys
from pathlib import Path

from sqlalchemy import text
from sqlmodel import create_engine

from src.core import chunking_jobs
from src.database import models as _models  # noqa: F401


def main(argv: list[str]) -> int:
    """Execute one silence-chunking job in an isolated OS process."""
    if len(argv) < 3:
        sys.stderr.write(
            "Usage: python -m src.core.chunking_worker <job_id> <database_url> [chunk_root]\n"
        )
        return 2
    job_id = int(argv[1])
    database_url = argv[2]
    if len(argv) >= 4 and argv[3]:
        chunking_jobs.CHUNK_ROOT = Path(argv[3])

    engine = create_engine(
        database_url,
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    try:
        if engine.dialect.name == "sqlite" and engine.url.database not in (
            None,
            "",
            ":memory:",
        ):
            with engine.begin() as conn:
                conn.execute(text("PRAGMA journal_mode=WAL"))
                conn.execute(text("PRAGMA synchronous=NORMAL"))
                conn.execute(text("PRAGMA busy_timeout=30000"))
        chunking_jobs.execute_chunking_job(job_id, engine)
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
