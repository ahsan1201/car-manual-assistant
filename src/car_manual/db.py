"""SQLite: the ordinary tables. Vectors live in Chroma instead."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS manuals (
    name        TEXT PRIMARY KEY,   -- also the name of the Chroma collection
    file_name   TEXT NOT NULL,
    file_sha256 TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    prepared_at TEXT NOT NULL       -- UTC
);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return connection


def save_manual(path: Path, name: str, file_name: str, sha256: str, chunk_count: int) -> None:
    prepared_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(connect(path)) as connection, connection:
        connection.execute(
            "INSERT OR REPLACE INTO manuals VALUES (?, ?, ?, ?, ?)",
            (name, file_name, sha256, chunk_count, prepared_at),
        )
