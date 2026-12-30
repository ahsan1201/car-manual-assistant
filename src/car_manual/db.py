"""SQLite: the ordinary tables. Vectors live in Chroma instead."""

import sqlite3
from contextlib import closing
from dataclasses import astuple, dataclass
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

CREATE TABLE IF NOT EXISTS question_log (
    id         INTEGER PRIMARY KEY,
    asked_at   TEXT NOT NULL,       -- UTC
    manual     TEXT NOT NULL,
    question   TEXT NOT NULL,
    answer     TEXT NOT NULL,
    declined   TEXT NOT NULL,       -- why there was no answer, or '' if there was one
    best_score REAL,                -- NULL when declined before searching
    seconds    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS car_profile (
    id                INTEGER PRIMARY KEY CHECK (id = 1),  -- there is only one car
    name              TEXT NOT NULL,
    different_version INTEGER NOT NULL,  -- 1 if the manual is for another version of the car
    snowy_winters     INTEGER NOT NULL,
    carries_children  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS tips (
    id         INTEGER PRIMARY KEY,
    manual     TEXT NOT NULL,
    chunk_id   TEXT NOT NULL,       -- the passage it was written from
    text       TEXT NOT NULL,
    pages      TEXT NOT NULL,       -- from the passage, never from the LLM
    section    TEXT NOT NULL,
    passage    TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'draft'
               CHECK (status IN ('draft', 'approved', 'sent', 'rejected')),
    created_at TEXT NOT NULL,       -- UTC
    decided_at TEXT,                -- UTC, when it was approved or rejected
    UNIQUE (manual, chunk_id)       -- a rejected passage is never drafted again
);

CREATE TABLE IF NOT EXISTS send_log (
    day    TEXT PRIMARY KEY,        -- local date: the database allows one email a day
    tip_id INTEGER NOT NULL REFERENCES tips (id),
    status TEXT NOT NULL CHECK (status IN ('sending', 'sent')),
    at     TEXT NOT NULL            -- UTC
);
"""


@dataclass(frozen=True)
class Profile:
    name: str = "My car"
    different_version: bool = False
    snowy_winters: bool = True
    carries_children: bool = True


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return connection


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_manual(path: Path, name: str, file_name: str, sha256: str, chunk_count: int) -> None:
    with closing(connect(path)) as connection, connection:
        connection.execute(
            "INSERT OR REPLACE INTO manuals VALUES (?, ?, ?, ?, ?)",
            (name, file_name, sha256, chunk_count, _now()),
        )


def log_question(
    path: Path,
    *,
    manual: str,
    question: str,
    answer: str,
    declined: str,
    best_score: float | None,
    seconds: float,
) -> None:
    with closing(connect(path)) as connection, connection:
        connection.execute(
            "INSERT INTO question_log"
            " (asked_at, manual, question, answer, declined, best_score, seconds)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (_now(), manual, question, answer, declined, best_score, round(seconds, 2)),
        )


# --- Daily tip ---------------------------------------------------------------


def save_profile(path: Path, profile: Profile) -> None:
    with closing(connect(path)) as connection, connection:
        connection.execute(
            "INSERT OR REPLACE INTO car_profile VALUES (1, ?, ?, ?, ?)", astuple(profile)
        )


def load_profile(path: Path) -> Profile | None:
    with closing(connect(path)) as connection:
        row = connection.execute("SELECT * FROM car_profile").fetchone()
    if row is None:
        return None
    return Profile(
        row["name"],
        bool(row["different_version"]),
        bool(row["snowy_winters"]),
        bool(row["carries_children"]),
    )


def add_draft(
    path: Path, *, manual: str, chunk_id: str, text: str, pages: str, section: str, passage: str
) -> None:
    with closing(connect(path)) as connection, connection:
        connection.execute(
            "INSERT OR IGNORE INTO tips"
            " (manual, chunk_id, text, pages, section, passage, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (manual, chunk_id, text, pages, section, passage, _now()),
        )


def get_tips(path: Path, manual: str, status: str) -> list[sqlite3.Row]:
    """Oldest decision first, so approved tips are sent in the order they were approved."""
    with closing(connect(path)) as connection:
        return connection.execute(
            "SELECT * FROM tips WHERE manual = ? AND status = ? ORDER BY decided_at, id",
            (manual, status),
        ).fetchall()


def used_chunks(path: Path, manual: str) -> set[str]:
    with closing(connect(path)) as connection:
        rows = connection.execute("SELECT chunk_id FROM tips WHERE manual = ?", (manual,))
        return {row["chunk_id"] for row in rows}


def decide_tip(path: Path, tip_id: int, status: str) -> None:
    """Approve or reject a tip. One that was already sent never changes."""
    if status not in ("approved", "rejected"):
        raise ValueError(f"A person can only approve or reject a tip, not mark it {status!r}.")
    with closing(connect(path)) as connection, connection:
        connection.execute(
            "UPDATE tips SET status = ?, decided_at = ?"
            " WHERE id = ? AND status IN ('draft', 'approved')",
            (status, _now(), tip_id),
        )


def sent_on(path: Path, day: str) -> bool:
    with closing(connect(path)) as connection:
        row = connection.execute("SELECT 1 FROM send_log WHERE day = ?", (day,)).fetchone()
    return row is not None


def claim_day(path: Path, day: str, tip_id: int) -> bool:
    """Reserve today for one tip, before sending. False if the day or tip is already taken."""
    with closing(connect(path)) as connection:
        try:
            with connection:  # both changes happen, or neither does
                connection.execute(
                    "INSERT INTO send_log VALUES (?, ?, 'sending', ?)", (day, tip_id, _now())
                )
                changed = connection.execute(
                    "UPDATE tips SET status = 'sent' WHERE id = ? AND status = 'approved'",
                    (tip_id,),
                )
                if changed.rowcount != 1:
                    raise sqlite3.IntegrityError("the tip is no longer approved")
        except sqlite3.IntegrityError:
            return False
    return True


def confirm_sent(path: Path, day: str) -> None:
    with closing(connect(path)) as connection, connection:
        connection.execute("UPDATE send_log SET status = 'sent', at = ? WHERE day = ?", (_now(), day))


def release_day(path: Path, day: str, tip_id: int) -> None:
    """Undo claim_day, for when the mail server definitely refused the email."""
    with closing(connect(path)) as connection, connection:
        connection.execute("DELETE FROM send_log WHERE day = ? AND status = 'sending'", (day,))
        connection.execute("UPDATE tips SET status = 'approved' WHERE id = ?", (tip_id,))
