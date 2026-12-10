import sqlite3
from datetime import date
from pathlib import Path

from storage import DATA_FILE, read_sessions
from study import StudySession


DATABASE_FILE = DATA_FILE.with_name("careertrack.db")
JSON_MIGRATION = "study_sessions_json"
MAX_SQLITE_INTEGER = 2**63 - 1
INSERT_SESSION = """
    INSERT INTO study_sessions (topic, date, duration_minutes)
    VALUES (?, ?, ?)
"""


def connect_database(path: Path = DATABASE_FILE) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path)


def initialize_database(
    connection: sqlite3.Connection, json_path: Path = DATA_FILE
) -> None:
    with connection:
        # Acquire the write lock before checking the migration marker.
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("""
            CREATE TABLE IF NOT EXISTS study_sessions (
                id INTEGER PRIMARY KEY,
                topic TEXT NOT NULL CHECK (length(trim(topic)) > 0),
                date TEXT NOT NULL CHECK (
                    date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'
                    AND substr(date, 1, 4) <> '0000'
                    AND date(date, '+0 days') IS date
                ),
                duration_minutes INTEGER NOT NULL CHECK (
                    typeof(duration_minutes) = 'integer'
                    AND duration_minutes > 0
                )
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS migrations (
                name TEXT NOT NULL PRIMARY KEY
            )
        """)
        migrated = connection.execute(
            "SELECT 1 FROM migrations WHERE name = ?", (JSON_MIGRATION,)
        ).fetchone()
        if migrated:
            return

        # Leave the migration pending if no source file exists yet.
        try:
            sessions = read_sessions(json_path)
        except FileNotFoundError:
            return

        connection.executemany(
            INSERT_SESSION, (session_values(session) for session in sessions)
        )
        connection.execute(
            "INSERT INTO migrations (name) VALUES (?)", (JSON_MIGRATION,)
        )


def session_values(session: StudySession) -> tuple[str, str, int]:
    if session.duration_minutes > MAX_SQLITE_INTEGER:
        raise ValueError("Длительность превышает допустимый диапазон SQLite.")
    return session.topic, session.date.isoformat(), session.duration_minutes


def insert_session(
    connection: sqlite3.Connection, session: StudySession
) -> None:
    with connection:
        connection.execute(INSERT_SESSION, session_values(session))


def get_sessions(connection: sqlite3.Connection) -> list[StudySession]:
    rows = connection.execute(
        "SELECT topic, date, duration_minutes FROM study_sessions ORDER BY id"
    )
    return [
        StudySession(topic, date.fromisoformat(session_date), duration)
        for topic, session_date, duration in rows
    ]


def get_summary(
    connection: sqlite3.Connection,
) -> tuple[int, int, dict[str, int]]:
    with connection:
        connection.execute("BEGIN")
        count, total = connection.execute("""
            SELECT COUNT(*), COALESCE(SUM(duration_minutes), 0)
            FROM study_sessions
        """).fetchone()
        by_topic = dict(connection.execute("""
            SELECT topic, SUM(duration_minutes)
            FROM study_sessions
            GROUP BY topic
            ORDER BY MIN(id)
        """))
    return count, total, by_topic
