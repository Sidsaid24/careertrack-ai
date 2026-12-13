import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

from ai_models import validate_response
from storage import DATA_FILE, read_sessions
from study import Recommendation, StudySession


DATABASE_FILE = DATA_FILE.with_name("careertrack.db")
JSON_MIGRATION = "study_sessions_json"
MAX_SQLITE_INTEGER = 2**63 - 1
SCHEMA_VERSION = 2
SESSION_FIELDS = (
    "topic, date, duration_minutes, category, difficulty, understanding, notes"
)
INSERT_SESSION = """
    INSERT INTO study_sessions (topic, date, duration_minutes, category,
                                difficulty, understanding, notes)
    VALUES (?, ?, ?, ?, ?, ?, ?)
"""


def connect_database(path: Path = DATABASE_FILE) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path)


def initialize_database(
    connection: sqlite3.Connection, json_path: Path | None = DATA_FILE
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
        migrate_schema(connection)
        migrated = connection.execute(
            "SELECT 1 FROM migrations WHERE name = ?", (JSON_MIGRATION,)
        ).fetchone()
        if migrated or json_path is None:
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


def migrate_schema(connection: sqlite3.Connection) -> None:
    version, = connection.execute("PRAGMA user_version").fetchone()
    if version > SCHEMA_VERSION:
        raise ValueError("База создана более новой версией приложения.")
    if version == 0:
        connection.execute("""
            ALTER TABLE study_sessions ADD COLUMN category TEXT
            CHECK (category IS NULL OR length(trim(category)) > 0)
        """)
        connection.execute("""
            ALTER TABLE study_sessions ADD COLUMN difficulty TEXT
            CHECK (difficulty IN ('Лёгкая', 'Средняя', 'Высокая'))
        """)
        connection.execute("""
            ALTER TABLE study_sessions ADD COLUMN understanding INTEGER
            CHECK (understanding BETWEEN 1 AND 5
                   AND typeof(understanding) = 'integer'
                   OR understanding IS NULL)
        """)
        connection.execute("ALTER TABLE study_sessions ADD COLUMN notes TEXT")
        connection.execute("""
            CREATE TABLE learning_goals (
                period TEXT NOT NULL PRIMARY KEY
                    CHECK (period IN ('week', 'month')),
                minutes INTEGER NOT NULL
                    CHECK (typeof(minutes) = 'integer' AND minutes > 0)
            )
        """)
        connection.execute("""
            CREATE TABLE ai_recommendations (
                id INTEGER PRIMARY KEY,
                created_at TEXT NOT NULL,
                goal TEXT NOT NULL,
                recommendation_type TEXT NOT NULL,
                minutes INTEGER NOT NULL CHECK (minutes IN (30, 60, 90, 120)),
                answer TEXT NOT NULL,
                model TEXT,
                finish_reason TEXT,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                total_tokens INTEGER,
                cost REAL
            )
        """)
        connection.execute("PRAGMA user_version = 1")
    if version < 2:
        connection.execute("""
            ALTER TABLE ai_recommendations ADD COLUMN structured_json TEXT
        """)
        connection.execute("PRAGMA user_version = 2")


def session_values(session: StudySession) -> tuple:
    if session.duration_minutes > MAX_SQLITE_INTEGER:
        raise ValueError("Длительность превышает допустимый диапазон SQLite.")
    return (
        session.topic, session.date.isoformat(), session.duration_minutes,
        session.category, session.difficulty, session.understanding,
        session.notes,
    )


def insert_session(
    connection: sqlite3.Connection, session: StudySession
) -> None:
    with connection:
        connection.execute(INSERT_SESSION, session_values(session))


def get_sessions(connection: sqlite3.Connection) -> list[StudySession]:
    rows = connection.execute(
        f"SELECT {SESSION_FIELDS} FROM study_sessions ORDER BY id"
    )
    return [
        StudySession(topic, date.fromisoformat(session_date), *details)
        for topic, session_date, *details in rows
    ]


def get_session(
    connection: sqlite3.Connection, session_id: int,
) -> StudySession:
    row = connection.execute(
        f"SELECT {SESSION_FIELDS} FROM study_sessions WHERE id = ?",
        (session_id,),
    ).fetchone()
    if row is None:
        raise ValueError("Занятие уже отсутствует в истории.")
    topic, day, *details = row
    return StudySession(topic, date.fromisoformat(day), *details)


def update_session(
    connection: sqlite3.Connection, session_id: int, session: StudySession,
) -> None:
    with connection:
        result = connection.execute("""
            UPDATE study_sessions
            SET topic = ?, date = ?, duration_minutes = ?, category = ?,
                difficulty = ?, understanding = ?, notes = ?
            WHERE id = ?
        """, (*session_values(session), session_id))
        if not result.rowcount:
            raise ValueError("Занятие уже отсутствует в истории.")


def delete_session(connection: sqlite3.Connection, session_id: int) -> None:
    with connection:
        result = connection.execute(
            "DELETE FROM study_sessions WHERE id = ?", (session_id,)
        )
        if not result.rowcount:
            raise ValueError("Занятие уже отсутствует в истории.")


def get_goals(connection: sqlite3.Connection) -> dict[str, int]:
    rows = connection.execute("SELECT period, minutes FROM learning_goals")
    return dict(rows)


def save_goals(connection: sqlite3.Connection, week: int, month: int) -> None:
    if any(type(value) is not int or not 0 < value <= MAX_SQLITE_INTEGER
           for value in (week, month)):
        raise ValueError("Цели должны быть положительными целыми числами.")
    with connection:
        connection.executemany("""
            INSERT INTO learning_goals (period, minutes) VALUES (?, ?)
            ON CONFLICT(period) DO UPDATE SET minutes = excluded.minutes
        """, (("week", week), ("month", month)))


@dataclass(frozen=True)
class SavedRecommendation:
    id: int
    created_at: str
    goal: str
    recommendation_type: str
    minutes: int
    result: Recommendation


def save_recommendation(
    connection: sqlite3.Connection, goal: str, recommendation_type: str,
    minutes: int, result: Recommendation,
) -> None:
    structured_json = None
    if result.structured is not None:
        if result.finish_reason == "length":
            raise ValueError("Неполный ответ нельзя сохранить.")
        structured_json = result.structured.model_dump_json()
        validate_response(structured_json, recommendation_type, minutes)
    with connection:
        connection.execute("""
            INSERT INTO ai_recommendations (
                created_at, goal, recommendation_type, minutes, answer, model,
                finish_reason, prompt_tokens, completion_tokens, total_tokens,
                cost, structured_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            goal, recommendation_type, minutes, result.text, result.model,
            result.finish_reason, result.prompt_tokens,
            result.completion_tokens, result.total_tokens, result.cost,
            structured_json,
        ))


def get_recommendations(
    connection: sqlite3.Connection,
) -> list[SavedRecommendation]:
    rows = connection.execute("""
        SELECT id, created_at, goal, recommendation_type, minutes, answer,
               model, finish_reason, prompt_tokens, completion_tokens,
               total_tokens, cost, structured_json
        FROM ai_recommendations ORDER BY id DESC
    """)
    records = []
    for row in rows:
        structured = None
        answer = row[5]
        if row[-1] is not None:
            try:
                structured = validate_response(row[-1], row[3], row[4])
            except ValueError:
                answer = "Сохранённый структурированный ответ повреждён."
        result = Recommendation(answer, *row[6:-1], structured=structured)
        records.append(SavedRecommendation(*row[:5], result))
    return records


def delete_recommendation(
    connection: sqlite3.Connection, recommendation_id: int,
) -> None:
    with connection:
        result = connection.execute(
            "DELETE FROM ai_recommendations WHERE id = ?", (recommendation_id,)
        )
        if not result.rowcount:
            raise ValueError("Рекомендация уже отсутствует в истории.")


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
