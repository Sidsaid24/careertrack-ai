import json
import sqlite3
from contextlib import closing

import pytest

from database import (
    connect_database,
    get_sessions,
    get_summary,
    initialize_database,
    insert_session,
)
from study import create_session


@pytest.fixture
def database_paths(tmp_path):
    return tmp_path / "data" / "careertrack.db", tmp_path / "legacy.json"


@pytest.fixture
def connection(database_paths):
    db_path, json_path = database_paths
    with closing(connect_database(db_path)) as connection:
        initialize_database(connection, json_path)
        yield connection


def write_legacy_json(path, sessions):
    records = [
        {
            "topic": session.topic,
            "date": session.date.isoformat(),
            "duration_minutes": session.duration_minutes,
        }
        for session in sessions
    ]
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


def test_create_database(connection, database_paths):
    db_path, _ = database_paths
    assert db_path.is_file()
    tables = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    )
    assert {name for (name,) in tables} == {
        "study_sessions", "migrations", "learning_goals", "ai_recommendations",
    }


def test_empty_database(connection):
    assert get_sessions(connection) == []
    assert get_summary(connection) == (0, 0, {})


def test_insert_and_read_after_reopening(connection, database_paths):
    db_path, _ = database_paths
    session = create_session("Python: строки 'и кавычки'", "2026-12-11", "25")
    insert_session(connection, session)
    with closing(connect_database(db_path)) as reopened:
        assert get_sessions(reopened) == [session]


def test_summary(connection):
    entries = [("Циклы", "25"), ("Списки", "15"), ("Циклы", "10")]
    for topic, duration in entries:
        session = create_session(topic, "2026-12-11", duration)
        insert_session(connection, session)

    assert get_summary(connection) == (3, 50, {"Циклы": 35, "Списки": 15})


def test_migration_preserves_duplicates_and_source(database_paths):
    db_path, json_path = database_paths
    first = create_session("Циклы", "2026-12-11", "25")
    second = create_session("Списки", "2026-12-11", "15")
    original_sessions = [first, first, second]
    write_legacy_json(json_path, original_sessions)
    original_content = json_path.read_bytes()

    with closing(connect_database(db_path)) as connection:
        initialize_database(connection, json_path)
        assert get_sessions(connection) == original_sessions
        assert get_summary(connection) == (3, 65, {"Циклы": 50, "Списки": 15})

    with closing(connect_database(db_path)) as connection:
        initialize_database(connection, json_path)
        assert get_sessions(connection) == original_sessions
    assert json_path.read_bytes() == original_content


def test_failed_migration_rolls_back_rows_and_can_retry(
    connection, database_paths
):
    _, json_path = database_paths
    existing = create_session("Строки", "2026-12-10", "20")
    first = create_session("Циклы", "2026-12-11", "25")
    second = create_session("Списки", "2026-12-11", "15")
    insert_session(connection, existing)
    write_legacy_json(json_path, [first, second])
    original_content = json_path.read_bytes()

    connection.execute("""
        CREATE TRIGGER reject_second_session
        BEFORE INSERT ON study_sessions
        WHEN NEW.topic = 'Списки'
        BEGIN
            SELECT RAISE(ABORT, 'simulated migration error');
        END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="simulated migration"):
        initialize_database(connection, json_path)

    assert get_sessions(connection) == [existing]
    markers = connection.execute("SELECT COUNT(*) FROM migrations").fetchone()
    assert markers == (0,)
    assert json_path.read_bytes() == original_content

    connection.execute("DROP TRIGGER reject_second_session")
    initialize_database(connection, json_path)
    assert get_sessions(connection) == [existing, first, second]


def test_invalid_json_preserves_existing_data(connection, database_paths):
    _, json_path = database_paths
    existing = create_session("Строки", "2026-12-10", "20")
    insert_session(connection, existing)
    json_path.write_bytes(b"[{")

    with pytest.raises(ValueError):
        initialize_database(connection, json_path)

    assert get_sessions(connection) == [existing]
    assert json_path.read_bytes() == b"[{"
