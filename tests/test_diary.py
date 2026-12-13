import json
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from ai_assistant import build_messages
from analytics import build_report, calculate_goal_progress, summarize_history
from database import (
    connect_database,
    delete_recommendation,
    delete_session,
    get_goals,
    get_recommendations,
    get_session,
    initialize_database,
    insert_session,
    save_goals,
    save_recommendation,
    update_session,
)
from study import Recommendation, Streaks, calculate_streaks, create_session


def create_v06_database(connection: sqlite3.Connection) -> None:
    with connection:
        connection.execute("""
            CREATE TABLE study_sessions (
                id INTEGER PRIMARY KEY, topic TEXT NOT NULL,
                date TEXT NOT NULL, duration_minutes INTEGER NOT NULL
            )
        """)
        connection.execute("CREATE TABLE migrations (name TEXT PRIMARY KEY)")
        connection.execute("INSERT INTO migrations VALUES ('study_sessions_json')")
        connection.execute("""
            INSERT INTO study_sessions VALUES (42, 'Старая тема', '2026-12-10', 25)
        """)


def test_upgrade_preserves_legacy_rows_and_runs_once(tmp_path: Path) -> None:
    path = tmp_path / "careertrack.db"
    legacy = tmp_path / "study_sessions.json"
    legacy.write_text("[{", encoding="utf-8")
    with closing(connect_database(path)) as connection:
        create_v06_database(connection)
        initialize_database(connection, legacy)
        initialize_database(connection, legacy)
        assert connection.execute("PRAGMA user_version").fetchone() == (2,)
        assert connection.execute("SELECT COUNT(*) FROM study_sessions").fetchone() == (1,)
        session = get_session(connection, 42)
        assert session == create_session("Старая тема", "2026-12-10", "25")
    assert legacy.read_text(encoding="utf-8") == "[{"


def test_failed_upgrade_rolls_back_columns_and_version(tmp_path: Path) -> None:
    with closing(connect_database(tmp_path / "careertrack.db")) as connection:
        create_v06_database(connection)
        connection.execute("CREATE TABLE learning_goals (dummy TEXT)")
        with pytest.raises(sqlite3.OperationalError, match="already exists"):
            initialize_database(connection, tmp_path / "legacy.json")
        names = [row[1] for row in connection.execute(
            "PRAGMA table_info(study_sessions)"
        )]
        assert names == ["id", "topic", "date", "duration_minutes"]
        assert connection.execute("PRAGMA user_version").fetchone() == (0,)
        connection.execute("DROP TABLE learning_goals")
        initialize_database(connection, tmp_path / "legacy.json")
        assert get_session(connection, 42).topic == "Старая тема"


def test_update_delete_and_missing_session(tmp_path: Path) -> None:
    with closing(connect_database(tmp_path / "careertrack.db")) as connection:
        initialize_database(connection, tmp_path / "legacy.json")
        original = create_session("JOIN", "2026-12-10", "25")
        updated = create_session(
            "JOIN", "2026-12-11", "40", category=" SQL ",
            difficulty="Высокая", understanding=4, notes=" Повторить LEFT JOIN ",
        )
        insert_session(connection, original)
        update_session(connection, 1, updated)
        assert get_session(connection, 1) == updated
        assert build_report(connection).total_minutes == 40
        delete_session(connection, 1)
        assert build_report(connection).session_count == 0
        with pytest.raises(ValueError, match="отсутствует"):
            update_session(connection, 1, updated)
        with pytest.raises(ValueError, match="отсутствует"):
            delete_session(connection, 1)
        with pytest.raises(ValueError, match="отсутствует"):
            get_session(connection, 1)


@pytest.mark.parametrize("fields", [
    {"difficulty": "Очень высокая"}, {"understanding": 0},
    {"understanding": 6}, {"understanding": 2.5}, {"understanding": True},
])
def test_invalid_optional_fields(fields: dict) -> None:
    with pytest.raises(ValueError):
        create_session("JOIN", "2026-12-10", "25", **fields)


def test_goals_across_month_and_year(tmp_path: Path) -> None:
    with closing(connect_database(tmp_path / "careertrack.db")) as connection:
        initialize_database(connection, tmp_path / "legacy.json")
        assert get_goals(connection) == {}
        save_goals(connection, 40, 100)
        save_goals(connection, 30, 70)
        with pytest.raises(ValueError):
            save_goals(connection, 0, 100)
        goals = get_goals(connection)
        assert goals == {"week": 30, "month": 70}
        for day in ("2026-12-27", "2026-12-31", "2027-01-01", "2027-01-04"):
            insert_session(connection, create_session("SQL", day, "30"))
        report = build_report(connection)
        progress = calculate_goal_progress(report, goals, date(2027, 1, 1))
        assert progress["week"].actual == 60
        assert progress["week"].percentage == 200
        assert progress["week"].remaining == 0
        assert progress["month"].actual == 30
        assert progress["month"].remaining == 40
        progress = calculate_goal_progress(report, goals, date(2027, 1, 4))
        assert progress["week"].actual == 30
        assert progress["month"].actual == 60


def test_streak_counts_distinct_days_and_ignores_future() -> None:
    days = list(map(date.fromisoformat, (
        "2026-12-27", "2026-12-28", "2026-12-29", "2026-12-31",
        "2027-01-01", "2027-01-01", "2027-01-03", "2027-01-04",
    )))
    assert calculate_streaks(days, date(2027, 1, 2)) == Streaks(2, 3, 5)
    assert calculate_streaks(days, date(2027, 1, 1)) == Streaks(2, 3, 5)
    assert calculate_streaks(days, date(2027, 1, 7)) == Streaks(0, 3, 7)
    assert calculate_streaks(days, date(2026, 12, 1)) == Streaks(0, 0, 0)


def test_categories_and_ai_aggregates_do_not_include_notes() -> None:
    history = pd.DataFrame([
        ("JOIN", "2026-12-10", 20, "SQL", "Высокая", 3, "Личная заметка"),
        ("JOIN", "2026-12-11", 40, "SQL", "Высокая", 5, None),
        ("JOIN", "2026-12-11", 10, "Python", None, None, None),
        ("Старая тема", "2026-12-10", 10, None, None, None, None),
    ], columns=[
        "topic", "date", "duration_minutes", "category", "difficulty",
        "understanding", "notes",
    ])
    report = summarize_history(history)
    by_subtopic = report.by_subtopic.dropna().set_index(["category", "topic"])
    assert by_subtopic["total_minutes"].to_dict() == {
        ("SQL", "JOIN"): 60, ("Python", "JOIN"): 10,
    }
    _, prompt = build_messages(
        report, "Аналитик", "План следующего занятия", 60,
        today=date(2026, 12, 12),
    )
    assert "Личная заметка" not in prompt["content"]
    assert "2026-12-11" not in prompt["content"]
    sent = json.loads(prompt["content"])
    assert sent["Средняя самооценка"] == 4
    assert sent["Количество самооценок"] == 2
    assert sent["Текущая серия дней"] == 2
    assert {"category": "Без категории", "total_minutes": 10, "session_count": 1} in (
        sent["Категории"]
    )


def test_recommendation_storage_and_delete(tmp_path: Path) -> None:
    path = tmp_path / "careertrack.db"
    result = Recommendation("План", "free-model", "stop", 20, 10, 30, 0)
    with closing(connect_database(path)) as connection:
        initialize_database(connection, tmp_path / "legacy.json")
        save_recommendation(connection, "Аналитик", "План", 60, result)
    with closing(connect_database(path)) as connection:
        saved, = get_recommendations(connection)
        assert saved.created_at.endswith("+00:00")
        assert (saved.goal, saved.recommendation_type, saved.minutes) == (
            "Аналитик", "План", 60,
        )
        assert saved.result == result
        delete_recommendation(connection, saved.id)
        assert get_recommendations(connection) == []
        with pytest.raises(ValueError, match="отсутствует"):
            delete_recommendation(connection, saved.id)
