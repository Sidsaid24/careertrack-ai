import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import pytest

import backups
from analytics import (
    build_report,
    compare_periods,
    markdown_summary,
    rating_distribution,
)
from backups import BackupError, create_backup, restore_backup
from database import (
    connect_database,
    get_goals,
    get_recommendations,
    get_sessions,
    initialize_database,
    insert_session,
)
from demo import demo_database_path, initialize_demo
from study import create_session


@pytest.fixture
def connection(tmp_path: Path):
    with closing(connect_database(tmp_path / "careertrack.db")) as connection:
        initialize_database(connection, json_path=None)
        yield connection


def test_comparison_across_year_and_missing_previous(connection) -> None:
    report = build_report(connection)
    empty = compare_periods(report, date(2027, 1, 5))
    assert empty["week"].current == 0 and empty["month"].percentage is None

    for day, minutes in [
        ("2026-12-01", "30"), ("2026-12-31", "20"), ("2027-01-03", "10"),
        ("2027-01-04", "50"), ("2027-01-07", "80"),
    ]:
        insert_session(connection, create_session("SQL", day, minutes))
    report = build_report(connection)
    result = compare_periods(report, date(2027, 1, 5))
    assert (result["week"].current, result["week"].previous) == (50, 30)
    assert result["week"].difference == 20
    assert result["week"].percentage == pytest.approx(66.67, abs=0.01)
    assert (result["month"].current, result["month"].previous) == (60, 50)
    assert result["month"].percentage == 20
    march = compare_periods(report, date(2027, 3, 5))
    assert march["month"].percentage is None


def test_summary_aggregates_ratings_without_copying_notes(connection) -> None:
    insert_session(connection, create_session(
        "JOIN", "2026-12-10", "20", category="[SQL]", difficulty="Средняя",
        understanding=4, notes="Личная заметка",
    ))
    insert_session(connection, create_session("Списки", "2026-12-11", "15"))
    report = build_report(connection)
    assert rating_distribution(report)["session_count"].tolist() == [0, 0, 0, 1, 0]
    markdown = markdown_summary(report, date(2026, 12, 12))
    assert r"\[SQL\]" in markdown and "Средняя самооценка: 4.00/5" in markdown
    assert "Личная заметка" not in markdown
    assert get_sessions(connection)[0].notes == "Личная заметка"


def test_restore_creates_previous_backup_and_includes_wal(
    connection, tmp_path: Path,
) -> None:
    assert connection.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    expected = create_session("SQL", "2026-12-10", "25")
    insert_session(connection, expected)
    directory = tmp_path / "backups"
    snapshot = create_backup(connection, directory)
    content = snapshot.read_bytes()
    with closing(connect_database(snapshot)) as copied:
        assert get_sessions(copied) == [expected]
    newer = create_session("Python", "2026-12-11", "45")
    insert_session(connection, newer)
    previous = restore_backup(connection, content, directory)
    assert get_sessions(connection) == [expected]
    assert snapshot.read_bytes() == content
    with closing(connect_database(previous)) as copied:
        assert get_sessions(copied) == [expected, newer]
    legacy = tmp_path / "still-present.json"
    legacy.write_text("[{", encoding="utf-8")
    initialize_database(connection, legacy)
    assert get_sessions(connection) == [expected]


@pytest.mark.parametrize("kind", ["garbage", "corrupt", "version", "schema"])
def test_rejects_bad_backup_without_changing_original(
    connection, tmp_path: Path, kind: str,
) -> None:
    original = create_session("SQL", "2026-12-10", "25")
    insert_session(connection, original)
    path = tmp_path / "upload.db"
    with closing(connect_database(path)) as upload:
        initialize_database(upload, json_path=None)
        if kind == "version":
            upload.execute("PRAGMA user_version=999")
        if kind == "schema":
            upload.execute("CREATE VIEW unexpected AS SELECT 1")
    content = path.read_bytes()
    if kind == "garbage":
        content = b"not SQLite"
    if kind == "corrupt":
        content = content[:128]
    directory = tmp_path / "backups"
    with pytest.raises(BackupError):
        restore_backup(connection, content, directory)
    assert get_sessions(connection) == [original]
    assert not directory.exists()


def test_failed_pre_restore_copy_preserves_original(
    connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = tmp_path / "backups"
    snapshot = create_backup(connection, directory)
    original = create_session("SQL", "2026-12-10", "25")
    insert_session(connection, original)

    def fail_copy(*args) -> None:
        raise OSError("simulated disk error")

    monkeypatch.setattr(backups, "create_backup", fail_copy)
    with pytest.raises(OSError):
        restore_backup(connection, snapshot.read_bytes(), directory)
    assert get_sessions(connection) == [original]


def test_demo_is_persistent_separate_and_rejected_as_personal_backup(
    connection, tmp_path: Path,
) -> None:
    user_path = tmp_path / "careertrack.db"
    original = create_session("Личная запись", "2026-12-10", "25")
    insert_session(connection, original)
    user_data = user_path.read_bytes()
    demo_path = demo_database_path(user_path)
    today = date(2026, 12, 12)
    initialize_demo(demo_path, today)
    initialize_demo(demo_path, today)
    with closing(sqlite3.connect(demo_path)) as demo:
        sessions = get_sessions(demo)
        assert len(sessions) == 24
        assert {session.category for session in sessions} == {
            "Python", "SQL", "Pandas", "Статистика", "Машинное обучение",
        }
        assert sessions[-1].date == today
        assert len(get_goals(demo)) == 2
        recommendations = get_recommendations(demo)
        assert len(recommendations) == 3
        assert all(record.result.structured for record in recommendations)
    assert user_path.read_bytes() == user_data
    directory = tmp_path / "backups"
    with pytest.raises(BackupError, match="Демонстрационная"):
        restore_backup(connection, demo_path.read_bytes(), directory)
    assert get_sessions(connection) == [original]
