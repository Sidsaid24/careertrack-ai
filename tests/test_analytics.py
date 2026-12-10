import codecs
import csv
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest

from analytics import build_report, export_reports
from database import connect_database, initialize_database, insert_session
from study import create_session


@pytest.fixture
def connection(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(connect_database(tmp_path / "careertrack.db")) as connection:
        initialize_database(connection, tmp_path / "legacy.json")
        yield connection


def add_sessions(
    connection: sqlite3.Connection, rows: list[tuple[str, str, str]]
) -> None:
    for row in rows:
        insert_session(connection, create_session(*row))


def test_empty_report(connection: sqlite3.Connection, tmp_path: Path) -> None:
    report = build_report(connection)

    assert report.session_count == report.total_minutes == 0
    assert report.topic_count == report.active_days == 0
    assert report.average_minutes is report.min_minutes is None
    assert report.max_minutes is None
    assert report.top_topics == []
    assert all(
        table.empty
        for table in (report.history, report.by_topic,
                      report.by_day, report.by_week)
    )
    folder = export_reports(report, tmp_path / "reports")
    assert pd.read_csv(folder / "by_topic.csv").empty


def test_summary_and_topic_statistics(connection: sqlite3.Connection) -> None:
    add_sessions(connection, [
        ("Циклы", "2026-12-10", "20"),
        ("Циклы", "2026-12-11", "40"),
        ("Списки", "2026-12-11", "15"),
    ])
    report = build_report(connection)

    assert report.session_count == 3
    assert report.total_minutes == 75
    assert report.average_minutes == 25
    assert (report.min_minutes, report.max_minutes) == (15, 40)
    assert (report.topic_count, report.active_days) == (2, 2)
    assert report.top_topics == ["Циклы"]

    topics = report.by_topic.set_index("topic")
    assert topics.loc["Циклы"].to_dict() == {
        "total_minutes": 60,
        "session_count": 2,
        "average_minutes": 30,
        "time_percent": 80,
    }
    assert topics.loc["Списки", "time_percent"] == pytest.approx(20)
    assert topics["time_percent"].sum() == pytest.approx(100)


def test_day_and_week_groups_across_new_year(
    connection: sqlite3.Connection,
) -> None:
    add_sessions(connection, [
        ("Циклы", "2027-01-03", "20"),  # Sunday
        ("Строки", "2027-01-03", "5"),
        ("Циклы", "2026-12-31", "15"),
        ("Циклы", "2027-01-04", "30"),  # Monday
    ])
    report = build_report(connection)

    assert report.by_day.set_index("date")["total_minutes"].to_dict() == {
        "2026-12-31": 15, "2027-01-03": 25, "2027-01-04": 30,
    }
    assert report.by_week.set_index("week_start")[
        "total_minutes"
    ].to_dict() == {"2026-12-28": 40, "2027-01-04": 30}


def test_all_topics_tied_for_first_are_returned(
    connection: sqlite3.Connection,
) -> None:
    add_sessions(connection, [
        ("Циклы", "2026-12-11", "20"),
        ("Списки", "2026-12-11", "20"),
        ("Строки", "2026-12-11", "10"),
    ])

    assert build_report(connection).top_topics == ["Списки", "Циклы"]


def test_csv_exports_use_bom_and_preserve_earlier_reports(
    connection: sqlite3.Connection, tmp_path: Path
) -> None:
    add_sessions(connection, [("Циклы, строки", "2026-12-11", "25")])
    report = build_report(connection)
    first = export_reports(report, tmp_path / "reports")
    old_files = {path.name: path.read_bytes() for path in first.iterdir()}
    assert set(old_files) == {
        "history.csv", "by_topic.csv", "by_day.csv", "by_week.csv",
    }
    for content in old_files.values():
        assert content.startswith(codecs.BOM_UTF8)
    history_file = first / "history.csv"
    with history_file.open(encoding="utf-8-sig", newline="") as file:
        assert next(csv.DictReader(file)) == {
            "id": "1", "topic": "Циклы, строки", "date": "2026-12-11",
            "duration_minutes": "25",
        }

    add_sessions(connection, [("Списки", "2026-12-12", "30")])
    second = export_reports(build_report(connection), tmp_path / "reports")
    assert first != second
    assert len(pd.read_csv(second / "history.csv")) == 2
    current_files = {path.name: path.read_bytes() for path in first.iterdir()}
    assert current_files == old_files


def test_analytics_and_export_leave_database_unchanged(
    connection: sqlite3.Connection, tmp_path: Path
) -> None:
    add_sessions(connection, [("Циклы", "2026-12-11", "20")])
    original = (tmp_path / "careertrack.db").read_bytes()
    changes = connection.total_changes
    connection.execute("PRAGMA query_only = ON")

    export_reports(build_report(connection), tmp_path / "reports")

    assert connection.total_changes == changes
    assert (tmp_path / "careertrack.db").read_bytes() == original
