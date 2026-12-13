import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

from database import DATABASE_FILE
from study import Streaks, calculate_streaks


REPORTS_DIR = DATABASE_FILE.parent / "reports"
HISTORY_COLUMNS = ["id", "topic", "date", "duration_minutes"]


@dataclass
class AnalyticsReport:
    history: pd.DataFrame
    by_topic: pd.DataFrame
    by_day: pd.DataFrame
    by_week: pd.DataFrame
    session_count: int
    total_minutes: int
    average_minutes: float | None
    min_minutes: int | None
    max_minutes: int | None
    topic_count: int
    active_days: int
    top_topics: list[str]
    by_category: pd.DataFrame
    by_subtopic: pd.DataFrame
    by_difficulty: pd.DataFrame
    average_understanding: float | None
    rated_sessions: int


@dataclass(frozen=True)
class GoalProgress:
    target: int | None
    actual: int

    @property
    def percentage(self) -> float | None:
        return 100 * self.actual / self.target if self.target else None

    @property
    def remaining(self) -> int | None:
        return max(0, self.target - self.actual) if self.target else None


@dataclass(frozen=True)
class PeriodComparison:
    current: int
    previous: int

    @property
    def difference(self) -> int:
        return self.current - self.previous

    @property
    def percentage(self) -> float | None:
        return 100 * self.difference / self.previous if self.previous else None


def build_report(connection: sqlite3.Connection) -> AnalyticsReport:
    return summarize_history(read_history(connection))


def read_history(connection: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query("""
        SELECT id, topic, date, duration_minutes, category, difficulty,
               understanding, notes
        FROM study_sessions
        ORDER BY id
    """, connection)


def summarize_history(history: pd.DataFrame) -> AnalyticsReport:
    # Keep Python integers so a sum can exceed the SQLite integer range.
    history = history.astype({"duration_minutes": object})
    durations = history["duration_minutes"]
    total = int(durations.sum())
    by_topic = history.groupby("topic", as_index=False).agg(
        total_minutes=("duration_minutes", "sum"),
        session_count=("duration_minutes", "size"),
        average_minutes=("duration_minutes", "mean"),
    )
    by_topic["average_minutes"] = by_topic["average_minutes"].astype(float)
    by_topic["time_percent"] = (
        by_topic["total_minutes"].map(lambda minutes: 100 * minutes / total)
    )
    top_topics = by_topic.loc[
        by_topic["total_minutes"] == by_topic["total_minutes"].max(), "topic"
    ].tolist()

    by_day = time_by_period(history, "date")
    dates = pd.to_datetime(history["date"], format="%Y-%m-%d")
    weeks = dates.dt.to_period("W-SUN")
    mondays = weeks.dt.asfreq("D", how="start").astype(str)
    by_week = time_by_period(history.assign(week_start=mondays), "week_start")
    empty_labels = pd.Series(pd.NA, index=history.index, dtype="string")
    categories = history.get("category", empty_labels).astype("string")
    categorized = history.assign(category=categories)
    rated = history.get("understanding", pd.Series(dtype=float)).dropna()
    difficulty = history.get("difficulty", empty_labels).astype("string")

    return AnalyticsReport(
        history=history,
        by_topic=by_topic,
        by_day=by_day,
        by_week=by_week,
        session_count=len(history),
        total_minutes=total,
        average_minutes=None if history.empty else float(durations.mean()),
        min_minutes=None if history.empty else int(durations.min()),
        max_minutes=None if history.empty else int(durations.max()),
        topic_count=len(by_topic),
        active_days=len(by_day),
        top_topics=top_topics,
        by_category=group_sessions(categorized, ["category"]),
        by_subtopic=group_sessions(categorized, ["category", "topic"]),
        by_difficulty=group_sessions(
            history.assign(difficulty=difficulty), ["difficulty"]
        ),
        average_understanding=float(rated.mean()) if len(rated) else None,
        rated_sessions=len(rated),
    )


def group_sessions(history: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return history.groupby(columns, as_index=False, dropna=False).agg(
        total_minutes=("duration_minutes", "sum"),
        session_count=("duration_minutes", "size"),
    )


def report_streaks(report: AnalyticsReport, today: date) -> Streaks:
    return calculate_streaks(
        (date.fromisoformat(day) for day in report.by_day["date"]), today
    )


def calculate_goal_progress(
    report: AnalyticsReport, goals: dict[str, int], today: date,
) -> dict[str, GoalProgress]:
    starts = {
        "week": today - timedelta(days=today.weekday()),
        "month": today.replace(day=1),
    }
    daily = report.by_day.set_index("date")["total_minutes"]
    return {
        period: GoalProgress(
            goals.get(period),
            int(daily.loc[
                (daily.index >= start.isoformat())
                & (daily.index <= today.isoformat())
            ].sum()),
        )
        for period, start in starts.items()
    }


def compare_periods(
    report: AnalyticsReport, today: date,
) -> dict[str, PeriodComparison]:
    week_start = today - timedelta(days=today.weekday())
    month_start = today.replace(day=1)
    last_month_end = month_start - timedelta(days=1)
    boundaries = {
        "week": (week_start, week_start - timedelta(days=7)),
        "month": (month_start, last_month_end.replace(day=1)),
    }
    daily = report.by_day.set_index("date")["total_minutes"]
    return {
        period: PeriodComparison(
            int(daily.loc[
                (daily.index >= start.isoformat())
                & (daily.index <= today.isoformat())
            ].sum()),
            int(daily.loc[
                (daily.index >= previous.isoformat())
                & (daily.index < start.isoformat())
            ].sum()),
        )
        for period, (start, previous) in boundaries.items()
    }


def rating_distribution(report: AnalyticsReport) -> pd.DataFrame:
    ratings = report.history.get("understanding", pd.Series(dtype=float))
    counts = ratings.value_counts().reindex(range(1, 6), fill_value=0)
    return pd.DataFrame({"rating": counts.index, "session_count": counts.values})


def markdown_summary(report: AnalyticsReport, today: date) -> str:
    lines = [
        "# CareerTrack AI — сводный отчёт",
        "",
        f"Дата формирования: {today:%d.%m.%Y}",
        "",
        f"- Занятий: {report.session_count}",
        f"- Время обучения: {report.total_minutes} мин.",
        f"- Активных дней: {report.active_days}",
        f"- Самооценок: {report.rated_sessions}",
    ]
    if report.average_understanding is not None:
        lines.append(f"- Средняя самооценка: {report.average_understanding:.2f}/5")
    lines.extend(["", "## Сравнение периодов", ""])
    for (period, values), title in zip(
        compare_periods(report, today).items(), ("Неделя", "Месяц")
    ):
        percent = values.percentage
        change = f"{percent:+.1f}%" if percent is not None else "—"
        lines.append(
            f"- {title}: {values.current} мин. по сегодня, "
            f"{values.previous} мин. за предыдущий период. "
            f"Изменение {values.difference:+} мин. ({change})."
        )
    for title, field, table in (
        ("Категории", "category", report.by_category),
        ("Сложность", "difficulty", report.by_difficulty),
        ("Самооценка", "rating", rating_distribution(report)),
    ):
        lines.extend(["", f"## {title}", ""])
        if table.empty or (field == "rating" and not report.rated_sessions):
            lines.append("Пока нет данных.")
        else:
            for entry in table.to_dict(orient="records"):
                name = entry[field]
                label = "—" if pd.isna(name) else escape_markdown(str(name))
                minutes = entry.get("total_minutes")
                line = f"- {label}: {entry['session_count']} зан."
                lines.append(line if minutes is None else f"{line}, {minutes} мин.")
    return "\n".join(lines) + "\n"


def escape_markdown(value: str) -> str:
    plain = " ".join(value.splitlines())
    return "".join(f"\\{char}" if char in r"\`*_{}[]<>()#!|&" else char
                   for char in plain)


def time_by_period(history: pd.DataFrame, column: str) -> pd.DataFrame:
    return history.groupby(column, as_index=False).agg(
        total_minutes=("duration_minutes", "sum"),
    )


def export_reports(
    report: AnalyticsReport, reports_dir: Path = REPORTS_DIR
) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    export_dir = Path(mkdtemp(prefix="report_", dir=reports_dir))
    for filename, table in report_tables(report).items():
        (export_dir / filename).write_bytes(csv_bytes(table))
    return export_dir


def report_tables(report: AnalyticsReport) -> dict[str, pd.DataFrame]:
    return {
        "history.csv": report.history[HISTORY_COLUMNS],
        "by_topic.csv": report.by_topic,
        "by_day.csv": report.by_day,
        "by_week.csv": report.by_week,
    }


def csv_bytes(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False).encode("utf-8-sig")
