from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date

from ai_models import Response


DIFFICULTIES = ("Лёгкая", "Средняя", "Высокая")


@dataclass
class StudySession:
    topic: str
    date: date
    duration_minutes: int
    category: str | None = None
    difficulty: str | None = None
    understanding: int | None = None
    notes: str | None = None


@dataclass(frozen=True)
class Recommendation:
    text: str
    model: str | None
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    cost: int | float | None
    structured: Response | None = None


def create_session(
    topic_input: str, date_input: str, duration_input: str,
    *, category: str = "", difficulty: str | None = None,
    understanding: int | None = None, notes: str = "",
) -> StudySession:
    topic = topic_input.strip()
    if not topic:
        raise ValueError("Введите название темы.")

    date_text = date_input.strip()
    try:
        session_date = date.fromisoformat(date_text)
    except ValueError:
        message = "Введите существующую дату в формате ГГГГ-ММ-ДД."
        raise ValueError(message) from None
    if session_date.isoformat() != date_text:
        raise ValueError("Используйте формат даты ГГГГ-ММ-ДД.")

    duration_text = duration_input.strip()
    if not duration_text.isdecimal():
        raise ValueError("Введите положительное целое число минут.")
    try:
        duration_minutes = int(duration_text)
    except ValueError:
        raise ValueError("Введите меньше цифр для длительности.") from None
    if duration_minutes == 0:
        raise ValueError("Длительность должна быть больше нуля.")

    if difficulty is not None and difficulty not in DIFFICULTIES:
        raise ValueError("Выберите допустимую сложность.")
    if understanding is not None and (
        type(understanding) is not int or not 1 <= understanding <= 5
    ):
        raise ValueError("Самооценка должна быть целым числом от 1 до 5.")

    return StudySession(
        topic, session_date, duration_minutes, category.strip() or None,
        difficulty, understanding, notes.strip() or None,
    )


@dataclass(frozen=True)
class Streaks:
    current: int
    longest: int
    active_days: int


def calculate_streaks(days: Iterable[date], today: date) -> Streaks:
    active = sorted({day.toordinal() for day in days if day <= today})
    longest = current = 0
    previous = -1
    for day in active:
        current = current + 1 if day == previous + 1 else 1
        longest = max(longest, current)
        previous = day
    if today.toordinal() - previous > 1:
        current = 0
    return Streaks(current, longest, len(active))


def total_minutes(sessions: list[StudySession]) -> int:
    return sum(session.duration_minutes for session in sessions)


def minutes_by_topic(sessions: list[StudySession]) -> dict[str, int]:
    totals = {}
    for session in sessions:
        topic = session.topic
        totals[topic] = totals.get(topic, 0) + session.duration_minutes
    return totals
