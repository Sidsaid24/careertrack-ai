from dataclasses import dataclass
from datetime import date


@dataclass
class StudySession:
    topic: str
    date: date
    duration_minutes: int


def create_session(
    topic_input: str, date_input: str, duration_input: str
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

    return StudySession(topic, session_date, duration_minutes)


def total_minutes(sessions: list[StudySession]) -> int:
    return sum(session.duration_minutes for session in sessions)


def minutes_by_topic(sessions: list[StudySession]) -> dict[str, int]:
    totals = {}
    for session in sessions:
        topic = session.topic
        totals[topic] = totals.get(topic, 0) + session.duration_minutes
    return totals
