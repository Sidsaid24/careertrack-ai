import json
from pathlib import Path
from tempfile import TemporaryDirectory

from study import StudySession, create_session


DATA_FILE = Path(__file__).resolve().parent / "data" / "study_sessions.json"


def load_sessions() -> list[StudySession]:
    try:
        return read_sessions(DATA_FILE)
    except FileNotFoundError:
        return []


def read_sessions(path: Path) -> list[StudySession]:
    content = path.read_text(encoding="utf-8")
    records = json.loads(content)
    if not isinstance(records, list):
        raise ValueError("В JSON должен быть список занятий.")

    sessions = []
    for index, record in enumerate(records, start=1):
        try:
            sessions.append(parse_record(record))
        except ValueError as error:
            raise ValueError(f"Запись {index}. {error}") from error
    return sessions


def parse_record(record: object) -> StudySession:
    if not isinstance(record, dict):
        raise ValueError("Запись занятия должна быть объектом JSON.")

    topic = record.get("topic")
    session_date = record.get("date")
    duration = record.get("duration_minutes")
    if not isinstance(topic, str) or not isinstance(session_date, str):
        raise ValueError("Тема и дата должны быть строками.")
    if type(duration) is not int:
        raise ValueError("Длительность должна быть целым числом.")

    topic.encode("utf-8")
    return create_session(topic, session_date, str(duration))


def save_sessions(sessions: list[StudySession]) -> None:
    # Проверяем исходный файл ещё раз: он мог измениться после запуска.
    load_sessions()
    records = [
        {
            "topic": session.topic,
            "date": session.date.isoformat(),
            "duration_minutes": session.duration_minutes,
        }
        for session in sessions
    ]

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA_FILE.parent) as temp_dir:
        temp_file = Path(temp_dir) / DATA_FILE.name
        content = json.dumps(records, ensure_ascii=False, indent=2)
        temp_file.write_text(content + "\n", encoding="utf-8")
        temp_file.replace(DATA_FILE)
