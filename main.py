from storage import load_sessions, save_sessions
from study import StudySession, create_session, minutes_by_topic, total_minutes


def add_session(sessions: list[StudySession]) -> None:
    topic = input("Тема: ")
    session_date = input("Дата (ГГГГ-ММ-ДД): ")
    duration = input("Длительность в минутах: ")

    try:
        session = create_session(topic, session_date, duration)
    except ValueError as error:
        print(f"Занятие не добавлено. {error}")
        return

    updated_sessions = [*sessions, session]
    try:
        save_sessions(updated_sessions)
    except (OSError, ValueError) as error:
        print(f"Занятие не сохранено. {error}")
        return

    sessions.append(session)
    print("Занятие добавлено.")


def show_history(sessions: list[StudySession]) -> None:
    if not sessions:
        print("История пуста. Добавьте первое занятие.")
        return

    for session in sessions:
        print(
            f"{session.date} | {session.topic} | "
            f"{session.duration_minutes} мин."
        )


def show_summary(sessions: list[StudySession]) -> None:
    print(f"Общее время обучения: {total_minutes(sessions)} мин.")
    print(f"Всего занятий: {len(sessions)}")
    if not sessions:
        print("Добавьте занятие, чтобы увидеть время по темам.")
        return

    print("Время по темам:")
    for topic, minutes in minutes_by_topic(sessions).items():
        print(f"- {topic}: {minutes} мин.")


def main() -> None:
    print("CareerTrack AI v0.2")
    try:
        sessions = load_sessions()
    except (OSError, ValueError) as error:
        print(f"Не удалось загрузить data/study_sessions.json. {error}")
        return

    while True:
        print("\n1. Добавить занятие")
        print("2. Посмотреть историю")
        print("3. Показать сводку")
        print("0. Выйти")
        choice = input("Выберите пункт меню: ").strip()

        if choice == "1":
            add_session(sessions)
        elif choice == "2":
            show_history(sessions)
        elif choice == "3":
            show_summary(sessions)
        elif choice == "0":
            break
        else:
            print("Введите 1, 2, 3 или 0.")

    print("До свидания!")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nДо свидания!")
