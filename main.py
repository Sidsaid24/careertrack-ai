import sqlite3
from contextlib import closing

from pandas.errors import DatabaseError

from analytics import build_report, export_reports
from database import (
    connect_database,
    get_sessions,
    get_summary,
    initialize_database,
    insert_session,
)
from study import create_session


def add_session(connection: sqlite3.Connection) -> None:
    topic = input("Тема: ")
    session_date = input("Дата (ГГГГ-ММ-ДД): ")
    duration = input("Длительность в минутах: ")

    try:
        session = create_session(topic, session_date, duration)
    except ValueError as error:
        print(f"Занятие не добавлено. {error}")
        return

    try:
        insert_session(connection, session)
    except (sqlite3.Error, ValueError) as error:
        print(f"Занятие не сохранено. {error}")
        return

    print("Занятие добавлено.")


def show_history(connection: sqlite3.Connection) -> None:
    try:
        sessions = get_sessions(connection)
    except (sqlite3.Error, ValueError) as error:
        print(f"Не удалось прочитать историю. {error}")
        return

    if not sessions:
        print("История пуста. Добавьте первое занятие.")
        return

    for session in sessions:
        print(
            f"{session.date} | {session.topic} | "
            f"{session.duration_minutes} мин."
        )


def show_summary(connection: sqlite3.Connection) -> None:
    try:
        count, total, by_topic = get_summary(connection)
    except sqlite3.Error as error:
        print(f"Не удалось получить сводку. {error}")
        return

    print(f"Общее время обучения: {total} мин.")
    print(f"Всего занятий: {count}")
    if not count:
        print("Добавьте занятие, чтобы увидеть время по темам.")
        return

    print("Время по темам:")
    for topic, minutes in by_topic.items():
        print(f"- {topic}: {minutes} мин.")


def main() -> None:
    print("CareerTrack AI v1.0.0")
    try:
        with closing(connect_database()) as connection:
            initialize_database(connection)
            run_menu(connection)
    except (OSError, sqlite3.Error, ValueError) as error:
        print(f"Не удалось подготовить базу данных. {error}")


def show_analytics(connection: sqlite3.Connection) -> None:
    try:
        report = build_report(connection)
    except (sqlite3.Error, DatabaseError, ValueError) as error:
        print(f"Не удалось получить аналитику. {error}")
        return

    print(f"Всего занятий: {report.session_count}")
    print(f"Общее время обучения: {report.total_minutes} мин.")
    if report.average_minutes is None:
        print("Добавьте занятие, чтобы увидеть расширенную аналитику.")
        return

    print(f"Средняя длительность: {report.average_minutes:.2f} мин.")
    print(f"Минимальная длительность: {report.min_minutes} мин.")
    print(f"Максимальная длительность: {report.max_minutes} мин.")
    print(f"Уникальных тем: {report.topic_count}")
    print(f"Активных дней: {report.active_days}")
    print(f"Темы с наибольшим временем: {', '.join(report.top_topics)}")

    print("\nСтатистика по темам:")
    topic_columns = {
        "topic": "Тема",
        "total_minutes": "Всего, мин.",
        "session_count": "Занятий",
        "average_minutes": "Среднее, мин.",
        "time_percent": "Доля, %",
    }
    topics = report.by_topic.rename(columns=topic_columns)
    print(topics.to_string(index=False, float_format="{:.2f}".format))

    print("\nВремя по дням:")
    days = report.by_day.rename(
        columns={"date": "Дата", "total_minutes": "Минут"}
    )
    print(days.to_string(index=False))

    print("\nВремя по неделям (понедельник — воскресенье):")
    weeks = report.by_week.rename(
        columns={"week_start": "Понедельник", "total_minutes": "Минут"}
    )
    print(weeks.to_string(index=False))


def export_csv(connection: sqlite3.Connection) -> None:
    try:
        export_dir = export_reports(build_report(connection))
    except (OSError, sqlite3.Error, DatabaseError, ValueError) as error:
        print(f"Не удалось завершить экспорт CSV. {error}")
        return

    print(f"Отчёты CSV сохранены: {export_dir}")


def run_menu(connection: sqlite3.Connection) -> None:
    while True:
        print("\n1. Добавить занятие")
        print("2. Посмотреть историю")
        print("3. Показать сводку")
        print("4. Расширенная аналитика")
        print("5. Экспорт отчётов в CSV")
        print("0. Выйти")
        choice = input("Выберите пункт меню: ").strip()

        if choice == "1":
            add_session(connection)
        elif choice == "2":
            show_history(connection)
        elif choice == "3":
            show_summary(connection)
        elif choice == "4":
            show_analytics(connection)
        elif choice == "5":
            export_csv(connection)
        elif choice == "0":
            break
        else:
            print("Введите 1, 2, 3, 4, 5 или 0.")

    print("До свидания!")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nДо свидания!")
