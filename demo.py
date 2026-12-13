import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

from ai_models import validate_response
from database import (
    connect_database,
    initialize_database,
    insert_session,
    save_goals,
    save_recommendation,
)
from study import Recommendation, create_session


DEMO_SESSIONS = (
    ("Python", "Функции и области видимости", 40, "Лёгкая", 4),
    ("SQL", "JOIN и дубли строк", 55, "Средняя", 3),
    ("Pandas", "Группировка выручки", 45, "Средняя", 4),
    ("Статистика", "Среднее и медиана", 35, "Лёгкая", 5),
    ("Машинное обучение", "Разделение выборки", 60, "Средняя", 4),
    ("Python", "Файлы и исключения", 40, "Средняя", 4),
    ("SQL", "Оконные функции", 55, "Высокая", 3),
    ("Pandas", "Объединение таблиц", 50, "Средняя", 4),
    ("Статистика", "Доверительные интервалы", 45, "Высокая", 3),
    ("Машинное обучение", "Метрики классификации", 65, "Высокая", 3),
)


def demo_database_path(user_path: Path) -> Path:
    return user_path.parent / "demo" / "careertrack.db"


def initialize_demo(path: Path, today: date) -> None:
    with closing(connect_database(path)) as target:
        if target.execute("PRAGMA user_version").fetchone()[0]:
            return
        # Prepare a complete demo before publishing it as one SQLite snapshot.
        with closing(sqlite3.connect(":memory:")) as sample:
            initialize_database(sample, json_path=None)
            for index in range(24):
                category, topic, minutes, difficulty, score = (
                    DEMO_SESSIONS[index % len(DEMO_SESSIONS)]
                )
                day = today - timedelta(days=34 - (index * 3 // 2))
                insert_session(sample, create_session(
                    topic, day.isoformat(), str(minutes + index % 4 * 5),
                    category=category, difficulty=difficulty,
                    understanding=score,
                ))
            save_goals(sample, 240, 1000)
            seed_recommendations(sample)
            with sample:
                sample.execute("INSERT INTO migrations VALUES ('demo_data')")
            sample.backup(target)


def seed_recommendations(connection: sqlite3.Connection) -> None:
    samples = {
        "Комплексный анализ": (
            '{"summary":"Практика охватывает пять направлений.",'
            '"observations":["Вернись к оконным функциям SQL.",'
            '"Сравни метрики на несбалансированных классах."]}'
        ),
        "План следующего занятия": (
            '{"title":"Оконные функции SQL","goal":"Сравнить ранжирование",'
            '"total_minutes":30,"stages":['
            '{"title":"Повторение","minutes":10,"actions":"Разобрать DENSE_RANK"},'
            '{"title":"Практика","minutes":20,"actions":"Решить задачу на ранги"}'
            '],"expected_result":"Запрос ранжирует товары по выручке."}'
        ),
        "Приоритетные темы": (
            '{"topics":[{"topic":"Оконные функции SQL",'
            '"reason":"Полезны для сравнения показателей по группам.",'
            '"next_action":"Сравнить RANK и DENSE_RANK на примере продаж."}]}'
        ),
    }
    for kind, text in samples.items():
        response = validate_response(text, kind, 30)
        result = Recommendation(
            "", "демонстрационный пример", None, None, None, None, None, response
        )
        save_recommendation(connection, "Аналитик данных", kind, 30, result)
