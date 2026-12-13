import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from ai_models import (
    LearningAnalysis,
    StudyPlan,
    TopicPriorities,
    validate_response,
)
from database import (
    connect_database,
    delete_recommendation,
    get_recommendations,
    initialize_database,
    save_recommendation,
)
from study import Recommendation


PLAN_KIND = "План следующего занятия"


@pytest.fixture
def plan() -> dict:
    return {
        "title": "Циклы",
        "goal": "Закрепить циклы",
        "total_minutes": 30,
        "stages": [{
            "title": "Практика", "minutes": 30, "actions": "Решить задачи",
        }],
        "expected_result": "Решены две задачи",
    }


def test_valid_plan_and_markdown_fence(plan: dict) -> None:
    text = json.dumps(plan, ensure_ascii=False)
    fenced = "```json\n" + text + "\n```"
    result = validate_response(fenced, PLAN_KIND, 30)
    assert isinstance(result, StudyPlan)
    assert result.stages[0].minutes == result.total_minutes == 30


@pytest.mark.parametrize(("field", "value"), [
    ("title", "   "), ("goal", None), ("total_minutes", "30"),
    ("total_minutes", True), ("total_minutes", -1), ("total_minutes", 0),
    ("total_minutes", 30.0), ("total_minutes", 31),
    ("stages", []), ("stages", [{}]), ("bogus", "unexpected"),
])
def test_invalid_plan_fields(plan: dict, field: str, value: object) -> None:
    plan[field] = value
    with pytest.raises(ValueError):
        validate_response(json.dumps(plan), PLAN_KIND, 30)


@pytest.mark.parametrize("minutes", [0, -5, "30", 30.0, False, 20])
def test_invalid_stage_duration(plan: dict, minutes: object) -> None:
    plan["stages"][0]["minutes"] = minutes
    with pytest.raises(ValueError):
        validate_response(json.dumps(plan), PLAN_KIND, 30)


def test_rejects_invalid_json_missing_fields_and_wrong_duration(
    plan: dict,
) -> None:
    with pytest.raises(ValueError):
        validate_response("{broken", PLAN_KIND, 30)
    with pytest.raises(ValueError, match="выбранной длительности"):
        validate_response(json.dumps(plan), PLAN_KIND, 60)
    del plan["expected_result"]
    with pytest.raises(ValueError):
        validate_response(json.dumps(plan), PLAN_KIND, 30)


def test_distinct_analysis_and_priorities_schemas() -> None:
    analysis = '{"summary":"Есть прогресс","observations":["Практика"]}'
    priorities = '{"topics":[{"topic":"SQL","reason":"Цель","next_action":"JOIN"}]}'
    assert isinstance(
        validate_response(analysis, "Комплексный анализ", 30), LearningAnalysis
    )
    assert isinstance(
        validate_response(priorities, "Приоритетные темы", 30), TopicPriorities
    )
    with pytest.raises(ValueError):
        validate_response(analysis, "Приоритетные темы", 30)


def test_v07_migration_preserves_markdown_and_stores_json(
    tmp_path: Path, plan: dict,
) -> None:
    path = tmp_path / "careertrack.db"
    source = tmp_path / "legacy.json"
    legacy = Recommendation("## Старый план", "older", "stop", 1, 2, 3, 0)
    with closing(connect_database(path)) as connection:
        initialize_database(connection, source)
        save_recommendation(connection, "Аналитик", PLAN_KIND, 30, legacy)
        with connection:
            connection.execute(
                "ALTER TABLE ai_recommendations DROP COLUMN structured_json"
            )
            connection.execute("PRAGMA user_version = 1")
        before = connection.execute("SELECT * FROM ai_recommendations").fetchall()
        initialize_database(connection, source)
        initialize_database(connection, source)
        assert connection.execute("PRAGMA user_version").fetchone() == (2,)
        rows = connection.execute("SELECT * FROM ai_recommendations").fetchall()
        assert rows == [(*before[0], None)]

        payload = validate_response(json.dumps(plan), PLAN_KIND, 30)
        result = Recommendation("", "free", "stop", 1, 2, 3, 0, payload)
        with pytest.raises(ValueError, match="выбранной длительности"):
            save_recommendation(connection, "Аналитик", PLAN_KIND, 60, result)
        save_recommendation(connection, "Аналитик", PLAN_KIND, 30, result)

    with closing(connect_database(path)) as connection:
        fresh, old = get_recommendations(connection)
        assert fresh.result == result
        assert old.result == legacy
        delete_recommendation(connection, old.id)
        assert get_recommendations(connection) == [fresh]


def test_schema_upgrade_rolls_back_if_legacy_import_fails(
    tmp_path: Path,
) -> None:
    path = tmp_path / "careertrack.db"
    source = tmp_path / "legacy.json"
    with closing(connect_database(path)) as connection:
        initialize_database(connection, source)
        with connection:
            connection.execute(
                "ALTER TABLE ai_recommendations DROP COLUMN structured_json"
            )
            connection.execute("PRAGMA user_version = 1")
        source.write_text("{", encoding="utf-8")
        with pytest.raises(ValueError):
            initialize_database(connection, source)
        assert connection.execute("PRAGMA user_version").fetchone() == (1,)
        assert "structured_json" not in {
            column[1] for column in connection.execute(
                "PRAGMA table_info(ai_recommendations)"
            )
        }
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("SELECT structured_json FROM ai_recommendations")
