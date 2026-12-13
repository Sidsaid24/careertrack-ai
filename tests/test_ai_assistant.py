import json
from datetime import date
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from ai_assistant import (
    BACKUP_MODEL,
    DEFAULT_MODEL,
    OPENROUTER_URL,
    AssistantError,
    build_messages,
    request_recommendation,
)
from analytics import AnalyticsReport, summarize_history


VALID_ANALYSIS = '{"summary":"Есть прогресс","observations":["Практика"]}'
VALID_PLAN = json.dumps({
    "title": "Циклы", "goal": "Закрепить циклы", "total_minutes": 90,
    "stages": [{"title": "Практика", "minutes": 90, "actions": "Решить задачи"}],
    "expected_result": "Решены две задачи",
}, ensure_ascii=False)


@pytest.fixture
def report() -> AnalyticsReport:
    history = pd.DataFrame(
        [(81, "Циклы", "2026-12-10", 20), (82, "Циклы", "2026-12-11", 40)],
        columns=["id", "topic", "date", "duration_minutes"],
    )
    return summarize_history(history)


@pytest.fixture
def post(monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-test-key")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    post = Mock()
    monkeypatch.setattr("ai_assistant.requests.post", post)
    return post


def test_prompt_only_contains_aggregates(report: AnalyticsReport) -> None:
    system, user = build_messages(
        report, "Аналитик", "План следующего занятия", 90,
        goals={"week": 40}, today=date(2026, 12, 12),
    )
    assert system["role"] == "system"
    assert "на русском" in system["content"]
    assert "точно совпадать" in system["content"]
    assert "Не определяй уровень знаний только по времени" in system["content"]
    assert user["role"] == "user"
    assert json.loads(user["content"]) == {
        "Профессиональная цель": "Аналитик",
        "Тип рекомендаций": "План следующего занятия",
        "Длительность следующего занятия, мин.": 90,
        "Общее время обучения, мин.": 60,
        "Количество занятий": 2,
        "Средняя длительность, мин.": 30.0,
        "Количество активных дней": 2,
        "Статистика по темам": [{
            "topic": "Циклы", "total_minutes": 60, "session_count": 2,
            "average_minutes": 30.0, "time_percent": 100.0,
        }],
        "Категории": [{
            "category": "Без категории", "total_minutes": 60, "session_count": 2,
        }],
        "Подтемы по категориям": [{
            "category": "Без категории", "topic": "Циклы",
            "total_minutes": 60, "session_count": 2,
        }],
        "Занятия по сложности": [{
            "difficulty": "Не указана", "total_minutes": 60, "session_count": 2,
        }],
        "Средняя самооценка": None,
        "Количество самооценок": 0,
        "Текущая серия дней": 2,
        "Максимальная серия дней": 2,
        "Активных дней по день расчёта": 2,
        "Прогресс целей": {
            "week": {"Цель, мин.": 40, "Факт, мин.": 60, "Выполнено, %": 150.0},
            "month": {"Цель, мин.": None, "Факт, мин.": 60, "Выполнено, %": None},
        },
    }


def test_free_request_and_result_metadata(
    report: AnalyticsReport, post: Mock,
) -> None:
    post.return_value.status_code = 200
    post.return_value.json.return_value = {
        "model": "provider/free-model",
        "choices": [{
            "finish_reason": "stop",
            "message": {"content": VALID_PLAN},
        }],
        "usage": {
            "prompt_tokens": 25, "completion_tokens": 20,
            "total_tokens": 45, "cost": 0,
        },
    }
    result = request_recommendation(report, "Аналитик", "План следующего занятия", 90)
    assert result.structured.title == "Циклы"
    assert (result.model, result.finish_reason) == ("provider/free-model", "stop")
    assert (result.prompt_tokens, result.completion_tokens) == (25, 20)
    assert result.total_tokens == 45 and result.cost == 0
    post.assert_called_once_with(
        OPENROUTER_URL,
        headers={"Authorization": "Bearer fake-test-key"},
        json={
            "model": DEFAULT_MODEL,
            "messages": build_messages(
                report, "Аналитик", "План следующего занятия", 90,
            ),
            "max_tokens": 4096,
            "reasoning": {"enabled": False},
            "provider": {
                "max_price": {"prompt": 0, "completion": 0, "request": 0},
                "require_parameters": True,
            },
        },
        timeout=120,
        allow_redirects=False,
    )


def test_missing_key_and_empty_history_never_send_http(
    report: AnalyticsReport, post: Mock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(AssistantError, match="OPENROUTER_API_KEY"):
        request_recommendation(report, "Аналитик", "Комплексный анализ", 30)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-test-key")
    empty = summarize_history(report.history.iloc[:0])
    with pytest.raises(AssistantError, match="Добавьте занятие"):
        request_recommendation(empty, "Аналитик", "Комплексный анализ", 30)
    post.assert_not_called()


@pytest.mark.parametrize(("status", "message"), [
    (401, "API-ключ"), (402, "нехватке средств"), (403, "настройки аккаунта"),
    (302, "отклонил HTTP"),
])
def test_http_errors(
    report: AnalyticsReport, post: Mock, status: int, message: str,
) -> None:
    post.return_value.status_code = status
    with pytest.raises(AssistantError, match=message):
        request_recommendation(report, "Аналитик", "Комплексный анализ", 30)
    post.assert_called_once()
    post.return_value.json.assert_not_called()


@pytest.mark.parametrize(("error", "message"), [
    (requests.Timeout("fake-test-key"), "не ответил вовремя"),
    (requests.ConnectionError("fake-test-key"), "связаться с OpenRouter"),
])
def test_transport_errors_omit_details(
    report: AnalyticsReport, post: Mock, error: Exception, message: str,
) -> None:
    post.side_effect = error
    with pytest.raises(AssistantError, match=message) as caught:
        request_recommendation(report, "Аналитик", "Комплексный анализ", 30)
    assert "fake-test-key" not in str(caught.value)


def test_invalid_json(report: AnalyticsReport, post: Mock) -> None:
    post.return_value.status_code = 200
    post.return_value.json.side_effect = ValueError("fake-test-key")
    with pytest.raises(AssistantError, match="некорректный JSON"):
        request_recommendation(report, "Аналитик", "Комплексный анализ", 30)
    assert post.call_count == 2


@pytest.mark.parametrize(("payload", "message"), [
    ([], "Неожиданный формат"),
    ({"choices": []}, "Неожиданный формат"),
    ({"choices": [{"message": {"content": []}}]}, "Неожиданный формат"),
    ({"choices": [{"message": {"content": " "}}]}, "пустой ответ"),
    ({"choices": [{
        "message": {"content": None}, "finish_reason": "length",
    }]}, "Лимит токенов"),
])
def test_invalid_or_empty_response(
    report: AnalyticsReport, post: Mock, payload: object, message: str,
) -> None:
    post.return_value.status_code = 200
    post.return_value.json.return_value = payload
    with pytest.raises(AssistantError, match=message):
        request_recommendation(report, "Аналитик", "Комплексный анализ", 30)


def test_partial_response_is_not_returned_even_if_valid_json(
    report: AnalyticsReport, post: Mock,
) -> None:
    post.return_value.status_code = 200
    post.return_value.json.return_value = {"choices": [{
        "finish_reason": "length",
        "message": {"content": VALID_ANALYSIS},
    }]}
    with pytest.raises(AssistantError, match="Ответ не завершён"):
        request_recommendation(report, "Аналитик", "Комплексный анализ", 30)
    assert post.call_count == 2


def mock_reply(status: int, payload: dict, **headers: str) -> Mock:
    response = Mock(status_code=status, headers=headers)
    response.json.return_value = payload
    return response


@pytest.mark.parametrize("failure", ["provider_429", "unavailable", "length"])
def test_fallback_once_and_returns_actual_model(
    report: AnalyticsReport, post: Mock, monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    wait = Mock()
    monkeypatch.setattr("ai_assistant.sleep", wait)
    primary = {
        "provider_429": mock_reply(429, {
            "error": {"metadata": {"provider_name": "Provider"}},
        }, **{"Retry-After": "2"}),
        "unavailable": mock_reply(503, {}),
        "length": mock_reply(200, {"choices": [{
            "finish_reason": "length", "message": {"content": None},
        }]}),
    }[failure]
    post.side_effect = [primary, mock_reply(200, {
        "model": "actual-backup",
        "choices": [{"message": {"content": VALID_ANALYSIS}}],
    })]
    result = request_recommendation(report, "Аналитик", "Комплексный анализ", 30)
    assert result.model == "actual-backup"
    bodies = [call.kwargs["json"] for call in post.call_args_list]
    assert [body["model"] for body in bodies] == [DEFAULT_MODEL, BACKUP_MODEL]
    assert all(body["reasoning"] == {"enabled": False} for body in bodies)
    if failure == "provider_429":
        wait.assert_called_once_with(2)
    else:
        wait.assert_not_called()


@pytest.mark.parametrize(("payload", "headers", "message"), [
    ({"error": {"message": "Rate limit exceeded: free-models-per-day"}},
     {}, "дневной лимит"),
    ({"error": {"message": "secret upstream detail"}},
     {}, "Источник ограничения"),
    ({"error": {"metadata": {"provider_name": "Provider"}}},
     {"Retry-After": "60"}, "60 сек"),
])
def test_429_can_stop_without_fallback(
    report: AnalyticsReport, post: Mock, monkeypatch: pytest.MonkeyPatch,
    payload: dict, headers: dict, message: str,
) -> None:
    wait = Mock()
    monkeypatch.setattr("ai_assistant.sleep", wait)
    post.return_value = mock_reply(429, payload, **headers)
    with pytest.raises(AssistantError, match=message) as caught:
        request_recommendation(report, "Аналитик", "Комплексный анализ", 30)
    assert "secret upstream detail" not in str(caught.value)
    post.assert_called_once()
    wait.assert_not_called()


def test_two_failures_stop_after_backup(
    report: AnalyticsReport, post: Mock,
) -> None:
    post.return_value = mock_reply(503, {})
    with pytest.raises(AssistantError, match="Ошибка на стороне"):
        request_recommendation(report, "Аналитик", "Комплексный анализ", 30)
    assert post.call_count == 2


def test_paid_override_is_rejected(
    report: AnalyticsReport, post: Mock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_MODEL", "provider/paid")
    with pytest.raises(AssistantError, match=":free"):
        request_recommendation(report, "Аналитик", "Комплексный анализ", 30)
    post.assert_not_called()


@pytest.mark.parametrize(("mandatory", "response_parameters", "expected"), [
    (True, [], None),
    (False, ["response_format"], "json_object"),
    (False, ["response_format", "structured_outputs"], "json_schema"),
])
def test_model_override_uses_catalog_capabilities(
    report: AnalyticsReport, post: Mock, monkeypatch: pytest.MonkeyPatch,
    mandatory: bool, response_parameters: list[str], expected: str | None,
) -> None:
    model = "example/text:free"
    monkeypatch.setenv("OPENROUTER_MODEL", model)
    get = Mock(return_value=mock_reply(200, {"data": [{
        "id": model,
        "pricing": {"prompt": "0", "completion": "0"},
        "architecture": {
            "input_modalities": ["text"], "output_modalities": ["text"],
        },
        "supported_parameters": ["reasoning", "max_tokens", *response_parameters],
        "reasoning": {"mandatory": mandatory},
    }]}))
    monkeypatch.setattr("ai_assistant.requests.get", get)
    post.return_value = mock_reply(200, {
        "choices": [{"message": {"content": VALID_ANALYSIS}}],
    })
    request_recommendation(report, "Аналитик", "Комплексный анализ", 30)
    assert "headers" not in get.call_args.kwargs
    body = post.call_args.kwargs["json"]
    assert body["model"] == model
    assert ("reasoning" in body) is not mandatory
    assert body.get("response_format", {}).get("type") == expected


@pytest.mark.parametrize("order", [
    ("invalid", "success"), ("invalid", "unavailable"),
    ("unavailable", "invalid"), ("invalid", "invalid"),
])
def test_correction_and_fallback_share_two_attempts(
    report: AnalyticsReport, post: Mock, order: tuple[str, str],
) -> None:
    replies = {
        "invalid": mock_reply(200, {
            "choices": [{"message": {"content": "{secret model output"}}],
        }),
        "unavailable": mock_reply(503, {}),
        "success": mock_reply(200, {
            "choices": [{"message": {"content": VALID_ANALYSIS}}],
        }),
    }
    post.side_effect = [replies[key] for key in order]
    if order[1] == "success":
        result = request_recommendation(
            report, "Аналитик", "Комплексный анализ", 30
        )
        assert result.structured.summary == "Есть прогресс"
    else:
        with pytest.raises(AssistantError) as caught:
            request_recommendation(report, "Аналитик", "Комплексный анализ", 30)
        assert "secret model output" not in str(caught.value)
    assert post.call_count == 2
    second_body = post.call_args.kwargs["json"]
    if order[0] == "invalid":
        assert second_body["model"] == DEFAULT_MODEL
        assert "Предыдущий ответ не прошёл" in second_body["messages"][0]["content"]
    else:
        assert second_body["model"] == BACKUP_MODEL
