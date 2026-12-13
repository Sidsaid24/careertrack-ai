import codecs
import csv
import io
import json
from contextlib import closing
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import database
from study import Recommendation, create_session


@pytest.fixture
def web_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.delenv("CAREERTRACK_DEMO", raising=False)
    monkeypatch.setattr(database, "DATABASE_FILE", tmp_path / "careertrack.db")
    script = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(script), default_timeout=45).run()
    assert not app.exception
    return app


def open_page(app: AppTest, page: str) -> AppTest:
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    return app


def test_empty_dashboard_and_history(web_app: AppTest) -> None:
    assert web_app.metric[1].value == "0"
    assert web_app.metric[2].value == "—"
    assert not web_app.get("plotly_chart")
    open_page(web_app, "История занятий")
    assert "История пуста" in web_app.info[0].value
    assert not web_app.dataframe


@pytest.mark.parametrize(
    ("days", "step_days"),
    [
        (["2026-12-10"], 1),
        (["2026-12-10", "2026-12-11"], 1),
        (["2026-06-13", "2026-12-10"], 30),
    ],
)
def test_daily_chart_uses_whole_day_ticks(
    web_app: AppTest, days: list[str], step_days: int,
) -> None:
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        for day in days:
            database.insert_session(conn, create_session("Циклы", day, "25"))

    for page in ("Главная", "Аналитика"):
        open_page(web_app, page)
        chart = web_app.get("plotly_chart")[0]
        axis = json.loads(chart.proto.spec)["layout"]["xaxis"]
        assert axis["tickformat"] == "%d.%m.%Y"
        assert axis["tickmode"] == "linear"
        assert axis["tick0"] == days[0]
        assert axis["dtick"] == step_days * 86_400_000


def test_add_session_and_refresh_statistics(web_app: AppTest) -> None:
    open_page(web_app, "Добавить занятие")
    web_app.button[0].click().run()
    assert "Введите название темы" in web_app.error[0].value

    web_app.text_input[0].set_value("Циклы")
    web_app.date_input[0].set_value(date(2026, 12, 11))
    web_app.number_input[0].set_value(35)
    web_app.button[0].click().run()
    assert "Занятие сохранено" in web_app.success[0].value
    web_app.run()
    assert not web_app.success

    open_page(web_app, "Главная")
    assert [metric.value for metric in web_app.metric] == [
        "35 мин.", "1", "35.0 мин.", "1", "1"
    ]
    assert web_app.text[0].value == "Циклы"
    assert len(web_app.get("plotly_chart")) == 2
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        assert len(database.get_sessions(conn)) == 1


def test_filters_sort_order_and_filtered_analytics(web_app: AppTest) -> None:
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        for topic, day, minutes in [
            ("Циклы", "2026-12-10", "20"),
            ("Списки", "2026-12-11", "15"),
            ("Циклы", "2026-12-12", "30"),
        ]:
            database.insert_session(conn, create_session(topic, day, minutes))

    open_page(web_app, "История занятий")
    assert web_app.dataframe[0].value["Тема"].tolist() == [
        "Циклы", "Списки", "Циклы",
    ]
    web_app.multiselect[0].set_value(["Циклы"]).run()
    web_app.selectbox[0].set_value("Сначала ранние").run()
    duration_column = "Длительность, мин."
    assert web_app.dataframe[0].value[duration_column].tolist() == [20, 30]
    web_app.date_input[0].set_value(date(2026, 12, 12)).run()
    assert web_app.dataframe[0].value[duration_column].tolist() == [30]

    open_page(web_app, "Аналитика")
    web_app.multiselect[0].set_value(["Списки"])
    web_app.date_input[0].set_value(date(2026, 12, 11)).run()
    assert web_app.metric[0].value == "15 мин."
    assert web_app.dataframe[0].value["Доля, %"].tolist() == [100.0]
    assert len(web_app.get("plotly_chart")) == 3
    web_app.date_input[1].set_value(date(2026, 12, 11))
    web_app.date_input[0].set_value(date(2026, 12, 12)).run()
    assert web_app.warning
    assert "По выбранным фильтрам" in web_app.info[0].value
    assert web_app.metric[1].value == "0"
    assert not web_app.get("plotly_chart")


def test_download_data_stays_in_memory_until_archive_clicked(
    web_app: AppTest, tmp_path: Path,
) -> None:
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        session = create_session("Циклы, строки", "2026-12-11", "25")
        database.insert_session(conn, session)
    original_database = database.DATABASE_FILE.read_bytes()

    download_button = st.download_button
    with patch.object(st, "download_button", wraps=download_button) as button:
        open_page(web_app, "Отчёты")
    assert len(web_app.get("download_button")) == 5
    downloads = {
        call.kwargs["file_name"]: call.args[1]
        for call in button.call_args_list
    }
    assert all(
        call.kwargs["on_click"] == "ignore" for call in button.call_args_list
    )
    markdown = downloads.pop("careertrack-summary.md").decode("utf-8")
    assert "## Сравнение периодов" in markdown
    assert set(downloads) == {
        "history.csv", "by_topic.csv", "by_day.csv", "by_week.csv",
    }
    assert all(data.startswith(codecs.BOM_UTF8) for data in downloads.values())
    history = io.StringIO(downloads["history.csv"].decode("utf-8-sig"))
    assert next(csv.DictReader(history))["topic"] == "Циклы, строки"
    assert set(tmp_path.iterdir()) == {database.DATABASE_FILE}

    web_app.button[0].click().run()
    assert "Архив сохранён" in web_app.success[0].value
    reports = tmp_path / "reports"
    archive = next(reports.iterdir())
    archived_files = {
        file.name: file.read_bytes() for file in archive.iterdir()
    }
    assert archived_files == downloads
    web_app.button[0].click().run()
    assert len(list(reports.iterdir())) == 2
    assert database.DATABASE_FILE.read_bytes() == original_database


def test_ai_prerequisites(
    web_app: AppTest, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    post = Mock()
    monkeypatch.setattr("ai_assistant.requests.post", post)
    open_page(web_app, "ИИ-ассистент")
    assert any("OPENROUTER_API_KEY" in item.value for item in web_app.info)
    assert any("Добавьте занятие" in item.value for item in web_app.info)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-test-key")
    web_app.run()
    assert not web_app.button
    post.assert_not_called()


def test_ai_sends_only_on_click_and_keeps_response(
    web_app: AppTest, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-test-key")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    post = Mock()
    post.return_value.status_code = 200
    post.return_value.json.return_value = {
        "choices": [{
            "finish_reason": "stop",
            "message": {"content": json.dumps({
                "title": "Практика с циклами",
                "goal": "Закрепить циклы",
                "total_minutes": 90,
                "stages": [{
                    "title": "Практика", "minutes": 90, "actions": "Решить задачи",
                }],
                "expected_result": "Решены две задачи",
            })},
        }],
        "model": "free-test-model",
        "usage": {"total_tokens": 40, "cost": 0},
    }
    monkeypatch.setattr("ai_assistant.requests.post", post)
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        session = create_session("Циклы", "2026-12-11", "25")
        database.insert_session(conn, session)

    open_page(web_app, "ИИ-ассистент")
    web_app.selectbox[0].set_value("Собственная цель").run()
    web_app.button[0].click().run()
    assert "Укажите профессиональную цель" in web_app.error[0].value
    web_app.text_input[0].set_value("Инженер данных")
    web_app.selectbox[1].set_value("План следующего занятия")
    web_app.selectbox[2].set_value(90).run()
    post.assert_not_called()
    assert "агрегированную статистику" in web_app.warning[0].value
    web_app.button[0].click().run()
    post.assert_called_once()
    messages = post.call_args.kwargs["json"]["messages"]
    sent = json.loads(messages[1]["content"])
    assert sent["Профессиональная цель"] == "Инженер данных"
    assert sent["Длительность следующего занятия, мин."] == 90
    assert any(item.value == "Практика с циклами" for item in web_app.text)
    assert "Ответ прошёл проверку" in web_app.success[0].value
    assert web_app.dataframe[0].value["Минуты"].tolist() == [90]
    assert any("Всего токенов: 40" == item.value for item in web_app.text)
    assert any("Стоимость, USD: 0" == item.value for item in web_app.text)

    web_app.selectbox[2].set_value(120).run()
    open_page(web_app, "Главная")
    open_page(web_app, "ИИ-ассистент")
    assert any(item.value == "Практика с циклами" for item in web_app.text)
    post.assert_called_once()

    post.return_value.status_code = 429
    post.return_value.json.return_value = {
        "error": {"message": "Rate limit exceeded: free-models-per-day"},
    }
    web_app.button[0].click().run()
    assert "дневной лимит" in web_app.error[0].value
    assert any(item.value == "Практика с циклами" for item in web_app.text)
    assert any("free-test-model" in item.value for item in web_app.text)
    assert post.call_count == 2

    open_page(web_app, "История рекомендаций")
    assert any(item.value == "Практика с циклами" for item in web_app.text)
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        assert len(database.get_recommendations(conn)) == 1
    web_app.button[0].click().run()
    assert "Подтвердите удаление" in web_app.warning[-1].value
    web_app.checkbox[0].check()
    web_app.button[0].click().run()
    assert "Рекомендация удалена" in web_app.success[0].value
    assert "пока нет" in web_app.info[0].value
    post.assert_called()
    assert post.call_count == 2


def test_legacy_recommendation_opens_as_text_without_network(
    web_app: AppTest, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    post = Mock()
    monkeypatch.setattr("ai_assistant.requests.post", post)
    answer = "## Старый план\n![Картинка](https://example.invalid/image)"
    result = Recommendation(answer, "free", "stop", 1, 2, 3, 0)
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        database.save_recommendation(conn, "Аналитик", "План", 30, result)
    open_page(web_app, "История рекомендаций")
    assert any(item.value == answer for item in web_app.text)
    assert not web_app.markdown
    web_app.checkbox[0].check()
    web_app.button[0].click().run()
    assert "Рекомендация удалена" in web_app.success[0].value
    post.assert_not_called()


def test_web_edits_filters_and_confirms_removal(web_app: AppTest) -> None:
    open_page(web_app, "Добавить занятие")
    web_app.text_input[0].set_value("JOIN")
    web_app.text_input[1].set_value("SQL")
    web_app.selectbox[0].set_value("Высокая")
    web_app.selectbox[1].set_value(4)
    web_app.text_area[0].set_value("Локальная заметка")
    web_app.button[0].click().run()
    assert web_app.success

    open_page(web_app, "История занятий")
    web_app.multiselect[1].set_value(["SQL"]).run()
    assert web_app.dataframe[0].value["Категория"].tolist() == ["SQL"]
    web_app.selectbox[1].set_value(1).run()
    assert web_app.text_area[0].value == "Локальная заметка"
    web_app.number_input[0].set_value(40)
    web_app.button[0].click().run()
    assert "Изменения сохранены" in web_app.success[0].value
    assert web_app.dataframe[0].value["Длительность, мин."].tolist() == [40]
    web_app.button[1].click().run()
    assert "Подтвердите удаление" in web_app.warning[0].value
    web_app.checkbox[0].check()
    web_app.button[1].click().run()
    assert "Занятие удалено" in web_app.success[0].value
    assert not web_app.dataframe
    open_page(web_app, "Главная")
    assert web_app.metric[1].value == "0"


def test_goal_cards_cap_bar_but_show_real_percentage(web_app: AppTest) -> None:
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        session = create_session("Циклы", date.today().isoformat(), "60")
        database.insert_session(conn, session)
    open_page(web_app, "Цели")
    web_app.number_input[0].set_value(30)
    web_app.number_input[1].set_value(120)
    web_app.button[0].click().run()
    assert "Цели сохранены" in web_app.success[0].value
    open_page(web_app, "Главная")
    progress = [component.proto for component in web_app.get("progress")]
    assert [(bar.value, bar.text) for bar in progress] == [
        (100, "200.0%"), (50, "50.0%"),
    ]


def test_settings_backup_download_and_confirmed_restore(
    web_app: AppTest, tmp_path: Path,
) -> None:
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        original = create_session("SQL", "2026-12-10", "20")
        database.insert_session(conn, original)
    open_page(web_app, "Настройки")
    web_app.button[0].click().run()
    assert "Копия создана" in web_app.success[0].value
    snapshot, = (tmp_path / "backups").glob("*.sqlite3")
    assert len(web_app.get("download_button")) == 1
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        newer = create_session("Python", "2026-12-11", "40")
        database.insert_session(conn, newer)
    web_app.file_uploader[0].upload(snapshot.name, snapshot.read_bytes())
    web_app.button[1].click().run()
    assert "подтвердите" in web_app.info[-1].value
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        assert database.get_sessions(conn) == [original, newer]

    web_app.file_uploader[0].upload(snapshot.name, snapshot.read_bytes())
    web_app.checkbox[0].check()
    web_app.button[1].click().run()
    assert "Данные восстановлены" in web_app.success[-1].value
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        assert database.get_sessions(conn) == [original]


def test_demo_page_uses_no_api_or_personal_data(
    web_app: AppTest, monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = database.DATABASE_FILE.read_bytes()
    monkeypatch.setenv("CAREERTRACK_DEMO", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-test-key")
    post = Mock()
    monkeypatch.setattr("ai_assistant.requests.post", post)
    open_page(web_app, "ИИ-ассистент")
    assert any("вымышлены" in message.value for message in web_app.info)
    assert "Ответ прошёл проверку" in web_app.success[0].value
    post.assert_not_called()
    assert database.DATABASE_FILE.read_bytes() == before


def test_history_renders_missing_values_as_dashes(web_app: AppTest) -> None:
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        session = create_session("SQL", "2026-12-12", "25")
        database.insert_session(conn, session)
    open_page(web_app, "История занятий")
    row = web_app.dataframe[0].value.iloc[0]
    assert all(row[field] == "—" for field in (
        "Категория", "Сложность", "Самооценка", "Заметки",
    ))
    with closing(database.connect_database(database.DATABASE_FILE)) as conn:
        assert database.get_sessions(conn) == [session]
