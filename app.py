import os
import sqlite3
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from pandas.errors import DatabaseError

from ai_models import LearningAnalysis, Response, StudyPlan

from ai_assistant import (
    AssistantError,
    Recommendation,
    has_api_key,
    redact_api_key,
    request_recommendation,
)
from analytics import (
    REPORTS_DIR,
    AnalyticsReport,
    GoalProgress,
    build_report,
    calculate_goal_progress,
    compare_periods,
    csv_bytes,
    export_reports,
    markdown_summary,
    rating_distribution,
    read_history,
    report_tables,
    report_streaks,
    summarize_history,
)
from backups import BackupError, create_backup, restore_backup
from database import (
    DATABASE_FILE,
    connect_database,
    delete_recommendation,
    delete_session,
    get_goals,
    get_recommendations,
    get_session,
    initialize_database,
    insert_session,
    save_goals,
    save_recommendation,
    update_session,
)
from demo import demo_database_path, initialize_demo
from storage import DATA_FILE
from study import DIFFICULTIES, StudySession, create_session


PAGES = (
    "Главная", "Добавить занятие", "История занятий", "Аналитика", "Цели",
    "Отчёты", "ИИ-ассистент", "История рекомендаций", "Настройки",
)
PAGE_DESCRIPTIONS = {
    "Главная": "Прогресс обучения, регулярность и цели за неделю и месяц.",
    "Добавить занятие": "Запишите тему, дату, время и итоги занятия.",
    "История занятий": "Найдите запись по фильтрам, измените или удалите её.",
    "Аналитика": "Сравните периоды и изучите распределение занятий.",
    "Цели": "Задайте план на календарную неделю и месяц.",
    "Отчёты": "Скачайте CSV или сводку в Markdown.",
    "ИИ-ассистент": "Получите план, анализ прогресса или список приоритетов.",
    "История рекомендаций": "Просмотрите сохранённые ответы.",
    "Настройки": "Сохраните копию SQLite или восстановите данные из копии.",
}
GOAL_LABELS = {"week": "Текущая неделя", "month": "Текущий месяц"}
CHART_COLORS = ["#0F766E", "#3666AB", "#A45927", "#7C55A1", "#367B96"]
CHART_LABELS = {
    "topic": "Тема",
    "date": "Дата",
    "week_start": "Начало недели",
    "total_minutes": "Минуты",
}


def show_metrics(report: AnalyticsReport) -> None:
    average = report.average_minutes
    columns = st.columns(5)
    columns[0].metric(
        "Время обучения", f"{report.total_minutes} мин.", border=True
    )
    columns[1].metric("Занятия", report.session_count, border=True)
    columns[2].metric(
        "Средняя длительность",
        f"{average:.1f} мин." if average is not None else "—",
        border=True,
    )
    columns[3].metric("Активные дни", report.active_days, border=True)
    columns[4].metric(
        "Тем в выбранном периоде", report.topic_count, border=True
    )
    if report.top_topics:
        st.caption("Больше всего времени уделено")
        st.text(", ".join(report.top_topics))


def show_daily_chart(report: AnalyticsReport) -> None:
    st.subheader("Динамика обучения")
    figure = px.line(
        report.by_day, x="date", y="total_minutes", markers=True,
        labels=CHART_LABELS, color_discrete_sequence=CHART_COLORS,
    )
    dates = report.by_day["date"]
    first_day = date.fromisoformat(dates.min())
    last_day = date.fromisoformat(dates.max())
    span_days = (last_day - first_day).days
    step_days = max(1, (span_days + 5) // 6)
    figure.update_xaxes(
        type="date",
        tickformat="%d.%m.%Y",
        tickmode="linear",
        tick0=first_day.isoformat(),
        dtick=step_days * 86_400_000,
    )
    figure.update_traces(
        hovertemplate="%{x|%d.%m.%Y}<br>%{y} мин.<extra></extra>"
    )
    st.plotly_chart(figure, config={"displayModeBar": False})


def show_topic_share(report: AnalyticsReport) -> None:
    st.subheader("Доля времени по темам")
    figure = px.pie(
        report.by_topic, names="topic", values="total_minutes", hole=0.56,
        color_discrete_sequence=CHART_COLORS,
    )
    figure.update_traces(
        hovertemplate="%{label}<br>%{value} мин. · %{percent}<extra></extra>"
    )
    figure.update_layout(legend={"orientation": "h", "y": -0.12})
    st.plotly_chart(figure, config={"displayModeBar": False})


def show_dashboard(report: AnalyticsReport, goals: dict[str, int]) -> None:
    show_metrics(report)
    show_goal_progress(calculate_goal_progress(report, goals, date.today()))
    show_period_comparison(report)
    show_streaks(report)
    if report.history.empty:
        st.info("История пока пуста. Откройте «Добавить занятие» для первой записи.")
        return
    trend, share = st.columns([3, 2])
    with trend.container(border=True):
        show_daily_chart(report)
    with share.container(border=True):
        show_topic_share(report)


def session_fields(session: StudySession) -> dict:
    topic = st.text_input("Подтема", value=session.topic)
    day_column, duration_column = st.columns(2)
    with day_column:
        day = st.date_input(
            "Дата занятия", value=session.date, format="DD.MM.YYYY",
            min_value=date.min, max_value=date.max,
        )
    with duration_column:
        duration = st.number_input(
            "Длительность, мин.", min_value=1, step=1,
            value=session.duration_minutes,
        )
    category = st.text_input(
        "Категория", value=session.category or "",
        placeholder="Например, Python или SQL",
    )
    difficulty_options = (None, *DIFFICULTIES)
    difficulty = st.selectbox(
        "Сложность", difficulty_options,
        index=difficulty_options.index(session.difficulty),
        format_func=lambda value: value or "Не указана",
    )
    ratings = (None, 1, 2, 3, 4, 5)
    understanding = st.selectbox(
        "Самооценка усвоения", ratings,
        index=ratings.index(session.understanding),
        format_func=lambda value: str(value) if value else "Не указана",
    )
    notes = st.text_area("Заметки", value=session.notes or "")
    return {
        "topic_input": topic, "date_input": day.isoformat(),
        "duration_input": str(duration), "category": category,
        "difficulty": difficulty, "understanding": understanding,
        "notes": notes,
    }


def show_add_session(connection: sqlite3.Connection) -> None:
    with st.form("add_session", clear_on_submit=True, border=True):
        fields = session_fields(StudySession("", date.today(), 25))
        submitted = st.form_submit_button("Сохранить занятие", type="primary")

    if submitted:
        try:
            session = create_session(**fields)
            insert_session(connection, session)
        except (sqlite3.Error, ValueError) as error:
            st.error(f"Занятие не сохранено. {error}")
        else:
            st.success("Занятие сохранено.")


def filter_history(history: pd.DataFrame) -> pd.DataFrame:
    with st.container(border=True):
        topics = st.multiselect(
            "Подтемы", sorted(history["topic"].unique()),
            placeholder="Все подтемы",
        )
        categories = sorted(history["category"].dropna().unique())
        if history["category"].isna().any():
            categories.insert(0, None)
        selected_categories = st.multiselect(
            "Категории", categories,
            placeholder="Все категории",
            format_func=lambda value: value if value is not None
            else "Без категории (старые или неклассифицированные)",
        )
        left, right = st.columns(2)
        with left:
            start = st.date_input(
                "Дата с", value=None, format="DD.MM.YYYY",
                min_value=date.min, max_value=date.max,
            )
        with right:
            end = st.date_input(
                "Дата по", value=None, format="DD.MM.YYYY",
                min_value=date.min, max_value=date.max,
            )
    if start and end and start > end:
        st.warning("Начальная дата должна быть не позже конечной.")
        return history.iloc[:0]

    if topics:
        history = history.loc[history["topic"].isin(topics)]
    if selected_categories:
        included = history["category"].isin(selected_categories)
        if None in selected_categories:
            included |= history["category"].isna()
        history = history.loc[included]
    if start:
        history = history.loc[history["date"] >= start.isoformat()]
    if end:
        history = history.loc[history["date"] <= end.isoformat()]
    return history


def show_history(
    connection: sqlite3.Connection, history: pd.DataFrame,
) -> None:
    flash = st.session_state.pop("history_message", None)
    if flash:
        st.success(flash)
    if history.empty:
        st.info("История пуста. Добавьте первое занятие.")
        return
    history = filter_history(history)
    if history.empty:
        st.info("По выбранным фильтрам занятий нет.")
        return
    sort_options = {
        "Сначала новые": ("date", False),
        "Сначала ранние": ("date", True),
        "Сначала длинные": ("duration_minutes", False),
        "По названию темы": ("topic", True),
    }
    sort_order = st.selectbox("Порядок записей", list(sort_options))
    column, ascending = sort_options[sort_order]
    ordered = history.sort_values(column, ascending=ascending, kind="stable")
    display = ordered.assign(
        category=ordered["category"].astype("string").fillna("—"),
        difficulty=ordered["difficulty"].astype("string").fillna("—"),
        understanding=ordered["understanding"].astype("Int64")
        .astype("string").fillna("—"),
        notes=ordered["notes"].astype("string").fillna("—"),
    )
    st.dataframe(
        display[[
            "id", "date", "category", "topic", "duration_minutes",
            "difficulty", "understanding", "notes",
        ]].rename(columns={
            "id": "ID", "date": "Дата", "category": "Категория",
            "topic": "Тема", "duration_minutes": "Длительность, мин.",
            "difficulty": "Сложность",
            "understanding": "Самооценка", "notes": "Заметки",
        }),
        hide_index=True,
        width="stretch",
    )
    with st.expander("Редактировать или удалить занятие"):
        session_id = st.selectbox("ID занятия", ordered["id"].tolist(),
                                  index=None, placeholder="Выберите ID")
        if session_id is not None:
            manage_session(connection, session_id)


def manage_session(connection: sqlite3.Connection, session_id: int) -> None:
    try:
        session = get_session(connection, session_id)
        with st.form(f"edit_{session_id}"):
            fields = session_fields(session)
            edited = st.form_submit_button("Сохранить изменения")
        with st.form(f"delete_{session_id}", clear_on_submit=True):
            confirmed = st.checkbox("Подтверждаю удаление занятия")
            deleted = st.form_submit_button("Удалить занятие")
        if edited:
            update_session(connection, session_id, create_session(**fields))
            st.session_state["history_message"] = "Изменения сохранены."
            st.rerun()
        if deleted:
            if not confirmed:
                st.warning("Подтвердите удаление занятия.")
                return
            delete_session(connection, session_id)
            st.session_state["history_message"] = "Занятие удалено."
            st.rerun()
    except (sqlite3.Error, ValueError) as error:
        st.error(f"Не удалось изменить историю. {error}")


def show_analytics(report: AnalyticsReport) -> None:
    show_metrics(report)
    show_streaks(report)
    show_period_comparison(report)
    if report.history.empty:
        st.info("По выбранным фильтрам занятий нет.")
        return

    with st.container(border=True):
        show_daily_chart(report)
    totals, share = st.columns([3, 2])
    with totals.container(border=True):
        st.subheader("Время по темам")
        figure = px.bar(
            report.by_topic.sort_values("total_minutes"),
            x="total_minutes", y="topic", orientation="h",
            labels=CHART_LABELS, color_discrete_sequence=CHART_COLORS,
        )
        st.plotly_chart(figure, config={"displayModeBar": False})
    with share.container(border=True):
        show_topic_share(report)

    topic_table, week_table = st.columns([3, 2])
    with topic_table.container(border=True):
        st.subheader("Статистика по темам")
        st.dataframe(
            report.by_topic.rename(columns={
                "topic": "Тема", "total_minutes": "Минуты",
                "session_count": "Занятий", "average_minutes": "Среднее, мин.",
                "time_percent": "Доля, %",
            }),
            column_config={
                "Среднее, мин.": st.column_config.NumberColumn(format="%.2f"),
                "Доля, %": st.column_config.NumberColumn(format="%.2f"),
            },
            hide_index=True,
            width="stretch",
        )
    with week_table.container(border=True):
        st.subheader("Статистика по неделям")
        st.caption("В первом столбце указана дата понедельника.")
        st.dataframe(
            report.by_week.rename(columns={
                "week_start": "Начало недели", "total_minutes": "Минуты",
            }),
            hide_index=True,
            width="stretch",
        )
    with st.expander("Категории и подтемы", expanded=True):
        labels = {
            "category": "Категория", "topic": "Подтема",
            "total_minutes": "Минуты", "session_count": "Занятий",
        }
        for title, table in (
            ("По категориям", report.by_category),
            ("По подтемам", report.by_subtopic),
        ):
            st.subheader(title)
            table = table.fillna({"category": "—"})
            st.dataframe(table.rename(columns=labels), hide_index=True,
                         width="stretch")
        st.caption("Прочерк означает, что категория не указана.")
    with st.expander("Сложность и самооценка", expanded=True):
        difficulty, understanding = st.columns(2)
        with difficulty:
            st.subheader("Сложность")
            table = report.by_difficulty.fillna({"difficulty": "—"})
            st.dataframe(table.rename(columns={
                "difficulty": "Уровень", "total_minutes": "Минуты",
                "session_count": "Занятий",
            }), hide_index=True)
        with understanding:
            st.subheader("Самооценка")
            if not report.rated_sessions:
                st.info("В выбранных занятиях нет самооценок.")
            else:
                st.caption(
                    f"Средняя · {report.average_understanding:.2f}/5 · "
                    f"Оценено занятий: {report.rated_sessions}"
                )
                st.dataframe(rating_distribution(report).rename(columns={
                    "rating": "Оценка", "session_count": "Занятий",
                }), hide_index=True)


def show_period_comparison(report: AnalyticsReport) -> None:
    st.subheader("Сравнение периодов")
    st.caption("Текущий период — по сегодня. Предыдущий — целиком.")
    comparisons = compare_periods(report, date.today())
    for (period, values), column in zip(comparisons.items(), st.columns(2)):
        with column.container(border=True):
            st.markdown(f"**{GOAL_LABELS[period]}**")
            percentage = values.percentage
            change = f"{percentage:+.1f}%" if percentage is not None else "—"
            st.caption(
                f"{values.current} мин. · Предыдущий: {values.previous} мин."
            )
            st.caption(f"Изменение: {values.difference:+} мин. ({change})")


def show_streaks(report: AnalyticsReport) -> None:
    streaks = report_streaks(report, date.today())
    st.caption(
        f"Текущая серия · {streaks.current} дн. | "
        f"Максимальная · {streaks.longest} дн. | "
        f"Активных дней по сегодня · {streaks.active_days}"
    )


def show_goal_progress(progress: dict[str, GoalProgress]) -> None:
    for (period, values), column in zip(progress.items(), st.columns(2)):
        with column.container(border=True):
            st.markdown(f"**{GOAL_LABELS[period]}**")
            percentage = values.percentage
            if percentage is None:
                st.caption(f"Факт · {values.actual} мин. · Цель не задана")
            else:
                st.caption(
                    f"План · {values.target} мин. | "
                    f"Факт · {values.actual} мин. "
                    f"| Осталось · {values.remaining} мин."
                )
                st.progress(
                    min(1.0, percentage / 100), text=f"{percentage:.1f}%"
                )


def show_goals(connection: sqlite3.Connection) -> None:
    report = build_report(connection)
    goals = get_goals(connection)
    with st.form("learning_goals", border=True):
        week = st.number_input(
            "Недельная цель, мин.", min_value=1, value=goals.get("week", 120)
        )
        month = st.number_input(
            "Месячная цель, мин.", min_value=1, value=goals.get("month", 480)
        )
        submitted = st.form_submit_button("Сохранить цели", type="primary")
    if submitted:
        try:
            save_goals(connection, week, month)
            goals = get_goals(connection)
            st.success("Цели сохранены.")
        except (sqlite3.Error, ValueError) as error:
            st.error(f"Не удалось сохранить цели. {error}")
    show_goal_progress(calculate_goal_progress(report, goals, date.today()))


def show_reports(report: AnalyticsReport, reports_dir: Path) -> None:
    labels = {
        "history.csv": "Скачать историю занятий",
        "by_topic.csv": "Скачать статистику по темам",
        "by_day.csv": "Скачать статистику по дням",
        "by_week.csv": "Скачать статистику по неделям",
    }
    with st.container(border=True):
        st.subheader("Скачать CSV")
        st.caption("Отчёты включают всю историю. Кодировка UTF-8 с BOM.")
        for filename, table in report_tables(report).items():
            st.download_button(
                labels[filename], csv_bytes(table), file_name=filename,
                mime="text/csv", on_click="ignore",
            )
    st.download_button(
        "Скачать сводку в Markdown",
        markdown_summary(report, date.today()).encode("utf-8"),
        file_name="careertrack-summary.md", mime="text/markdown",
        on_click="ignore",
    )
    if st.button("Сохранить архивный отчёт"):
        try:
            export_dir = export_reports(report, reports_dir)
        except OSError as error:
            st.error(f"Не удалось сохранить архив. {error}")
        else:
            st.success(f"Архив сохранён в папке {export_dir}.")


def show_settings(connection: sqlite3.Connection, backup_dir: Path) -> None:
    st.subheader("Резервная копия")
    st.caption("Копия содержит занятия, заметки, цели и историю рекомендаций.")
    if st.button("Создать резервную копию", type="primary"):
        try:
            path = create_backup(connection, backup_dir)
            st.session_state["backup_file"] = path
            st.success(f"Копия создана: {path.name}")
        except (OSError, sqlite3.Error, BackupError):
            st.error("Не удалось создать копию. Проверьте доступ и место на диске.")
    path = st.session_state.get("backup_file")
    if path:
        try:
            data = path.read_bytes()
        except OSError:
            st.info("Копия недоступна. Создайте новую копию для скачивания.")
        else:
            st.download_button(
                "Скачать резервную копию", data, file_name=path.name,
                mime="application/vnd.sqlite3", on_click="ignore",
            )

    st.subheader("Восстановление")
    st.warning(
        "Загруженная копия заменит текущие данные. Перед восстановлением "
        "приложение сохранит резервную копию текущей базы."
    )
    with st.form("restore_database", clear_on_submit=True):
        upload = st.file_uploader(
            "Файл копии SQLite", type=["sqlite3", "sqlite", "db"],
        )
        confirmed = st.checkbox("Подтверждаю замену текущих данных")
        submitted = st.form_submit_button("Восстановить из копии")
    if not submitted:
        return
    if upload is None or not confirmed:
        st.info("Выберите файл копии и подтвердите замену данных.")
        return
    try:
        previous = restore_backup(connection, upload.getvalue(), backup_dir)
    except BackupError as error:
        st.error(str(error))
    except OSError:
        st.error("Не удалось подготовить файлы восстановления.")
    else:
        for key in ("ai_recommendation", "ai_request_label"):
            st.session_state.pop(key, None)
        st.success(f"Данные восстановлены. Предыдущая копия: {previous.name}")


def show_recommendation(result: Recommendation) -> None:
    st.subheader("Рекомендации")
    if result.finish_reason == "length":
        st.warning("Ответ неполный: модель достигла лимита токенов.")
    if result.structured is None:
        st.text(result.text)
    else:
        show_structured_recommendation(result.structured)
        st.success("Ответ прошёл проверку.")
    metadata = {
        "Модель по данным OpenRouter": result.model or "не указана",
        "Причина завершения": result.finish_reason,
        "Токены запроса": result.prompt_tokens,
        "Токены ответа": result.completion_tokens,
        "Всего токенов": result.total_tokens,
        "Стоимость, USD": result.cost,
    }
    for label, value in metadata.items():
        if value is not None:
            st.text(f"{label}: {value}")


def show_structured_recommendation(response: Response) -> None:
    if isinstance(response, StudyPlan):
        st.text(response.title)
        st.caption("Цель занятия")
        st.text(response.goal)
        st.dataframe(
            [
                {"Этап": stage.title, "Минуты": stage.minutes,
                 "Действия": stage.actions}
                for stage in response.stages
            ],
            hide_index=True,
        )
        st.metric(
            "Проверенная продолжительность", f"{response.total_minutes} мин."
        )
        st.subheader("Ожидаемый результат")
        st.text(response.expected_result)
    elif isinstance(response, LearningAnalysis):
        st.subheader("Краткий анализ прогресса")
        st.text(response.summary)
        st.subheader("Ключевые наблюдения")
        for number, observation in enumerate(response.observations, start=1):
            st.text(f"{number}. {observation}")
    else:
        st.subheader("Приоритетные темы")
        st.dataframe(
            [
                {"Тема": item.topic, "Почему важна": item.reason,
                 "Следующий шаг": item.next_action}
                for item in response.topics
            ],
            hide_index=True,
        )


def show_ai_assistant(
    connection: sqlite3.Connection, report: AnalyticsReport,
) -> None:
    show_metrics(report)
    if not report.session_count:
        st.info("Добавьте занятие, чтобы получить рекомендации.")
    key_available = has_api_key()
    if not key_available:
        st.info(
            "Задайте OPENROUTER_API_KEY в PowerShell, затем запустите "
            "Streamlit из того же окна. Инструкция есть в README."
        )
    if not report.session_count or not key_available:
        return

    with st.container(border=True):
        goal = st.selectbox("Профессиональная цель", (
            "Аналитик данных", "Python-разработчик", "Backend-разработчик",
            "ML-инженер", "Собственная цель",
        ))
        if goal == "Собственная цель":
            goal = st.text_input("Опишите свою цель", max_chars=500).strip()
        recommendation_type = st.selectbox(
            "Тип рекомендаций",
            ("Комплексный анализ", "План следующего занятия",
             "Приоритетные темы"),
        )
        minutes = st.selectbox("Продолжительность, мин.", (30, 60, 90, 120))
        st.warning(
            "При нажатии кнопки OpenRouter получит агрегированную статистику, "
            "категории и подтемы, сводку по сложности и самооценкам, "
            "прогресс целей, регулярность и параметры рекомендаций."
        )
        submitted = st.button("Сформировать рекомендации", type="primary")

    if submitted:
        try:
            with st.spinner("Ожидаем ответ OpenRouter…"):
                result = request_recommendation(
                    report, goal, recommendation_type, minutes,
                    goals=get_goals(connection),
                )
        except AssistantError as error:
            st.error(str(error))
        else:
            goal = redact_api_key(goal)
            st.session_state["ai_recommendation"] = result
            st.session_state["ai_request_label"] = (
                f"{goal} · {recommendation_type} · {minutes} мин."
            )
            try:
                save_recommendation(
                    connection, goal, recommendation_type, minutes, result
                )
            except (sqlite3.Error, ValueError):
                st.error(
                    "Получен ответ, но сохранить его в SQLite не удалось."
                )

    if "ai_recommendation" in st.session_state:
        st.caption("Параметры последнего успешного запроса")
        st.text(st.session_state["ai_request_label"])
        show_recommendation(st.session_state["ai_recommendation"])


def show_recommendation_history(connection: sqlite3.Connection) -> None:
    if st.session_state.pop("recommendation_deleted", False):
        st.success("Рекомендация удалена.")
    records = {record.id: record for record in get_recommendations(connection)}
    if not records:
        st.info("Сохранённых рекомендаций пока нет.")
        return
    labels = {}
    for record in records.values():
        local_time = datetime.fromisoformat(record.created_at).astimezone()
        labels[record.id] = (
            f"#{record.id} · {local_time:%d.%m.%Y %H:%M} · "
            f"{record.goal} · {record.recommendation_type}"
        )
    selected = st.selectbox("Сохранённая рекомендация", list(records),
                            format_func=labels.__getitem__)
    record = records[selected]
    st.caption(f"Длительность занятия · {record.minutes} мин.")
    show_recommendation(record.result)
    with st.form(f"delete_recommendation_{selected}", clear_on_submit=True):
        confirmed = st.checkbox("Подтверждаю удаление рекомендации")
        submitted = st.form_submit_button("Удалить рекомендацию")
    if submitted:
        if not confirmed:
            st.warning("Подтвердите удаление рекомендации.")
            return
        try:
            delete_recommendation(connection, selected)
        except (sqlite3.Error, ValueError) as error:
            st.error(f"Не удалось удалить рекомендацию. {error}")
        else:
            st.session_state["recommendation_deleted"] = True
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="CareerTrack AI", layout="wide")
    st.sidebar.title("CareerTrack AI")
    st.sidebar.caption("Дневник обучения · v1.0.0")
    page = st.sidebar.radio("Раздел", PAGES)
    st.title(page)
    st.caption(PAGE_DESCRIPTIONS[page])
    is_demo = os.environ.get("CAREERTRACK_DEMO") == "1"
    database_path = DATABASE_FILE
    if is_demo:
        st.info("Демонстрационный режим. Все исходные данные вымышлены.")
        database_path = demo_database_path(DATABASE_FILE)

    try:
        if is_demo:
            initialize_demo(database_path, date.today())
        with closing(connect_database(database_path)) as connection:
            json_path = None if is_demo else database_path.with_name(DATA_FILE.name)
            initialize_database(connection, json_path)
            if page == "Главная":
                show_dashboard(build_report(connection), get_goals(connection))
            elif page == "Добавить занятие":
                show_add_session(connection)
            elif page == "Отчёты":
                reports_dir = database_path.parent / REPORTS_DIR.name
                show_reports(build_report(connection), reports_dir)
            elif page == "ИИ-ассистент":
                if is_demo:
                    st.caption("Готовые примеры рекомендаций доступны без API.")
                    show_recommendation_history(connection)
                else:
                    show_ai_assistant(connection, build_report(connection))
            elif page == "Цели":
                show_goals(connection)
            elif page == "История рекомендаций":
                show_recommendation_history(connection)
            elif page == "Настройки":
                if is_demo:
                    st.info("Резервное копирование доступно в обычном режиме.")
                else:
                    show_settings(connection, database_path.parent / "backups")
            else:
                history = read_history(connection)
                if page == "История занятий":
                    show_history(connection, history)
                elif history.empty:
                    st.info("История пуста. Добавьте первое занятие.")
                else:
                    show_analytics(summarize_history(filter_history(history)))
    except (OSError, sqlite3.Error, DatabaseError, ValueError) as error:
        st.error(f"Не удалось открыть раздел. {error}")


if __name__ == "__main__":
    main()
