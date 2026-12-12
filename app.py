import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from pandas.errors import DatabaseError

from ai_assistant import (
    AssistantError,
    Recommendation,
    has_api_key,
    request_recommendation,
)
from analytics import (
    REPORTS_DIR,
    AnalyticsReport,
    build_report,
    csv_bytes,
    export_reports,
    read_history,
    report_tables,
    summarize_history,
)
from database import (
    DATABASE_FILE,
    connect_database,
    initialize_database,
    insert_session,
)
from storage import DATA_FILE
from study import create_session


PAGES = (
    "Главная", "Добавить занятие", "История занятий", "Аналитика", "Отчёты",
    "ИИ-ассистент",
)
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


def show_dashboard(report: AnalyticsReport) -> None:
    show_metrics(report)
    if report.history.empty:
        st.info("Добавьте первое занятие, чтобы увидеть графики.")
        return
    trend, share = st.columns([3, 2])
    with trend.container(border=True):
        show_daily_chart(report)
    with share.container(border=True):
        show_topic_share(report)


def show_add_session(connection: sqlite3.Connection) -> None:
    with st.form("add_session", clear_on_submit=True, border=True):
        topic = st.text_input("Тема", placeholder="Например, циклы в Python")
        day_column, duration_column = st.columns(2)
        with day_column:
            session_date = st.date_input(
                "Дата занятия", format="DD.MM.YYYY",
                min_value=date.min, max_value=date.max,
            )
        with duration_column:
            duration = st.number_input(
                "Длительность, мин.", min_value=1, value=25, step=1,
            )
        submitted = st.form_submit_button("Сохранить занятие", type="primary")

    if submitted:
        try:
            session = create_session(
                topic, session_date.isoformat(), str(duration)
            )
            insert_session(connection, session)
        except (sqlite3.Error, ValueError) as error:
            st.error(f"Занятие не сохранено. {error}")
        else:
            st.success("Занятие сохранено.")


def filter_history(history: pd.DataFrame) -> pd.DataFrame:
    with st.container(border=True):
        topics = st.multiselect("Темы", sorted(history["topic"].unique()))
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
    if start:
        history = history.loc[history["date"] >= start.isoformat()]
    if end:
        history = history.loc[history["date"] <= end.isoformat()]
    return history


def show_history(history: pd.DataFrame) -> None:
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
    st.dataframe(
        ordered[["date", "topic", "duration_minutes"]].rename(columns={
            "date": "Дата", "topic": "Тема",
            "duration_minutes": "Длительность, мин.",
        }),
        hide_index=True,
        width="stretch",
    )


def show_analytics(report: AnalyticsReport) -> None:
    show_metrics(report)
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
    if st.button("Сохранить архивный отчёт"):
        try:
            export_dir = export_reports(report, reports_dir)
        except OSError as error:
            st.error(f"Не удалось сохранить архив. {error}")
        else:
            st.success(f"Архив сохранён в папке {export_dir}.")


def show_recommendation(result: Recommendation) -> None:
    st.subheader("Рекомендации")
    if result.finish_reason == "length":
        st.warning("Ответ неполный: модель достигла лимита токенов.")
    st.markdown(result.text)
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


def show_ai_assistant(report: AnalyticsReport) -> None:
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
            "названия тем, выбранную цель и настройки рекомендаций."
        )
        submitted = st.button("Сформировать рекомендации", type="primary")

    if submitted:
        try:
            with st.spinner("Ожидаем ответ OpenRouter…"):
                result = request_recommendation(
                    report, goal, recommendation_type, minutes,
                )
        except AssistantError as error:
            st.error(str(error))
        else:
            st.session_state["ai_recommendation"] = result
            st.session_state["ai_request_label"] = (
                f"{goal} · {recommendation_type} · {minutes} мин."
            )

    if "ai_recommendation" in st.session_state:
        st.caption("Параметры последнего успешного запроса")
        st.text(st.session_state["ai_request_label"])
        show_recommendation(st.session_state["ai_recommendation"])


def main() -> None:
    st.set_page_config(page_title="CareerTrack AI", layout="wide")
    st.sidebar.title("CareerTrack AI")
    st.sidebar.caption("Дневник обучения · v0.6")
    page = st.sidebar.radio("Раздел", PAGES)
    st.title(page)

    try:
        with closing(connect_database(DATABASE_FILE)) as connection:
            json_path = DATABASE_FILE.with_name(DATA_FILE.name)
            initialize_database(connection, json_path)
            if page == "Главная":
                show_dashboard(build_report(connection))
            elif page == "Добавить занятие":
                show_add_session(connection)
            elif page == "Отчёты":
                reports_dir = DATABASE_FILE.parent / REPORTS_DIR.name
                show_reports(build_report(connection), reports_dir)
            elif page == "ИИ-ассистент":
                show_ai_assistant(build_report(connection))
            else:
                history = read_history(connection)
                if history.empty:
                    st.info("История пуста. Добавьте первое занятие.")
                elif page == "История занятий":
                    show_history(filter_history(history))
                else:
                    show_analytics(summarize_history(filter_history(history)))
    except (OSError, sqlite3.Error, DatabaseError, ValueError) as error:
        st.error(f"Не удалось открыть раздел. {error}")


if __name__ == "__main__":
    main()
