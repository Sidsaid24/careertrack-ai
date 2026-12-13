# Changelog

## v1.0.0

- Prepared English and Russian READMEs with architecture diagrams, setup instructions, and a walkthrough of the offline demo.
- Added GitHub Actions checks for dependency compatibility and the full test suite on Python 3.12.
- Updated the web and console version labels.

## v0.9

- Added weekly and monthly comparisons, difficulty and self-assessment analytics, and a Markdown summary.
- Added SQLite backup downloads and validated restore with a pre-restore snapshot.
- Added an isolated demo with synthetic sessions, goals, and offline recommendations.

## v0.8

- Added structured AI analyses, lesson plans, and topic priorities with Pydantic validation.
- Added a two-request limit shared by correction and fallback.
- Stored validated JSON recommendations while preserving older text records.

## v0.7

- Added editing and deletion for study sessions and optional category, difficulty, self-assessment, and notes fields.
- Added learning goals, streaks, recommendation history, and versioned SQLite migrations.

## v0.6

- Added optional OpenRouter recommendations, free-model fallback, and handling for rate limits and provider failures.

## v0.5

- Added a Streamlit dashboard, interactive Plotly charts, browser CSV downloads, and AppTest coverage.

## v0.4

- Added Pandas analytics and CSV reports for session history, topics, days, and weeks.

## v0.3

- Moved storage to SQLite, added transactional JSON migration, and introduced automated tests.

## v0.2

- Added JSON persistence to retain study sessions between launches.

## v0.1

- Added the console journal with in-memory sessions, input validation, and study summaries.
