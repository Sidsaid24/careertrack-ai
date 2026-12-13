# CareerTrack AI

[Русская версия](README_RU.md) · [Changelog](CHANGELOG.md) · [MIT License](LICENSE)

CareerTrack AI is a local learning journal that turns study sessions into progress reports. It is a portfolio project for practicing Python, SQL, data analysis, and automated testing. The web and console interfaces are in Russian.

## Features

- Log, filter, edit, and delete study sessions in the web interface. Add categories, difficulty, self-assessments, and notes.
- Track weekly and monthly goals, learning streaks, and time by topic, category, day, and week.
- Compare the current week or month through today with the previous full calendar period. If the previous period has zero minutes, the percentage change is shown as a dash.
- Download CSV reports or a Markdown summary, and create downloadable SQLite backups. Restoration checks the schema and integrity and saves a backup of the current data before applying the upload.
- Optionally request a learning analysis, a timed study plan, or priority topics from OpenRouter. Validated recommendations are available in the local history.
- Explore the same dashboard with a separate, synthetic dataset and offline recommendation examples.

## Stack and architecture

Python 3.12 · Streamlit · SQLite via `sqlite3` · Pandas · Plotly · Pydantic v2 · Requests · pytest and Streamlit AppTest.

```mermaid
flowchart LR
    Web["Streamlit · app.py"] --> DB["SQLite access · database.py"]
    CLI["Console · main.py"] --> DB
    Web --> Analytics["Pandas reports · analytics.py"]
    CLI --> Analytics
    Analytics -->|queries via an open connection| SQLite[("Local SQLite")]
    DB --> SQLite
    DB --> Legacy["Legacy JSON import · storage.py"]
    Web --> Demo["Demo seed · demo.py"]
    Demo --> DB
    Web --> Backups["Backup and restore · backups.py"]
    Backups --> SQLite
    Analytics --> Files["CSV and Markdown"]
    Web --> AI["Optional assistant · ai_assistant.py"]
    Analytics -->|aggregates| AI
    AI --> Router["OpenRouter"]
    AI --> Validation["Pydantic schemas · ai_models.py"]
    AI -->|validated result| Web
```

| Path | Responsibility |
| --- | --- |
| `app.py`, `main.py` | Web and console entry points |
| `study.py`, `database.py`, `storage.py` | Domain types, SQLite access and migrations, legacy JSON import |
| `analytics.py` | Aggregations, goal and period comparisons, and report generation |
| `ai_assistant.py`, `ai_models.py` | OpenRouter integration and strict validation of model output |
| `backups.py`, `demo.py` | SQLite backup and restore, and synthetic demo data |
| `tests/`, `.github/workflows/ci.yml` | Automated tests and GitHub Actions workflow |

Personal mode uses `data/careertrack.db`. The console supports adding sessions, viewing history and analytics, and exporting CSV. Local data, demo databases, backups, and generated reports under `data/` are ignored by Git.

## Quick start

From the repository root in PowerShell, with Python 3.12 installed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. On macOS or Linux, create the environment with `python3.12 -m venv .venv` and use `./.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. To open the console version, run `.\.venv\Scripts\python.exe main.py`.

### Demo without an API key

```powershell
$env:CAREERTRACK_DEMO = '1'
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use `CAREERTRACK_DEMO=1 ./.venv/bin/python -m streamlit run app.py`. Demo mode creates `data/demo/careertrack.db` with 24 synthetic sessions, goals, and examples of all three recommendation types. Browse them under **ИИ-ассистент** or **История рекомендаций**. To return to personal mode, stop Streamlit, run `Remove-Item Env:CAREERTRACK_DEMO` in PowerShell (or `unset CAREERTRACK_DEMO` in a POSIX shell), and restart.

## OpenRouter setup

In the PowerShell session that will launch Streamlit:

```powershell
$env:OPENROUTER_API_KEY = [System.Net.NetworkCredential]::new(
    '', (Read-Host 'OpenRouter API key' -AsSecureString)
).Password
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The key is optional and is read from the environment. The default models are `google/gemma-4-31b-it:free` and `nvidia/nemotron-3.5-lightning:free` as fallback. `OPENROUTER_MODEL` may select a compatible `:free` model. Requests specify a zero price ceiling. Model availability and quotas can vary; the app does not switch to paid models.

A click can trigger at most two generation requests. The second can correct invalid output or try the fallback for an eligible provider error or a truncated response. The app respects short `Retry-After` intervals, reports longer waits, and stops when the account’s daily quota is exhausted. An error leaves the previous successful result available. Pydantic checks the schema and the total minutes of a plan; content quality is still a matter of judgment.

The assistant sends aggregate learning statistics, category and topic names, and the selected goal and request parameters. Notes, individual sessions, and the database file stay local. Keep private details out of topic names and the custom goal.

## Backups and reports

Create or restore a backup from **Настройки**. Restore accepts compatible SQLite schema version 2 and requires explicit confirmation. The previous database snapshot is saved under `data/backups/`. Backups contain personal data and should be kept private. The demo keeps backup and restore controls disabled.

**Отчёты** offers CSV downloads with a UTF-8 BOM and a Markdown summary. The CSV archive button also writes the four CSV reports to `data/reports/`.

## Tests and CI

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -v tests
```

Tests use temporary databases and mocked OpenRouter calls. GitHub Actions runs the same dependency and test checks on Python 3.12 when a push or pull request triggers CI.

## Screenshots

The screenshots show the running app with its built-in demo dataset.

### Dashboard

Study totals, goal progress, period comparisons, and learning activity at a glance.

![Dashboard with study progress and charts](docs/screenshots/dashboard.png)

### Analytics

Daily learning time and the distribution of study minutes across topics.

![Daily learning activity and study time by topic](docs/screenshots/analytics.png)

### Study history

Example sessions with filters for topic, category, and date range.

![Study history with example sessions](docs/screenshots/history.png)

### Learning goals

Weekly and monthly targets, actual time, and remaining minutes.

![Weekly and monthly learning goals](docs/screenshots/goals.png)

### AI assistant

A validated 30-minute SQL lesson plan from the offline demo examples.

![AI assistant with a validated demo study plan](docs/screenshots/ai-assistant.png)
