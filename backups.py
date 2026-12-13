import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory, mkstemp
from time import monotonic

from database import JSON_MIGRATION, SCHEMA_VERSION, initialize_database


class BackupError(ValueError):
    """Безопасное сообщение об ошибке резервного копирования."""


def copy_database(source: sqlite3.Connection, target: sqlite3.Connection) -> None:
    deadline = monotonic() + 5

    def check_busy(status: int, remaining: int, total: int) -> None:
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            if monotonic() >= deadline:
                raise BackupError("База занята. Повторите операцию позже.")

    source.backup(target, progress=check_busy)


def create_backup(
    source: sqlite3.Connection, directory: Path, prefix: str = "careertrack-",
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    fd, name = mkstemp(dir=directory, prefix=prefix, suffix=".sqlite3")
    os.close(fd)
    path = Path(name)
    try:
        with closing(sqlite3.connect(path)) as target:
            copy_database(source, target)
    except (OSError, sqlite3.Error, BackupError):
        path.unlink(missing_ok=True)
        raise
    return path


def schema_definition(connection: sqlite3.Connection) -> list[tuple]:
    rows = connection.execute("""
        SELECT type, name, tbl_name, sql FROM sqlite_schema
        WHERE name NOT GLOB 'sqlite_*'
        ORDER BY type, name
    """)
    return [
        (kind, name, table, " ".join(sql.split()) if sql else None)
        for kind, name, table, sql in rows
    ]


def validate_backup(source: sqlite3.Connection) -> None:
    if source.execute("PRAGMA user_version").fetchone() != (SCHEMA_VERSION,):
        raise BackupError("Версия схемы копии несовместима с приложением.")
    with closing(sqlite3.connect(":memory:")) as expected:
        initialize_database(expected, json_path=None)
        if schema_definition(source) != schema_definition(expected):
            raise BackupError("Структура файла не соответствует CareerTrack AI.")
    if source.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise BackupError("Проверка целостности копии не пройдена.")
    if source.execute(
        "SELECT 1 FROM migrations WHERE name = 'demo_data'"
    ).fetchone():
        raise BackupError("Демонстрационная база не подходит для восстановления.")


def restore_backup(
    target: sqlite3.Connection, content: bytes, backup_dir: Path,
) -> Path:
    if not content.startswith(b"SQLite format 3\0"):
        raise BackupError("Загруженный файл не является копией SQLite.")
    if target.in_transaction:
        raise BackupError("Завершите текущую операцию перед восстановлением.")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "uploaded.sqlite3"
        path.write_bytes(content)
        try:
            with closing(sqlite3.connect(
                path.as_uri() + "?mode=rw", uri=True
            )) as source:
                source.execute("PRAGMA trusted_schema = OFF")
                validate_backup(source)
                # The restored snapshot replaces legacy data as well.
                with source:
                    source.execute(
                        "INSERT OR IGNORE INTO migrations (name) VALUES (?)",
                        (JSON_MIGRATION,),
                    )
                previous = create_backup(target, backup_dir, "before-restore-")
                copy_database(source, target)
        except sqlite3.Error:
            raise BackupError(
                "Не удалось прочитать или восстановить копию SQLite."
            ) from None
    return previous
