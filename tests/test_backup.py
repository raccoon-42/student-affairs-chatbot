"""deploy/backup.py: the nightly copy restores every row, and old copies go."""
import datetime
import gzip
import importlib.util
import sqlite3
from pathlib import Path

import pytest

from app import storage
from config import settings

spec = importlib.util.spec_from_file_location(
    "backup", Path(__file__).resolve().parents[1] / "deploy" / "backup.py")
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)

TODAY = datetime.date(2026, 12, 7)


def restored(path, tmp_path):
    db = tmp_path / "restored.db"
    db.write_bytes(gzip.decompress(path.read_bytes()))
    return sqlite3.connect(db)


def test_a_backup_restores_every_row(tmp_path):
    storage.upsert_user({"email": "ali@std.iyte.edu.tr", "name": "Ali", "picture": "", "member": True})
    for n in range(3):
        storage.record_exchange(f"c{n}", "ali@std.iyte.edu.tr", "harç ne kadar", f"cevap {n} [1]")
    storage.record_usage("ali@std.iyte.edu.tr", "haiku", "chat", 1500, 260, 0.0004)

    target = backup.backup(Path(settings.DB_PATH), tmp_path / "backups", today=TODAY)

    assert target.name == "app-2026-12-07.db.gz"
    copy = restored(target, tmp_path)
    assert copy.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    for table in ("users", "conversations", "messages", "usage_log"):
        query = f"SELECT * FROM {table} ORDER BY rowid"
        with storage._connect() as live:
            assert copy.execute(query).fetchall() == [tuple(row) for row in live.execute(query)]


def test_copies_older_than_the_kept_days_go(tmp_path):
    with storage._connect():
        pass  # an empty database
    dest = tmp_path / "backups"
    dest.mkdir()
    for days in range(1, 21):
        (dest / f"app-{TODAY - datetime.timedelta(days=days)}.db.gz").write_bytes(b"")
    (dest / "notes.txt").write_text("not a backup")

    backup.backup(Path(settings.DB_PATH), dest, keep_days=14, today=TODAY)

    kept = sorted(path.name for path in dest.glob("app-*.db.gz"))
    assert len(kept) == 14
    assert kept[0] == "app-2026-11-24.db.gz" and kept[-1] == "app-2026-12-07.db.gz"
    assert (dest / "notes.txt").exists()


def test_a_missing_database_fails_instead_of_backing_up_an_empty_one(tmp_path):
    with pytest.raises(FileNotFoundError):
        backup.backup(tmp_path / "gone.db", tmp_path / "backups", today=TODAY)
    assert not list((tmp_path / "backups").glob("*"))
