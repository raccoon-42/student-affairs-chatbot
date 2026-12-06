#!/usr/bin/env python3
"""The chatbot's database, copied every night and kept KEEP_DAYS days.

    HC_PING_URL=https://hc-ping.com/<uuid> python3 /srv/iytebot/backup.py

From the server's crontab (deploy/README.md). SQLite's own backup, safe
while the app writes; checked, then gzipped as app-YYYY-MM-DD.db.gz. Older
copies are deleted, so what a student deleted, or a usage row past its
retention, leaves the backups too. Pings HC_PING_URL (healthchecks.io)
when it worked and URL/fail when not: a missed night sends an email.
Standard library only: runs on the server itself, not in a container.
"""
import argparse
import datetime
import gzip
import os
import shutil
import sqlite3
import sys
import tempfile
import urllib.request
from pathlib import Path

KEEP_DAYS = 14


def backup(db: Path, dest: Path, keep_days: int = KEEP_DAYS, today: datetime.date = None) -> Path:
    """Today's copy of db in dest, the ones past keep_days gone."""
    if not db.is_file():
        # connecting would make an empty database and back that up
        raise FileNotFoundError(f"no database at {db}")
    today = today or datetime.date.today()
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = dest / f"app-{today.isoformat()}.db.gz"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        copy = Path(tmp) / "app.db"
        source, copied = sqlite3.connect(db), sqlite3.connect(copy)
        try:
            source.backup(copied)
            check = copied.execute("PRAGMA integrity_check").fetchone()[0]
        finally:
            source.close()
            copied.close()
        if check != "ok":
            raise RuntimeError(f"the copy failed its integrity check: {check}")
        packed = Path(tmp) / target.name
        with open(copy, "rb") as raw, gzip.open(packed, "wb") as out:
            shutil.copyfileobj(raw, out)
        os.replace(packed, target)  # appears whole or not at all
    prune(dest, keep_days, today)
    return target


def prune(dest: Path, keep_days: int, today: datetime.date):
    """Delete the copies older than keep_days: today and the days before it
    make keep_days copies."""
    cutoff = today - datetime.timedelta(days=keep_days)
    for old in dest.glob("app-*.db.gz"):
        try:
            day = datetime.date.fromisoformat(old.name[len("app-"):-len(".db.gz")])
        except ValueError:
            continue
        if day <= cutoff:
            old.unlink()


def ping(url, ok):
    if url:
        urllib.request.urlopen(url if ok else url.rstrip("/") + "/fail", timeout=10).close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=Path("/srv/iytebot/data/app.db"))
    parser.add_argument("--dest", type=Path, default=Path("/srv/iytebot/backups"))
    parser.add_argument("--keep-days", type=int, default=KEEP_DAYS)
    args = parser.parse_args()
    os.umask(0o077)  # students' conversations: readable by this user only
    url = os.getenv("HC_PING_URL")
    try:
        target = backup(args.db, args.dest, args.keep_days)
    except Exception as error:
        print(f"backup failed: {error}", file=sys.stderr)
        ping(url, ok=False)
        sys.exit(1)
    print(f"backed up to {target} ({target.stat().st_size / 1e6:.1f} MB)")
    ping(url, ok=True)


if __name__ == "__main__":
    main()
