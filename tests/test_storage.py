"""Persistence tested against a throwaway SQLite file (conftest fixture)."""
from app import storage

USER = {"email": "ali@std.iyte.edu.tr", "name": "Ali", "picture": "", "member": True}


def test_education_type_survives_re_login():
    storage.upsert_user(USER)
    storage.set_education_type(USER["email"], "lisans")

    storage.upsert_user(USER)  # signing in again must not wipe the profile
    storage.create_auth_session("token2", USER["email"])
    assert storage.get_auth_user("token2")["education_type"] == "lisans"


def test_auth_session_roundtrip():
    storage.upsert_user(USER)
    storage.create_auth_session("token1", USER["email"])

    user = storage.get_auth_user("token1")
    assert user["email"] == USER["email"]
    assert user["member"] is True

    storage.drop_auth_session("token1")
    assert storage.get_auth_user("token1") is None


def test_a_copy_of_the_database_holds_no_working_session():
    storage.upsert_user(USER)
    storage.create_auth_session("secret-token", USER["email"])

    with storage._connect() as conn:
        [stored] = [row[0] for row in conn.execute("SELECT token_hash FROM auth_sessions")]
    assert stored != "secret-token"
    # the stored value itself, sent as the cookie, signs nobody in
    assert storage.get_auth_user(stored) is None
    assert storage.get_auth_user("secret-token")["email"] == USER["email"]


def test_cleartext_sessions_are_dropped_by_the_migration():
    import sqlite3

    from config import settings

    # a database from before hashing: the token itself is the key
    conn = sqlite3.connect(settings.DB_PATH)
    conn.executescript("""
        CREATE TABLE users (email TEXT PRIMARY KEY, name TEXT NOT NULL DEFAULT '',
            picture TEXT NOT NULL DEFAULT '', member INTEGER NOT NULL DEFAULT 0,
            education_type TEXT, created_at REAL NOT NULL);
        CREATE TABLE auth_sessions (token TEXT PRIMARY KEY,
            email TEXT NOT NULL REFERENCES users(email) ON DELETE CASCADE,
            created_at REAL NOT NULL);
        INSERT INTO users (email, created_at) VALUES ('ali@std.iyte.edu.tr', 0);
        INSERT INTO auth_sessions VALUES ('legacy-token', 'ali@std.iyte.edu.tr', 1e12);
    """)
    conn.commit()
    conn.close()

    # a token taken from an old copy of the file no longer signs in...
    assert storage.get_auth_user("legacy-token") is None
    # ...and new sessions work after the upgrade
    storage.create_auth_session("fresh-token", USER["email"])
    assert storage.get_auth_user("fresh-token")["email"] == USER["email"]


def _version(conn):
    return conn.execute("PRAGMA user_version").fetchone()[0]


def test_a_database_from_before_versioning_ends_up_like_a_new_one(tmp_path, monkeypatch):
    import sqlite3

    from config import settings

    old = sqlite3.connect(tmp_path / "old.db")  # before sources, usage, cost and kind
    old.executescript("""
        CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
            created_at REAL NOT NULL);
        CREATE TABLE usage_log (id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL,
            model TEXT NOT NULL, prompt_tokens INTEGER NOT NULL,
            completion_tokens INTEGER NOT NULL, created_at REAL NOT NULL);
    """)
    old.close()

    def shape(name):
        monkeypatch.setattr(settings, "DB_PATH", str(tmp_path / name))
        with storage._connect() as conn:
            tables = [row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
            return {table: storage._columns(conn, table) for table in tables}, _version(conn)

    assert shape("old.db") == shape("new.db")


def test_the_tables_are_checked_once_not_on_every_call(monkeypatch):
    # every call used to re-run the schema and four column checks
    calls = []
    migrate = storage._migrate
    monkeypatch.setattr(storage, "_migrate", lambda path: calls.append(path) or migrate(path))
    for _ in range(5):
        storage.get_auth_user("nobody")
    assert len(calls) == 1


def test_a_later_migration_runs_once_on_a_database_in_use(monkeypatch):
    import sqlite3

    from config import settings

    storage.upsert_user(USER)
    ran = []

    def nickname(conn):
        ran.append(True)
        conn.execute("ALTER TABLE users ADD COLUMN nickname TEXT")

    monkeypatch.setattr(storage, "MIGRATIONS", [*storage.MIGRATIONS, nickname])
    for _ in range(2):  # two restarts of the server
        monkeypatch.setattr(storage, "_migrated", set())
        storage.get_auth_user("nobody")
    conn = sqlite3.connect(settings.DB_PATH)
    assert ran == [True] and "nickname" in storage._columns(conn, "users")
    assert _version(conn) == len(storage.MIGRATIONS)
    assert storage.get_auth_user("nobody") is None  # the data came through


def test_a_failed_migration_leaves_no_half_change(monkeypatch):
    # Python's sqlite3 commits ALTER TABLE at once by default: a crash
    # before the version bump would have kept the column, and the next start
    # failed on "duplicate column name"
    import sqlite3

    import pytest

    from config import settings

    storage.upsert_user(USER)

    def half(conn):
        conn.execute("ALTER TABLE users ADD COLUMN nickname TEXT")
        raise RuntimeError("the disk filled up")

    monkeypatch.setattr(storage, "MIGRATIONS", [*storage.MIGRATIONS, half])
    monkeypatch.setattr(storage, "_migrated", set())
    with pytest.raises(RuntimeError):
        storage.get_auth_user("nobody")
    conn = sqlite3.connect(settings.DB_PATH)
    assert "nickname" not in storage._columns(conn, "users")
    assert _version(conn) == len(storage.MIGRATIONS) - 1  # all but the failed one


def test_every_connection_is_closed_when_its_call_ends(monkeypatch):
    # they were left to the garbage collector: 50 simulated students ran
    # the server out of file handles ("Too many open files")
    import sqlite3

    import pytest

    opened = []
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: opened.append(connect(*a, **k)) or opened[-1])
    storage.upsert_user(USER)
    storage.create_auth_session("token1", USER["email"])
    assert storage.get_auth_user("token1")["email"] == USER["email"]
    with pytest.raises(sqlite3.IntegrityError):  # an error closes it too
        storage.create_auth_session("token2", "nobody@example.com")
    assert len(opened) >= 5  # the migration's own, and one per call
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")


def test_exchanges_accumulate_with_placeholder_title():
    storage.upsert_user(USER)
    storage.record_exchange("conv1", USER["email"], "ilk soru", "ilk cevap")
    storage.record_exchange("conv1", USER["email"], "ikinci soru", "ikinci cevap")

    [conversation] = storage.list_conversations(USER["email"])
    # never the question text — empty until the model writes the title,
    # and flagged pending so clients show their localized placeholder
    assert conversation["title"] == ""
    assert conversation["pending"] is True

    storage.set_conversation_title("conv1", "Ders Kaydı")
    [conversation] = storage.list_conversations(USER["email"])
    assert conversation["title"] == "Ders Kaydı"
    assert conversation["pending"] is False
    messages = storage.conversation_messages("conv1")
    assert [(m["role"], m["content"]) for m in messages] == [
        ("user", "ilk soru"), ("assistant", "ilk cevap"),
        ("user", "ikinci soru"), ("assistant", "ikinci cevap"),
    ]
    assert all(m["created_at"] for m in messages)


def test_sources_roundtrip():
    storage.upsert_user(USER)
    sources = [{"type": "SSS", "label": "Kaç AKTS ile mezun olabilirim?", "url": "https://x"}]
    storage.record_exchange("conv-s", USER["email"], "soru", "cevap", sources=sources)

    messages = storage.conversation_messages("conv-s")
    assert messages[0]["sources"] is None       # user message carries none
    assert messages[1]["sources"] == sources    # assistant message does


def test_ownership_and_delete():
    storage.upsert_user(USER)
    storage.record_exchange("conv1", USER["email"], "soru", "cevap")

    assert storage.conversation_owner("conv1") == USER["email"]
    assert storage.conversation_owner("unknown") is None

    storage.delete_conversation("conv1", "someone@else.com")  # not the owner: no-op
    assert storage.conversation_owner("conv1") == USER["email"]

    storage.delete_conversation("conv1", USER["email"])
    assert storage.conversation_owner("conv1") is None
    assert storage.conversation_messages("conv1") == []  # cascade removed them


def test_rows_past_their_retention_are_purged(monkeypatch):
    # the periods the privacy notice states: usage 12 months, ratings 24
    import time
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now - 400 * 86400)
    storage.record_usage("1.2.3.4", "m", "chat", 1, 1)
    storage.record_feedback("old", "c", "1.2.3.4", 1, "q", "a")
    monkeypatch.setattr(time, "time", lambda: now - 800 * 86400)
    storage.record_feedback("older", "c", "1.2.3.4", 1, "q", "a")
    monkeypatch.setattr(time, "time", lambda: now)
    storage.record_usage("1.2.3.4", "m", "chat", 1, 1)

    assert storage.purge_expired() == {"usage": 1, "feedback": 1}
    assert storage.usage_by_key(days=36500)[0]["calls"] == 1
    assert [row["query"] for row in storage.list_feedback(days=36500)] == ["q"]


def test_a_question_reads_its_user_s_rows_not_every_row(monkeypatch):
    # with no index on either, the quota check before every question read
    # every stored message: 87 ms at 64,000 messages, growing all term
    # (8-hour soak test, docs/adr/0032)
    import sqlite3

    from config import settings

    storage.upsert_user(USER)
    storage.record_exchange("c1", USER["email"], "harç ne kadar", "cevap [1]")
    ran = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(ran.append)
        return conn
    monkeypatch.setattr(sqlite3, "connect", traced)
    storage.stored_message_bytes(USER["email"])
    storage.list_conversations(USER["email"])
    storage.conversation_messages("c1")
    storage.conversation_owner("c1")

    reads = [sql for sql in ran if sql.lstrip().upper().startswith("SELECT")
             and ("messages" in sql or "conversations" in sql)]
    check = connect(settings.DB_PATH)
    assert len(reads) == 4
    for sql in reads:
        plan = " | ".join(row[3] for row in check.execute("EXPLAIN QUERY PLAN " + sql))
        assert "SCAN" not in plan and "TEMP B-TREE" not in plan, (sql, plan)
