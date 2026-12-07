"""SQLite persistence: one module owns the schema and every query.

Users, auth sessions, and the conversations of signed-in users live
here, so login and chat history survive restarts. Anonymous chats are
never written — they exist only in the browser and in the in-memory
conversation cache — except an answer someone rates, which is kept with
its question (feedback).

sqlite3 from the stdlib, one short-lived connection per operation:
no pooling, no ORM, no extra dependency. Fine at this scale.
"""
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from config import settings

# The tables as of migration 1. Never edited: a change to the tables is a
# new MIGRATIONS entry, which every database, new or old, runs.
SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    email TEXT PRIMARY KEY,
    name TEXT NOT NULL DEFAULT '',
    picture TEXT NOT NULL DEFAULT '',
    member INTEGER NOT NULL DEFAULT 0,
    education_type TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS auth_sessions (
    token_hash TEXT PRIMARY KEY,
    email TEXT NOT NULL REFERENCES users(email) ON DELETE CASCADE,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    user_email TEXT NOT NULL REFERENCES users(email) ON DELETE CASCADE,
    title TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL,
    sources TEXT,
    "usage" TEXT
);
CREATE TABLE IF NOT EXISTS usage_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL,
    model TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'chat',
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost REAL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS usage_log_key_time ON usage_log (key, created_at);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id TEXT NOT NULL UNIQUE,
    conversation_id TEXT NOT NULL,
    key TEXT NOT NULL,
    rating INTEGER NOT NULL,
    query TEXT NOT NULL,
    response TEXT NOT NULL,
    context TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS feedback_time ON feedback (created_at);
"""


def _columns(conn, table):
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _tables_before_versioning(conn):
    """Migration 1: the tables, and the columns added before migrations
    were numbered. A database from then has user_version 0 and any mix of
    those columns, so each is checked instead of assumed."""
    for statement in SCHEMA.split(";"):  # one by one: executescript would commit
        if statement.strip():
            conn.execute(statement)
    # sources arrived after the first deployments; usage so conversation
    # totals survive reloads
    if "sources" not in _columns(conn, "messages"):
        conn.execute("ALTER TABLE messages ADD COLUMN sources TEXT")
    if "usage" not in _columns(conn, "messages"):
        conn.execute('ALTER TABLE messages ADD COLUMN "usage" TEXT')
    # cost and kind arrived after usage_log
    if "cost" not in _columns(conn, "usage_log"):
        conn.execute("ALTER TABLE usage_log ADD COLUMN cost REAL")
    if "kind" not in _columns(conn, "usage_log"):
        conn.execute("ALTER TABLE usage_log ADD COLUMN kind TEXT NOT NULL DEFAULT 'chat'")
    # sessions were stored as cleartext tokens. Those rows are dropped, not
    # hashed in place, so a token read from an older copy of the file signs
    # nobody in; their users sign in once more.
    if "token" in _columns(conn, "auth_sessions"):
        conn.execute("DELETE FROM auth_sessions")
        conn.execute("ALTER TABLE auth_sessions RENAME COLUMN token TO token_hash")


def _index_by_owner_and_conversation(conn):
    """Migration 2: conversations by owner, messages by conversation.
    Without them the quota check before every question read every stored
    message: 87 ms at 64,000 messages, and growing all term (8-hour soak
    test, docs/adr/0032)."""
    conn.execute("CREATE INDEX IF NOT EXISTS conversations_user ON conversations (user_email, updated_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS messages_conversation ON messages (conversation_id)")


# Each runs once per database, in order; PRAGMA user_version counts those
# that have. A change goes in a new entry at the end: never edit one that
# has run, the databases past it would miss the edit.
MIGRATIONS = [_tables_before_versioning, _index_by_owner_and_conversation]


@contextmanager
def _transaction(conn):
    # IMMEDIATE: the write lock before the version is read, so two
    # processes never run the same migration
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def _migrate(path):
    """Run the migrations the database hasn't had. Each commits with its
    version bump, so a failed one leaves no half change and runs again next
    time."""
    conn = sqlite3.connect(path, isolation_level=None)  # transactions by hand
    try:
        while True:
            with _transaction(conn):
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version >= len(MIGRATIONS):
                    return
                MIGRATIONS[version](conn)
                conn.execute(f"PRAGMA user_version = {version + 1}")
    finally:
        conn.close()


_migrated = set()  # databases this process has brought up to date
_migrate_lock = threading.Lock()


@contextmanager
def _connect():
    """A connection for one operation: committed (rolled back on an error)
    and closed when the block ends. Left to the garbage collector, under
    load they ran the server out of file handles ("Too many open files")."""
    path = settings.DB_PATH
    with _migrate_lock:
        # once per process and database, and again when the file is gone
        # (a test or the load test starting over): connecting makes it empty
        if path not in _migrated or not os.path.exists(path):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            _migrate(path)
            _migrated.add(path)
    conn = sqlite3.connect(path)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            yield conn
    finally:
        conn.close()


def _hash_token(token: str) -> str:
    """Only a hash of the cookie value is stored, so a copy of the database
    holds no working session. The token is random (uuid4), so a plain
    SHA-256 needs no salt."""
    return hashlib.sha256(token.encode()).hexdigest()


def _user_dict(row) -> dict:
    return {
        "email": row["email"],
        "name": row["name"],
        "picture": row["picture"],
        "member": bool(row["member"]),
        "education_type": row["education_type"],
    }


# ---------- users & auth sessions ----------

def upsert_user(user: dict):
    """Insert or refresh identity fields; education_type is never
    overwritten here — the profile prompt owns it."""
    with _connect() as conn:
        conn.execute(
            """INSERT INTO users (email, name, picture, member, created_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(email) DO UPDATE SET
                 name = excluded.name, picture = excluded.picture,
                 member = excluded.member""",
            (user["email"], user["name"], user["picture"], int(user["member"]), time.time()),
        )


def set_education_type(email: str, education_type: str):
    with _connect() as conn:
        conn.execute("UPDATE users SET education_type = ? WHERE email = ?",
                     (education_type, email))


def create_auth_session(token: str, email: str):
    now = time.time()
    with _connect() as conn:
        # opportunistic cleanup: every login clears out expired tokens so
        # the table can't grow without bound
        conn.execute("DELETE FROM auth_sessions WHERE created_at < ?",
                     (now - settings.AUTH_SESSION_TTL_DAYS * 86400,))
        conn.execute("INSERT INTO auth_sessions (token_hash, email, created_at) VALUES (?, ?, ?)",
                     (_hash_token(token), email, now))


def get_auth_user(token) -> dict | None:
    if not token:
        return None
    cutoff = time.time() - settings.AUTH_SESSION_TTL_DAYS * 86400
    with _connect() as conn:
        row = conn.execute(
            """SELECT u.* FROM auth_sessions s JOIN users u ON u.email = s.email
               WHERE s.token_hash = ? AND s.created_at >= ?""",
            (_hash_token(token), cutoff)).fetchone()
    return _user_dict(row) if row else None


def drop_auth_session(token):
    if not token:
        return
    with _connect() as conn:
        conn.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (_hash_token(token),))


# ---------- conversations & messages ----------

# untitled conversations store an empty title; clients render their own
# localized placeholder. The old fixed Turkish placeholder still marks
# rows persisted before this scheme — both count as "pending a title".
LEGACY_PLACEHOLDER_TITLE = "Yeni konuşma"


def _title_pending(title: str) -> bool:
    return title in ("", LEGACY_PLACEHOLDER_TITLE)


def record_exchange(conversation_id: str, email: str, query: str, answer: str, sources=None,
                    usage=None, continuing=False):
    """One completed turn: creates the conversation row on first use and
    appends both messages. `sources` documents what the answer was
    grounded on, `usage` what it cost. The title stays empty — the
    question must never serve as one; set_conversation_title fills it
    with the model-written title shortly after.

    `continuing` says the conversation existed when the turn began: then
    a missing row means it was deleted while the answer streamed, and
    the turn is dropped instead of bringing the conversation back."""
    now = time.time()
    title = ""
    with _connect() as conn:
        if continuing:
            updated = conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ? AND user_email = ?",
                (now, conversation_id, email))
            if updated.rowcount == 0:
                return
        else:
            conn.execute(
                """INSERT INTO conversations (id, user_email, title, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at""",
                (conversation_id, email, title, now, now),
            )
        conn.executemany(
            """INSERT INTO messages (conversation_id, role, content, created_at, sources, "usage")
               VALUES (?, ?, ?, ?, ?, ?)""",
            [(conversation_id, "user", query, now, None, None),
             (conversation_id, "assistant", answer, now,
              json.dumps(sources, ensure_ascii=False) if sources else None,
              json.dumps(usage) if usage else None)],
        )


def stored_message_bytes(email: str) -> int:
    """UTF-8 size of every message the account has stored."""
    with _connect() as conn:
        row = conn.execute(
            """SELECT COALESCE(SUM(LENGTH(CAST(m.content AS BLOB))), 0) FROM messages m
               JOIN conversations c ON c.id = m.conversation_id
               WHERE c.user_email = ?""", (email,)).fetchone()
    return row[0]


def import_conversation(conversation_id: str, email: str, messages: list, title: str = None):
    """Adopt an anonymous conversation into an account: the browser sends
    the transcript it kept locally (plus the model-written title it
    already has), we persist it as if it had always been the user's.
    Caller must have checked ownership."""
    now = time.time()
    title = title or ""
    with _connect() as conn:
        conn.execute(
            """INSERT INTO conversations (id, user_email, title, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?)""",
            (conversation_id, email, title, now, now),
        )
        conn.executemany(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            [(conversation_id, m["role"], m["content"], now) for m in messages],
        )


# ---------- token usage ----------

def record_usage(key: str, model: str, kind: str, prompt_tokens: int, completion_tokens: int,
                 cost: float = None):
    """One LLM call. `key` is the rate-limit identity: the email of a
    signed-in user, otherwise the client IP — anonymous traffic counts
    too, unlike conversation persistence. `kind` says which pipeline step
    paid (chat/gate/rewrite/image/title); `cost` is the charged USD
    amount OpenRouter reported, when it did."""
    with _connect() as conn:
        conn.execute(
            """INSERT INTO usage_log (key, model, kind, prompt_tokens, completion_tokens,
                                      cost, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (key, model, kind, prompt_tokens, completion_tokens, cost, time.time()),
        )


def usage_by_kind(key: str, days: float = 30, kind: str = None) -> list:
    """One person's spend broken down by pipeline step and model — feeds
    the settings Usage tab and the admin page's expanded rows (the UIs
    show the model only when a step ran on more than one)."""
    since = time.time() - days * 86400
    where = "key = ? AND created_at >= ?" + (" AND kind = ?" if kind else "")
    params = (key, since, kind) if kind else (key, since)
    with _connect() as conn:
        rows = conn.execute(
            f"""SELECT kind, model, COUNT(*) AS calls,
                       SUM(prompt_tokens) AS prompt_tokens,
                       SUM(completion_tokens) AS completion_tokens,
                       SUM(cost) AS cost
                FROM usage_log WHERE {where}
                GROUP BY kind, model
                ORDER BY SUM(cost) DESC""",
            params).fetchall()
    return [dict(row) for row in rows]


def usage_by_key(days: float = 7, kind: str = None) -> list:
    """Per-person totals over the window, biggest spender first — the
    outlier view. `messages` counts main answers, `calls` every LLM call
    (gate, rewrite, title, … included); `kind` narrows to one call type."""
    since = time.time() - days * 86400
    where = "created_at >= ?" + (" AND kind = ?" if kind else "")
    params = (since, kind) if kind else (since,)
    with _connect() as conn:
        rows = conn.execute(
            f"""SELECT key,
                       SUM(kind = 'chat') AS messages,
                       COUNT(*) AS calls,
                       SUM(prompt_tokens) AS prompt_tokens,
                       SUM(completion_tokens) AS completion_tokens,
                       SUM(cost) AS cost,
                       MAX(created_at) AS last_seen
                FROM usage_log WHERE {where}
                GROUP BY key
                ORDER BY SUM(cost) DESC""",
            params).fetchall()
    return [dict(row) for row in rows]


def set_conversation_title(conversation_id: str, title: str):
    """Swap the first-question placeholder for the LLM-written title.
    A no-op for anonymous conversations (no row to update)."""
    with _connect() as conn:
        conn.execute("UPDATE conversations SET title = ? WHERE id = ?",
                     (title, conversation_id))


def conversation_title(conversation_id: str) -> str | None:
    """The stored title; None while it is pending, and for anonymous
    conversations (no row)."""
    with _connect() as conn:
        row = conn.execute("SELECT title FROM conversations WHERE id = ?",
                           (conversation_id,)).fetchone()
    return row["title"] if row and not _title_pending(row["title"]) else None


def conversation_owner(conversation_id: str) -> str | None:
    with _connect() as conn:
        row = conn.execute("SELECT user_email FROM conversations WHERE id = ?",
                           (conversation_id,)).fetchone()
    return row["user_email"] if row else None


def list_conversations(email: str) -> list:
    """`pending` marks rows still waiting for their model-written title —
    the client shows its own localized placeholder and keeps retrying."""
    with _connect() as conn:
        rows = conn.execute(
            """SELECT id, title, updated_at FROM conversations
               WHERE user_email = ? ORDER BY updated_at DESC""", (email,)).fetchall()
    return [{"id": r["id"], "title": r["title"], "updated": r["updated_at"],
             "pending": _title_pending(r["title"])} for r in rows]


def conversation_messages(conversation_id: str) -> list:
    with _connect() as conn:
        rows = conn.execute(
            """SELECT role, content, created_at, sources, "usage" FROM messages
               WHERE conversation_id = ? ORDER BY id""", (conversation_id,)).fetchall()
    return [
        {"role": r["role"], "content": r["content"], "created_at": r["created_at"],
         "sources": json.loads(r["sources"]) if r["sources"] else None,
         "usage": json.loads(r["usage"]) if r["usage"] else None}
        for r in rows
    ]


def delete_conversation(conversation_id: str, email: str):
    with _connect() as conn:
        deleted = conn.execute("DELETE FROM conversations WHERE id = ? AND user_email = ?",
                               (conversation_id, email))
        if deleted.rowcount:  # a deleted chat takes its ratings with it
            conn.execute("DELETE FROM feedback WHERE conversation_id = ?", (conversation_id,))


# ---------- retention ----------

def purge_expired() -> dict:
    """Delete what is past the periods the privacy notice states: usage rows
    (with their emails and IPs) and ratings. Conversations stay until their
    owner deletes them."""
    now = time.time()
    with _connect() as conn:
        usage = conn.execute("DELETE FROM usage_log WHERE created_at < ?",
                             (now - settings.USAGE_RETENTION_DAYS * 86400,)).rowcount
        feedback = conn.execute("DELETE FROM feedback WHERE created_at < ?",
                                (now - settings.FEEDBACK_RETENTION_DAYS * 86400,)).rowcount
    return {"usage": usage, "feedback": feedback}


# ---------- feedback ----------

def pseudonym(key: str) -> str:
    """Who rated or asked, on the admin page: the same person always gets
    the same name, which says nothing of their email or IP without the key."""
    secret = (settings.PSEUDONYM_KEY.encode() if settings.PSEUDONYM_KEY
              else _key_file(str(Path(settings.DB_PATH).parent / "pseudonym.key")))
    return hmac.new(secret, key.encode(), hashlib.sha256).hexdigest()[:10]


@lru_cache
def _key_file(path: str) -> bytes:
    """With no PSEUDONYM_KEY (dev): a key made once and kept beside the
    database, so a restart doesn't give everyone a new name."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return Path(path).read_bytes()
    with os.fdopen(fd, "w") as f:
        f.write(secrets.token_hex(32))
    return Path(path).read_bytes()


def record_feedback(turn_id: str, conversation_id: str, key: str, rating: int, query: str,
                    response: str, context: dict = None) -> bool:
    """One rating per answer (1 like, -1 dislike), for good: False when the
    answer was rated already. `context` is what the answer was made from
    (Conversation.turns), kept for dislikes only. `key` is the email or
    IP, as in usage_log; only its pseudonym is stored."""
    with _connect() as conn:
        inserted = conn.execute(
            """INSERT INTO feedback (turn_id, conversation_id, key, rating, query, response,
                                     context, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(turn_id) DO NOTHING""",
            (turn_id, conversation_id, pseudonym(key), rating, query, response,
             json.dumps(context, ensure_ascii=False) if context else None, time.time()),
        )
    return inserted.rowcount == 1


def list_feedback(days: float = 30, rating: int = None, refused: bool = False) -> list:
    """Newest first, without the context: the admin page opens one at a time.
    `refused`: only the disliked refusals (a dislike's context says so)."""
    since = time.time() - days * 86400
    where = "created_at >= ?" + (" AND rating = ?" if rating else "")
    params = (since, rating) if rating else (since,)
    is_refusal = "json_extract(context, '$.refused') IS NOT NULL"
    if refused:
        where += f" AND {is_refusal}"
    with _connect() as conn:
        rows = conn.execute(
            f"""SELECT id, key, rating, query, response, context IS NOT NULL AS has_context,
                       {is_refusal} AS refused, created_at
                FROM feedback WHERE {where} ORDER BY created_at DESC""", params).fetchall()
    return [dict(row) | {"has_context": bool(row["has_context"]), "refused": bool(row["refused"])}
            for row in rows]


def feedback_detail(feedback_id: int) -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM feedback WHERE id = ?", (feedback_id,)).fetchone()
    if not row:
        return None
    return dict(row) | {"context": json.loads(row["context"]) if row["context"] else None}


def recent_questions(days: float = 7, limit: int = 500) -> list:
    """Signed-in users' questions, newest first, by pseudonym (anonymous
    ones are never stored, unless rated)."""
    since = time.time() - days * 86400
    with _connect() as conn:
        rows = conn.execute(
            """SELECT m.content AS query, c.user_email AS email, m.created_at
               FROM messages m JOIN conversations c ON c.id = m.conversation_id
               WHERE m.role = 'user' AND m.created_at >= ?
               ORDER BY m.created_at DESC LIMIT ?""", (since, limit)).fetchall()
    return [{"query": row["query"], "who": pseudonym(row["email"]),
             "created_at": row["created_at"]} for row in rows]
