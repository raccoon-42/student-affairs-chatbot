"""Chat titling through the API with fakes on both seams.

The title must survive the conditions that used to strand conversations
on the "Yeni konuşma" placeholder: a server restart / cache eviction
between the answer and the title fetch, and a failed title call whose
retry only a later page session could issue.
"""
from fastapi.testclient import TestClient

from app import auth, storage
from app.api import api
from app.ratelimit import RateLimiter
from config import settings


class FakeLLM:
    def __init__(self, reply="cevap", title="Final Sınavı Tarihleri"):
        self.reply = reply
        self.title = title

    @staticmethod
    def _is_title_prompt(messages):
        return "dört kelimelik" in messages[-1]["content"]

    def chat(self, model, messages):
        return self.title if self._is_title_prompt(messages) else self.reply

    def chat_stream(self, model, messages):
        yield from self.reply.split(" ")


class CountingLLM(FakeLLM):
    def __init__(self, title="Final Sınavı Tarihleri"):
        super().__init__(title=title)
        self.title_calls = 0

    def chat(self, model, messages):
        self.title_calls += self._is_title_prompt(messages)
        return super().chat(model, messages)


class FakeRetriever:
    def retrieve_all(self, query, audience=None, also=()):
        return {}


class SavesNow:
    """api._SAVES running each save at once, so a test reads what it wrote."""

    def submit(self, fn, *args, **kwargs):
        fn(*args, **kwargs)


def make_client(monkeypatch, llm=None):
    monkeypatch.setattr(settings, "RATELIMIT_EXEMPT", {"testclient"})
    monkeypatch.setattr(api, "_SAVES", SavesNow())
    backend = (llm or FakeLLM(), FakeRetriever(), "test-model", "small-model")
    monkeypatch.setattr(api, "_backend", lambda name: backend)
    api._sessions.clear()
    user = {"email": "ali@gmail.com", "name": "Ali", "picture": "", "member": False}
    monkeypatch.setattr(auth, "verify_google_token", lambda credential: user)
    client = TestClient(api.app)
    client.post("/auth/google", json={"credential": "fake"})
    return client


def stored_title(session_id):
    with storage._connect() as conn:
        row = conn.execute("SELECT title FROM conversations WHERE id = ?",
                           (session_id,)).fetchone()
    return row["title"] if row else None


def test_title_lands_after_first_exchange(monkeypatch):
    client = make_client(monkeypatch)
    client.post("/chat", json={"query": "final ne zaman", "session_id": "conv1"})
    # no language is baked into the stored placeholder — clients localize it
    assert stored_title("conv1") == ""

    assert client.get("/chat/title",
                      params={"session_id": "conv1"}).json()["title"] == "Final Sınavı Tarihleri"
    assert stored_title("conv1") == "Final Sınavı Tarihleri"


def test_title_survives_cache_eviction(monkeypatch):
    """A restart or the 30-min TTL between answer and title fetch must not
    strand the placeholder — the endpoint rehydrates from SQLite."""
    client = make_client(monkeypatch)
    client.post("/chat", json={"query": "final ne zaman", "session_id": "conv2"})
    api._sessions.clear()

    assert client.get("/chat/title",
                      params={"session_id": "conv2"}).json()["title"] == "Final Sınavı Tarihleri"
    assert stored_title("conv2") == "Final Sınavı Tarihleri"


def test_unknown_session_is_not_rehydrated(monkeypatch):
    """No conversation row -> no title and, critically, no cache entry
    (an unauthenticated caller must not be able to grow the cache)."""
    client = make_client(monkeypatch)
    assert client.get("/chat/title", params={"session_id": "ghost"}).json()["title"] is None
    assert ("openrouter", "ghost") not in api._sessions


def test_legacy_placeholder_rows_count_as_pending(monkeypatch):
    """Rows persisted before the empty-title scheme carry the old fixed
    Turkish placeholder — they must surface as pending too."""
    client = make_client(monkeypatch)
    storage.record_exchange("conv-legacy", "ali@gmail.com", "soru", "cevap")
    storage.set_conversation_title("conv-legacy", storage.LEGACY_PLACEHOLDER_TITLE)

    [row] = client.get("/conversations").json()
    assert row["pending"] is True


def test_failed_title_is_flagged_for_later_retry(monkeypatch):
    """One stalled title call must leave a signal a future page session can
    act on: /conversations marks placeholder rows as pending."""
    class FlakyLLM(FakeLLM):
        def chat(self, model, messages):
            if self._is_title_prompt(messages):
                raise RuntimeError("upstream stall")
            return self.reply

    client = make_client(monkeypatch, llm=FlakyLLM())
    client.post("/chat", json={"query": "final ne zaman", "session_id": "conv3"})
    assert client.get("/chat/title", params={"session_id": "conv3"}).json()["title"] is None

    [row] = client.get("/conversations").json()
    assert row["pending"] is True

    # the retry (next page session, after the upstream recovered): the same
    # endpoint now succeeds and the row stops being pending
    monkeypatch.setattr(api, "_backend",
                        lambda name: (FakeLLM(), FakeRetriever(), "test-model", "small-model"))
    api._sessions.clear()
    assert client.get("/chat/title",
                      params={"session_id": "conv3"}).json()["title"] == "Final Sınavı Tarihleri"
    [row] = client.get("/conversations").json()
    assert row["pending"] is False


def test_titled_conversation_is_not_retitled(monkeypatch):
    """A repeat call for a titled chat (another tab) gets the stored title
    back: no model call, no quota slot."""
    llm = CountingLLM()
    client = make_client(monkeypatch, llm=llm)
    monkeypatch.setattr(api, "_title_limiter", RateLimiter(limit=1))
    client.post("/chat", json={"query": "final ne zaman", "session_id": "conv4"})

    for _ in range(3):
        assert client.get("/chat/title",
                          params={"session_id": "conv4"}).json()["title"] == "Final Sınavı Tarihleri"
    assert llm.title_calls == 1


def test_untitled_repeats_hit_the_title_quota(monkeypatch):
    """A first message that talks the model out of a title (a rambling reply
    is no title) must not buy one model call per request."""
    llm = CountingLLM(title="uzun " * 40)
    client = make_client(monkeypatch, llm=llm)
    monkeypatch.setattr(api, "_title_limiter", RateLimiter(limit=2))
    client.post("/chat", json={"query": "final ne zaman", "session_id": "conv5"})

    for _ in range(2):
        assert client.get("/chat/title", params={"session_id": "conv5"}).json()["title"] is None
    assert client.get("/chat/title", params={"session_id": "conv5"}).status_code == 429
    assert llm.title_calls == 2


def test_nothing_to_title_costs_no_slot(monkeypatch):
    """A cached chat whose first turn failed has no exchange: no model call,
    so the UI's retry after the error reply must not use up the quota."""
    client = make_client(monkeypatch)
    monkeypatch.setattr(api, "_title_limiter", RateLimiter(limit=1))
    api.get_conversation("empty")

    for _ in range(3):
        assert client.get("/chat/title", params={"session_id": "empty"}).json()["title"] is None
    client.post("/chat", json={"query": "final ne zaman", "session_id": "empty"})
    assert client.get("/chat/title",
                      params={"session_id": "empty"}).json()["title"] == "Final Sınavı Tarihleri"


def test_a_locked_database_does_not_cost_the_title(monkeypatch):
    # under load the title's two writes met "database is locked" and the
    # request failed with them (17 of 490 in a load test); they're retried
    # off the request now
    import sqlite3
    client = make_client(monkeypatch)
    monkeypatch.setattr(api, "SAVE_RETRY_SECONDS", (0, 0))
    client.post("/chat", json={"query": "final ne zaman", "session_id": "conv1"})
    for name in ("record_usage", "set_conversation_title"):
        write, tries = getattr(storage, name), []

        def locked_once(*args, _write=write, _tries=tries, **kwargs):
            _tries.append(1)
            if len(_tries) == 1:
                raise sqlite3.OperationalError("database is locked")
            return _write(*args, **kwargs)

        monkeypatch.setattr(storage, name, locked_once)
    response = client.get("/chat/title", params={"session_id": "conv1"})
    assert response.status_code == 200 and response.json()["title"] == "Final Sınavı Tarihleri"
    assert stored_title("conv1") == "Final Sınavı Tarihleri"
