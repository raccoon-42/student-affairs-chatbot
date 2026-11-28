"""Like/dislike under an answer: what a rating keeps, and who reads it."""
from fastapi.testclient import TestClient

from app import storage
from app.api import api
from config import settings
from tests.test_api_turns import FakeLLM, make_client


class OneChunkRetriever:
    def retrieve_all(self, query, audience=None, also=(), parts=()):
        return {"faq": [{"text": "Soru: Final ne zaman?\nCevap: 5 Ocak.", "score": 1.0,
                         "metadata": {}}]}


def answer(monkeypatch, session="s1"):
    """A signed-in client, one answered question, and that answer's turn id."""
    client = make_client(monkeypatch)
    backend = (FakeLLM(reply="Final 5 Ocak'ta [1]"), OneChunkRetriever(), "test-model",
               "small-model")
    monkeypatch.setattr(api, "_backend", lambda name: backend)
    client.post("/chat/stream", json={"query": "final ne zaman", "session_id": session})
    turn_id = client.get("/chat/sources", params={"session_id": session}).json()["turn_id"]
    assert turn_id
    return client, turn_id


def rate(client, turn_id, rating, session="s1"):
    return client.post("/feedback", json={"session_id": session, "turn_id": turn_id,
                                          "rating": rating})


def test_a_dislike_keeps_what_the_answer_was_made_from(monkeypatch):
    client, turn_id = answer(monkeypatch)
    assert rate(client, turn_id, -1).status_code == 200

    [row] = storage.list_feedback()
    assert row["rating"] == -1 and row["query"] == "final ne zaman"
    assert row["key"] == storage.pseudonym("ali@gmail.com") and row["has_context"]
    context = storage.feedback_detail(row["id"])["context"]
    assert any("5 Ocak" in entry for entry in context["reference"])
    assert context["raw_response"] and context["debug"] and context["chat_model"] == settings.OPENROUTER_MODEL


def test_a_like_keeps_only_the_question_and_answer(monkeypatch):
    client, turn_id = answer(monkeypatch)
    rate(client, turn_id, 1)
    [row] = storage.list_feedback()
    assert row["rating"] == 1 and row["response"] and not row["has_context"]


def test_an_answer_is_rated_once_for_good(monkeypatch):
    client, turn_id = answer(monkeypatch)
    assert rate(client, turn_id, 1).status_code == 200
    assert rate(client, turn_id, -1).status_code == 409
    assert rate(client, turn_id, 0).status_code == 422  # no taking it back
    assert [(r["rating"], r["has_context"]) for r in storage.list_feedback()] == [(1, False)]


def test_a_refusal_can_be_disliked_and_shows_as_one(monkeypatch):
    # an off-topic refusal had no thumbs: a question the gate wrongly
    # turned away ("nuri furkan pala ne") reached no one. /chat/sources
    # also gave the previous answer's sources after a refusal
    from app.guardrails import REFUSALS, ScopeGate
    client, answered = answer(monkeypatch)
    rate(client, answered, -1)
    monkeypatch.setattr(ScopeGate, "verdict", lambda self, query: "off_topic")
    client.post("/chat/stream", json={"query": "selma tekir ne", "session_id": "s1"})
    data = client.get("/chat/sources", params={"session_id": "s1"}).json()
    assert data["sources"] == [] and data["answer"] == REFUSALS["off_topic"] and data["turn_id"]
    assert rate(client, data["turn_id"], -1).status_code == 200

    monkeypatch.setattr(settings, "ADMIN_EMAILS", {"ali@gmail.com"})
    assert [r["refused"] for r in client.get("/admin/feedback").json()["feedback"]] == [True, False]
    [row] = client.get("/admin/feedback", params={"refused": True}).json()["feedback"]
    assert row["query"] == "selma tekir ne"
    context = client.get(f"/admin/feedback/{row['id']}").json()["context"]
    assert context["refused"] == "off_topic"
    assert any("verdict off_topic" in line for line in context["debug"])


def test_only_answers_still_in_the_cache_can_be_rated(monkeypatch):
    client, turn_id = answer(monkeypatch)
    assert rate(client, "f" * 32, -1).status_code == 410  # a made-up turn
    api._sessions.clear()  # evicted, or the server restarted
    assert rate(client, turn_id, -1).status_code == 410
    assert rate(client, turn_id, 2).status_code == 422
    assert storage.list_feedback() == []


def test_someone_elses_conversation_cannot_be_rated(monkeypatch):
    _, turn_id = answer(monkeypatch)
    stranger = TestClient(api.app)  # no session: the conversation is ali's
    assert rate(stranger, turn_id, -1).status_code == 403


def test_deleting_a_conversation_deletes_its_ratings(monkeypatch):
    client, turn_id = answer(monkeypatch)
    rate(client, turn_id, -1)
    client.delete("/conversations/s1")
    assert storage.list_feedback() == []


def test_ratings_have_their_own_quota(monkeypatch):
    client, turn_id = answer(monkeypatch)
    monkeypatch.setattr(settings, "RATELIMIT_EXEMPT", set())
    monkeypatch.setattr(api, "_feedback_limiter", api.RateLimiter(1))
    assert [rate(client, turn_id, r).status_code for r in (1, -1)] == [200, 429]


def test_only_admins_read_ratings_and_questions(monkeypatch):
    client, turn_id = answer(monkeypatch)
    rate(client, turn_id, -1)
    for path in ("/admin/feedback", "/admin/questions", "/admin/feedback/1"):
        assert client.get(path).status_code == 403

    monkeypatch.setattr(settings, "ADMIN_EMAILS", {"ali@gmail.com"})
    [row] = client.get("/admin/feedback", params={"rating": -1}).json()["feedback"]
    assert row["query"] == "final ne zaman"
    detail = client.get(f"/admin/feedback/{row['id']}").json()
    assert detail["context"]["search_query"]
    assert client.get("/admin/feedback/999").status_code == 404
    [question] = client.get("/admin/questions").json()["questions"]
    assert question == {"query": "final ne zaman", "who": storage.pseudonym("ali@gmail.com"),
                        "created_at": question["created_at"]}


def test_pseudonyms_need_the_key(monkeypatch):
    # a plain hash of a guessed address would give the person away
    import hashlib
    monkeypatch.setattr(settings, "PSEUDONYM_KEY", "a" * 64)
    name = storage.pseudonym("ali@gmail.com")
    assert name == storage.pseudonym("ali@gmail.com")  # the same person, the same name
    assert name not in hashlib.sha256(b"ali@gmail.com").hexdigest()
    monkeypatch.setattr(settings, "PSEUDONYM_KEY", "b" * 64)
    assert storage.pseudonym("ali@gmail.com") != name


def test_without_a_key_one_is_made_once_and_kept(monkeypatch, tmp_path):
    # a key made anew at every start gave one person a new name after each
    # reload, and the questions and the ratings stopped matching
    import stat
    monkeypatch.setattr(settings, "PSEUDONYM_KEY", None)
    name = storage.pseudonym("ali@gmail.com")
    key_file = tmp_path / "pseudonym.key"  # beside the test's database
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    storage._key_file.cache_clear()  # a restart
    assert storage.pseudonym("ali@gmail.com") == name
