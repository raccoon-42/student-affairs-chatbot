"""The load test's fakes stand in for the paid calls without changing what
the app does around them (tests/load/server.py)."""
import json
from types import SimpleNamespace

from app import auth
from app.api import api
from config import settings
from tests.load.server import FakeEmbedder, FakeLLM, index_vectors, seed
from tests.test_api_turns import make_client
from tests.test_feedback import OneChunkRetriever

NO_DELAYS = dict.fromkeys(("gate", "rewrite", "first_token", "token", "title"), 0)


def test_a_turn_on_the_fakes_is_a_whole_turn(monkeypatch):
    # the gate lets it through, the rewrite is searched, the answer streams
    # and is kept, the title comes from the fake: none of them spends money
    client = make_client(monkeypatch)
    monkeypatch.setattr(api, "_backend", lambda name: (FakeLLM(NO_DELAYS), OneChunkRetriever(),
                                                       "test-model", "small-model"))
    body = client.post("/chat/stream", json={"query": "final ne zaman", "session_id": "s1"}).text
    assert FakeLLM.ANSWER.split()[0] in body
    sources = client.get("/chat/sources", params={"session_id": "s1"}).json()
    assert sources["sources"] and sources["turn_id"]
    title = client.get("/chat/title", params={"session_id": "s1"}).json()["title"]
    assert title == "Yük testi sohbeti"


def test_the_fake_rewrite_changes_only_some_questions(monkeypatch):
    # always changing them gated and searched every question twice: real
    # rewrites give the student's words back for 58% of questions
    from pathlib import Path

    from tests.load.server import KEEPS_WORDS, keeps_words

    client = make_client(monkeypatch)
    monkeypatch.setattr(api, "_backend", lambda name: (FakeLLM(NO_DELAYS), OneChunkRetriever(),
                                                       "test-model", "small-model"))
    candidates = ["final ne zaman", "harç ne kadar", "yaz okulu var mı", "erasmus başvurusu",
                  "ders kaydı ne zaman", "mezuniyet şartları"]
    kept = next(q for q in candidates if keeps_words(q))
    changed = next(q for q in candidates if not keeps_words(q))
    for session, query, searched in (("kept", kept, kept),
                                     ("changed", changed, f"{changed} hakkında bilgi")):
        client.post("/chat/stream", json={"query": query, "session_id": session})
        [turn] = api._sessions[("openrouter", session)][0].turns.values()
        assert turn["search_query"] == searched

    evals = Path(__file__).parent / "data" / "retrieval_eval"
    questions = [case["query"] for name in ("core", "faq", "synthetic")
                 for case in json.loads((evals / f"{name}.json").read_text())["cases"]]
    share = sum(map(keeps_words, questions)) / len(questions)
    assert abs(share - KEEPS_WORDS) < 0.06


def test_seeded_students_are_signed_in_and_not_rate_limited(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DB_PATH", settings.DB_PATH)  # seed moves it
    monkeypatch.setattr(settings, "RATELIMIT_EXEMPT", set())
    tokens = seed(3, tmp_path)
    assert json.loads((tmp_path / "tokens.json").read_text()) == tokens
    students = [auth.sessions.get(token) for token in tokens]
    assert {s["education_type"] for s in students} == {"lisans"}
    assert settings.RATELIMIT_EXEMPT == {s["email"] for s in students}
    assert seed(1, tmp_path) and auth.sessions.get(tokens[0]) is None  # a fresh database


def test_a_question_gets_a_dense_vector_of_the_index():
    # collections with question vectors return the dense one as ""
    points = {"faq": [SimpleNamespace(vector=[1.0, 0.0])],
              "guides": [SimpleNamespace(vector={"": [0.0, 1.0], "questions": [[9.0, 9.0]]})]}
    client = SimpleNamespace(
        get_collections=lambda: SimpleNamespace(
            collections=[SimpleNamespace(name=name) for name in points]),
        scroll=lambda name, limit, with_vectors: (points[name], None))
    vectors = index_vectors(client)
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    embedder = FakeEmbedder(vectors, delay=0)
    assert embedder.embed_query("harç ne zaman") == embedder.embed_query("harç ne zaman")


def test_a_traced_run_writes_snapshots_and_a_memory_line(tmp_path):
    import time
    import tracemalloc

    from tests.load.server import trace_memory

    try:
        trace_memory(0.05, run_dir=tmp_path)
        for _ in range(100):
            if (tmp_path / "memory.log").exists() and list(tmp_path.glob("trace-*.snap")):
                break
            time.sleep(0.05)
        minute, traced, rss = (tmp_path / "memory.log").read_text().splitlines()[0].split()
        assert int(minute) == 0 and float(traced) >= 0 and rss
        assert tracemalloc.Snapshot.load(str(next(tmp_path.glob("trace-*.snap")))).traces
    finally:
        tracemalloc.stop()
