"""The writes after an answer survive a passing failure (api._save): with
200 students at once, one try lost 26 conversations' answers."""
import sqlite3
import time

from app import storage
from app.api import api
from tests.test_api_turns import FakeLLM, FakeRetriever, make_client


def test_a_failed_save_is_tried_again(monkeypatch):
    monkeypatch.setattr(api, "SAVE_RETRY_SECONDS", (0, 0))
    tries = []

    def flaky(*args, **kwargs):
        tries.append(args)
        if len(tries) < 3:
            raise sqlite3.OperationalError("unable to open database file")

    assert api._save("answer in conversation c1", flaky, "c1", "final ne zaman")
    assert len(tries) == 3


def test_a_save_that_keeps_failing_is_logged_without_the_students_words(monkeypatch, capsys):
    monkeypatch.setattr(api, "SAVE_RETRY_SECONDS", (0, 0))

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    assert not api._save("answer in conversation c1", locked, "c1", "ali@gmail.com",
                         "final ne zaman", "5 Ocak")
    log = capsys.readouterr().err
    assert "[error] answer in conversation c1 not saved after 3 tries: database is locked" in log
    assert "final ne zaman" not in log and "ali@gmail.com" not in log


def test_an_answer_whose_first_save_fails_is_kept(monkeypatch):
    client = make_client(monkeypatch)
    monkeypatch.setattr(api, "_backend", lambda name: (FakeLLM(), FakeRetriever(),
                                                       "test-model", "small-model"))
    monkeypatch.setattr(api, "SAVE_RETRY_SECONDS", (0, 0))
    record = storage.record_exchange
    tries = []

    def first_fails(*args, **kwargs):
        tries.append(1)
        if len(tries) == 1:
            raise sqlite3.OperationalError("unable to open database file")
        return record(*args, **kwargs)

    monkeypatch.setattr(storage, "record_exchange", first_fails)
    client.post("/chat/stream", json={"query": "final ne zaman", "session_id": "s1"})
    for _ in range(100):  # saved on a background thread
        if storage.conversation_messages("s1"):
            break
        time.sleep(0.01)
    assert [m["role"] for m in storage.conversation_messages("s1")] == ["user", "assistant"]
    assert len(tries) == 2
