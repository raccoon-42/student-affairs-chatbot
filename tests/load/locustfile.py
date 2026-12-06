"""Simulated students for a load test of tests/load/server.py.

    uv run locust -f tests/load/locustfile.py --host http://127.0.0.1:8001

Each student signs in with a token the server seeded, opens the app, and
asks 1-5 questions per conversation, 20-60 s apart, now and then rating
an answer. Besides the requests, two timings the student feels: "first
token" and "full answer".
"""
import itertools
import json
import os
import random
import time
import uuid
from pathlib import Path

from locust import HttpUser, between, task
from requests.exceptions import RequestException

ROOT = Path(__file__).resolve().parents[2]
# the server's run folder (LOADTEST_DIR), where it wrote the tokens
TOKENS = json.loads((Path(os.getenv("LOADTEST_DIR") or ROOT / "data" / "loadtest")
                     / "tokens.json").read_text())
QUESTIONS = sorted({case["query"]
                    for name in ("core", "faq", "synthetic")
                    for case in json.loads((ROOT / "tests" / "data" / "retrieval_eval"
                                            / f"{name}.json").read_text())["cases"]})
STAGES = {ord(marker): None for marker in "\x01\x02\x03"}  # app/conversation.py STAGE_*
# the stream's own error texts, sent with status 200 (app/api/api.py)
BROKE_OFF = ("Şu anda yanıt veremiyorum", "Bağlantı hatası")
_seats = itertools.count()


class Student(HttpUser):
    wait_time = between(20, 60)  # reading the answer, typing the next question

    def on_start(self):
        # more students than tokens share accounts, each with its own chats
        self.client.cookies.set("auth_token", TOKENS[next(_seats) % len(TOKENS)])
        self.client.get("/auth/me")
        self.client.get("/conversations")
        self.conversation, self.turns, self.length = None, 0, 0

    @task
    def ask(self):
        if self.turns == self.length:
            self.check_saved()
            self.conversation, self.turns, self.length = uuid.uuid4().hex, 0, random.randint(1, 5)
        if self.stream(random.choice(QUESTIONS)) is None:
            return
        self.turns += 1
        # name=: one row per endpoint in the report, not one per conversation
        params = {"session_id": self.conversation}
        response = self.client.get("/chat/sources", params=params, name="/chat/sources")
        turn = response.json().get("turn_id") if response.ok else None
        if self.turns == 1:
            self.client.get("/chat/title", params=params, name="/chat/title")
        if turn and random.random() < 0.1:
            self.client.post("/feedback", json={"session_id": self.conversation, "turn_id": turn,
                                                "rating": random.choice((1, -1))})

    def stream(self, query):
        """The answer as the browser reads it; None when it failed."""
        start = time.perf_counter()
        first, parts = None, []
        with self.client.post("/chat/stream", json={"query": query, "lang": "tr",
                                                    "session_id": self.conversation},
                              stream=True, catch_response=True) as response:
            if response.status_code == 503:
                # the server's cap on concurrent answers: "busy, try again",
                # by design; counted apart from failures
                response.success()
                self.timing("turned away (busy)", time.perf_counter() - start)
                return None
            if response.status_code != 200:
                response.failure(f"status {response.status_code}")
                return None
            try:
                for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
                    text = chunk.translate(STAGES)
                    if text and first is None:
                        first = time.perf_counter() - start
                    parts.append(text)
            except RequestException as error:
                response.failure(f"stream cut: {error}")
                return None
            answer = "".join(parts)
            if not answer or any(text in answer for text in BROKE_OFF):
                response.failure("the answer broke off")
                return None
            response.success()
        self.timing("first token", first)
        self.timing("full answer", time.perf_counter() - start)
        return answer

    def check_saved(self):
        """The finished conversation's turns are all in the database: they
        are saved on a thread after the stream ends, where a failed write
        reaches only the server log."""
        if not self.turns:
            return
        with self.client.get(f"/conversations/{self.conversation}", name="/conversations/[id]",
                             catch_response=True) as response:
            if not response.ok:
                return  # reported by its status
            saved = len(response.json()["messages"])
            if saved < 2 * self.turns:
                response.failure(f"{2 * self.turns - saved} of {2 * self.turns} messages not saved")

    def timing(self, name, seconds):
        self.environment.events.request.fire(
            request_type="STUDENT", name=name, response_time=seconds * 1000,
            response_length=0, exception=None, context={})
