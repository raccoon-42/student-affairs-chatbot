"""The app for a load test: everything real except the paid calls.

    uv run uvicorn --factory tests.load.server:build_app --port 8001

The LLM (gate, rewrite, answer, title) and the query embedding are fakes
that reply after real-looking delays: under load, a slow answer is what
holds a stream, and its thread, open. FastAPI, the streams, SQLite and
Qdrant are the real ones. The app gets a fresh database of its own
(data/loadtest/app.db, or LOADTEST_DIR) with LOADTEST_USERS signed-in students, whose
session tokens go to data/loadtest/tokens.json for the locustfile.
"""
import json
import os
import time
import zlib
from functools import lru_cache
from pathlib import Path

import anyio

from app import auth, storage
from app.conversation import REWRITE_PROMPT, TITLE_PROMPT
from app.guardrails import GATE_PROMPT
from config import settings

# a run's own folder: two servers on one folder deleted each other's
# database ("database disk image is malformed")
RUN_DIR = Path(os.getenv("LOADTEST_DIR") or Path(__file__).resolve().parents[2] / "data" / "loadtest")

# seconds, each overridable per run (LOADTEST_FIRST_TOKEN=3): medians of
# 10 real eval questions through the real pipeline (2026-12-06, Haiku 5.5
# over OpenRouter): rewrite 0.87, gate 0.89, retrieval 0.87 (about 0.5 of
# it the embedding), first token 0.86, then about 1.1 s for 260 tokens.
# The title call wasn't measured; a short Haiku call like the gate.
DELAYS = {name: float(os.getenv(f"LOADTEST_{name.upper()}", default))
          for name, default in (("gate", 0.9), ("rewrite", 0.9), ("embed", 0.5),
                                ("first_token", 0.9), ("token", 0.004), ("title", 0.9))}
WORDS_PER_PIECE = 4
USAGE = {"prompt_tokens": 2000, "completion_tokens": 300, "cost": 0.0,
         "cached_tokens": 0, "cache_write_tokens": 0}
# Real rewrites give the student's words back for 58% of questions (196 of
# 340 on the eval, docs/adr/0014); only a changed question is gated and
# searched a second time. Always changing it sent Qdrant 2 searches per
# question instead of about 1.42.
KEEPS_WORDS = 0.58


def keeps_words(question):
    """Whether the fake rewrite gives this question back unchanged: the
    same answer for the same question, KEEPS_WORDS of them in all."""
    return zlib.crc32(question.encode()) % 100 < KEEPS_WORDS * 100


def _first_line(template):
    return template.split("\n", 1)[0]


class FakeLLM:
    """The models' replies after the models' delays, for free. Which call
    it is shows in the prompt: each starts with its template's first line,
    the gate's in its system message."""

    ANSWER = " ".join(["Bu bir yük testi cevabıdır, gerçek bir model yazmadı."] * 30) + " [1]"

    def __init__(self, delays=None):
        self._delays = delays or DELAYS

    def chat(self, model, messages):
        return self.chat_with_usage(model, messages)[0]

    def chat_with_usage(self, model, messages, max_tokens=None):
        if messages[0]["content"] == GATE_PROMPT:
            return self._after("gate", "evet")
        prompt = messages[-1]["content"]
        prompt = prompt if isinstance(prompt, str) else ""
        if prompt.startswith(_first_line(REWRITE_PROMPT)):
            question = prompt.rsplit("Son mesaj:", 1)[-1].strip()
            return self._after("rewrite", question if keeps_words(question)
                               else f"{question} hakkında bilgi")
        if prompt.startswith(_first_line(TITLE_PROMPT)):
            return self._after("title", "Yük testi sohbeti")
        # the answer, not streamed (POST /chat)
        time.sleep(self._delays["first_token"] + self._delays["token"] * len(self.ANSWER.split()))
        return self.ANSWER, dict(USAGE)

    def _after(self, call, reply):
        time.sleep(self._delays[call])
        return reply, dict(USAGE)

    def _pieces(self):
        # a real answer streams in pieces of 4-5 tokens (61 for 285 tokens,
        # 2026-12-06); one word per piece sent 4.5x as many and overstated
        # the streaming work per answer
        words = self.ANSWER.split()
        return [" ".join(words[i:i + WORDS_PER_PIECE]) + " "
                for i in range(0, len(words), WORDS_PER_PIECE)]

    def chat_stream(self, model, messages):
        time.sleep(self._delays["first_token"])
        for piece in self._pieces():
            yield piece
            time.sleep(self._delays["token"] * WORDS_PER_PIECE)
        return dict(USAGE)

    async def chat_stream_async(self, model, messages):
        # what the API streams with: waits on the event loop, like the
        # real adapter's async stream
        await anyio.sleep(self._delays["first_token"])
        for piece in self._pieces():
            yield piece
            await anyio.sleep(self._delays["token"] * WORDS_PER_PIECE)
        yield dict(USAGE)


class FakeEmbedder:
    """Query vectors taken from the index itself: a question gets a real
    chunk's vector, so each search ranks and fuses as for a real one."""

    def __init__(self, vectors, delay=None):
        self._vectors = vectors
        self._delay = DELAYS["embed"] if delay is None else delay

    def embed_query(self, text):
        time.sleep(self._delay)
        return self._vectors[zlib.crc32(text.encode()) % len(self._vectors)]


def index_vectors(client, per_collection=50):
    """Dense vectors of the first chunks of every collection; a collection
    with question vectors too returns them by name, the dense one as ""."""
    vectors = []
    for collection in client.get_collections().collections:
        points, _ = client.scroll(collection.name, limit=per_collection, with_vectors=True)
        for point in points:
            vector = point.vector.get("") if isinstance(point.vector, dict) else point.vector
            if vector:
                vectors.append(vector)
    if not vectors:
        raise SystemExit("Qdrant has no indexed chunks: index the corpora first")
    return vectors


def seed(count, run_dir=RUN_DIR):
    """`count` signed-in undergraduates in a fresh database, exempt from
    the rate limits (a simulated student asks more often than one may);
    their session tokens, also written to tokens.json."""
    run_dir.mkdir(parents=True, exist_ok=True)
    settings.DB_PATH = str(run_dir / "app.db")
    Path(settings.DB_PATH).unlink(missing_ok=True)  # each run starts empty
    tokens, emails = [], set()
    for i in range(count):
        email = f"student{i}@loadtest.invalid"
        tokens.append(auth.sessions.create({"email": email, "name": f"Student {i}",
                                            "picture": "", "member": False}))
        storage.set_education_type(email, "lisans")
        emails.add(email)
    settings.RATELIMIT_EXEMPT = settings.RATELIMIT_EXEMPT | emails
    (run_dir / "tokens.json").write_text(json.dumps(tokens))
    return tokens


def trace_memory(every, run_dir=RUN_DIR):
    """Python's allocation tracer for a long run: every `every` seconds a
    snapshot (trace-<minute>.snap) and a memory.log line: minute, memory
    Python's objects hold (traced), the process's resident memory (RSS),
    in MB. Traced flat while RSS climbs: the allocator keeps memory it
    freed. Traced climbing: two snapshots compared name the lines that
    hold it (data/load_results/trace_compare.py)."""
    import threading
    import tracemalloc

    tracemalloc.start(5)
    start = time.monotonic()

    def rss_mb():
        try:  # Linux, as in the container
            with open("/proc/self/status") as status:
                return next(int(line.split()[1]) for line in status if line.startswith("VmRSS")) / 1000
        except OSError:
            return float("nan")

    def keep_tracing():
        while True:
            time.sleep(every)
            if not tracemalloc.is_tracing():
                return
            minute = round((time.monotonic() - start) / 60)
            tracemalloc.take_snapshot().dump(str(run_dir / f"trace-{minute:04d}.snap"))
            traced = tracemalloc.get_traced_memory()[0] / 1e6
            with open(run_dir / "memory.log", "a") as log:
                log.write(f"{minute} {traced:.1f} {rss_mb():.1f}\n")
    threading.Thread(target=keep_tracing, daemon=True, name="trace-memory").start()


def build_app():
    # read when an adapter is made: a call the fakes miss fails, unbilled
    settings.OPENROUTER_API_KEY = "loadtest-offline"
    tokens = seed(int(os.getenv("LOADTEST_USERS", "300")))
    # LOADTEST_TRACE_EVERY=3600: a long run that finds what holds memory
    if os.getenv("LOADTEST_TRACE_EVERY"):
        trace_memory(float(os.getenv("LOADTEST_TRACE_EVERY")))

    from app.api import api
    from app.retrieval import QdrantVectorStore, Retriever, qdrant_client
    llm = FakeLLM()
    retriever = Retriever(QdrantVectorStore(), FakeEmbedder(index_vectors(qdrant_client())))
    api._backend = lru_cache(
        lambda name: (llm, retriever, settings.OPENROUTER_MODEL, settings.GUARD_MODEL))
    print(f"[loadtest] {len(tokens)} students in {settings.DB_PATH}, delays {DELAYS}")
    return api.app
