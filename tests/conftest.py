import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import settings


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Every test gets a fresh SQLite file; storage reads the path per call."""
    monkeypatch.setattr(settings, "DB_PATH", str(tmp_path / "test.db"))


@pytest.fixture(autouse=True)
def saves_end_with_their_test(isolated_db, monkeypatch):
    """Every test its own pool for the saves after an answer, drained before
    the test ends. A save reads DB_PATH when it runs: one that ran late
    wrote into the next test's database, which on CI was being recreated
    ("disk I/O error")."""
    from concurrent.futures import ThreadPoolExecutor

    from app.api import api
    pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="save")
    monkeypatch.setattr(api, "_SAVES", pool)
    yield
    pool.shutdown(wait=True)


def pytest_terminal_summary(terminalreporter):
    """A judge run's real spend, from the usage OpenRouter returns."""
    from tests.evaluators.llm_judge import FAILURES, RUN_COSTS

    if RUN_COSTS["cases"]:
        total = RUN_COSTS["judge"] + RUN_COSTS["chatbot"]
        judge = ("judge on the Claude Code subscription" if settings.JUDGE_BACKEND == "claude-cli"
                 else f"judge ${RUN_COSTS['judge']:.3f}")
        terminalreporter.write_line(
            f"judge eval cost: ${total:.3f} for {RUN_COSTS['cases']} cases "
            f"({judge}, chatbot answers ${RUN_COSTS['chatbot']:.3f})")
        if RUN_COSTS["failed"]:
            terminalreporter.write_line(
                f"{RUN_COSTS['failed']} failed case(s) logged with answer and reasoning to {FAILURES}")
