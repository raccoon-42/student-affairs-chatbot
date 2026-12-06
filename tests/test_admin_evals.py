"""The review page's data: judge runs, admin-only."""
import json

from fastapi.testclient import TestClient

from app.api import api
from config import settings
from tests.test_api_turns import make_client


def write_run(directory, name, cases):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.jsonl").write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases), encoding="utf-8")


def test_runs_are_listed_newest_first_with_their_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "EVAL_RUNS", tmp_path)
    write_run(tmp_path, "2026-11-27T10-00-00", [{"turns": [{"passed": True}]}])
    write_run(tmp_path, "2026-11-28T10-00-00", [
        {"suite": "single", "turns": [{"query": "a", "passed": True}]},
        {"suite": "conversation", "turns": [{"query": "b", "passed": False},
                                            {"query": "c", "passed": True}]}])
    client = make_client(monkeypatch)
    monkeypatch.setattr(settings, "ADMIN_EMAILS", {"ali@gmail.com"})

    runs = client.get("/admin/evals").json()["runs"]
    assert [r["run"] for r in runs] == ["2026-11-28T10-00-00", "2026-11-27T10-00-00"]
    assert (runs[0]["cases"], runs[0]["turns"], runs[0]["failed"]) == (2, 3, 1)
    cases = client.get("/admin/evals/2026-11-28T10-00-00").json()["cases"]
    assert [turn["query"] for turn in cases[1]["turns"]] == ["b", "c"]


def test_only_admins_read_runs_and_only_run_files(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "EVAL_RUNS", tmp_path)
    write_run(tmp_path, "2026-11-28T10-00-00", [{"turns": []}])
    assert TestClient(api.app).get("/admin/evals").status_code == 403
    client = make_client(monkeypatch)
    monkeypatch.setattr(settings, "ADMIN_EMAILS", {"ali@gmail.com"})
    assert client.get("/admin/evals/2026-11-29T10-00-00").status_code == 404
    # a name that isn't a run's never reaches the file system
    assert client.get("/admin/evals/..%2F..%2F.env").status_code == 404


def admin(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "EVAL_RUNS", tmp_path / "runs")
    monkeypatch.setattr(api, "EVAL_REVIEWS", tmp_path / "reviews.jsonl")
    write_run(tmp_path / "runs", "2026-11-28T10-00-00", [
        {"suite": "single", "description": "Endüstri", "session_id": "s1",
         "turns": [{"query": "endüstri var mı", "response": "yok", "passed": False,
                    "reasoning": "fakülte desteksiz", "expected": "yok demeli"}]},
        {"suite": "conversation", "description": "Furkan", "session_id": "s2",
         "turns": [{"query": "a", "passed": True}, {"query": "b", "passed": True}]}])
    client = make_client(monkeypatch)
    monkeypatch.setattr(settings, "ADMIN_EMAILS", {"ali@gmail.com"})
    return client


def review(client, turn=0, verdict="deny", note="", session_id="s1"):
    return client.post("/admin/evals/2026-11-28T10-00-00/reviews",
                       json={"session_id": session_id, "turn": turn, "verdict": verdict, "note": note})


def test_a_verdict_and_note_show_with_the_run_and_the_latest_wins(tmp_path, monkeypatch):
    client = admin(monkeypatch, tmp_path)
    assert review(client, verdict="confirm").status_code == 200
    assert review(client, verdict="deny", note="fakülte bilgisi veride var").status_code == 200
    assert review(client, turn=1, verdict="confirm", session_id="s2").status_code == 200
    cases = client.get("/admin/evals/2026-11-28T10-00-00").json()["cases"]
    assert cases[0]["turns"][0]["review"]["verdict"] == "deny"
    assert cases[0]["turns"][0]["review"]["note"] == "fakülte bilgisi veride var"
    assert "review" not in cases[1]["turns"][0] and cases[1]["turns"][1]["review"]["verdict"] == "confirm"
    # taken back: no verdict at all
    review(client, verdict=None)
    assert "review" not in client.get("/admin/evals/2026-11-28T10-00-00").json()["cases"][0]["turns"][0]


def test_denials_across_runs_carry_what_the_judge_saw(tmp_path, monkeypatch):
    client = admin(monkeypatch, tmp_path)
    review(client, note="veride var")
    review(client, turn=0, verdict="confirm", session_id="s2")
    [denied] = client.get("/admin/eval-reviews", params={"verdict": "deny"}).json()["reviews"]
    assert denied["run"] == "2026-11-28T10-00-00" and denied["description"] == "Endüstri"
    assert denied["query"] == "endüstri var mı" and denied["reasoning"] == "fakülte desteksiz"
    assert denied["note"] == "veride var" and denied["passed"] is False


def test_only_real_messages_take_a_verdict(tmp_path, monkeypatch):
    client = admin(monkeypatch, tmp_path)
    assert review(client, turn=5).status_code == 404
    assert review(client, session_id="nobody").status_code == 404
    assert review(client, verdict="maybe").status_code == 422
    assert review(client, note="x" * 2001).status_code == 422
    assert TestClient(api.app).post("/admin/evals/2026-11-28T10-00-00/reviews",
                                    json={"session_id": "s1", "turn": 0,
                                          "verdict": "deny"}).status_code == 403


class FakeJob:
    """subprocess.Popen standing in for the pytest run of one case."""
    started = []

    def __init__(self, command, cwd, env, stdout, stderr):
        self.command, self.env, self.done = command, env, False
        FakeJob.started.append(self)

    def poll(self):
        return 0 if self.done else None


def test_run_again_starts_that_case_alone_once_at_a_time(tmp_path, monkeypatch):
    client = admin(monkeypatch, tmp_path)
    FakeJob.started = []
    monkeypatch.setattr(api.subprocess, "Popen", FakeJob)
    monkeypatch.setattr(api, "_RERUNS", {})
    monkeypatch.setattr(api, "_can_rerun", lambda: True)
    def rerun():
        return client.post("/admin/evals/2026-11-28T10-00-00/rerun", json={"session_id": "s2"})
    assert rerun().status_code == 200
    [job] = FakeJob.started
    assert job.command[-1] == "tests/test_conversations.py"
    assert json.loads(job.env["EVAL_ONLY_CASE"]) == {"suite": "conversation", "category": None,
                                                     "description": "Furkan"}
    assert job.env["EVAL_RUN_FILE"].endswith("2026-11-28T10-00-00.attempts.jsonl")
    assert rerun().status_code == 409  # still running
    run = client.get("/admin/evals/2026-11-28T10-00-00").json()
    assert run["cases"][1]["running"] and not run["cases"][0]["running"]
    # what it is doing, live: the steps the test writes after "started"
    with open(job.env["EVAL_PROGRESS_FILE"], "a", encoding="utf-8") as f:
        f.write(json.dumps({"case": job.env["EVAL_PROGRESS_CASE"], "step": "asking",
                            "turn": 0, "query": "a"}) + "\n")
    live = client.get("/admin/evals/2026-11-28T10-00-00").json()["cases"][1]["live"]
    assert [event["step"] for event in live] == ["started", "asking"]
    # the page polls this, not the whole run, twice a second
    light = client.get("/admin/evals/2026-11-28T10-00-00/live", params={"session_id": "s2"}).json()
    assert light["running"] and [event["step"] for event in light["live"]] == ["started", "asking"]
    job.done = True
    assert rerun().status_code == 200


def test_attempts_show_under_their_case_and_take_verdicts(tmp_path, monkeypatch):
    client = admin(monkeypatch, tmp_path)
    write_run(tmp_path / "runs", "2026-11-28T10-00-00.attempts", [
        {"suite": "single", "description": "Endüstri", "session_id": "r1",
         "turns": [{"query": "endüstri var mı", "response": "yok", "passed": True}]}])
    cases = client.get("/admin/evals/2026-11-28T10-00-00").json()["cases"]
    assert [a["session_id"] for a in cases[0]["attempts"]] == ["r1"] and cases[1]["attempts"] == []
    # an attempt is a run's case too: a verdict on it, and its denial listed
    assert review(client, session_id="r1", note="geçmeliydi").status_code == 200
    cases = client.get("/admin/evals/2026-11-28T10-00-00").json()["cases"]
    assert cases[0]["attempts"][0]["turns"][0]["review"]["verdict"] == "deny"
    [denied] = client.get("/admin/eval-reviews", params={"verdict": "deny"}).json()["reviews"]
    assert denied["session_id"] == "r1" and denied["note"] == "geçmeliydi"
    # the attempts file is no run of its own
    assert [r["run"] for r in client.get("/admin/evals").json()["runs"]] == ["2026-11-28T10-00-00"]


def test_run_again_needs_the_suites_and_the_judge(tmp_path, monkeypatch):
    client = admin(monkeypatch, tmp_path)
    monkeypatch.setattr(api, "_can_rerun", lambda: False)
    assert client.get("/admin/evals").json()["can_rerun"] is False
    assert client.post("/admin/evals/2026-11-28T10-00-00/rerun",
                       json={"session_id": "s1"}).status_code == 501
