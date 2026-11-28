"""End-to-end evaluation: real API server -> real retrieval -> real LLM,
judged by an LLM. Needs the whole stack running, so it's marked
`integration` and excluded from a plain `pytest` run.

Run with: pytest -m integration tests/test_llm_judge.py -v
Each test case is its own test, so one bad answer doesn't hide the rest;
select one with -k, e.g. -k "ilişik".
"""
import codecs
import glob
import json
import os
import re
import uuid

import pytest
import requests

from config import settings
from app.api.api import BROKE_OFF, MESSAGES
from app.conversation import STAGE_MARKERS
from app.guardrails import REFUSALS
from app.llm import OpenRouterLLM
from tests.evaluators.claude_cli import ClaudeCLI
from tests.evaluators.llm_judge import (RUN_COSTS, LLMJudge, cited_reference, log_failure,
                                        only_case, progress, record_case)

OPENROUTER_MODEL_TO_TEST = settings.OPENROUTER_MODEL

pytestmark = pytest.mark.integration


def ask_chatbot(query: str, model_name: str, session_id: str = None, on_text=None) -> dict:
    """The answer and what it was made from: "reference", the numbered
    chunks the model saw, so the judge can verify facts instead of
    guessing; "usage", what the answer call cost; "checks", what
    app/citations.py and app/links.py changed; "raw", the answer as the
    model wrote it, before them; "sources", what its chips show in the
    chat. A `session_id` continues that conversation
    (tests/test_conversations.py).

    The answer comes through /chat/stream, the way students get it;
    `on_text` sees each piece as it arrives (the review page streams it).
    "response" is still the answer after the citation checks, as the chat
    shows it once the stream ends."""
    session_id = session_id or uuid.uuid4().hex
    # generous but finite: a stalled upstream call should fail this one
    # case, not freeze the whole run (the server retries internally too)
    with requests.post(f"{settings.API_URL}/chat/stream", stream=True, timeout=300,
                       json={"query": query, "model_name": model_name,
                             "session_id": session_id, "lang": "tr"}) as response:
        response.raise_for_status()
        decoder, pieces = codecs.getincrementaldecoder("utf-8")(), []
        for chunk in [*response.iter_content(chunk_size=None), None]:
            text = decoder.decode(chunk or b"", final=chunk is None)
            for marker in STAGE_MARKERS:
                text = text.replace(marker, "")
            if text:
                pieces.append(text)
                if on_text:
                    on_text(text)
    streamed = "".join(pieces)
    # the stream says a failure in words (status 200): still an error here,
    # as /chat's 503 was, not an answer for the judge to grade
    if streamed == MESSAGES["service_unavailable"]["tr"] or streamed.endswith(BROKE_OFF["tr"]):
        raise RuntimeError(f"the chat stream failed: {streamed[-120:]!r}")
    reply = {"response": streamed, "session_id": session_id,
             "reference": [], "usage": None, "checks": [], "raw": None, "sources": []}
    params = {"session_id": session_id}
    debug = requests.get(f"{settings.API_URL}/chat/debug", params=params, timeout=30)
    if debug.ok:
        reply["reference"] = debug.json().get("reference", [])
        reply["usage"] = debug.json().get("usage")
        reply["checks"] = [line for line in debug.json().get("debug", [])
                           if line.startswith(("citations", "markers", "links"))]
        reply["raw"] = debug.json().get("raw_answer")
    # a refusal cites nothing, and the session's sources are still the
    # previous answer's
    if streamed.strip() not in REFUSALS.values():
        sources = requests.get(f"{settings.API_URL}/chat/sources", params=params, timeout=30)
        if sources.ok:
            # the checked answer: the stream carried the model's own
            reply["response"] = sources.json().get("answer") or streamed
            reply["sources"] = sources.json().get("sources", [])
    return reply


def load_test_cases():
    """Collected at import time so pytest can parametrize one test per case."""
    test_cases_dir = os.path.join(os.path.dirname(__file__), 'test_cases')
    all_test_cases = []

    for json_file in sorted(glob.glob(os.path.join(test_cases_dir, '*.json'))):
        with open(json_file, 'r', encoding='utf-8') as f:
            file_test_cases = json.load(f)
        category = os.path.splitext(os.path.basename(json_file))[0]
        for test_case in file_test_cases:
            test_case["category"] = category
        all_test_cases.extend(file_test_cases)

    assert all_test_cases, "No test cases found in tests/test_cases/"
    return all_test_cases


TEST_CASES = only_case(load_test_cases(), "single")


@pytest.fixture(scope="module")
def llm_judge():
    if settings.JUDGE_BACKEND == "claude-cli":
        llm = ClaudeCLI(effort=settings.JUDGE_REASONING_EFFORT)
    else:
        llm = OpenRouterLLM(reasoning_effort=settings.JUDGE_REASONING_EFFORT)
    return LLMJudge(llm, settings.JUDGE_MODEL)


@pytest.mark.parametrize(
    "test_case", TEST_CASES,
    ids=[f"{c['category']}: {c['description']}" for c in TEST_CASES])
def test_llm_response(llm_judge, test_case):
    model_name = OPENROUTER_MODEL_TO_TEST
    query = test_case["query"]
    expected_response = test_case["expected"]

    progress("asking", turn=0, query=query)
    reply = ask_chatbot(query, model_name,
                        on_text=lambda text: progress("delta", turn=0, text=text))
    response, entries, answer_usage = reply["response"], reply["reference"], reply["usage"]
    progress("answered", turn=0, response=response, sources=reply["sources"])
    citation_check, raw_response = reply["checks"], reply["raw"]
    reference = cited_reference(response, entries)
    evaluation = llm_judge.evaluate_response(query, response, expected_response,
                                             reference=reference)
    progress("judged", turn=0, passed=evaluation["score"] == 1, reasoning=evaluation["reasoning"])
    RUN_COSTS["cases"] += 1
    RUN_COSTS["chatbot"] += (answer_usage or {}).get("cost") or 0.0
    RUN_COSTS["judge"] += (evaluation["usage"] or {}).get("cost") or 0.0

    print(f"\nSorulan soru: {query}")
    print(f"Beklenen cevap: {expected_response}")
    print(f"Verilen cevap: {response}")
    print(f"Judge'a giden kaynak maddeleri: {len(reference.split(chr(10) * 2)) if reference else 0}")
    print(f"Puan: {evaluation['score']}")
    print(f"Mantık yürütme: {evaluation['reasoning']}")

    record_case({
        "suite": "single", "category": test_case["category"],
        "description": test_case["description"], "session_id": reply["session_id"],
        "chat_model": model_name, "judge_model": settings.JUDGE_MODEL,
        "turns": [{"query": query, "response": response, "sources": reply["sources"],
                   "passed": evaluation["score"] == 1, "reasoning": evaluation["reasoning"],
                   "expected": expected_response, "cited_reference": reference}],
    })
    if evaluation["score"] != 1:
        RUN_COSTS["failed"] += 1
        log_failure({
            "case": f"{test_case['category']}: {test_case['description']}",
            "query": query, "expected": expected_response, "response": response,
            "cited_reference": reference, "score": evaluation["score"],
            "reasoning": evaluation["reasoning"], "verdict": evaluation["verdict"],
            "citation_check": citation_check,
            # every chunk of the turn and the answer before the checks: a
            # new citation check can be replayed on the logged failures
            "raw_response": raw_response, "reference": entries,
            "chat_model": model_name, "judge_model": settings.JUDGE_MODEL,
        })
    assert evaluation["score"] == 1, (
        f"{test_case['description']}: judge scored {evaluation['score']} — "
        f"{evaluation['reasoning']}"
    )
