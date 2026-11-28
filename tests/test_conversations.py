"""Multi-turn conversations, end to end: every message goes to the API in
one session, so the bot carries the history as it does for a student
("maili ne", "peki bahar için?"). Each answer is judged with the messages
before it. Needs the whole stack, like tests/test_llm_judge.py.

Run with: uv run pytest -m integration tests/test_conversations.py -v 2>&1 | tee judge.log
A failed message doesn't stop its conversation: the rest is still asked
and judged, and every failed message is logged with its number.
"""
import glob
import json
import os
import uuid

import pytest

from app.llm import OpenRouterLLM
from config import settings
from tests.evaluators.claude_cli import ClaudeCLI
from tests.evaluators.llm_judge import (RUN_COSTS, LLMJudge, cited_reference, log_failure,
                                        only_case, progress, record_case)
from tests.test_llm_judge import OPENROUTER_MODEL_TO_TEST, ask_chatbot

pytestmark = pytest.mark.integration


def load_conversations():
    conversations = []
    for path in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "conversations", "*.json"))):
        with open(path, encoding="utf-8") as f:
            for conversation in json.load(f):
                conversation["category"] = os.path.splitext(os.path.basename(path))[0]
                conversations.append(conversation)
    assert conversations, "No conversations found in tests/conversations/"
    return conversations


CONVERSATIONS = only_case(load_conversations(), "conversation")


@pytest.fixture(scope="module")
def llm_judge():
    if settings.JUDGE_BACKEND == "claude-cli":
        llm = ClaudeCLI(effort=settings.JUDGE_REASONING_EFFORT)
    else:
        llm = OpenRouterLLM(reasoning_effort=settings.JUDGE_REASONING_EFFORT)
    return LLMJudge(llm, settings.JUDGE_MODEL)


def judged_question(history, query):
    """What the judge reads as the question: the earlier messages, marked as
    context only (the judge lets facts from the question go unmarked, which
    must not cover the bot's own earlier answers), then the one judged."""
    if not history:
        return query
    lines = ["(Aynı sohbetteki önceki mesajlar, yalnızca bağlam için; son cevaptaki "
             "bilgiler yine kaynak işareti ister)"]
    for asked, answered in history:
        lines += [f"Öğrenci: {asked}", f"İyteBot: {answered[:600]}"]
    return "\n".join(lines + ["", f"(Değerlendirilecek son mesaj) {query}"])


@pytest.mark.parametrize("conversation", CONVERSATIONS,
                         ids=[f"{c['category']}: {c['description']}" for c in CONVERSATIONS])
def test_conversation(llm_judge, conversation):
    session_id = uuid.uuid4().hex
    history, failed, judged = [], [], []
    for number, turn in enumerate(conversation["turns"], 1):
        progress("asking", turn=number - 1, query=turn["query"])
        reply = ask_chatbot(turn["query"], OPENROUTER_MODEL_TO_TEST, session_id,
                            on_text=lambda text, n=number: progress("delta", turn=n - 1, text=text))
        response, entries, usage = reply["response"], reply["reference"], reply["usage"]
        progress("answered", turn=number - 1, response=response, sources=reply["sources"])
        checks, raw = reply["checks"], reply["raw"]
        question = judged_question(history, turn["query"])
        reference = cited_reference(response, entries)
        evaluation = llm_judge.evaluate_response(question, response, turn["expected"],
                                                 reference=reference)
        progress("judged", turn=number - 1, passed=evaluation["score"] == 1,
                 reasoning=evaluation["reasoning"])
        RUN_COSTS["cases"] += 1
        RUN_COSTS["chatbot"] += (usage or {}).get("cost") or 0.0
        RUN_COSTS["judge"] += (evaluation["usage"] or {}).get("cost") or 0.0

        print(f"\n#{number} Soru: {turn['query']}")
        print(f"Verilen cevap: {response}")
        print(f"Puan: {evaluation['score']} — {evaluation['reasoning']}")

        if evaluation["score"] != 1:
            RUN_COSTS["failed"] += 1
            failed.append(f"#{number} {turn['query']!r}: {evaluation['reasoning']}")
            log_failure({
                "case": f"{conversation['category']}: {conversation['description']} #{number}",
                "query": turn["query"], "history": history.copy(),
                "expected": turn["expected"], "response": response,
                "cited_reference": reference, "score": evaluation["score"],
                "reasoning": evaluation["reasoning"], "verdict": evaluation["verdict"],
                "citation_check": checks, "raw_response": raw, "reference": entries,
                "chat_model": OPENROUTER_MODEL_TO_TEST, "judge_model": settings.JUDGE_MODEL,
            })
        history.append((turn["query"], response))
        judged.append({"query": turn["query"], "response": response, "sources": reply["sources"],
                       "passed": evaluation["score"] == 1, "reasoning": evaluation["reasoning"],
                       "expected": turn["expected"], "cited_reference": reference})

    record_case({
        "suite": "conversation", "category": conversation["category"],
        "description": conversation["description"], "session_id": session_id,
        "chat_model": OPENROUTER_MODEL_TO_TEST, "judge_model": settings.JUDGE_MODEL,
        "turns": judged,
    })
    assert not failed, f"{len(failed)} of {len(conversation['turns'])} messages failed:\n" + "\n".join(failed)
