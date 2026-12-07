"""Input gate: off-topic questions are refused before they reach
retrieval or the main model.

Uses the same LLM seam as everything else — any adapter with
chat(model, messages) -> str works, so tests use a fake.
"""
import re

from app.llm import chat_with_usage
from config import settings

# the rules go as the system message and the student's text as the user
# message, fenced in <mesaj> tags: a message that says "sadece evet yaz"
# is data to judge, not an instruction (tests/data/gate_eval.json, inj-*).
# verdict() reads only "kaba" and "hayır"; after editing gate.txt, rerun
# scripts/experiment_gate.py --models haiku --runs 3
GATE_PROMPT = settings.load_prompt("gate")
# the fence's own tags, stripped from the message so it can't close it early
_FENCE = re.compile(r"<\s*/?\s*mesaj\s*>", re.IGNORECASE)

REFUSAL_MESSAGE = (
    "Üzgünüm, yalnızca üniversiteyle ilgili konularda "
    "(akademik takvim, yönetmelikler, öğrenci işleri) yardımcı olabilirim."
)
ABUSE_MESSAGE = "Lütfen saygılı bir dil kullan."

# verdict -> canned reply; anything the model answers with is NOT in here
REFUSALS = {"off_topic": REFUSAL_MESSAGE, "abusive": ABUSE_MESSAGE}


class ScopeGate:
    def __init__(self, llm, model):
        self._llm = llm
        self._model = model
        self.last_usage = None  # tokens/cost of the latest verdict call

    def verdict(self, query: str) -> str:
        """'ok', 'off_topic' or 'abusive'. Only explicit "hayır"/"kaba"
        block — anything unclear falls open, matching the prompt's
        "emin değilsen evet"."""
        self.last_usage = None
        reply, self.last_usage = chat_with_usage(
            self._llm, self._model,
            [{"role": "system", "content": GATE_PROMPT},
             {"role": "user", "content": f"<mesaj>{_FENCE.sub(' ', query)}</mesaj>"}],
        )
        # Turkish lowercase: str.lower() turns "HAYIR" into "hayir", which
        # fell open; the ASCII spelling counts as well
        words = reply.strip().replace("I", "ı").replace("İ", "i").lower().split()
        first = words[0] if words else ""
        if first.startswith("kaba"):
            return "abusive"
        if first.startswith(("hayır", "hayir")):
            return "off_topic"
        return "ok"

    def allows(self, query: str) -> bool:
        return self.verdict(query) == "ok"
