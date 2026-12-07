"""The prompt files in config/prompts and the code that fills them must agree."""
from string import Formatter

from app.conversation import IMAGE_QUERY_PROMPT, REWRITE_PROMPT, TITLE_PROMPT
from app.guardrails import GATE_PROMPT
from config import settings


def fields(prompt):
    return {name for _, name, _, _ in Formatter().parse(prompt) if name is not None}


def test_each_prompt_holds_the_fields_its_code_fills_in():
    # a field the code doesn't fill raises KeyError on every call; a field
    # the file lost drops the student's text from the prompt
    assert fields(REWRITE_PROMPT) == {"history", "query"}
    assert fields(TITLE_PROMPT) == {"query", "answer"}
    assert fields(IMAGE_QUERY_PROMPT) == {"typed"}


def test_gate_prompt_names_the_answers_the_gate_reads():
    # ScopeGate.verdict blocks only on "kaba" and "hayır": a prompt that
    # renames them lets every message through
    for answer in ('"kaba"', '"hayır"', '"evet"'):
        assert answer in GATE_PROMPT


def test_loading_drops_only_the_final_newline(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "PROMPTS_DIR", tmp_path)
    (tmp_path / "x.txt").write_text("satır 1\n\nsatır 2\n", encoding="utf-8")
    assert settings.load_prompt("x") == "satır 1\n\nsatır 2"
