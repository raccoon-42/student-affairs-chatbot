"""PDF readers that meet a scan or an empty source: what they read from
the PDF itself, and what they refuse to write, with the LLM call faked."""
import pytest

from config import settings


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    # the parsers' main() exits without one; every call here is faked
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "test-key")


def test_a_scanned_calendar_is_read_from_the_pdf_and_an_empty_one_is_not_written(tmp_path, monkeypatch):
    # an empty extraction went to the model as "" and an empty calendar
    # replaced the year's events
    from preprocessing.parsers import academic_calendar_parser_llm as calendar

    pdf = tmp_path / "2027-2028-akademik-takvimi.pdf"
    pdf.write_bytes(b"%PDF")
    monkeypatch.setattr(calendar, "extract_raw_text", lambda path: "")
    monkeypatch.setattr(calendar, "OUTPUT_DIR", tmp_path / "out")
    sent = []
    monkeypatch.setattr(calendar, "json_array",
                        lambda prompt, timeout=300, pdf=None: sent.append((prompt, pdf)) or [])
    monkeypatch.setattr("sys.argv", ["calendar", str(pdf)])
    with pytest.raises(SystemExit, match="nothing written"):
        calendar.main()
    assert sent[0][1] == pdf and "taranmış" in sent[0][0]
    assert not (tmp_path / "out").exists()
