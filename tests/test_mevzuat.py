"""Regulations beyond the İYTE PDFs (a law article from mevzuat.gov.tr, an
announcement kept whole), and PDF readers that meet a scan or an empty
source, with the LLM call faked."""
import json

import pytest

from config import settings
from preprocessing.parsers import llm_call
from preprocessing.parsers import regulation_parser_llm as parser
from preprocessing.scrapers import mevzuat_scraper

@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    # the parsers' main() exits without one; every call here is faked
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "test-key")


LAW_PAGE = """<html><body>
<p>İlgilinin davranışları haklı kılacak nitelikte görülürse, talep yerine getirilir.</p>
<p>Öğrencilerin disiplin işleri: </p>
<p>Madde</p><p>54 –</p><p>(Değişik:2/2/2023-7437/2 md.)</p>
<p>(1)</p><p>Disiplin cezaları:</p><p>a)</p><p>Kınama: yazılı olarak bildirilmesidir.</p>
<p>(12)</p><p>Dosyalar dizi pusulasıyla teslim edilir.</p>
<p>ONUNCU BÖLÜM</p><p>Mali Hükümler</p><p>Gelir</p><p>kaynakları:</p>
<p>Madde</p><p>55 –</p><p>Yükseköğretim kurumlarının gelirleri şunlardır:</p>
</body></html>"""


def test_a_law_article_is_cut_from_its_title_to_the_next_article():
    text = mevzuat_scraper.law_article(LAW_PAGE, 54)
    assert text.splitlines()[0] == "Öğrencilerin disiplin işleri"
    assert "Kınama" in text and text.endswith("Dosyalar dizi pusulasıyla teslim edilir.")
    # the next article's title and the section heading are not part of it
    assert "BÖLÜM" not in text and "kaynakları" not in text and "gelirleri" not in text


def fake_manifest(tmp_path, monkeypatch, entries):
    raw = tmp_path / "raw"
    (raw / "kanunlar").mkdir(parents=True)
    (raw / "yonetmelikler").mkdir(parents=True)
    (raw / "manifest.json").write_text(json.dumps(entries), encoding="utf-8")
    monkeypatch.setattr(parser, "RAW_DIR", raw)
    monkeypatch.setattr(parser, "OUTPUT_DIR", tmp_path / "out")
    return raw


def test_a_law_article_is_split_into_its_paragraphs_by_the_model(tmp_path, monkeypatch):
    raw = fake_manifest(tmp_path, monkeypatch, [
        {"title": "2547 Madde 54", "category": "kanunlar", "source_url": "https://x",
         "file": "kanunlar/2547-madde-54.txt"}])
    (raw / "kanunlar" / "2547-madde-54.txt").write_text(
        "Öğrencilerin disiplin işleri\n" + "Madde 54 – (1) a) Kınama ... " * 20, encoding="utf-8")
    prompts = []

    def json_array(prompt, timeout=600, pdf=None):
        prompts.append(prompt)
        return [{"bolum": "Öğrencilerin disiplin işleri", "madde": 54,
                 "baslik": "(1) a) Kınama", "metin": "Kınama: ..."}]

    monkeypatch.setattr(parser, "json_array", json_array)
    monkeypatch.setattr("sys.argv", ["parser", "--all"])
    parser.main()
    assert "fıkra" in prompts[0] and "Madde 54" in prompts[0]
    assert "MADDE 54 - (1) a) Kınama" in (tmp_path / "out" / "2547-madde-54.txt").read_text(encoding="utf-8")


def test_an_announcement_is_kept_whole_without_the_model(tmp_path, monkeypatch):
    # the repealed discipline regulation's PDF is an announcement saying so;
    # with no MADDE the model returned nothing and it went unindexed
    stem = "yuksek-ogretim-kurumlari-ogrenci-disiplin-yonetmeligi"
    raw = fake_manifest(tmp_path, monkeypatch, [
        {"title": "Disiplin Yönetmeliği", "category": "yonetmelikler", "source_url": "https://x",
         "file": f"yonetmelikler/{stem}.pdf"}])
    (raw / "yonetmelikler" / f"{stem}.pdf").write_bytes(b"%PDF")
    monkeypatch.setattr(parser, "extract_raw_text",
                        lambda path: "Duyuru\nYönetmelik\nyürürlükten kaldırılmıştır.")
    monkeypatch.setattr(llm_call.requests, "post", lambda *a, **k: 1 / 0)  # no model call
    monkeypatch.setattr("sys.argv", ["parser", "--all"])
    parser.main()
    [entry] = json.loads((tmp_path / "out" / f"{stem}.json").read_text(encoding="utf-8"))
    assert entry["madde"] is None and "yürürlükten kaldırılmıştır" in entry["metin"]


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


def test_an_faq_source_with_no_pairs_writes_nothing(tmp_path, monkeypatch):
    from preprocessing.scrapers import faq_scraper

    monkeypatch.setattr(faq_scraper, "SOURCES", [{"link": "sorular", "format": "pdf",
                                                  "audience": "lisans"}])
    monkeypatch.setattr(faq_scraper, "source_urls", lambda html: {"lisans": "https://x/faq.pdf"})
    monkeypatch.setattr(faq_scraper, "_get", lambda url: type("R", (), {"text": ""}))
    monkeypatch.setattr(faq_scraper, "fetch_pdf_lines", lambda url: [""])
    monkeypatch.setattr(faq_scraper, "OUTPUT_PATH", tmp_path / "faq.json")
    with pytest.raises(SystemExit, match="old FAQ stays"):
        faq_scraper.main()
    assert not (tmp_path / "faq.json").exists()
