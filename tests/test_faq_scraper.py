"""The FAQ line parser, tested on text shaped like the real sources."""
from preprocessing.scrapers.faq_scraper import parse_faq_lines, _is_question

SAMPLE_LINES = [
    "LİSANS-SIKÇA SORULAN SORULAR",
    "ÖĞRENCİ KİMLİK KARTI",
    "Öğrenci Kimlik kartım kaybolursa ne yapmalıyım?",
    "Zayi dilekçesini doldurup imzaladıktan sonra teslim edin,",
    "₺50 ücreti IBAN'a yatırmanız gerekmektedir.",
    "",
    "BELGE TALEPLERİ",
    "Öğrenci Belgesi nasıl alınır?",
    "e-Devlet üzerinden alınabilir.",
]


def test_parses_questions_answers_and_categories():
    faqs = parse_faq_lines(SAMPLE_LINES, "lisans", "http://example.edu")

    assert len(faqs) == 2
    assert faqs[0]["question"] == "Öğrenci Kimlik kartım kaybolursa ne yapmalıyım?"
    assert faqs[0]["answer"] == (
        "Zayi dilekçesini doldurup imzaladıktan sonra teslim edin, "
        "₺50 ücreti IBAN'a yatırmanız gerekmektedir."
    )
    assert faqs[0]["category"] == "ÖĞRENCİ KİMLİK KARTI"
    assert faqs[1]["category"] == "BELGE TALEPLERİ"
    assert all(f["audience"] == "lisans" for f in faqs)


def test_intro_lines_before_first_question_are_dropped():
    lines = ["Hoş geldiniz, bu sayfada sorular var.", "Soru bir nedir?", "Cevap bir."]
    faqs = parse_faq_lines(lines, "lisans", "url")
    assert len(faqs) == 1
    assert faqs[0]["question"] == "Soru bir nedir?"


def test_question_without_answer_is_skipped():
    lines = ["Cevapsız soru?", "BAŞLIK", "Cevaplı soru?", "Cevap."]
    faqs = parse_faq_lines(lines, "lisans", "url")
    assert [f["question"] for f in faqs] == ["Cevaplı soru?"]


def test_question_with_trailing_parenthetical():
    # real case from the YDYO page that a plain endswith('?') missed
    assert _is_question("İngilizce Yeterlik Sınavı nasıl yapılır? (Eylül SBS)")
    assert _is_question("Sınava kimler katılabilirler? (Akademik takvime göre ay değişikliği olabilir**)")
    assert not _is_question("₺50 ücreti IBAN'a yatırmanız gerekmektedir.")
    assert not _is_question("Detaylar? için web sayfasına bakınız buradan devam eder")


def test_turkish_all_caps_headers_detected():
    faqs = parse_faq_lines(["ÇİFT ANADAL / YANDAL", "Soru mu?", "Cevap."], "lisans", "url")
    assert faqs[0]["category"] == "ÇİFT ANADAL / YANDAL"


FAQ_PAGE_HTML = """<main>
<a href="https://ydyo.iyte.edu.tr/egitim/ydyo-sorular/">İngilizce Hazırlık Sınıfı (Lisans – Lisansüstü)</a>
<a href="/wp-content/uploads/sites/99/2026/02/Sıkça-Sorulan-Sorular-Lisans-03.02.2026.pdf">Lisans – Sıkça Sorulan Sorular</a>
<a href="https://ogrenciisleri.iyte.edu.tr/wp-content/uploads/sites/99/2025/05/Lisansüstü-Sıkça-Sorulan-Sorular-16.05.2025.pdf">Lisansüstü – Sıkça Sorulan Sorular</a>
</main>"""


def test_the_sources_are_read_from_the_faq_page():
    # the PDFs carry their date in the file name: a new version is a new
    # URL, which a URL written in the scraper never saw
    from preprocessing.scrapers.faq_scraper import source_urls
    urls = source_urls(FAQ_PAGE_HTML)
    assert urls == {
        "hazirlik": "https://ydyo.iyte.edu.tr/egitim/ydyo-sorular/",
        "lisans": "https://ogrenciisleri.iyte.edu.tr/wp-content/uploads/sites/99/2026/02/"
                  "S%C4%B1k%C3%A7a-Sorulan-Sorular-Lisans-03.02.2026.pdf",
        "lisansustu": "https://ogrenciisleri.iyte.edu.tr/wp-content/uploads/sites/99/2025/05/"
                      "Lisans%C3%BCst%C3%BC-S%C4%B1k%C3%A7a-Sorulan-Sorular-16.05.2025.pdf",
    }


def test_a_source_missing_from_the_faq_page_fails():
    import pytest
    from preprocessing.scrapers.faq_scraper import source_urls
    without = FAQ_PAGE_HTML.replace("Lisansüstü – Sıkça Sorulan Sorular", "Duyurular")
    with pytest.raises(SystemExit, match="lisansustu"):
        source_urls(without)
