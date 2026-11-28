"""LLM-based academic calendar parser.

Modern alternative to academic_calendar_parser.py: instead of hand-tuned
pdfplumber table settings plus if/else formatting rules, pdfplumber only
extracts raw text and an LLM structures it into JSON events. Python then
renders the retrieval-friendly Turkish lines deterministically, so dates
and casing never depend on LLM formatting.

Fixes over the rule-based parser:
- full dates ("3 Haziran 2024 Pazartesi") instead of "03.Haz.24 Pzt"
- events wrapped across table rows come back as one line
- every line carries its term, so chunks keep context
- no .lower() mangling of Turkish dotted-I

Run: uv run python preprocessing/parsers/academic_calendar_parser_llm.py <pdf-path>
e.g. preprocessing/data/raw/takvim/2025-2026-akademik-takvimi.pdf
Outputs land in preprocessing/data/processed/takvim/<name>.{txt,json}.
Requires OPENROUTER_API_KEY in the environment / .env.
"""
import json
import sys
from datetime import date
from pathlib import Path

import pdfplumber

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config import settings
from preprocessing.parsers.llm_call import json_array

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "takvim"

MONTHS_TR = [
    "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
]
WEEKDAYS_TR = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]

RULES = """Kurallar:
- Çıktı SADECE bir JSON dizisi olsun, başka hiçbir şey yazma.
- Her takvim olayı için bir nesne: {"term": ..., "start_date": ..., "end_date": ..., "description": ...}
- "term": olayın ait olduğu yarıyıl başlığı (ör. "2024-2025 Güz Yarıyılı", "2024-2025 Bahar Yarıyılı").
- "start_date" ve "end_date": ISO formatında (YYYY-MM-DD). Tek günlük olaylarda end_date null olsun.
- Tarihi belirsiz olan olaylarda (ör. "*" veya "ÖSYM'ce belirlenecek") start_date null olsun ve
  description'a tarihin nasıl belirleneceğini ekle.
- "description": olayın tam açıklaması. Satır sonlarına bölünmüş cümleleri birleştir.
  Türkçe karakterleri ve kısaltmaların büyük/küçük harflerini (EABD, YDYO, ÖİDB, ÖBS, LUBES vb.) koru.
- Hiçbir olayı atlama.
"""

PROMPT = """Aşağıda bir üniversitenin akademik takvim PDF'inden çıkarılmış ham metin var.
Bunu yapılandırılmış JSON'a dönüştür.

""" + RULES + """
Ham metin:
"""

# a scan has no text to extract: the model reads the attached PDF's pages
SCAN_PROMPT = """Ekteki PDF taranmış bir akademik takvim (metin katmanı yok).
Sayfaları oku ve JSON'a dönüştür; okuyamadığın bir tarihi tahmin etme, start_date null bırak.

""" + RULES


def extract_raw_text(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        return "\n\n".join(page.extract_text() or "" for page in pdf.pages)


def call_llm(raw_text):
    return json_array(PROMPT + raw_text, timeout=300)


def parse_events(pdf_path):
    raw_text = extract_raw_text(pdf_path)
    if len(raw_text.strip()) >= 200:
        print(f"Extracted {len(raw_text)} chars, sending to {settings.PARSER_MODEL}...")
        return call_llm(raw_text)
    print(f"{pdf_path.stem}: no text layer, sending the PDF itself to {settings.PARSER_MODEL}...")
    return json_array(SCAN_PROMPT, timeout=900, pdf=pdf_path)


def format_date_tr(iso_date):
    d = date.fromisoformat(iso_date)
    return f"{d.day} {MONTHS_TR[d.month - 1]} {d.year} {WEEKDAYS_TR[d.weekday()]}"


def render_line(event):
    term = event.get("term") or "Akademik Takvim"
    description = event["description"].strip().rstrip(".")
    start, end = event.get("start_date"), event.get("end_date")
    if start and end:
        when = f"{format_date_tr(start)} ile {format_date_tr(end)} tarihleri arasında"
    elif start:
        when = f"{format_date_tr(start)} tarihinde"
    else:
        when = "Tarihi ayrıca duyurulacak:"
    return f"[{term}] {when} {description}."


def main():
    if not settings.OPENROUTER_API_KEY:
        sys.exit("OPENROUTER_API_KEY is not set.")
    if len(sys.argv) != 2:
        sys.exit(f"Usage: {sys.argv[0]} <pdf-path>")

    pdf_path = Path(sys.argv[1])
    output_json = OUTPUT_DIR / f"{pdf_path.stem}.json"
    output_txt = OUTPUT_DIR / f"{pdf_path.stem}.txt"

    events = parse_events(pdf_path)
    print(f"LLM returned {len(events)} events.")
    if not events:  # an empty calendar would replace the year's events
        sys.exit(f"FAILED {pdf_path.stem}: no events, nothing written; the old calendar stays")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
    output_txt.write_text("\n".join(render_line(e) for e in events) + "\n", encoding="utf-8")
    print(f"Wrote {output_txt.name} and {output_json.name}")


if __name__ == "__main__":
    main()
