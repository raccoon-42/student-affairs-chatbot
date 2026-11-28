"""Scrape every regulation PDF from the student-affairs mevzuat page.

The page lists three sections — Yönetmelikler, Yönergeler, Esaslar ve
İlkeler — each a <p><strong>header</strong></p> followed by a <ul> of
PDF links. Downloads land in preprocessing/data/raw/mevzuat/<category>/
with ASCII-slug filenames, plus a manifest.json recording the original
title, source URL, category and local path for each document.

It also saves the law articles in LAW_ARTICLES from mevzuat.gov.tr, as
text files listed in the same manifest.

Run again whenever the university updates the page; files are
re-downloaded unconditionally so revised PDFs replace stale ones.
"""
import json
import re
import unicodedata

from bs4 import BeautifulSoup

from config import settings
from preprocessing.scrapers.fetch import BROWSER_UA, fetch

PAGE_URL = "https://ogrenciisleri.iyte.edu.tr/yonetmelikler-yonergeler-isleyis-esaslari/"

CATEGORIES = {
    "Yönetmelikler": "yonetmelikler",
    "Yönergeler": "yonergeler",
    "Esaslar ve İlkeler": "esaslar",
}

OUTPUT_DIR = settings.ROOT / "preprocessing" / "data" / "raw" / "mevzuat"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"

# Law articles students are sent to that the İYTE page doesn't list: it
# announces the discipline regulation repealed, discipline following
# Article 54 of Law 2547. Saved as the article's text, not the page, so the
# daily check sees a change only when the article changes.
LAW_ARTICLES = [{
    "title": "2547 Sayılı Yükseköğretim Kanunu Madde 54: Öğrencilerin disiplin işleri",
    "page": "https://www.mevzuat.gov.tr/anasayfa/MevzuatFihristDetayIframe"
            "?MevzuatTur=1&MevzuatNo=2547&MevzuatTertip=5",
    "source_url": "https://www.mevzuat.gov.tr/mevzuat?MevzuatNo=2547&MevzuatTur=1&MevzuatTertip=5",
    "article": 54,
    "file": "kanunlar/2547-madde-54.txt",
}]

TURKISH_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def slugify(title):
    text = title.translate(TURKISH_MAP)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text


def extract_documents(html):
    """Yield (category_slug, title, pdf_url) for every listed document."""
    soup = BeautifulSoup(html, "html.parser")
    for header, slug in CATEGORIES.items():
        strong = soup.find("strong", string=lambda s: s and s.strip() == header)
        if strong is None:
            raise ValueError(f"section header not found on page: {header}")
        ul = strong.find_parent("p").find_next_sibling("ul")
        for link in ul.find_all("a", href=True):
            title = " ".join(link.get_text().split())
            yield slug, title, link["href"]


def law_article(html, number):
    """Article `number` of a law page on mevzuat.gov.tr: its title line
    ("Öğrencilerin disiplin işleri:") and its text, up to the next article."""
    lines = (" ".join(line.split()) for line in BeautifulSoup(html, "html.parser").get_text("\n").splitlines())
    text = "\n".join(line for line in lines if line)
    start = re.search(rf"^Madde\s+{number}\s*[–-]", text, re.M)
    end = start and re.search(rf"^Madde\s+{number + 1}\s*[–-]", text[start.end():], re.M)
    if not end:
        raise ValueError(f"article {number} not found on the law page")
    body = text[start.start():start.end() + end.start()].splitlines()
    # the next article's title and a section heading come before it; the
    # article's own last sentence ends with a full stop
    while body and not body[-1].endswith("."):
        body.pop()
    title = text[:start.start()].splitlines()[-1].rstrip(" :")
    return "\n".join([title, *body])


def main():
    print(f"Fetching {PAGE_URL}")
    resp = fetch(PAGE_URL)

    manifest = []
    for category, title, url in extract_documents(resp.text):
        target_dir = OUTPUT_DIR / category
        target_dir.mkdir(parents=True, exist_ok=True)
        filename = slugify(title) + ".pdf"
        path = target_dir / filename

        print(f"[{category}] {title}")
        pdf = fetch(url, timeout=60)
        path.write_bytes(pdf.content)

        manifest.append({
            "title": title,
            "category": category,
            "source_url": url,
            "file": f"{category}/{filename}",
        })

    for law in LAW_ARTICLES:
        print(f"[kanunlar] {law['title']}")
        page = fetch(law["page"], timeout=60, headers={"User-Agent": BROWSER_UA})
        path = OUTPUT_DIR / law["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(law_article(page.content.decode("utf-8"), law["article"]), encoding="utf-8")
        manifest.append({"title": law["title"], "category": "kanunlar",
                         "source_url": law["source_url"], "file": law["file"]})

    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nDownloaded {len(manifest)} documents, manifest at {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
