import json
import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List

from app.llm import chat_with_usage
from config import settings

# what a run spent, summed across cases; conftest prints it at the end
RUN_COSTS = {"cases": 0, "failed": 0, "judge": 0.0, "chatbot": 0.0}
# every failed case, appended across runs (data/ is gitignored): a failure
# that passes on rerun is otherwise gone, along with whether the answer or
# the grade was wrong
FAILURES = Path(settings.ROOT) / "data" / "eval_results" / "judge_failures.jsonl"
# every judged case of one pytest run, passed or not, for the review page
# (/review.html): both suites of a run land in the same file. "Run again"
# there sets EVAL_RUN_FILE to the run's attempts file instead
RUNS_DIR = Path(settings.ROOT) / "data" / "eval_results" / "runs"
RUN_FILE = (Path(os.environ["EVAL_RUN_FILE"]) if os.environ.get("EVAL_RUN_FILE")
            else RUNS_DIR / f"{datetime.now():%Y-%m-%dT%H-%M-%S}.jsonl")


def progress(step: str, **fields: Any) -> None:
    """One step of a case run again from the review page ("asking",
    "answered", "judged"), which shows them live. A full run sets no
    EVAL_PROGRESS_FILE: nothing written."""
    path = os.environ.get("EVAL_PROGRESS_FILE")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"case": os.environ.get("EVAL_PROGRESS_CASE"), "step": step,
                            "at": datetime.now().isoformat(timespec="seconds"), **fields},
                           ensure_ascii=False) + "\n")


def only_case(cases: List[Dict[str, Any]], suite: str) -> List[Dict[str, Any]]:
    """The suite's cases, or with EVAL_ONLY_CASE (the review page's "Run
    again") just that one: {"suite", "category", "description"}."""
    wanted = os.environ.get("EVAL_ONLY_CASE")
    if not wanted:
        return cases
    wanted = json.loads(wanted)
    return [case for case in cases if wanted["suite"] == suite
            and case.get("category") == wanted["category"]
            and case.get("description") == wanted["description"]]

JUDGE_PROMPT_TEMPLATE = """Sen bir akademik takvim asistanı chatbot'unun cevaplarını değerlendiren bir uzman değerlendiricisin.

Değerlendirme Kuralları:
1. Selamlamaları ve ek bilgileri göz ardı et
2. Sadece sorulan soruya verilen cevabın doğruluğuna odaklan
3. ÖNEMLİ: Eğer soru belirsiz ise (örn. hangi dönem olduğu belli değilse) ve chatbot bu belirsizliği gidermek için soru soruyorsa, bu yanıtı DOĞRU kabul et
4. Chatbot hem belirsizliği gidermek için soru sorup hem de genel bilgi veriyorsa, bu özellikle takdir edilmeli
5. Chatbot her bilginin sonuna kaynağını [n] işaretiyle koymak zorundadır. Referans veri bölümünde yalnızca cevabın işaretlediği maddeler vardır. Cevaptaki somut bilgileri (tarih, sayı, kredi, oda numarası, telefon, isim) bu maddelere karşı DOĞRULA: bilgi işaretlenen maddede geçiyorsa doğru say; işaretlenen maddelerde geçmiyorsa ya da somut bilgiyi hiçbir işaret kapsamıyorsa desteksiz say ve puanı 0 ver. Bir işaret kendi cümlesini ve aynı paragrafta ya da aynı listede ondan önce gelen işaretsiz cümleleri/maddeleri kapsar: paragrafın ya da listenin sonundaki tek işaret o paragrafın ya da listenin tamamını kapsar, kapsanan bilgiler de o maddeye karşı doğrulanır. İki nokta (:) ile biten ve hemen ardından gelen listeyi tanıtan cümledeki işaret (örn. "Lisans programları şunlar [28]:") o listenin tamamını kapsar, arada boş satır olsa da; listedeki bilgiler o maddeye karşı doğrulanır. Başka bir paragraftaki (boş satırla ayrılmış) işaret kapsamaz. Bilgi tabanından gelmeyen bilgiler işaret gerektirmez: bugünün tarihi ve içinde bulunulan yarıyıl (chatbot'a sistemden verilir), öğrencinin kendi sorusunda geçenler, somut bilgi içermeyen cevaplar (netleştirme sorusu, "elimdeki verilerde yok") ve bilgi yokken bir birime yönlendirme (yalnızca birimin adı, örn. "Uluslararası İlişkiler Ofisi'ne başvurabilirsin"). Yönlendirmede URL, e-posta ya da telefon yazılmışsa bunlar somut bilgidir ve işaret ister. Referans veriyi görebildiğin için "doğrulayamıyorum" deme.
6. Beklenen cevaptaki somut değerler (tarih, akademik yıl, oda numarası, isim) vakanın yazıldığı günün verisinden örneklerdir. Cevabın işaretlediği referans maddesi aynı bilgi için başka bir değer gösteriyorsa (yeni bir akademik yılın tarihi, değişmiş bir ofis) referanstaki değer doğrudur; beklenen cevaptaki eski değer geçmediği için puan kırma. Bu kural yalnızca bir değerin yerine referansta başka bir değer geçtiğinde geçerlidir: eksik bilgiyi, atlanan kişiyi ya da referansta olmayan bilgiyi kapsamaz. Bir tarihin geçip geçmediğine referanstaki DURUM etiketine ve bugünün tarihine göre karar ver, beklenen cevaptaki "henüz geçmedi" gibi ifadelere göre değil.

Örnek Değerlendirmeler:

Örnek 1:
Soru: "okul ne zaman kapanıyor?"
Beklenen Cevap: "hangi dönem için sorduğunu sorar ya da sınavların ne zaman bittiğini söyler."
Verilen Cevap: "Hangi dönemi kastettiğinizi öğrenebilir miyim? Güz ve bahar dönemlerinin kapanış tarihleri farklıdır."
Mantık yürütme: Belirsizliği gidermek için soru sorulmuş ve ek bilgi de verilmiş.
Puan: 1

Örnek 2:
Soru: "dersten çekilmek için son tarih nedir?"
Beklenen Cevap: "hangi dönem çekilmek istediği sorusunu sorar ya da 25 nisan 2025 diye söyler."
Verilen Cevap: "Hangi dönem için çekilmek istediğinizi belirtir misiniz? Bahar dönemi için son tarih 25 Nisan 2025'tir."
Mantık yürütme: Hem dönem belirsizliğini gidermek için soru sorulmuş hem de yararlı bilgi verilmiş.
Puan: 1

Şimdi şu yanıtı değerlendir:
Bugünün tarihi: {today}
Sorulan soru: {query}
Beklenen cevap: {expected_response}
Verilen cevap: {response}
{reference_block}

Aşağıdaki formatta cevap ver; önce gerekçeyi yaz, puanı en sona koy:
Mantık yürütme: (değerlendirmen)
Puan: (0 veya 1)
"""


class LLMJudge:
    """Scores a chatbot answer against an expected answer.

    Takes any LLM adapter with chat(model, messages) -> str: OpenRouter
    (the default for evaluation), the local claude CLI
    (JUDGE_BACKEND=claude-cli) or a fake in unit tests.
    """

    def __init__(self, llm, model_name: str):
        self._llm = llm
        self._model_name = model_name

    def evaluate_response(self, query: str, response: str, expected_response: str,
                          reference: str = "") -> Dict[str, Any]:
        reference_block = (
            f"\nCevabın kaynak gösterdiği referans maddeleri:\n{reference}\n"
            if reference else "\nCevap hiçbir referans maddesine kaynak göstermiyor.\n"
        )
        # expected answers name every year's date and say the one not yet
        # passed counts; without today the judge guessed it from the answer
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            today=date.today().isoformat(),
            query=query, expected_response=expected_response, response=response,
            reference_block=reference_block,
        )
        verdict, usage = chat_with_usage(self._llm, self._model_name,
                                         [{"role": "user", "content": prompt}])

        return {
            **parse_verdict(verdict),
            "query": query,
            "response": response,
            "expected_response": expected_response,
            "verdict": verdict,
            "usage": usage,
        }


def log_failure(entry: Dict[str, Any], path: Path = FAILURES) -> None:
    """Append one failed case as a JSON line, stamped with the time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), **entry},
                           ensure_ascii=False) + "\n")


def record_case(entry: Dict[str, Any], path: Path = None) -> None:
    """One judged case (a question, or a whole conversation) with every
    turn's question, answer, sources and verdict, for the review page."""
    path = path or RUN_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), **entry},
                           ensure_ascii=False) + "\n")


def cited_reference(response: str, entries: List[str]) -> str:
    """The reference entries ("[n] chunk text") the answer cites with [n]
    markers. The judge needs only these: the full block (~38 chunks, ~15k
    tokens) was most of a judge run's cost, and an uncited fact fails
    anyway."""
    cited = set(re.findall(r"\[(\d+)\]", response))
    return "\n\n".join(entry for entry in entries
                       if (m := re.match(r"\[(\d+)\]", entry)) and m.group(1) in cited)


def parse_verdict(text: str) -> Dict[str, Any]:
    """Extract score and reasoning from the judge's free-text verdict. The
    reasoning comes first and runs until the score line, over several lines
    if need be (a one-line capture hid why a case scored 0); the last score
    line wins."""
    scores = re.findall(r'Puan:\s*(\d)', text)
    reasoning_match = re.search(r'Mantık yürütme:\s*(.*?)\s*(?:\n\s*Puan:|\Z)', text, re.DOTALL)
    return {
        "score": int(scores[-1]) if scores else None,
        "reasoning": reasoning_match.group(1).strip() if reasoning_match else "",
    }
