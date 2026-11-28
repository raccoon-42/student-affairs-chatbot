"""The retrieval eval's scoring, offline: label matching, hit@k at each
collection's production top_k, and offline RRF."""
from scripts.eval_retrieval import TOP_K, matches, repair_label, rrf, score


def test_label_matches_text_and_metadata():
    text = "CENG 322 — Operating Systems (Bilgisayar Mühendisliği, lisans dersi)"
    assert matches({"contains": ["operating systems"]}, text, {})  # case-insensitive
    assert matches({"metadata": {"code": "CENG 322"}}, text, {"code": "CENG 322"})
    assert not matches({"contains": ["Operating Systems"], "metadata": {"code": "CENG 311"}},
                       text, {"code": "CENG 322"})


def test_hit_counts_only_within_the_collections_production_top_k():
    case = {"relevant": [{"collection": "forms", "contains": ["Dersten Çekilme"]}]}
    others = [("başka form", {})] * TOP_K["forms"]
    assert score(case, {"forms": [("Dersten Çekilme Talep Formu", {})] + others})["hit@1"]
    late = score(case, {"forms": others + [("Dersten Çekilme Talep Formu", {})]})
    assert not late["hit@k"] and late["rr"] == 1 / (TOP_K["forms"] + 1)
    assert score(case, {})["rr"] == 0.0


def test_any_relevant_chunk_is_a_hit():
    case = {"relevant": [{"collection": "programs", "contains": ["Bilgisayar Mühendisliği (Lisans"]},
                         {"collection": "programs", "contains": ["tam listesi"]}]}
    result = score(case, {"programs": [("İYTE lisans programlarının tam listesi", {})]})
    assert result["hit@1"] and result["recall@k"] == 0.5


def test_rrf_rewards_agreement_between_rankings():
    dense = [("a", "A", {}), ("b", "B", {}), ("c", "C", {})]
    sparse = [("c", "C", {}), ("b", "B", {})]
    # A: 1/2; B: 1/3 + 1/3; C: 1/4 + 1/2 — dense's #1 loses to chunks both rank
    assert [text for text, _ in rrf([dense, sparse], k=2)] == ["C", "B", "A"]


def test_a_stale_label_is_cut_back_to_the_heading_its_chunk_kept():
    # a re-parse kept the chunk's heading and rewrote the text after it;
    # the label was the chunk's first 180 characters
    chunks = [("SKS\nÖĞRENCİ TOPLULUKLARI\nKimya Topluluğu\nStandart kuruluş amacı: ...", {}),
              ("SKS\nÖĞRENCİ TOPLULUKLARI\nKalite Topluluğu\nKuruluş amacı: ...", {}),
              ("doğal dil işleme alanında çalışan öğretim elemanları (8 kişi): ...", {})]
    kimya = {"collection": "sks",
             "contains": ["ÖĞRENCİ TOPLULUKLARI\nKimya Topluluğu\nKuruluş amacı: Üyelerin"]}
    assert repair_label(kimya, chunks) == {
        "collection": "sks", "contains": ["ÖĞRENCİ TOPLULUKLARI\nKimya Topluluğu"]}
    nlp = {"collection": "people",
           "contains": ["doğal dil işleme alanında çalışan öğretim elemanları (11 kişi): Aytuğ"]}
    assert repair_label(nlp, chunks)["contains"] == [
        "doğal dil işleme alanında çalışan öğretim elemanları"]


def test_a_label_whose_chunk_is_gone_is_left_for_a_person():
    chunks = [("[2026-2027 Güz Yarıyılı] 1 Şubat 2027 Pazartesi tarihinde ...", {}),
              ("[2026-2027 Güz Yarıyılı] 9 Şubat 2027 Salı tarihinde ...", {})]
    moved = {"collection": "calendar",
             "contains": ["[2026-2027 Güz Yarıyılı] 27 Ocak 2027 Çarşamba tarihinde"]}
    assert repair_label(moved, chunks) is None  # what is left names two events
    # cut inside its sentence, it named another event of the same day
    chunks.append(("[2026-2027 Güz Yarıyılı] 27 Ocak 2027 Çarşamba tarihinde Lisans "
                   "programlarında notların ilanı.", {}))
    moved["contains"] = ["[2026-2027 Güz Yarıyılı] 27 Ocak 2027 Çarşamba tarihinde Lisans "
                         "Yönetmeliğinin 19. Maddesi uyarınca"]
    assert repair_label(moved, chunks) is None
    gone = {"collection": "people", "contains": ["Mahdi Hashemzadeh — Professor"]}
    assert repair_label(gone, chunks) is None


def test_a_cut_label_in_several_chunks_takes_its_chunks_title():
    chunks = [("güvenilir yapay zeka alanında çalışan öğretim elemanları (1 kişi): ...",
               {"document_title": "güvenilir yapay zeka — çalışan öğretim üyeleri"}),
              ("yapay zeka alanında çalışan öğretim elemanları (22 kişi): ...",
               {"document_title": "yapay zeka — çalışan öğretim üyeleri"})]
    label = {"collection": "people",
             "contains": ["yapay zeka alanında çalışan öğretim elemanları (21 kişi): Altuğ"]}
    assert repair_label(label, chunks) == {
        "collection": "people", "contains": ["yapay zeka alanında çalışan öğretim elemanları"],
        "metadata": {"document_title": "yapay zeka — çalışan öğretim üyeleri"}}
