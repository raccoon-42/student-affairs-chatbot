from preprocessing.indexing.bm25 import bm25_text, tokenize


def test_tokenize_folds_turkish_and_cuts_to_prefix():
    assert tokenize("Sınavları İYTE'de!") == ["sinav", "iyte", "de"]


def test_ascii_typed_query_matches_turkish_text():
    assert tokenize("sinav ogrenci") == tokenize("Sınav Öğrenci")


def test_numbers_are_not_cut():
    assert tokenize("CENG 3221, 2025-2026") == ["ceng", "3221", "2025", "2026"]


def test_the_field_qdrant_scores_is_the_tokens_joined():
    # Qdrant's word tokenizer splits this back into exactly our tokens
    assert bm25_text("Sınavları İYTE'de!") == "sinav iyte de"


def test_tokens_stay_those_the_index_was_built_with():
    # a faster tokenize must cut every text exactly as before, or indexed
    # words stop matching searched ones
    import unicodedata

    from preprocessing.indexing.bm25 import _NON_WORD, PREFIX_LENGTH

    def before(text):
        text = unicodedata.normalize("NFKD", text.lower().replace("ı", "i"))
        text = "".join(ch for ch in text if not unicodedata.combining(ch))
        return [word if any(ch.isdigit() for ch in word) else word[:PREFIX_LENGTH]
                for word in _NON_WORD.split(text) if word]
    texts = ["Öğrenci İşleri Daire Başkanlığı'nın 2025-2026 takvimi",
             "école, ạ̈́, ﬁnal ½ m² x³ ①",  # marks, ligature, digit forms
             "Straße Ærø Ελληνικά άέή Ǆ ǅ Ⅻ", "हिन्दी العَرَبِيَّة 日本語 한국어",
             "İ̇ ı̇ ̀́ '' __ ...", ""]
    for text in texts:
        assert tokenize(text) == before(text)


def test_text_without_words_gives_an_empty_field():
    assert tokenize("  !! ") == []
    assert bm25_text("?") == ""
