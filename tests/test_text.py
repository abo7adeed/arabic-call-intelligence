from app.nlp.text import contains_any, is_negated, normalize_arabic, normalize_for_wer, tokens


def test_normalisation_unifies_orthography():
    assert normalize_arabic("أَحْمَد") == normalize_arabic("احمد")
    assert normalize_arabic("مصطفى") == normalize_arabic("مصطفي")
    assert normalize_arabic("خدمة") == normalize_arabic("خدمه")
    assert normalize_arabic("١٢٣") == "123"


def test_punctuation_removed_and_lowercased():
    assert normalize_arabic("الفاتورة، غلط!") == "الفاتوره غلط"
    assert normalize_arabic("OTP كود") == "otp كود"


def test_tokens_drop_stopwords():
    toks = tokens("الفاتورة مش واضحة وأنا مش راضي", drop_stopwords=True)
    assert "الفاتوره" in toks
    assert "مش" not in toks


def test_negation_window():
    toks = normalize_arabic("أنا مش راضي").split()
    assert is_negated(toks, toks.index("راضي")) is True
    toks2 = normalize_arabic("أنا راضي").split()
    assert is_negated(toks2, toks2.index("راضي")) is False


def test_contains_any_whole_words_only():
    text = normalize_arabic("الفاتورة وصلت غلط")
    assert contains_any(text, ["فاتورة"]) == ["فاتورة"]
    assert contains_any(text, ["فاتور"]) == []


def test_wer_normalisation_removes_digits_and_punctuation():
    assert normalize_for_wer("الفاتورة 123، غلط!") == "الفاتوره غلط"
