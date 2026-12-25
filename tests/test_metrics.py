from eval.metrics import cer, classification_metrics, corpus_wer, levenshtein, timing_stats, wer


def test_levenshtein_basic():
    assert levenshtein(list("abc"), list("abc")) == 0
    assert levenshtein(list("abc"), list("abd")) == 1
    assert levenshtein(list("kitten"), list("sitting")) == 3


def test_wer_identical_and_substitution():
    assert wer("الفاتورة غلط", "الفاتورة غلط")["wer"] == 0.0
    assert wer("الفاتورة غلط", "الفاتورة صح")["wer"] == 0.5


def test_wer_ignores_diacritics_and_digits():
    assert wer("أحمد ١٢٣", "احمد 123")["wer"] == 0.0


def test_wer_empty_reference_is_none():
    assert wer("", "كلام")["wer"] is None


def test_cer_counts_characters():
    assert cer("اب", "اب")["cer"] == 0.0
    assert 0 < cer("اب", "اج")["cer"] < 1


def test_corpus_wer_weights_by_reference_words():
    result = corpus_wer([("a b c d", "a b c d"), ("a b", "a b")])
    assert result["corpus_wer"] == 0.0
    assert result["total_reference_words"] == 6


def test_classification_metrics_perfect():
    result = classification_metrics(["a", "b"], ["a", "b"])
    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0
    assert result["confusion_matrix"] == [[1, 0], [0, 1]]


def test_classification_metrics_mixed():
    result = classification_metrics(["a", "b", "b"], ["a", "b", "a"])
    assert result["accuracy"] == round(2 / 3, 4)
    assert result["per_class"]["b"]["recall"] == 0.5


def test_classification_metrics_empty():
    result = classification_metrics([], [])
    assert result["n"] == 0 and result["accuracy"] is None


def test_timing_stats():
    stats = timing_stats([1.0, 2.0, 3.0])
    assert stats["n"] == 3
    assert stats["median"] == 2.0
    assert stats["max"] == 3.0
