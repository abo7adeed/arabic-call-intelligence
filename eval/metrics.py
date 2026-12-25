"""Evaluation metrics, implemented without scikit-learn.

WER/CER are computed after Arabic normalisation (diacritics, alef/ya/ta-marbuta,
digits, punctuation) so spelling variants do not count as recognition errors.
"""
from __future__ import annotations

import statistics
from typing import Iterable, Sequence

from app.nlp.text import normalize_for_wer


def levenshtein(reference: Sequence, hypothesis: Sequence) -> int:
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            insert = previous[j] + 1
            delete = current[j - 1] + 1
            substitute = previous[j - 1] + (ref_item != hyp_item)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def wer(reference: str, hypothesis: str, *, normalize: bool = True) -> dict:
    ref = normalize_for_wer(reference) if normalize else reference
    hyp = normalize_for_wer(hypothesis) if normalize else hypothesis
    ref_tokens = ref.split()
    hyp_tokens = hyp.split()
    edits = levenshtein(ref_tokens, hyp_tokens)
    return {
        "wer": round(edits / len(ref_tokens), 4) if ref_tokens else None,
        "edits": edits,
        "reference_words": len(ref_tokens),
        "hypothesis_words": len(hyp_tokens),
    }


def cer(reference: str, hypothesis: str, *, normalize: bool = True) -> dict:
    ref = normalize_for_wer(reference) if normalize else reference
    hyp = normalize_for_wer(hypothesis) if normalize else hypothesis
    edits = levenshtein(list(ref), list(hyp))
    return {
        "cer": round(edits / len(ref), 4) if ref else None,
        "edits": edits,
        "reference_chars": len(ref),
        "hypothesis_chars": len(hyp),
    }


def corpus_wer(pairs: Iterable[tuple[str, str]], *, normalize: bool = True) -> dict:
    total_edits = 0
    total_words = 0
    for reference, hypothesis in pairs:
        result = wer(reference, hypothesis, normalize=normalize)
        total_edits += result["edits"]
        total_words += result["reference_words"]
    return {
        "corpus_wer": round(total_edits / total_words, 4) if total_words else None,
        "total_edits": total_edits,
        "total_reference_words": total_words,
    }


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict:
    """Accuracy, macro/weighted F1 and a confusion matrix over the observed labels."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        return {"n": 0, "accuracy": None, "macro_f1": None, "weighted_f1": None,
                "per_class": {}, "labels": [], "confusion_matrix": []}

    labels = sorted(set(y_true) | set(y_pred))
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for truth, pred in zip(y_true, y_pred):
        matrix[index[truth]][index[pred]] += 1

    per_class = {}
    for label in labels:
        i = index[label]
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(len(labels))) - tp
        fn = sum(matrix[i]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": int(sum(matrix[i])),
        }

    accuracy = sum(matrix[i][i] for i in range(len(labels))) / len(y_true)
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(labels)
    weighted_f1 = sum(v["f1"] * v["support"] for v in per_class.values()) / len(y_true)

    return {
        "n": len(y_true),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "labels": labels,
        "confusion_matrix": matrix,
    }


def timing_stats(values: Sequence[float]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "mean": round(statistics.fmean(ordered), 3),
        "median": round(statistics.median(ordered), 3),
        "p95": round(ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))], 3),
        "min": round(ordered[0], 3),
        "max": round(ordered[-1], 3),
    }
