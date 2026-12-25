"""Arabic text normalisation shared by the NLP rules and the WER/CER evaluation.

Handles the spelling variation that breaks naive matching: diacritics, tatweel,
alef/ya/ta-marbuta variants, Arabic-Indic digits, punctuation, and the Egyptian
circumfix negation (ما...ش).
"""
from __future__ import annotations

import re

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = re.compile(r"\u0640")
_NON_ARABIC_WORD = re.compile(r"[^\w\u0621-\u064A\s]", flags=re.UNICODE)
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_EXTENDED_ARABIC_INDIC = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

PUNCT_TABLE = str.maketrans({c: " " for c in ".,!?؟،؛:؛\"'«»()[]{}<>ـ…—–-*/\\|+=_@#$%^&~`"})

STOPWORDS = {
    "في", "من", "على", "عن", "الى", "إلى", "مع", "انا", "أنا", "انت", "أنت", "هو", "هي",
    "احنا", "إحنا", "هم", "كان", "كانت", "يكون", "هو", "ده", "دا", "دي", "كده", "كدا",
    "اللي", "اللى", "باشا", "يا", "بس", "لو", "ان", "أن", "إن", "او", "أو", "و", "ف",
    "ب", "ل", "ك", "ما", "مش", "لا", "اي", "أي", "ايه", "إيه", "ليه", "ازاي", "إزاي",
    "عشان", "علشان", "لان", "لأن", "بعد", "قبل", "كل", "شي", "شيء", "حاجة", "حاجه",
    "الله", "يعني", "برضو", "كمان", "تاني", "تانى", "أوي", "اوي", "جدا", "جداً",
    "علي", "عليه", "عليها", "لنا", "لهم", "بيه", "بها", "منه", "منها", "فيه", "فيها",
    "ال", "هذا", "هذه", "ذلك", "التي", "الذي", "الذين", "كما", "حتى", "قد", "لقد",
    "نعم", "أيضا", "ايضا", "ثم", "لكن", "ولا", "ولكن", "عند", "عندك", "عندي",
}

NEGATION_TOKENS = {"مش", "لا", "مب", "مو", "ما", "غير", "بدون", "مفيش", "ليس", "ليست", "لم", "لن"}
INTENSIFIERS = {"جدا", "جداً", "اوي", "أوي", "خالص", "تماما", "تماماً", "بشدة", "كثيرا", "كتير"}


def strip_diacritics(text: str) -> str:
    return _DIACRITICS.sub("", text)


def normalize_arabic(text: str, *, keep_digits: bool = True) -> str:
    """Normalise for matching. Not lossless: use only for comparison."""
    if not text:
        return ""
    text = strip_diacritics(text)
    text = _TATWEEL.sub("", text)
    text = text.translate(_ARABIC_INDIC).translate(_EXTENDED_ARABIC_INDIC)
    text = (
        text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا")
        .replace("ى", "ي").replace("ئ", "ي").replace("ؤ", "و")
        .replace("ة", "ه")
    )
    text = text.translate(PUNCT_TABLE)
    text = re.sub(r"\s+", " ", text)
    text = text.strip().lower()
    if not keep_digits:
        text = re.sub(r"\d", "", text)
    return text


def tokens(text: str, *, drop_stopwords: bool = False) -> list[str]:
    norm = normalize_arabic(text)
    toks = [t for t in norm.split(" ") if t]
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS and len(t) > 1]
    return toks


def normalize_for_wer(text: str) -> str:
    """Aggressive normalisation used by WER/CER so spelling variants do not count as errors."""
    norm = normalize_arabic(text, keep_digits=False)
    norm = re.sub(r"[^\w\s\u0621-\u064A]", " ", norm, flags=re.UNICODE)
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def is_negated(token_list: list[str], index: int, window: int = 2) -> bool:
    """True when a negation particle sits within `window` tokens before index."""
    start = max(0, index - window)
    for tok in token_list[start:index]:
        if tok in NEGATION_TOKENS or tok.endswith("ش") and tok.startswith("ما"):
            return True
    return False


def word_variants(word: str) -> set[str]:
    """A word plus its definite-article-stripped form (الفاتورة -> فاتورة)."""
    variants = {word}
    if len(word) > 4 and word.startswith("ال"):
        variants.add(word[2:])
    return variants


def contains_any(normalized_text: str, terms: list[str]) -> list[str]:
    """Return the terms found as whole words in already-normalised text."""
    text_words: set[str] = set()
    for word in normalized_text.split():
        text_words |= word_variants(word)
    found: list[str] = []
    for term in terms:
        norm_term = normalize_arabic(term)
        if norm_term and word_variants(norm_term) & text_words:
            found.append(term)
    return found


def count_occurrences(normalized_text: str, term: str) -> int:
    norm_term = normalize_arabic(term)
    if not norm_term:
        return 0
    return len(re.findall(rf"(?<!\w){re.escape(norm_term)}(?!\w)", normalized_text))


def fuzzy_term_hits(normalized_text: str, terms: list[str], *, threshold: float = 0.85) -> list[str]:
    """Whole-word match first (with definite-article tolerance), then an ASR-tolerant match.

    Whisper often writes a word one letter off (فاتورة -> الفتورة). Exact matching
    would drop it; a difflib ratio of 0.85 catches those without matching unrelated
    words. Terms shorter than four characters are matched exactly only.
    """
    from difflib import SequenceMatcher

    words = normalized_text.split()
    if not words:
        return []
    variants: set[str] = set()
    for word in words:
        variants |= word_variants(word)
    found: list[str] = []
    for term in terms:
        norm_term = normalize_arabic(term)
        if not norm_term:
            continue
        if word_variants(norm_term) & variants:
            found.append(term)
            continue
        if len(norm_term) < 4:
            continue
        for variant in variants:
            if abs(len(variant) - len(norm_term)) > 2:
                continue
            if SequenceMatcher(None, variant, norm_term).ratio() >= threshold:
                found.append(term)
                break
    return found
