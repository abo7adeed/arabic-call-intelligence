"""Topic extraction: frequency of content words plus domain buckets."""
from __future__ import annotations

from collections import Counter

from app.asr.base import TranscriptSegment
from app.nlp.base import ComponentResult, Evidence
from app.nlp.lexicons import TOPIC_BUCKETS
from app.nlp.text import STOPWORDS, fuzzy_term_hits, normalize_arabic, tokens

METHOD = "tf-bucket-topics-v1"


def extract_topics(segments: list[TranscriptSegment], *, max_terms: int = 10) -> ComponentResult:
    counter: Counter[str] = Counter()
    buckets: Counter[str] = Counter()
    bucket_terms: dict[str, list[str]] = {}

    for seg in segments:
        for tok in tokens(seg.text, drop_stopwords=True):
            if len(tok) < 3 or tok.isdigit():
                continue
            counter[tok] += 1
        text = normalize_arabic(seg.text)
        for bucket, terms in TOPIC_BUCKETS.items():
            for term in fuzzy_term_hits(text, terms):
                buckets[bucket] += 1
                bucket_terms.setdefault(bucket, [])
                if term not in bucket_terms[bucket]:
                    bucket_terms[bucket].append(term)

    # simple bigrams for slightly more readable phrases
    bigrams: Counter[str] = Counter()
    for seg in segments:
        toks = [t for t in tokens(seg.text, drop_stopwords=True) if len(t) > 2]
        for a, b in zip(toks, toks[1:]):
            if a in STOPWORDS or b in STOPWORDS:
                continue
            bigrams[f"{a} {b}"] += 1

    top_terms = [{"term": term, "count": count} for term, count in counter.most_common(max_terms)]
    top_phrases = [{"phrase": phrase, "count": count} for phrase, count in bigrams.most_common(5) if count > 1]
    top_buckets = [
        {"topic": bucket, "mentions": count, "terms": bucket_terms.get(bucket, [])[:6]}
        for bucket, count in buckets.most_common()
    ]

    evidence = Evidence(terms=[b["topic"] for b in top_buckets])
    return ComponentResult(
        value=[b["topic"] for b in top_buckets] or ["general"],
        method=METHOD,
        kind="detected",
        confidence=None,
        evidence=evidence,
        notes="term frequency after stopword removal; not a topic model",
        details={"top_terms": top_terms, "top_phrases": top_phrases, "buckets": top_buckets},
    )
