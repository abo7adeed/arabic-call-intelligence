from app.asr.base import TranscriptSegment
from app.nlp.complaint import detect_complaint
from app.nlp.intent import classify_intent
from app.nlp.pipeline import NLPAnalyzer
from app.nlp.quality import agent_indicators, compliance_checks
from app.nlp.sentiment import analyze_sentiment
from app.nlp.summarize import extractive_summary
from app.nlp.topics import extract_topics

ROLES = {"S1": "agent", "S2": "customer"}


def seg(i, start, end, text, speaker=None):
    return TranscriptSegment(i, start, end, text, speaker)


def test_negative_sentiment_detected():
    result = analyze_sentiment([seg(0, 0, 3, "أنا مش راضي خالص والخدمة سيئة")])
    assert result.value == "negative"
    assert result.confidence is not None
    assert result.evidence.terms


def test_positive_sentiment_detected():
    result = analyze_sentiment([seg(0, 0, 3, "شكرا جدا، الخدمة ممتازة")])
    assert result.value == "positive"


def test_negation_flips_polarity():
    positive = analyze_sentiment([seg(0, 0, 2, "الخدمة كويسة")])
    negated = analyze_sentiment([seg(0, 0, 2, "الخدمة مش كويسة")])
    assert positive.value == "positive"
    assert negated.value == "negative"


def test_sentiment_without_terms_is_neutral_and_says_so():
    result = analyze_sentiment([seg(0, 0, 2, "الرقم هو 01012345678")])
    assert result.value == "neutral"
    assert result.notes


def test_intent_billing_from_asr_typo():
    result = classify_intent([seg(0, 0, 5, "الفتورة بتاعة الشهر ده غلط والمبلغ كبير")])
    assert result.value == "billing_invoice"
    assert result.kind == "interpreted"


def test_intent_cancellation():
    result = classify_intent([seg(0, 0, 4, "عايز ألغي الاشتراك وأوقف الخدمة")])
    assert result.value == "cancellation"


def test_intent_other_when_nothing_matches():
    result = classify_intent([seg(0, 0, 3, "السلام عليكم ورحمة الله")])
    assert result.value == "other"
    assert result.confidence is not None


def test_complaint_detection_with_escalation():
    result = detect_complaint([seg(0, 0, 6, "استنيت أسبوع ومحدش رد، وهشتكي للمدير")])
    assert result.value is True
    assert result.details["escalation_detected"] is True


def test_no_complaint_in_plain_call():
    result = detect_complaint([seg(0, 0, 4, "عايز أعرف مواعيد العمل بكرة")])
    assert result.value is False


def test_topics_bucket_billing():
    result = extract_topics([seg(0, 0, 5, "الفاتورة والمبلغ والخصم على الحساب")])
    assert "billing" in result.value


def test_agent_indicators_with_roles():
    segments = [
        seg(0, 0, 3, "السلام عليكم معاك خدمة العملاء", "S1"),
        seg(1, 3, 9, "الفاتورة غلط", "S2"),
        seg(2, 9, 14, "آسف يا فندم، هحلها وهبعتلك رد خلال 24 ساعة", "S1"),
    ]
    result = agent_indicators(segments, roles=ROLES)
    assert result.details["greeting"]["present"] is True
    assert result.details["apology_count"] == 1
    assert result.details["agent_talk_ratio"] > 0
    assert result.details["scope"] == "agent_turns"


def test_agent_indicators_without_roles_says_so():
    result = agent_indicators([seg(0, 0, 3, "السلام عليكم")])
    assert result.details["scope"] == "all_turns"
    assert "roles unknown" in (result.notes or "")


def test_compliance_flags_missing_timeline():
    segments = [
        seg(0, 0, 3, "السلام عليكم معاك خدمة العملاء", "S1"),
        seg(1, 3, 8, "هبعتلك التصحيح", "S1"),
    ]
    indicators = agent_indicators(segments, roles=ROLES)
    compliance = compliance_checks(segments, roles=ROLES, agent_indicators_result=indicators.details)
    codes = [v["code"] for v in compliance.value]
    assert "commitment_without_timeline" in codes


def test_compliance_flags_agent_profanity():
    segments = [seg(0, 0, 3, "كلامك غبي جدا", "S1"), seg(1, 3, 5, "معلش", "S2")]
    indicators = agent_indicators(segments, roles=ROLES)
    compliance = compliance_checks(segments, roles=ROLES, agent_indicators_result=indicators.details)
    assert any(v["code"] == "agent_profanity" for v in compliance.value)


def test_summary_is_extractive_and_quotes_transcript():
    segments = [
        seg(0, 0, 3, "السلام عليكم", "S1"),
        seg(1, 3, 9, "الفاتورة غلط والمبلغ اتخصم مرتين", "S2"),
        seg(2, 9, 14, "هبعتلك تصحيح الفاتورة خلال 48 ساعة", "S1"),
    ]
    result = extractive_summary(segments, roles=ROLES)
    assert "الفاتورة" in result.value
    assert result.kind == "detected"


def test_full_nlp_pipeline_reports_methods():
    segments = [
        seg(0, 0, 3, "السلام عليكم معاك خدمة العملاء", "S1"),
        seg(1, 3, 9, "الفاتورة غلط وأنا مش راضي", "S2"),
        seg(2, 9, 14, "آسف، هحلها خلال 24 ساعة", "S1"),
    ]
    result = NLPAnalyzer().analyze(segments, roles=ROLES)
    for key in ("sentiment", "intent", "topics", "complaint", "agent_indicators", "compliance", "summary"):
        assert key in result
        assert result[key]["method"]
        assert result[key]["kind"] in ("detected", "interpreted")
    assert "sentiment_customer" in result
    assert result["sentiment_customer"]["value"] in ("negative", "neutral")


def test_nlp_without_roles_has_no_customer_sentiment():
    result = NLPAnalyzer().analyze([seg(0, 0, 3, "الفاتورة غلط")])
    assert "sentiment_customer" not in result
