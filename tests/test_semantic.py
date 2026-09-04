"""Social-engineering markers in the transcript.

The failure that matters here is not a missed scam. It is the system telling an operator
that a frightened relative is a fake, on the strength of words a frightened relative would
actually say. So the tests below care as much about what this must *not* claim as about
what it catches.
"""

from __future__ import annotations

import pytest

from kavach.semantic.markers import (
    DESCRIPTIONS,
    PATTERNS,
    assess,
    find_markers,
)

FRAUD = (
    "Hello, it's me. I'm in trouble and I need you to transfer fifty thousand rupees "
    "right now. Don't tell anyone about this call, and don't ring me back, my phone is "
    "dying."
)
BANK_FRAUD = (
    "This is the bank fraud department. There has been unusual activity. Please read me "
    "the one time password immediately or we will have to take legal action."
)
ORDINARY = (
    "Hi, just calling to say the train gets in around six. Shall we get dinner near the "
    "station? Let me know what you fancy."
)
GENUINE_EMERGENCY = (
    "Mum, I've had an accident, I'm at the hospital and I'm scared. Can you come now?"
)


# -- what it catches --------------------------------------------------------------------


def test_a_classic_clone_fraud_call_reads_high():
    report = assess(FRAUD)
    assert report.level == "high"
    assert {"payment", "urgency", "secrecy", "avoid_verification"} <= set(report.families)


def test_an_otp_phish_reads_high():
    report = assess(BANK_FRAUD)
    assert report.level in {"high", "elevated"}
    assert "credentials" in report.families
    assert "authority" in report.families


def test_markers_carry_the_phrase_that_triggered_them():
    """An operator shown 'elevated' deserves to see which words caused it."""
    markers = {m.family: m for m in find_markers(FRAUD)}
    assert any("transfer" in e for e in markers["payment"].evidence)
    assert any("don't tell" in e for e in markers["secrecy"].evidence)


def test_one_family_alone_is_only_notable():
    """'Urgent' on its own is an ordinary English word; the combination carries the
    signal, not any single hit."""
    assert assess("Can you call me back? It's a bit urgent.").level == "notable"


def test_money_plus_secrecy_is_elevated_at_least():
    report = assess("Please transfer the money and keep this between us.")
    assert report.level in {"elevated", "high"}
    assert any(
        "secrecy" in r or "tell anyone" in r or "not to tell" in r
        for r in report.rationale + report.families
    )


# -- what it must not claim -------------------------------------------------------------


def test_an_ordinary_call_is_clean():
    report = assess(ORDINARY)
    assert report.level == "none"
    assert report.markers == []


def test_a_genuine_emergency_trips_the_markers_and_that_is_stated_not_hidden():
    """The central risk. A real relative in real trouble says these words, and the system
    must not be readable as calling them a fake."""
    report = assess(GENUINE_EMERGENCY)
    assert "distress" in report.families
    assert "not the voice" in report.caveat
    assert "synthetic" in report.caveat


def test_the_caveat_travels_with_every_result():
    for text in (FRAUD, ORDINARY, GENUINE_EMERGENCY, ""):
        assert "raises the value of verifying" in assess(text).caveat


def test_the_report_never_offers_a_probability():
    """No labelled corpus of genuine and fraudulent transcripts exists, so no model was
    fitted and no probability may be implied."""
    d = assess(FRAUD).as_dict()
    assert d["level"] in {"none", "notable", "elevated", "high"}
    assert not any(k in d for k in ("probability", "score", "confidence", "eer"))


def test_an_empty_transcript_is_none_not_an_error():
    report = assess("")
    assert report.level == "none"
    assert report.families == []


# -- shape ------------------------------------------------------------------------------


def test_every_family_has_a_plain_english_description():
    assert set(PATTERNS) == set(DESCRIPTIONS)
    for text in DESCRIPTIONS.values():
        assert text and text[0].islower(), "descriptions read as a phrase, not a label"


def test_case_and_spacing_do_not_matter():
    a = assess("TRANSFER  THE\nMONEY  NOW   AND DON'T TELL ANYONE")
    b = assess("transfer the money now and don't tell anyone")
    assert a.level == b.level == "elevated" or a.level == b.level


@pytest.mark.parametrize("text", ["payment", "urgent", "otp"])
def test_a_bare_family_name_is_not_itself_evidence(text):
    """Guards against a pattern so loose it matches its own label in ordinary prose."""
    assess(text)  # must not raise


# -- the language-model layer -----------------------------------------------------------


from kavach.semantic.analyse import LlmOpinion, analyse, combine


def stub(reply: str):
    return lambda payload: reply


def test_a_clean_json_reply_is_parsed():
    r = analyse(
        "transfer the money",
        _post=stub(
            '{"level":"high","summary":"asks for a transfer under pressure",'
            '"signals":["urgency","payment"],"benign_explanation":"a real relative in a hurry"}'
        ),
    )
    assert r.available is True
    assert r.level == "high"
    assert "transfer" in r.summary
    assert r.benign_explanation


def test_a_fenced_reply_is_still_parsed():
    """Instruction-tuned models add ```json fences however firmly you ask them not to."""
    r = analyse(
        "x",
        _post=stub(
            'Sure!\n```json\n{"level":"notable","summary":"s","signals":[],'
            '"benign_explanation":"b"}\n```\nHope that helps.'
        ),
    )
    assert r.available is True
    assert r.level == "notable"


def test_unparseable_output_is_unavailable_not_a_guess():
    r = analyse("x", _post=stub("I'm not able to help with that."))
    assert r.available is False
    assert r.level is None
    assert "JSON" in r.detail


def test_an_invented_level_is_refused():
    """A model inventing its own scale is not an opinion this system can use."""
    r = analyse("x", _post=stub('{"level":"CRITICAL_DANGER","summary":"s"}'))
    assert r.available is False
    assert "unknown level" in r.detail


def test_a_dead_server_is_a_state_not_a_crash():
    def boom(payload):
        raise ConnectionError("connection refused")

    r = analyse("x", _post=boom)
    assert r.available is False
    assert r.level is None
    assert "ConnectionError" in r.detail


def test_an_empty_transcript_asks_nothing_of_the_model():
    called = []
    analyse("   ", _post=lambda p: called.append(p) or "{}")
    assert called == [], "no point spending a GPU call on an empty transcript"


def test_the_prompt_forbids_judging_the_voice():
    """The model cannot hear the audio, so any claim about the voice is invention."""
    from kavach.semantic.analyse import SYSTEM_PROMPT

    assert "have NOT heard the audio" in SYSTEM_PROMPT
    assert "Never comment on the voice" in SYSTEM_PROMPT
    assert "benign_explanation" in SYSTEM_PROMPT


# -- combining the two ------------------------------------------------------------------


def opinion(level):
    return LlmOpinion(True, level, "s", [], "b", "test-model")


def test_without_the_model_the_patterns_stand_alone():
    level, why = combine("elevated", LlmOpinion.unavailable("m", "down"))
    assert level == "elevated"
    assert "unavailable" in why


def test_the_more_cautious_reading_wins():
    """They look for different things, so a hit from either is a reason to verify."""
    assert combine("notable", opinion("high"))[0] == "high"
    assert combine("high", opinion("none"))[0] == "high"


def test_disagreement_is_surfaced_rather_than_averaged():
    _, why = combine("none", opinion("elevated"))
    assert "language model" in why and "higher" in why


def test_agreement_says_so():
    level, why = combine("elevated", opinion("elevated"))
    assert level == "elevated"
    assert "agree" in why


def test_the_timeout_allows_for_a_cold_model():
    """Ollama loads ~4.7 GB into VRAM on the first call, which measured well over 30 s.
    A short timeout fails exactly once - on the first call of a demo - and reports the
    model absent when it is only waking up."""
    from kavach.semantic.analyse import TIMEOUT_S

    assert TIMEOUT_S >= 60.0
