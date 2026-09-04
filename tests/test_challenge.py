"""Active challenge-response.

This exists because passive detection is weak where it matters - 34.12% cross-dataset on
telephony, 1.0% of cloned calls reaching 90% confidence. So the failure modes that matter
here are the ones that would make the workaround useless without raising: a predictable
challenge an attacker can pre-render, a content score that measures transcription style
rather than what was said, and a verdict that reads as a calibrated probability when
nothing was ever fitted.
"""

from __future__ import annotations

import numpy as np
import pytest

from kavach.audio.io import TARGET_SR
from kavach.audio.vad import Segment
from kavach.challenge.prompts import (
    Challenge,
    digit_challenge,
    new_challenge,
    word_challenge,
)
from kavach.challenge.verify import (
    CONTENT_PASS,
    HUMAN_ONSET_MAX_S,
    normalise,
    sequence_score,
    verify,
)


class StubVad:
    """Speech starting at a known offset, so onset can be asserted exactly."""

    def __init__(self, onset_s: float | None):
        self.onset_s = onset_s

    def segment(self, audio, rate):
        if self.onset_s is None:
            return type("R", (), {"speech": []})()
        seg = Segment(int(self.onset_s * TARGET_SR), int((self.onset_s + 1.0) * TARGET_SR),
                      TARGET_SR)
        return type("R", (), {"speech": [seg]})()


def audio(seconds: float = 4.0) -> np.ndarray:
    return np.zeros(int(seconds * TARGET_SR), dtype=np.float32)


# -- the challenge must be unguessable -------------------------------------------------


def test_challenges_do_not_repeat():
    """An attacker who can predict the challenge pre-renders the answer, and the whole
    mechanism is worthless. Generation uses secrets, not random."""
    seen = {digit_challenge(6).expected for _ in range(200)}
    assert len(seen) > 150, "digit challenges are repeating far too often"


def test_a_challenge_carries_what_a_correct_answer_looks_like():
    c = digit_challenge(5)
    assert len(c.expected) == 5
    assert c.expected.isdigit()
    assert c.spoken_length == 5
    assert c.expected not in c.prompt, "the prompt spaces the digits for reading aloud"
    assert " ".join(c.expected) in c.prompt


@pytest.mark.parametrize("length", [2, 11, 0, -1])
def test_an_unusable_digit_length_is_refused(length):
    with pytest.raises(ValueError, match="length"):
        digit_challenge(length)


def test_word_challenges_exist_for_variety():
    c = word_challenge(3)
    assert len(c.expected.split()) == 3
    assert c.kind == "words"


def test_an_unknown_challenge_kind_is_refused():
    with pytest.raises(ValueError, match="unknown challenge kind"):
        new_challenge("riddles")


# -- content scoring must measure the answer, not the transcriber ----------------------


@pytest.mark.parametrize("raw", ["4 7 2 9 1", "four seven two nine one", "47291",
                                 "Four, seven, two, nine, one.", "for seven too nine one"])
def test_every_way_whisper_writes_digits_normalises_the_same(raw):
    """Whisper returns numerals, words, or a mix for identical speech. Without this the
    content score would grade transcription style rather than the caller."""
    assert normalise(raw, "digits") == "47291"


def test_a_perfect_answer_scores_one():
    assert sequence_score("47291", "47291", "digits") == pytest.approx(1.0)


def test_one_misheard_digit_in_five_still_passes():
    """An 8 kHz line mishears digits. Failing a caller for one wrong digit blames them
    for the channel."""
    score = sequence_score("47291", "47391", "digits")
    assert score == pytest.approx(0.8)
    assert score >= CONTENT_PASS


def test_a_different_answer_fails():
    assert sequence_score("47291", "13856", "digits") < 0.5


def test_an_empty_answer_scores_zero():
    assert sequence_score("47291", "", "digits") == 0.0


def test_words_are_scored_as_words_not_letters():
    assert sequence_score("harbour lantern", "harbour lantern", "words") == pytest.approx(1.0)
    assert sequence_score("harbour lantern", "harbour compass", "words") == pytest.approx(0.5)


# -- the verdict -----------------------------------------------------------------------


def challenge() -> Challenge:
    return Challenge(kind="digits", prompt="read: 4 7 2 9 1", expected="47291",
                     spoken_length=5)


def test_a_prompt_human_answer_passes():
    r = verify(challenge(), audio(), vad=StubVad(0.6), transcript="four seven two nine one")
    assert r.verdict == "PASSED"
    assert r.content_score == pytest.approx(1.0)
    assert r.onset_plausible is True
    assert r.reasons == []


def test_a_correct_but_slow_answer_is_suspicious_not_passed():
    """The case that catches a live synthesis pipeline: it can produce the right content,
    but accepting text, running inference and playing the result takes seconds."""
    r = verify(challenge(), audio(8.0), vad=StubVad(4.2), transcript="4 7 2 9 1")
    assert r.verdict == "SUSPICIOUS"
    assert r.onset_plausible is False
    assert any("after the prompt" in reason for reason in r.reasons)


def test_a_wrong_answer_fails_however_fast_it_arrives():
    """A pre-rendered clone cannot answer an unpredictable question at all."""
    r = verify(challenge(), audio(), vad=StubVad(0.4), transcript="one one one one one")
    assert r.verdict == "FAILED"
    assert any("against" in reason for reason in r.reasons)


def test_silence_fails_rather_than_scoring_zero_latency():
    r = verify(challenge(), audio(), vad=StubVad(None), transcript="")
    assert r.verdict == "FAILED"
    assert r.onset_s is None
    assert r.onset_plausible is None
    assert any("no speech" in reason for reason in r.reasons)


def test_a_perfect_answer_in_a_synthetic_voice_is_still_flagged():
    """Real-time voice conversion answers correctly and quickly. Challenge-response does
    not defeat it; the passive score is the only thing that speaks to that case."""
    r = verify(challenge(), audio(), vad=StubVad(0.6), passive_risk=0.88,
               transcript="47291")
    assert r.verdict == "SUSPICIOUS"
    assert any("response audio itself" in reason for reason in r.reasons)


def test_a_low_passive_risk_does_not_downgrade_a_good_answer():
    r = verify(challenge(), audio(), vad=StubVad(0.6), passive_risk=0.10,
               transcript="47291")
    assert r.verdict == "PASSED"


def test_an_answer_that_starts_before_the_prompt_could_be_understood_is_flagged():
    r = verify(challenge(), audio(), vad=StubVad(0.02), transcript="47291")
    assert r.onset_plausible is False
    assert r.verdict == "SUSPICIOUS"


# -- the result must not read as a calibrated probability -------------------------------


def test_the_result_reports_components_rather_than_one_blended_score():
    """No labelled corpus of challenge responses exists, so no fusion was fitted. The
    three measurements are reported separately and the verdict is a documented rule."""
    r = verify(challenge(), audio(), vad=StubVad(0.6), passive_risk=0.3, transcript="47291")
    d = r.as_dict()
    assert {"content_score", "onset_s", "passive_risk", "verdict", "reasons"} <= set(d)
    assert d["verdict"] in {"PASSED", "SUSPICIOUS", "FAILED"}
    assert not any(k in d for k in ("probability", "confidence", "score"))


def test_every_negative_verdict_explains_itself():
    for kwargs in (
        {"vad": StubVad(4.2), "transcript": "47291"},
        {"vad": StubVad(0.6), "transcript": "11111"},
        {"vad": StubVad(None), "transcript": ""},
    ):
        r = verify(challenge(), audio(8.0), **kwargs)
        assert r.verdict != "PASSED"
        assert r.reasons, "a caller told 'suspicious' deserves the reason"


def test_the_human_window_is_stated_not_implied():
    assert 0.0 < HUMAN_ONSET_MAX_S < 10.0
    r = verify(challenge(), audio(8.0), vad=StubVad(HUMAN_ONSET_MAX_S + 0.5),
               transcript="47291")
    assert f"{HUMAN_ONSET_MAX_S:.1f}s" in " ".join(r.reasons)


# -- an answer surrounded by ordinary speech -------------------------------------------


def test_a_prefaced_answer_still_scores_full_marks():
    """People do not answer in bare digits, and `normalise` maps spoken homophones, so a
    preamble contributes stray digits of its own: measured on real speech, twenty seconds
    of unrelated prose normalised to "24" purely from the words *for* and *to*. Anchored
    matching would count those as insertions and fail a correct answer."""
    heard = normalise("Sure, it's four seven two nine one, okay?", "digits")
    assert sequence_score("47291", heard, "digits") == pytest.approx(1.0)


def test_a_trailing_confirmation_does_not_penalise_the_answer():
    heard = normalise("four seven two nine one. Did you get that, or shall I repeat?",
                      "digits")
    assert sequence_score("47291", heard, "digits") >= CONTENT_PASS


def test_free_matching_does_not_let_a_wrong_answer_through():
    """The relaxation must not become "some digits appeared somewhere"."""
    heard = normalise("I think it was one three eight five six", "digits")
    assert sequence_score("47291", heard, "digits") < CONTENT_PASS


def test_a_long_unrelated_transcript_does_not_accidentally_match():
    heard = normalise(
        "Every morning the city slowly wakes up as sunlight slips between the buildings "
        "and the streets begin to fill with people rushing toward work for the day",
        "digits",
    )
    assert sequence_score("47291", heard, "digits") < CONTENT_PASS


def test_a_prefaced_answer_passes_end_to_end():
    r = verify(challenge(), audio(), vad=StubVad(0.7),
               transcript="Yeah sure, that's four seven two nine one.")
    assert r.verdict == "PASSED"


# -- the microphone hearing the prompt --------------------------------------------------


def test_a_recording_that_captured_the_prompt_is_invalid_not_passed():
    """The bug the auto-speak flow introduced: the page reads the challenge over the
    speakers with echo cancellation off, the microphone records it, and the digits are in
    the answer before the caller says a word - so content scores ~100% and everything
    passes. Silently passing is far worse than refusing to score."""
    r = verify(challenge(), audio(), vad=StubVad(0.5),
               transcript="Please read these digits back to me: 4 7 2 9 1. 4 7 2 9 1")
    assert r.verdict == "INVALID"
    assert any("headphones" in reason for reason in r.reasons)


def test_an_echoed_prompt_is_flagged_even_though_the_content_looks_perfect():
    r = verify(challenge(), audio(), vad=StubVad(0.5),
               transcript="read these digits back to me four seven two nine one")
    assert r.content_score == pytest.approx(1.0), "content really does look perfect"
    assert r.verdict == "INVALID", "and that is exactly why it must not pass"


def test_a_clean_answer_is_not_mistaken_for_an_echo():
    r = verify(challenge(), audio(), vad=StubVad(0.6),
               transcript="four seven two nine one")
    assert r.verdict == "PASSED"


def test_an_answer_mentioning_digits_casually_is_not_an_echo():
    """The markers are prompt phrasing, not the word 'digits'. A caller saying 'the digits
    are four seven two nine one' must still pass."""
    r = verify(challenge(), audio(), vad=StubVad(0.6),
               transcript="the digits are four seven two nine one")
    assert r.verdict == "PASSED"
