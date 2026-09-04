"""Generating a challenge the attacker could not have prepared for.

Passive detection degrades badly on telephony - 34.12% cross-dataset EER, and only 1.0%
of cloned calls reach 90% confidence through a phone. That is the measured weakness this
module exists to work around rather than apologise for: if the audio will not tell us,
make the caller do something.

**The threat model, stated precisely, because the value of this depends entirely on it.**

1. *Pre-rendered clone.* The attacker prepared audio in advance. It cannot answer an
   unpredictable question at all, so content alone defeats it.
2. *Live synthesis pipeline.* The attacker types a reply and TTS renders it in the
   victim's voice. It can answer correctly, but typing plus inference plus playback adds
   seconds, and that shows in response latency.
3. *Real-time voice conversion.* The attacker speaks and their voice is converted live.
   This answers correctly **and** quickly. **Challenge-response does not defeat it.**
   Only the passive detector speaks to that case, and it is weak on telephony - so this
   module narrows the gap, it does not close it.

The challenge must be unpredictable, short enough to say in one breath, and unambiguous
under ASR on an 8 kHz line. Digits are the workhorse: a closed vocabulary, robust to
telephony bandwidth, and trivially scorable as a sequence. Word challenges exist for
variety in a demo, but digits are what a deployment should use.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass

# Spoken forms, because ASR returns words for digits about as often as numerals and the
# comparison has to normalise both to the same thing.
DIGIT_WORDS = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "one": "1",
    "two": "2",
    "to": "2",
    "too": "2",
    "three": "3",
    "four": "4",
    "for": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "ate": "8",
    "nine": "9",
}

# Deliberately excludes digits whose telephony-band confusions are worst. Measured
# confusions on narrowband ASR cluster on five/nine and one/nine; keeping all ten and
# scoring per-digit is more honest than pretending a curated subset is unbiased, so the
# full set is used and near-misses are reported rather than hidden.
DIGITS = "0123456789"

WORD_BANK = [
    "harbour",
    "lantern",
    "compass",
    "thistle",
    "marble",
    "orchard",
    "cinder",
    "velvet",
    "kestrel",
    "quarry",
    "saffron",
    "trellis",
]


@dataclass(frozen=True)
class Challenge:
    """One thing to ask the caller, plus what a correct answer looks like."""

    kind: str
    prompt: str
    expected: str  # normalised form the response is compared against
    spoken_length: int  # tokens the caller must produce, for latency expectations

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "prompt": self.prompt,
            "expected": self.expected,
            "spoken_length": self.spoken_length,
        }


def digit_challenge(length: int = 5) -> Challenge:
    """A random digit string. `secrets`, not `random`: an attacker who can predict the
    challenge can pre-render the answer, which defeats the entire mechanism."""
    if not 3 <= length <= 10:
        raise ValueError(f"digit challenge length must be 3-10, got {length}")
    digits = "".join(secrets.choice(DIGITS) for _ in range(length))
    spaced = " ".join(digits)
    return Challenge(
        kind="digits",
        prompt=f"Please read these digits back to me: {spaced}",
        expected=digits,
        spoken_length=length,
    )


def word_challenge(count: int = 3) -> Challenge:
    """Uncommon words, for variety. Weaker than digits under narrowband ASR."""
    if not 2 <= count <= 5:
        raise ValueError(f"word challenge length must be 2-5, got {count}")
    words = [secrets.choice(WORD_BANK) for _ in range(count)]
    return Challenge(
        kind="words",
        prompt=f"Please repeat these words back to me: {', '.join(words)}",
        expected=" ".join(words),
        spoken_length=count,
    )


def new_challenge(kind: str = "digits", length: int | None = None) -> Challenge:
    if kind == "digits":
        return digit_challenge(length or 5)
    if kind == "words":
        return word_challenge(length or 3)
    raise ValueError(f"unknown challenge kind {kind!r}; expected 'digits' or 'words'")
