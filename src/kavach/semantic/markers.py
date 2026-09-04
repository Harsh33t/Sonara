"""Social-engineering markers in what the caller actually says.

Every other signal in Kavach asks *how the voice was made*. This one asks *what is being
requested*, and it is the only signal an 8 kHz codec cannot touch: compression destroys
vocoder artifacts, and leaves meaning entirely intact. That matters because telephony is
where the artifact detector is weakest - 34.12% cross-dataset EER, 1.0% of cloned calls
reaching 90% confidence.

**This does not detect synthesis, and must never be reported as if it does.** A real
daughter in real trouble, calling from a hospital and asking for money urgently, trips
every marker here. So does the fraud. The markers say "this request has the shape that
warrants verification", never "this voice is fake" - and because the same person may be
genuine, the output raises the value of a verification step rather than accusing anyone.
That is the same rule the whole system runs on, applied to language.

Deterministic and dependency-free by design. The LLM layer in `analyse.py` is better at
nuance and is also unavailable, slow, or wrong sometimes; this layer always answers, is
unit-testable against fixed phrases, and gives the model's judgement something to be
checked against.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Each family is a category of pressure that fraud calls apply and ordinary calls rarely
# combine. Individually they are unremarkable - "urgent" is a normal English word. It is
# the *combination* that carries signal, which is why the rule below counts families
# rather than hits.
PATTERNS: dict[str, tuple[str, ...]] = {
    "payment": (
        r"\btransfer(?:ring|red)?\b",
        r"\bsend (?:me )?(?:the )?money\b",
        r"\bwire\b",
        r"\bpay(?:ment)?\b",
        r"\bupi\b",
        r"\bgift card\b",
        r"\bbitcoin\b|\bcrypto\b",
        r"\b(?:rs\.?|inr|₹|\$|£)\s?\d",
        r"\b\d+\s?(?:thousand|lakh|crore|k)\b",
        r"\baccount number\b",
        r"\bifsc\b",
    ),
    "urgency": (
        r"\bright now\b",
        r"\bimmediately\b",
        r"\burgent(?:ly)?\b",
        r"\bquickly\b",
        r"\bno time\b",
        r"\bbefore .{0,20}(?:closes|expires|too late)\b",
        r"\bwithin (?:the next )?(?:\d+|a few) (?:minutes|hours)\b",
        r"\bhurry\b",
        r"\blast chance\b",
    ),
    "secrecy": (
        r"\bdon'?t tell\b",
        r"\bdo not tell\b",
        r"\bbetween (?:you and me|us)\b",
        r"\bkeep (?:this|it) (?:quiet|secret|between)\b",
        r"\bdon'?t mention\b",
        r"\bnobody (?:else )?(?:needs to|should) know\b",
    ),
    "credentials": (
        r"\botp\b",
        r"\bone[- ]time (?:password|code|pin)\b",
        r"\bpin\b",
        r"\bcvv\b",
        r"\bpassword\b",
        r"\bverification code\b",
        r"\bread (?:me |out )?the code\b",
    ),
    "authority": (
        r"\bthis is the bank\b",
        r"\bfrom the bank\b",
        r"\bpolice\b",
        r"\bcustoms\b",
        r"\bincome tax\b",
        r"\bcyber ?crime\b",
        r"\barrest(?:ed|ing|_warrant)?\b",
        r"\blegal action\b",
        r"\bfraud department\b",
    ),
    "distress": (
        r"\bin trouble\b",
        r"\baccident\b",
        r"\bhospital\b",
        r"\bemergency\b",
        r"\bstranded\b",
        r"\bi(?:'|')?m scared\b",
        r"\bplease help me\b",
    ),
    "avoid_verification": (
        r"\bdon'?t (?:call|ring) (?:me |them )?back\b",
        r"\bcan'?t talk long\b",
        r"\bno time to (?:check|verify|confirm)\b",
        r"\bmy phone (?:is )?(?:dying|broken)\b",
        r"\bthis is a (?:different|new) number\b",
        r"\bdon'?t hang up\b",
    ),
}

# What a family means to someone reading the transcript, in their words not the system's.
DESCRIPTIONS = {
    "payment": "asks for money or account details",
    "urgency": "presses for immediate action",
    "secrecy": "asks the caller not to tell anyone",
    "credentials": "asks for a code, PIN or password",
    "authority": "claims to be a bank or an official body",
    "distress": "describes an emergency",
    "avoid_verification": "discourages checking or calling back",
}

# Families that are damning in combination rather than alone. Asking for money is normal;
# asking for money while discouraging verification and requesting secrecy is not.
HIGH_RISK_PAIRS = (
    ("payment", "secrecy"),
    ("payment", "avoid_verification"),
    ("credentials", "urgency"),
    ("credentials", "authority"),
    ("payment", "credentials"),
)


@dataclass
class Marker:
    family: str
    description: str
    evidence: list[str] = field(default_factory=list)


@dataclass
class MarkerReport:
    """What the transcript asks for, and how unusual that combination is."""

    markers: list[Marker]
    families: list[str]
    level: str  # none | notable | elevated | high
    rationale: list[str]
    caveat: str = (
        "This describes the request, not the voice. A genuine caller in a real emergency "
        "trips the same markers, so this raises the value of verifying who is calling - "
        "it is never evidence that a voice is synthetic."
    )

    def as_dict(self) -> dict:
        return {
            "markers": [
                {"family": m.family, "description": m.description, "evidence": m.evidence}
                for m in self.markers
            ],
            "families": self.families,
            "level": self.level,
            "rationale": self.rationale,
            "caveat": self.caveat,
        }


def find_markers(transcript: str) -> list[Marker]:
    """Every family present in the transcript, with the phrases that triggered it."""
    text = " ".join(transcript.lower().split())
    found: list[Marker] = []
    for family, patterns in PATTERNS.items():
        evidence: list[str] = []
        for pattern in patterns:
            for match in re.finditer(pattern, text):
                phrase = match.group(0).strip()
                if phrase and phrase not in evidence:
                    evidence.append(phrase)
        if evidence:
            found.append(Marker(family, DESCRIPTIONS[family], evidence[:4]))
    return found


def assess(transcript: str) -> MarkerReport:
    """Rule over the families present. A rule, and labelled as one.

    There is no labelled corpus of genuine and fraudulent call transcripts here, so there
    is no fitted model and no probability. Counting families and naming the combinations
    that matter is defensible and inspectable; a number invented from an unfitted blend
    would not be.
    """
    markers = find_markers(transcript)
    families = sorted(m.family for m in markers)
    present = set(families)
    rationale: list[str] = []

    pairs = [p for p in HIGH_RISK_PAIRS if present.issuperset(p)]
    for a, b in pairs:
        rationale.append(f"{DESCRIPTIONS[a]} and {DESCRIPTIONS[b]}")

    if pairs and len(present) >= 3:
        level = "high"
    elif pairs:
        level = "elevated"
    elif len(present) >= 3:
        level = "elevated"
        rationale.append(f"{len(present)} kinds of pressure in one call")
    elif present:
        level = "notable"
        rationale.append("one kind of pressure, which is common in ordinary calls too")
    else:
        level = "none"

    return MarkerReport(markers=markers, families=families, level=level, rationale=rationale)
