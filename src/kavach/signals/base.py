"""The contract every secondary signal obeys.

Phase 4 fuses several weak scorers - prosody, silence forensics, speaker consistency -
into one risk number. That only works if "I cannot score this" is representable, because
the alternatives are both fatal: inventing a neutral 0.5 tells the fusion layer a
confident lie, and raising tells a live call to drop.

So a score is either a real number or `None`, never a placeholder, and `None` always
carries a machine-readable reason. CLAUDE.md is explicit about this for ECAPA - no
enrollment must yield null rather than a fabricated score - and the same rule is applied
to every signal here so the fusion layer has exactly one case to handle.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Why a score may be missing. Fusion branches on these, so they are a closed set.
OK = "ok"
MODEL_NOT_TRAINED = "model_not_trained"
NO_ENROLLMENT = "no_enrollment"
INSUFFICIENT_AUDIO = "insufficient_audio"
NO_VOICED_FRAMES = "no_voiced_frames"
EXTRACTION_FAILED = "extraction_failed"

STATUSES = frozenset(
    {OK, MODEL_NOT_TRAINED, NO_ENROLLMENT, INSUFFICIENT_AUDIO, NO_VOICED_FRAMES,
     EXTRACTION_FAILED}
)


@dataclass(frozen=True)
class SignalScore:
    """One sub-scorer's verdict on one piece of audio.

    `score` is the probability the audio is **bonafide**, matching the polarity fixed in
    kavach.data.asvspoof and kavach.eval.metrics: higher always means more genuine. Every
    signal in the system points the same way, so a sign error cannot hide in fusion.
    """

    name: str
    score: float | None
    status: str
    features: dict[str, float] = field(default_factory=dict)
    detail: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r}; expected one of {sorted(STATUSES)}")
        # The invariant the fusion layer relies on: ok means a number, anything else
        # means None. Without it, a caller could read 0.0 from a failed extraction.
        if self.status == OK:
            if self.score is None:
                raise ValueError(f"{self.name}: status 'ok' requires a score")
            if not 0.0 <= self.score <= 1.0:
                raise ValueError(
                    f"{self.name}: score {self.score} outside [0, 1] - this is a "
                    "bonafide probability, not a logit"
                )
        elif self.score is not None:
            raise ValueError(
                f"{self.name}: status {self.status!r} must carry score None, got "
                f"{self.score} - a placeholder score would be indistinguishable from a "
                "real one downstream"
            )

    @property
    def is_available(self) -> bool:
        return self.status == OK

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "score": self.score,
            "status": self.status,
            "features": dict(self.features),
            "detail": self.detail,
        }

    @classmethod
    def unavailable(cls, name: str, status: str, detail: str = "", **kwargs) -> SignalScore:
        """Build a scoreless result. The only supported way to say "no answer"."""
        if status == OK:
            raise ValueError("unavailable() cannot carry status 'ok'")
        return cls(
            name=name,
            score=None,
            status=status,
            features=kwargs.get("features", {}),
            detail=detail,
        )
