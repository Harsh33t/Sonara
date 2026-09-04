"""Secondary signals: prosody, silence forensics, speaker consistency.

Each scorer answers weakly on its own and feeds Phase 4 fusion. They share one rule,
enforced in base.py: a score is a real number or None with a reason, never a placeholder.
"""

from kavach.signals.base import (
    EXTRACTION_FAILED,
    INSUFFICIENT_AUDIO,
    MODEL_NOT_TRAINED,
    NO_ENROLLMENT,
    NO_VOICED_FRAMES,
    OK,
    SignalScore,
)

__all__ = [
    "EXTRACTION_FAILED",
    "INSUFFICIENT_AUDIO",
    "MODEL_NOT_TRAINED",
    "NO_ENROLLMENT",
    "NO_VOICED_FRAMES",
    "OK",
    "SignalScore",
]
