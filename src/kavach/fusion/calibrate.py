"""Calibrated fusion of sub-scores into one risk number.

Three things have to be right here, and getting any of them wrong poisons every number
downstream, which is why this is a separate module with its own tests rather than a few
lines inside a scoring script.

**Weights are fitted on validation, never on the set they are reported on.** A naive
rank-mean of the artifact model and prosody took ASVspoof from 12.12% to 9.91% EER - but
the mixing weight was scanned over the same eval set, so 9.91% was an upper bound, not a
measurement. Everything here fits on one split and reports on another.

**Sub-scores go missing, and missingness is not zero.** ECAPA returns None whenever the
caller is not enrolled, which is the normal case rather than an error. Substituting a
neutral 0.5 tells the model a measurement happened. Instead each sub-score carries an
explicit presence indicator, and the model learns what to do when a signal is absent.

**The output is a calibrated probability.** Downstream this drives a recommendation shown
to a human about another human, so "0.8" has to mean "80% of calls scoring like this are
synthetic", not "0.8 came out of a logistic". Calibration quality is measured and
reported, not assumed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np

# Sub-scores are probabilities in [0, 1]; a logistic fusion works better on the log-odds
# scale, where a well-behaved detector's scores are closer to linearly separable.
EPS = 1e-6


def to_logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(clipped / (1.0 - clipped))


@dataclass
class FusionMetadata:
    signals: list[str]
    fitted_on: str = ""
    n_fit: int = 0
    coefficients: dict[str, float] = field(default_factory=dict)
    intercept: float = 0.0
    presence_rates: dict[str, float] = field(default_factory=dict)
    notes: str = ""


class ScoreFusion:
    """Logistic regression over sub-score log-odds plus presence indicators.

    Logistic rather than another gradient-boosted model: the inputs are a handful of
    already-strong scores, the coefficients are directly interpretable as how much each
    signal is trusted, and it calibrates cleanly. A tree ensemble here would be harder to
    audit and would overfit the small number of effective degrees of freedom.
    """

    def __init__(self, signals: list[str]):
        self.signals = list(signals)
        self.model = None
        self.metadata: FusionMetadata | None = None

    # -- feature construction --------------------------------------------------------

    def design_matrix(self, frame) -> np.ndarray:
        """Build [logit(score), present] per signal.

        A missing sub-score contributes 0 to its log-odds column and 0 to its presence
        column, so the model can learn a different intercept for "this signal is absent"
        rather than being told a measurement of 0.5 occurred.
        """
        columns = []
        for signal in self.signals:
            if signal not in frame.columns:
                raise ValueError(
                    f"fusion expects a column {signal!r}; got {list(frame.columns)}"
                )
            raw = frame[signal].to_numpy(dtype=np.float64)
            present = np.isfinite(raw)
            logits = np.zeros_like(raw)
            logits[present] = to_logit(raw[present])
            columns.append(logits)
            columns.append(present.astype(np.float64))
        return np.column_stack(columns)

    # -- fitting ---------------------------------------------------------------------

    def fit(self, frame, label_column: str = "label", seed: int = 1234) -> ScoreFusion:
        from sklearn.linear_model import LogisticRegression

        matrix = self.design_matrix(frame)
        labels = frame[label_column].to_numpy().astype(int)

        self.model = LogisticRegression(
            max_iter=2000,
            # Balanced, for the same reason the sub-scorers are: ASVspoof is ~9:1 spoof
            # and an unweighted fit would put the decision boundary in the wrong place.
            class_weight="balanced",
            random_state=seed,
        )
        self.model.fit(matrix, labels)

        names = [f"{s}{suffix}" for s in self.signals for suffix in ("", "_present")]
        self.metadata = FusionMetadata(
            signals=list(self.signals),
            n_fit=len(labels),
            coefficients=dict(zip(names, self.model.coef_[0].tolist())),
            intercept=float(self.model.intercept_[0]),
            presence_rates={
                s: float(np.isfinite(frame[s].to_numpy(dtype=np.float64)).mean())
                for s in self.signals
            },
        )
        return self

    def predict_proba(self, frame) -> np.ndarray:
        """Calibrated probability that the audio is bonafide."""
        if self.model is None:
            raise RuntimeError("fusion model is not fitted")
        return self.model.predict_proba(self.design_matrix(frame))[:, 1]

    # -- persistence -----------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "signals": self.signals}, path)
        if self.metadata is not None:
            path.with_suffix(".json").write_text(
                json.dumps(asdict(self.metadata), indent=2), encoding="utf-8"
            )
        return path

    @classmethod
    def load(cls, path: str | Path) -> ScoreFusion:
        import joblib

        payload = joblib.load(Path(path))
        fusion = cls(payload["signals"])
        fusion.model = payload["model"]
        return fusion


def expected_calibration_error(
    probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> float:
    """Mean gap between confidence and reality, weighted by bin population.

    0 means every "70% likely bonafide" bucket really is 70% bonafide. Reported alongside
    EER because a detector can rank perfectly and still be badly calibrated, and the
    recommendation shown to an operator depends on the probability, not the ranking.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for low, high in pairwise(edges):
        mask = (probabilities >= low) & (probabilities < high if high < 1.0 else
                                         probabilities <= high)
        if not mask.any():
            continue
        confidence = probabilities[mask].mean()
        accuracy = labels[mask].mean()
        total += mask.mean() * abs(confidence - accuracy)
    return float(total)
