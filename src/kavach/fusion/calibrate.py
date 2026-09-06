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

# Sub-scores arrive on wildly different scales and this is not negotiable: the artifact
# model emits raw logits (measured range -45.8 to +12.2), prosody emits a probability in
# [0, 1], and ECAPA emits a shifted cosine. An earlier version of this module assumed all
# three were probabilities and pushed them through a logit transform, which clipped 99.6%
# of the artifact scores to a boundary and produced a *worse* fused EER than the artifact
# model alone - 23.75% against 12.12% in-domain, and an inverted 84.87% cross-dataset.
#
# So nothing is assumed about scale. Each signal is standardised using statistics from the
# fitting split, and the logistic layer does the calibrating. For a single signal that is
# exactly Platt scaling, and a test pins that it leaves EER unchanged.
EPS = 1e-6


def to_logit(probabilities: np.ndarray) -> np.ndarray:
    """Log-odds of a value that really is a probability. Not used on raw model scores."""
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
    presence_signals: list[str] = field(default_factory=list)
    # Per-signal centring and scaling, taken from the fitting split and reused unchanged
    # at evaluation. Recomputing them on the evaluation split would leak it into the model.
    standardisation: dict[str, list[float]] = field(default_factory=dict)
    fitted_prior: float = 0.5
    notes: str = ""


class ScoreFusion:
    """Logistic regression over sub-score log-odds plus presence indicators.

    Logistic rather than another gradient-boosted model: the inputs are a handful of
    already-strong scores, the coefficients are directly interpretable as how much each
    signal is trusted, and it calibrates cleanly. A tree ensemble here would be harder to
    audit and would overfit the small number of effective degrees of freedom.
    """

    def __init__(self, signals: list[str], presence_signals: list[str] | None = None):
        """`presence_signals` names the signals allowed a presence indicator.

        Absence is usually informative and worth modelling. It is not always *honestly*
        informative: on ASVspoof, whether an utterance has analysable silence separates the
        classes at AUC 0.78, because bonafide files there contain silence and spoof files
        often do not. Measured on the fused scores, the silence presence channel carried
        the signal's entire apparent contribution - destroying the silence scores while
        keeping presence left EER at 5.04% against 5.00%, while keeping the scores and
        neutralising presence gave 7.79%. The fusion layer had rediscovered the corpus
        artefact through the missing-value channel.

        So a signal whose availability is corpus-dependent is excluded here by name, and
        its absence contributes nothing rather than a free label hint.
        """
        self.signals = list(signals)
        self.presence_signals = (
            list(signals) if presence_signals is None else list(presence_signals)
        )
        self.model = None
        self.standardisation: dict[str, tuple[float, float]] = {}
        # The base rate the model's probabilities are expressed against, needed to shift
        # them to any other. Balanced class weighting makes this an effective 0.5.
        self.fitted_prior: float = 0.5
        self.metadata: FusionMetadata | None = None

    # -- feature construction --------------------------------------------------------

    def _fit_standardisation(self, frame) -> None:
        """Centre and scale each signal using the fitting split only."""
        self.standardisation = {}
        for signal in self.signals:
            values = frame[signal].to_numpy(dtype=np.float64)
            present = values[np.isfinite(values)]
            centre = float(present.mean()) if present.size else 0.0
            spread = float(present.std()) if present.size else 1.0
            self.standardisation[signal] = (centre, max(spread, 1e-9))

    def design_matrix(self, frame) -> np.ndarray:
        """Build [standardised score, present] per signal.

        A missing sub-score contributes 0 to its value column - the fitting split's mean,
        after centring - and 0 to its presence column. The model therefore learns a
        distinct response to "this signal is absent" rather than being told a measurement
        occurred. That is the normal case for ECAPA, since most callers are not enrolled.
        """
        if not self.standardisation:
            raise RuntimeError(
                "standardisation has not been fitted; call fit() before design_matrix()"
            )
        columns = []
        for signal in self.signals:
            if signal not in frame.columns:
                raise ValueError(f"fusion expects a column {signal!r}; got {list(frame.columns)}")
            raw = frame[signal].to_numpy(dtype=np.float64)
            present = np.isfinite(raw)
            centre, spread = self.standardisation[signal]
            scaled = np.zeros_like(raw)
            scaled[present] = (raw[present] - centre) / spread
            columns.append(scaled)
            if signal in self.presence_signals:
                columns.append(present.astype(np.float64))
        return np.column_stack(columns)

    # -- fitting ---------------------------------------------------------------------

    def fit(self, frame, label_column: str = "label", seed: int = 1234) -> ScoreFusion:
        from sklearn.linear_model import LogisticRegression

        self._fit_standardisation(frame)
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
        # class_weight="balanced" reweights the fit as if the classes were even, so the
        # probabilities it emits are expressed against a 0.5 base rate rather than the
        # split's true one.
        self.fitted_prior = (
            0.5 if self.model.class_weight == "balanced" else float((labels == 1).mean())
        )

        names = []
        for signal in self.signals:
            names.append(signal)
            if signal in self.presence_signals:
                names.append(f"{signal}_present")
        self.metadata = FusionMetadata(
            signals=list(self.signals),
            n_fit=len(labels),
            coefficients=dict(zip(names, self.model.coef_[0].tolist())),
            intercept=float(self.model.intercept_[0]),
            presence_rates={
                s: float(np.isfinite(frame[s].to_numpy(dtype=np.float64)).mean())
                for s in self.signals
            },
            standardisation={k: list(v) for k, v in self.standardisation.items()},
            fitted_prior=self.fitted_prior,
            presence_signals=list(self.presence_signals),
        )
        return self

    def predict_proba(self, frame, prior: float | None = None) -> np.ndarray:
        """Calibrated probability that the audio is bonafide.

        `prior` is the expected bonafide rate where this will be deployed. Supplying it
        matters more than it looks: a probability is only meaningful relative to a base
        rate, and ours differ by a factor of six between corpora - ASVspoof eval is 10.3%
        bonafide, In-the-Wild is 62.8%. Calibrating for one makes the other badly wrong.
        Measured on the fused codec_unseen scores, expected calibration error moves from
        0.079 to 0.447 across that gap while EER shifts by 0.05 points, because the
        ranking is untouched and only the meaning of the number changes.

        In deployment the base rate is a property of the call stream, not of the model,
        and nobody knows it in advance - so it is an explicit argument rather than a
        constant baked in at fit time. Left as None, the fitting split's own prior applies.
        """
        if isinstance(frame, dict):
            return np.array([self.predict_proba_single(frame, prior=prior)])
        if self.model is None:
            raise RuntimeError("fusion model is not fitted")
        logits = self.model.decision_function(self.design_matrix(frame))
        if prior is not None:
            logits = logits + self._prior_shift(prior)
        return 1.0 / (1.0 + np.exp(-logits))

    def predict_proba_single(self, row: dict[str, float], prior: float | None = None) -> float:
        """Fast-path calibrated probability for a single chunk dictionary, avoiding DataFrame overhead."""
        if self.model is None:
            raise RuntimeError("fusion model is not fitted")
        feats: list[float] = []
        for signal in self.signals:
            val = float(row.get(signal, np.nan))
            present = np.isfinite(val)
            centre, spread = self.standardisation[signal]
            scaled = (val - centre) / spread if present else 0.0
            feats.append(scaled)
            if signal in self.presence_signals:
                feats.append(1.0 if present else 0.0)
        logit = float(np.dot(self.model.coef_[0], feats) + self.model.intercept_[0])
        if prior is not None:
            logit += self._prior_shift(prior)
        return float(1.0 / (1.0 + np.exp(-logit)))

    def _prior_shift(self, prior: float) -> float:
        """Log-odds offset moving from the fitted base rate to the deployment one."""
        if not 0.0 < prior < 1.0:
            raise ValueError(f"prior must lie strictly between 0 and 1, got {prior}")
        fitted = self.fitted_prior
        if not 0.0 < fitted < 1.0:
            return 0.0
        return float(np.log(prior / (1.0 - prior)) - np.log(fitted / (1.0 - fitted)))

    # -- persistence -----------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "signals": self.signals,
                "standardisation": self.standardisation,
                "fitted_prior": self.fitted_prior,
                "presence_signals": self.presence_signals,
            },
            path,
        )
        if self.metadata is not None:
            path.with_suffix(".json").write_text(
                json.dumps(asdict(self.metadata), indent=2), encoding="utf-8"
            )
        return path

    @classmethod
    def load(cls, path: str | Path) -> ScoreFusion:
        import joblib

        payload = joblib.load(Path(path))
        fusion = cls(payload["signals"], payload.get("presence_signals"))
        fusion.model = payload["model"]
        fusion.standardisation = payload.get("standardisation", {})
        fusion.fitted_prior = payload.get("fitted_prior", 0.5)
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
        mask = (probabilities >= low) & (
            probabilities < high if high < 1.0 else probabilities <= high
        )
        if not mask.any():
            continue
        confidence = probabilities[mask].mean()
        accuracy = labels[mask].mean()
        total += mask.mean() * abs(confidence - accuracy)
    return float(total)
