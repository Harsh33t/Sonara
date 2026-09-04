"""A trained scorer over a feature table, wrapped in the missing-score contract.

Prosody and silence forensics both reduce to the same shape: a fixed set of scalar
features per utterance, a gradient-boosted model over them, and a bonafide probability
out. This holds that shape once so the two do not drift apart, and so Phase 4 sees one
interface regardless of which signal produced a number.

Gradient boosting rather than a GRU, deliberately. The feature count is ~27, the training
set is tens of thousands of rows, and the measured per-feature separation is weak - the
strongest transferable prosody feature reaches AUC 0.65. That regime rewards a
low-variance model with built-in feature selection, not a sequence model with more
parameters than the signal can support. A GRU over frame-level contours is defensible
later; it is not what this data supports now.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from kavach.signals.base import (
    EXTRACTION_FAILED,
    MODEL_NOT_TRAINED,
    OK,
    SignalScore,
)


@dataclass
class ScorerMetadata:
    """Everything needed to know what a saved model is, and what it was measured at."""

    name: str
    features: list[str]
    trained_on: str = ""
    condition: str = ""
    n_train: int = 0
    n_bonafide: int = 0
    n_spoof: int = 0
    val_eer: float = float("nan")
    val_auc: float = float("nan")
    notes: str = ""
    extra: dict = field(default_factory=dict)


class SignalScorer:
    """Gradient-boosted scorer over a fixed feature vector.

    Untrained, it answers `model_not_trained` rather than a number. CLAUDE.md forbids
    placeholder ML outputs, and a fusion layer that received 0.5 from an untrained scorer
    could not tell it apart from a genuine coin-flip measurement.
    """

    def __init__(self, name: str, features: list[str] | None = None):
        self.name = name
        self.features = list(features) if features else []
        self.model = None
        self.metadata: ScorerMetadata | None = None

    # -- training -------------------------------------------------------------------

    def fit(
        self,
        frame,
        features: list[str],
        label_column: str = "label",
        seed: int = 1234,
        max_iter: int = 300,
        learning_rate: float = 0.06,
        max_leaf_nodes: int = 15,
    ) -> SignalScorer:
        """Fit on a dataframe of features plus a label column (1 = bonafide)."""
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.features = list(features)
        matrix = self._matrix(frame)
        labels = frame[label_column].to_numpy().astype(int)

        # ASVspoof train is roughly 9:1 spoof. Unweighted, the model reaches 90%
        # "accuracy" by always answering spoof - the meaningless number CLAUDE.md forbids.
        weights = np.where(
            labels == 1,
            len(labels) / max((labels == 1).sum(), 1),
            len(labels) / max((labels == 0).sum(), 1),
        )

        self.model = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=seed,
        )
        self.model.fit(matrix, labels, sample_weight=weights)
        self.metadata = ScorerMetadata(
            name=self.name,
            features=self.features,
            n_train=len(labels),
            n_bonafide=int((labels == 1).sum()),
            n_spoof=int((labels == 0).sum()),
        )
        return self

    # -- scoring --------------------------------------------------------------------

    def _matrix(self, frame) -> np.ndarray:
        missing = [f for f in self.features if f not in frame.columns]
        if missing:
            raise ValueError(
                f"{self.name}: feature table is missing {missing}. A model must be scored "
                "on the same features it was fitted on, in the same order."
            )
        matrix = frame[self.features].to_numpy(dtype=np.float64)
        return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)

    def predict_proba(self, frame) -> np.ndarray:
        """Bonafide probability per row. Raises if untrained - callers use score()."""
        if self.model is None:
            raise RuntimeError(f"{self.name} is not trained")
        return self.model.predict_proba(self._matrix(frame))[:, 1]

    def score_features(self, features: dict[str, float]) -> SignalScore:
        """Score one utterance's feature dict, honouring the missing-score contract."""
        if self.model is None:
            return SignalScore.unavailable(
                self.name,
                MODEL_NOT_TRAINED,
                "no trained model has been loaded for this signal",
            )
        missing = [f for f in self.features if f not in features]
        if missing:
            return SignalScore.unavailable(
                self.name,
                EXTRACTION_FAILED,
                f"features not extracted: {missing[:5]}",
            )
        vector = np.array([[float(features[f]) for f in self.features]], dtype=np.float64)
        vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)
        probability = float(self.model.predict_proba(vector)[0, 1])
        return SignalScore(
            name=self.name,
            score=probability,
            status=OK,
            features={k: float(v) for k, v in features.items()},
        )

    # -- persistence ----------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "name": self.name, "features": self.features}, path)
        if self.metadata is not None:
            path.with_suffix(".json").write_text(
                json.dumps(asdict(self.metadata), indent=2), encoding="utf-8"
            )
        return path

    @classmethod
    def load(cls, path: str | Path) -> SignalScorer:
        import joblib

        path = Path(path)
        payload = joblib.load(path)
        scorer = cls(payload["name"], payload["features"])
        scorer.model = payload["model"]
        meta_path = path.with_suffix(".json")
        if meta_path.exists():
            scorer.metadata = ScorerMetadata(**json.loads(meta_path.read_text(encoding="utf-8")))
        return scorer

    @classmethod
    def untrained(cls, name: str) -> SignalScorer:
        """An explicitly empty scorer. Answers model_not_trained to everything."""
        return cls(name)
