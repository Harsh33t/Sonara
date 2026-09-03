"""Anti-spoofing metrics: DET curve, EER, and the ASVspoof t-DCF.

EER is the headline number because a single "accuracy" figure is meaningless on a
corpus that is 90% spoof - a model that always says "spoof" would score 90%.

Honesty note on t-DCF: the official ASVspoof 2019 min-tDCF is defined against the
organisers' ASV system scores on the same trials. Those score files ship inside the
original LA.zip and are *not* present in the parquet mirror we train from. So
`compute_min_tdcf` takes the ASV operating point explicitly. When called with
`ASV_LA_EVAL_DEFAULTS` it reproduces the published LA evaluation operating point, and
every report that does so is labelled as using a fixed ASV operating point rather than
the official per-trial score file. Do not present it as the official number without
that qualifier.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AsvOperatingPoint:
    """Error rates of the reference ASV system, needed to weight the t-DCF costs."""

    p_miss_asv: float  # ASV rejects a genuine target
    p_fa_asv: float  # ASV accepts a nontarget impostor
    p_miss_spoof_asv: float  # ASV rejects a spoofed trial


# Published operating point of the ASVspoof 2019 LA reference ASV system at its EER
# threshold. Used when the official per-trial ASV score file is unavailable.
ASV_LA_EVAL_DEFAULTS = AsvOperatingPoint(
    p_miss_asv=0.0128, p_fa_asv=0.0128, p_miss_spoof_asv=0.0298
)

# Cost model from the ASVspoof 2019 evaluation plan.
COST_MODEL = {
    "p_spoof": 0.05,
    "c_miss_asv": 1.0,
    "c_fa_asv": 10.0,
    "c_miss_cm": 1.0,
    "c_fa_cm": 10.0,
}


def compute_det_curve(
    target_scores: np.ndarray, nontarget_scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Miss and false-alarm rates across every threshold.

    Convention: higher score = more bonafide. `target_scores` are bonafide trials,
    `nontarget_scores` are spoof trials.
    """
    target = np.asarray(target_scores, dtype=np.float64).ravel()
    nontarget = np.asarray(nontarget_scores, dtype=np.float64).ravel()
    if target.size == 0 or nontarget.size == 0:
        raise ValueError("both bonafide and spoof scores are required to build a DET curve")

    n_scores = target.size + nontarget.size
    all_scores = np.concatenate((target, nontarget))
    labels = np.concatenate((np.ones(target.size), np.zeros(nontarget.size)))

    # mergesort keeps ties in a stable order, which matters for reproducibility.
    order = np.argsort(all_scores, kind="mergesort")
    labels = labels[order]

    tar_sums = np.cumsum(labels)
    nontarget_sums = nontarget.size - (np.arange(1, n_scores + 1) - tar_sums)

    frr = np.concatenate((np.atleast_1d(0.0), tar_sums / target.size))
    far = np.concatenate((np.atleast_1d(1.0), nontarget_sums / nontarget.size))
    thresholds = np.concatenate((np.atleast_1d(all_scores[order[0]] - 1e-6), all_scores[order]))
    return frr, far, thresholds


def compute_eer(target_scores: np.ndarray, nontarget_scores: np.ndarray) -> tuple[float, float]:
    """Equal error rate and the threshold at which it occurs. Returns (eer, threshold)."""
    frr, far, thresholds = compute_det_curve(target_scores, nontarget_scores)
    index = int(np.nanargmin(np.abs(frr - far)))
    return float((frr[index] + far[index]) / 2.0), float(thresholds[index])


def compute_min_tdcf(
    bonafide_scores: np.ndarray,
    spoof_scores: np.ndarray,
    asv: AsvOperatingPoint = ASV_LA_EVAL_DEFAULTS,
    cost_model: dict[str, float] | None = None,
) -> tuple[float, float]:
    """Minimum normalised t-DCF and its threshold.

    Returns (min_tdcf, threshold). See the module docstring on what `asv` means and
    why this is not automatically the official number.
    """
    costs = {**COST_MODEL, **(cost_model or {})}
    p_tar = (1.0 - costs["p_spoof"]) * 0.99
    p_non = (1.0 - costs["p_spoof"]) * 0.01

    frr_cm, far_cm, thresholds = compute_det_curve(bonafide_scores, spoof_scores)

    # Cost coefficients on CM miss and CM false-alarm, per the 2019 evaluation plan.
    c1 = (
        p_tar * (costs["c_miss_cm"] - costs["c_miss_asv"] * asv.p_miss_asv)
        - p_non * costs["c_fa_asv"] * asv.p_fa_asv
    )
    c2 = costs["c_fa_cm"] * costs["p_spoof"] * (1.0 - asv.p_miss_spoof_asv)
    if c1 < 0 or c2 < 0:
        raise ValueError("negative t-DCF cost coefficient - check the ASV operating point")

    tdcf = c1 * frr_cm + c2 * far_cm
    tdcf_norm = tdcf / max(min(c1, c2), 1e-12)
    index = int(np.argmin(tdcf_norm))
    return float(tdcf_norm[index]), float(thresholds[index])


@dataclass
class ScoreSummary:
    """Everything we report for one (model, eval-condition) cell."""

    eer: float
    eer_threshold: float
    min_tdcf: float
    tdcf_threshold: float
    n_bonafide: int
    n_spoof: int
    tdcf_is_official: bool = False

    @property
    def eer_pct(self) -> float:
        return self.eer * 100.0

    def as_row(self) -> str:
        return (
            f"EER {self.eer_pct:6.2f}%   min-tDCF {self.min_tdcf:.4f}   "
            f"(n={self.n_bonafide}+{self.n_spoof})"
        )


def summarise(
    scores: np.ndarray,
    labels: np.ndarray,
    asv: AsvOperatingPoint = ASV_LA_EVAL_DEFAULTS,
) -> ScoreSummary:
    """Score one evaluation set. `labels` is 1 for bonafide, 0 for spoof."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).ravel()
    if scores.shape != labels.shape:
        raise ValueError(f"scores {scores.shape} and labels {labels.shape} must match")

    bonafide = scores[labels == 1]
    spoof = scores[labels == 0]
    eer, eer_th = compute_eer(bonafide, spoof)
    tdcf, tdcf_th = compute_min_tdcf(bonafide, spoof, asv=asv)
    return ScoreSummary(
        eer=eer,
        eer_threshold=eer_th,
        min_tdcf=tdcf,
        tdcf_threshold=tdcf_th,
        n_bonafide=int(bonafide.size),
        n_spoof=int(spoof.size),
        tdcf_is_official=False,
    )


def bootstrap_eer_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI on EER, so we can say how much a difference means.

    Cross-dataset EER differences of a couple of points are frequently noise; this is
    what stops us claiming a win that a wider interval would erase.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).ravel()
    rng = np.random.default_rng(seed)
    bona_idx = np.flatnonzero(labels == 1)
    spoof_idx = np.flatnonzero(labels == 0)

    draws = []
    for _ in range(n_resamples):
        b = scores[rng.choice(bona_idx, bona_idx.size, replace=True)]
        s = scores[rng.choice(spoof_idx, spoof_idx.size, replace=True)]
        draws.append(compute_eer(b, s)[0])
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(draws, [alpha, 1.0 - alpha])
    return float(lo), float(hi)
