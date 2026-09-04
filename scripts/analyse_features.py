#!/usr/bin/env python3
"""Does a feature set separate bonafide from spoof at all, and by how much?

    uv run python scripts/analyse_features.py data/processed/features/*.parquet

Run this before training anything on a new feature set. A GBM will happily fit noise and
report a confident-looking number; per-feature AUC against a shuffled-label control says
whether there is signal to fit in the first place.

AUC is reported rather than EER because it is symmetric and needs no threshold: 0.5 is
chance, and a feature at 0.5 +- the shuffle band is contributing nothing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

METADATA_COLUMNS = {"utt_id", "speaker_id", "system_id", "label", "variant", "error"}


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Probability a random bonafide outranks a random spoof, via the rank identity.

    Ties get average ranks, so a constant feature scores exactly 0.5 rather than 0 or 1.
    """
    from scipy.stats import rankdata

    positive = labels == 1
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def shuffle_band(labels: np.ndarray, n_features: int, seed: int = 0, trials: int = 200) -> float:
    """The AUC a *useless* feature reaches on this sample size, by chance.

    With 27 features and a few hundred positives, the best of them will look informative
    even when none are. This returns the 95th percentile of |AUC - 0.5| over shuffled
    labels, corrected for taking a maximum over n_features - anything inside it is noise.
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(labels.size)
    deviations = []
    for _ in range(trials):
        shuffled = rng.permutation(labels)
        deviations.append(abs(auc(noise, shuffled) - 0.5))
    single = float(np.percentile(deviations, 95))
    # Bonferroni-ish: the max over n independent features exceeds the single-feature
    # threshold more often, so widen the band rather than declaring false positives.
    return single * (1.0 + np.log(max(n_features, 1)) / 3.0)


def analyse(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    features = [c for c in frame.columns if c not in METADATA_COLUMNS]
    labels = frame["label"].to_numpy()
    n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())

    rows = []
    for column in features:
        values = frame[column].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        a = auc(values, labels)
        rows.append(
            {
                "feature": column,
                "auc": a,
                "separation": abs(a - 0.5),
                "bonafide_mean": float(values[labels == 1].mean()),
                "spoof_mean": float(values[labels == 0].mean()),
                "constant": frame[column].nunique() <= 1,
            }
        )

    band = shuffle_band(labels, len(features))
    result = pd.DataFrame(rows).sort_values("separation", ascending=False)
    result["informative"] = result["separation"] > band

    print(f"\n=== {name} ===")
    print(f"{len(frame)} rows: {n_pos} bonafide / {n_neg} spoof, {len(features)} features")
    print(f"chance band (95th pct of shuffled labels, max-corrected): +-{band:.4f}")
    print(f"{'feature':<26} {'AUC':>7} {'sep':>7} {'bonafide':>12} {'spoof':>12}  signal")
    for row in result.itertuples(index=False):
        flag = "yes" if row.informative else ("CONSTANT" if row.constant else "-")
        print(
            f"{row.feature:<26} {row.auc:7.3f} {row.separation:7.3f} "
            f"{row.bonafide_mean:12.4f} {row.spoof_mean:12.4f}  {flag}"
        )

    informative = result[result["informative"]]
    print(f"\n{len(informative)}/{len(features)} features carry signal above chance.")
    if not informative.empty:
        best = informative.iloc[0]
        print(f"strongest: {best.feature} at AUC {best.auc:.3f}")
    else:
        print("NO feature separates the classes beyond chance on this sample.")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Per-feature separability")
    parser.add_argument("parquet", nargs="+")
    parser.add_argument("--out", default=None, help="write the ranked table to csv")
    args = parser.parse_args()

    tables = []
    for path_str in args.parquet:
        path = Path(path_str)
        if not path.exists():
            raise SystemExit(f"not found: {path}")
        table = analyse(pd.read_parquet(path), path.stem)
        table.insert(0, "source", path.stem)
        tables.append(table)

    if args.out:
        pd.concat(tables).to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
