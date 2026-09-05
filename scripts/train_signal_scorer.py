#!/usr/bin/env python3
"""Train a secondary-signal scorer on an extracted feature table, and measure it honestly.

    uv run python scripts/train_signal_scorer.py --signal prosody --condition codec

Trains on the ASVspoof train split, selects on validation, then reports EER on every
evaluation table it is given - in-domain, held-out telephony, and cross-dataset. All three
in one report, because a secondary signal is exactly the kind of thing that looks useful
in-domain and does nothing on a real call, and reporting only the first number would be
the same mistake Phase 2 was built to expose.

Trained on the codec condition by default, for the reason the artifact model is: a scorer
that has only seen studio audio has not seen a phone call.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.eval.metrics import bootstrap_eer_ci, compute_eer
from kavach.signals.prosody import PROSODY_FEATURES
from kavach.signals.scorer import SignalScorer
from kavach.signals.silence import SILENCE_FEATURES
from kavach.utils.paths import data_dir, load_dotenv, models_dir

FEATURE_SETS = {
    "prosody": list(PROSODY_FEATURES),
    "silence": list(SILENCE_FEATURES),
    "both": list(PROSODY_FEATURES) + list(SILENCE_FEATURES),
}

# Silence features are NaN where an utterance has too little non-speech to describe. The
# silence scorer is therefore trained and evaluated only on rows where it can answer -
# see AVAILABILITY_COLUMN. Availability itself is never a feature: on ASVspoof it alone
# separates the classes at AUC 0.78, because bonafide files there simply contain silence
# and spoof files often do not.
AVAILABILITY_COLUMN = "silence_available"

# Features whose separation on ASVspoof is a property of the corpus rather than the voice.
# speech_ratio alone reaches AUC 0.88 there because bonafide files simply carry more
# silence; a scorer keyed on it learns the corpus. --drop-leaky removes this family so the
# in-domain number stops flattering itself.
LEAKY_FEATURES = ("speech_ratio", "voiced_ratio", "voiced_prob_mean", "voiced_prob_std")


def feature_path(corpus: str, split: str, condition: str) -> Path:
    return data_dir() / "processed" / "features" / f"{corpus}_{split}_{condition}_signals.parquet"


def restrict_to_available(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    """Keep only rows where silence forensics can actually answer.

    Scoring an utterance with no non-speech would mean feeding the model NaN, and
    imputing zero would hand it a noise floor that was never measured.
    """
    if AVAILABILITY_COLUMN not in frame.columns:
        return frame
    kept = frame[frame[AVAILABILITY_COLUMN]].reset_index(drop=True)
    print(
        f"  {label}: {len(kept)}/{len(frame)} rows have usable non-speech "
        f"({len(kept) / max(len(frame), 1):.1%})"
    )
    return kept


def load_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(
            f"missing feature table: {path}\nExtract it first:\n"
            f"  uv run python scripts/extract_features.py --split ... --condition ..."
        )
    return pd.read_parquet(path)


def evaluate(scorer: SignalScorer, frame: pd.DataFrame, label: str, bootstrap: int = 500) -> dict:
    scores = scorer.predict_proba(frame)
    labels = frame["label"].to_numpy().astype(int)
    eer, threshold = compute_eer(scores[labels == 1], scores[labels == 0])
    lo, hi = (
        bootstrap_eer_ci(scores, labels, n_resamples=bootstrap)
        if bootstrap
        else (float("nan"), float("nan"))
    )
    # AUC via the rank identity, so a degenerate scorer reads 0.5 rather than crashing.
    from scipy.stats import rankdata

    ranks = rankdata(scores)
    n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
    auc = float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return {
        "set": label,
        "eer": float(eer),
        "eer_lo": lo,
        "eer_hi": hi,
        "auc": auc,
        "n": len(labels),
        "n_bonafide": n_pos,
        "n_spoof": n_neg,
        "threshold": float(threshold),
    }


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Train a secondary-signal scorer")
    parser.add_argument("--signal", default="prosody", choices=sorted(FEATURE_SETS))
    parser.add_argument("--condition", default="codec", help="training condition")
    parser.add_argument("--corpus", default="asvspoof2019")
    parser.add_argument("--out", default=None)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--drop-leaky",
        action="store_true",
        help="exclude the silence-proportion family that ASVspoof separates on",
    )
    parser.add_argument(
        "--eval",
        action="append",
        default=None,
        help="corpus:split:condition to score, repeatable",
    )
    args = parser.parse_args()

    features = FEATURE_SETS[args.signal]
    if args.drop_leaky:
        features = [f for f in features if f not in LEAKY_FEATURES]

    train = load_table(feature_path(args.corpus, "train", args.condition))
    validation = load_table(feature_path(args.corpus, "validation", args.condition))

    needs_silence = any(f in SILENCE_FEATURES for f in features)
    if needs_silence:
        train = restrict_to_available(train, "train")
        validation = restrict_to_available(validation, "validation")

    print(
        f"signal    : {args.signal}  ({len(features)} features"
        f"{', leaky family dropped' if args.drop_leaky else ''})"
    )
    print(
        f"train     : {feature_path(args.corpus, 'train', args.condition).name}  {len(train)} rows"
    )
    print(f"validation: {len(validation)} rows\n")

    scorer = SignalScorer(args.signal).fit(train, features, seed=args.seed)

    evaluations = args.eval or [
        f"{args.corpus}:test:clean",
        f"{args.corpus}:test:codec",
        f"{args.corpus}:test:codec_unseen",
        "in_the_wild:test:clean",
        "in_the_wild:test:codec",
        "in_the_wild:test:codec_unseen",
    ]

    rows = [evaluate(scorer, validation, "validation", args.bootstrap)]
    for spec in evaluations:
        corpus, split, condition = spec.split(":")
        path = feature_path(corpus, split, condition)
        if not path.exists():
            print(f"  (skipping {spec} - {path.name} not extracted)")
            continue
        table = load_table(path)
        if needs_silence:
            table = restrict_to_available(table, spec)
        rows.append(evaluate(scorer, table, spec, args.bootstrap))

    report = pd.DataFrame(rows)
    if scorer.metadata is not None:
        scorer.metadata.trained_on = f"{args.corpus}:train:{args.condition}"
        scorer.metadata.condition = args.condition
        validation_row = report.iloc[0]
        scorer.metadata.val_eer = float(validation_row["eer"])
        scorer.metadata.val_auc = float(validation_row["auc"])

    out = Path(args.out) if args.out else models_dir() / "signals" / f"{args.signal}.joblib"
    scorer.save(out)

    print(f"{'evaluation set':<34} {'EER':>8} {'95% CI':>17} {'AUC':>7} {'n':>8}")
    print("-" * 80)
    for row in report.itertuples(index=False):
        ci = f"[{row.eer_lo * 100:.2f}-{row.eer_hi * 100:.2f}]"
        print(f"{row.set:<34} {row.eer * 100:7.2f}% {ci:>17} {row.auc:7.3f} {row.n:8d}")

    csv_path = Path(out).with_name(f"{args.signal}_report.csv")
    report.to_csv(csv_path, index=False)
    print(f"\nmodel : {out}\nreport: {csv_path}")

    in_domain = report[report["set"].str.startswith(f"{args.corpus}:test")]
    cross = report[report["set"].str.startswith("in_the_wild")]
    if not in_domain.empty and not cross.empty:
        print(
            f"\nin-domain EER {in_domain.eer.min() * 100:.2f}%-{in_domain.eer.max() * 100:.2f}%"
            f"  vs cross-dataset {cross.eer.min() * 100:.2f}%-{cross.eer.max() * 100:.2f}%"
        )
        print(
            "A secondary signal is judged on the cross-dataset column. On its own it is "
            "expected to be weak; what matters for Phase 4 is whether it is weak in a "
            "way the artifact model is not."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
