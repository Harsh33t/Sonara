#!/usr/bin/env python3
"""Assemble every sub-score per utterance, fuse them, and report the fused number.

    uv run python scripts/eval_fusion.py --condition codec_unseen

Fusion weights are fitted on the ASVspoof **validation** split and reported on eval splits
that had no part in fitting them. That separation is the whole point: an earlier rank-mean
probe took ASVspoof from 12.12% to 9.91% EER, but its mixing weight was scanned over the
same eval set, so 9.91% was an upper bound rather than a result.

Sub-scores are joined on utt_id, never on row position. Three independent pipelines
produce them - the artifact model, the feature scorers, and ECAPA - and each drops or
reorders different utterances, so positional joins would silently misalign labels.

A sub-score that is genuinely unavailable stays NaN and is carried through as an explicit
absence. ECAPA has nothing to say about a caller nobody enrolled, and silence forensics
has nothing to say about an utterance with no silence; the fusion layer is built to take
that as a state rather than a value.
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

from kavach.eval.metrics import bootstrap_eer_ci, compute_eer
from kavach.fusion.calibrate import ScoreFusion, expected_calibration_error
from kavach.signals.scorer import SignalScorer
from kavach.utils.paths import data_dir, load_dotenv, models_dir

SIGNALS = ("artifact", "prosody", "silence", "speaker")

# Signals whose *availability* tracks the label for corpus reasons rather than acoustic
# ones. They still contribute their scores; they contribute no free hint from being absent.
ARTEFACTUAL_AVAILABILITY = ("silence",)


def artifact_scores(corpus: str, split: str, condition: str, model: str) -> pd.DataFrame | None:
    path = (
        models_dir()
        / "reports"
        / "fusion_probe"
        / f"scores_{corpus}_{model}_{split}_{condition}.parquet"
    )
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    return frame[["utt_id", "label", "score"]].rename(columns={"score": "artifact"})


def feature_scores(corpus: str, split: str, condition: str) -> pd.DataFrame | None:
    """Prosody and silence probabilities from the saved scorers, where they can answer."""
    root = data_dir() / "processed" / "features"
    # _signals tables carry prosody and silence; _prosody_yin is the earlier prosody-only
    # generation, still usable for the prosody column while re-extraction catches up.
    candidates = [
        root / f"{corpus}_{split}_{condition}_signals.parquet",
        root / f"{corpus}_{split}_{condition}_prosody_yin.parquet",
    ]
    path = next((c for c in candidates if c.exists()), None)
    if path is None:
        return None
    frame = pd.read_parquet(path)
    keep = ["utt_id"] + (["speaker_id"] if "speaker_id" in frame.columns else [])
    out = frame[keep].copy()

    for signal, model_name in (("prosody", "prosody_noleak"), ("silence", "silence")):
        # Prefer a scorer trained on this very condition. Scoring clean audio with a
        # codec-trained scorer, or the reverse, would silently measure a domain mismatch
        # and report it as the signal's strength.
        #
        # The fallback is doing real work for `codec_unseen`, and deliberately: there is
        # no scorer trained on a held-out pool, because training on the pool you intend to
        # hold out would defeat the point. `prosody_noleak.joblib` is trained on the
        # *training* pool and evaluated here against unseen telephony, exactly parallel to
        # how the artifact model is treated.
        model_path = next(
            (
                candidate
                for candidate in (
                    models_dir() / "signals" / f"{model_name}_{condition}.joblib",
                    models_dir() / "signals" / f"{model_name}.joblib",
                )
                if candidate.exists()
            ),
            None,
        )
        if model_path is None:
            continue
        scorer = SignalScorer.load(model_path)
        if any(f not in frame.columns for f in scorer.features):
            continue
        values = np.full(len(frame), np.nan)
        # Silence features are NaN where an utterance has no non-speech to describe;
        # those rows stay unscored rather than being imputed.
        usable = frame[scorer.features].notna().all(axis=1).to_numpy()
        if usable.any():
            values[usable] = scorer.predict_proba(frame.loc[usable])
        out[signal] = values
    return out


def speaker_scores(corpus: str, split: str, condition: str) -> pd.DataFrame | None:
    suffix = "" if split == "test" else f"_{split}"
    path = models_dir() / "reports" / "speaker" / f"trials_{corpus}{suffix}_{condition}.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    return frame[["utt_id", "score"]].rename(columns={"score": "speaker"})


def assemble(corpus: str, split: str, condition: str, model: str) -> pd.DataFrame | None:
    """Join every available sub-score on utt_id. Absent signals stay NaN columns."""
    base = artifact_scores(corpus, split, condition, model)
    if base is None:
        return None
    for extra in (
        feature_scores(corpus, split, condition),
        speaker_scores(corpus, split, condition),
    ):
        if extra is not None:
            base = base.merge(extra, on="utt_id", how="left")
    for signal in SIGNALS:
        if signal not in base.columns:
            base[signal] = np.nan
    return base


def speaker_disjoint_split(frame: pd.DataFrame, fraction: float, seed: int = 1234):
    """Split by speaker, so no speaker appears in both halves.

    Splitting by row would put the same speaker either side, and fusion weights fitted
    against a speaker it will later be scored on are not held out in any useful sense.
    """
    speakers = np.array(sorted(frame["speaker_id"].astype(str).unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(speakers)
    n_fit = max(1, round(len(speakers) * fraction))
    fit_speakers = set(speakers[:n_fit])
    mask = frame["speaker_id"].astype(str).isin(fit_speakers)
    return frame[mask].reset_index(drop=True), frame[~mask].reset_index(drop=True)


def measure(scores: np.ndarray, labels: np.ndarray, bootstrap: int) -> dict:
    finite = np.isfinite(scores)
    scores, labels = scores[finite], labels[finite]
    eer, _ = compute_eer(scores[labels == 1], scores[labels == 0])
    lo, hi = (
        bootstrap_eer_ci(scores, labels, n_resamples=bootstrap)
        if bootstrap
        else (float("nan"), float("nan"))
    )
    return {"eer": float(eer), "lo": lo, "hi": hi, "n": int(finite.sum())}


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Fuse sub-scores and report")
    parser.add_argument("--condition", default="codec_unseen")
    parser.add_argument("--model", default="codec_augmented")
    parser.add_argument("--fit-corpus", default="asvspoof2019")
    parser.add_argument("--fit-split", default="validation")
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--signals", nargs="+", default=None)
    parser.add_argument(
        "--fit-holdout",
        type=float,
        default=None,
        metavar="FRACTION",
        help="instead of the validation split, fit on a speaker-disjoint fraction of each "
        "evaluation corpus and report on the remainder. Needed for the clean "
        "condition, where the artifact model reaches 0.24%% EER on ASVspoof "
        "validation - LA dev reuses the training attacks A01-A06 - leaving a fit with "
        "nothing to learn from",
    )
    args = parser.parse_args()

    fitting = assemble(args.fit_corpus, args.fit_split, args.condition, args.model)
    if fitting is None:
        raise SystemExit(
            f"no artifact scores for {args.fit_corpus}:{args.fit_split}:{args.condition}.\n"
            "Produce them with:\n"
            f"  uv run python scripts/evaluate.py --split {args.fit_split} "
            f"--conditions {args.condition} --save-scores "
            "--out-dir models_store/reports/fusion_probe "
            f"--checkpoint {args.model}=models_store/{args.model}/best.pt"
        )

    available = [s for s in (args.signals or SIGNALS) if np.isfinite(fitting[s].to_numpy()).any()]
    print(f"condition : {args.condition}")
    print(f"fitted on : {args.fit_corpus}:{args.fit_split}  ({len(fitting)} utterances)")
    print(f"signals   : {', '.join(available)}")
    for signal in available:
        rate = float(np.isfinite(fitting[signal].to_numpy()).mean())
        print(f"    {signal:<10} present on {rate:6.1%} of fitting rows")
    print()

    # Silence gets no presence indicator. Its availability separates ASVspoof at AUC 0.78
    # for reasons of corpus assembly, and measurement showed the fusion layer taking the
    # signal's entire apparent contribution from that channel rather than from its scores.
    presence = [s for s in available if s not in ARTEFACTUAL_AVAILABILITY]
    dropped = sorted(set(available) - set(presence))
    if dropped:
        print(
            f"presence indicator withheld from: {', '.join(dropped)} "
            "(availability is corpus-artefactual)"
        )
    fusion = ScoreFusion(available, presence_signals=presence).fit(fitting)
    print("coefficients:", {k: round(v, 3) for k, v in fusion.metadata.coefficients.items()})
    fusion.save(models_dir() / "fusion" / f"fusion_{args.condition}.joblib")

    rows = []
    for corpus, split in (("asvspoof2019", "test"), ("in_the_wild", "test")):
        table = assemble(corpus, split, args.condition, args.model)
        if table is None:
            print(f"\n(skipping {corpus}:{split} - no artifact scores saved)")
            continue
        if args.fit_holdout:
            # Refit per corpus on speakers the reported half never contains, because the
            # validation split cannot serve as a fitting set for every condition.
            held_fit, table = speaker_disjoint_split(table, args.fit_holdout)
            fusion = ScoreFusion(available, presence_signals=presence).fit(held_fit)
            print(
                f"  {corpus}: refit on {len(held_fit)} rows from "
                f"{held_fit.speaker_id.nunique()} speakers, reporting on {len(table)} "
                f"rows from {table.speaker_id.nunique()} disjoint speakers"
            )
        labels = table["label"].to_numpy().astype(int)
        prior = float((labels == 1).mean())
        fused = fusion.predict_proba(table)
        # The same scores expressed against this set's own base rate. The ranking is
        # identical; only what the probability claims about a caller changes.
        at_prior = fusion.predict_proba(table, prior=prior)
        row = {"set": f"{corpus}:{split}", "prior": prior}
        row.update(
            {
                f"artifact_{k}": v
                for k, v in measure(table["artifact"].to_numpy(), labels, args.bootstrap).items()
            }
        )
        row.update({f"fused_{k}": v for k, v in measure(fused, labels, args.bootstrap).items()})
        row["ece"] = expected_calibration_error(fused, labels)
        row["ece_at_prior"] = expected_calibration_error(at_prior, labels)
        rows.append(row)

    report = pd.DataFrame(rows)
    header = (
        f"{'set':<20} {'prior':>6} {'artifact EER':>13} {'fused EER':>11} "
        f"{'delta':>7} {'ECE':>7} {'ECE@prior':>10}"
    )
    print("\n" + header)
    print("-" * len(header))
    for row in report.itertuples(index=False):
        delta = (row.fused_eer - row.artifact_eer) * 100
        print(
            f"{row.set:<20} {row.prior:6.3f} {row.artifact_eer * 100:12.2f}% "
            f"{row.fused_eer * 100:10.2f}% {delta:+7.2f} {row.ece:7.4f} "
            f"{row.ece_at_prior:10.4f}"
        )

    out = models_dir() / "reports" / f"fusion_{args.condition}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)
    print(f"\nreport: {out}")
    if args.fit_holdout:
        print(
            "Negative delta means fusion helped. Weights were refitted per corpus on a "
            f"{args.fit_holdout:.0%} speaker-disjoint holdout; no speaker appears in "
            "both the fitting and the reported half."
        )
    else:
        print(
            "Negative delta means fusion helped. Weights came from "
            f"{args.fit_corpus}:{args.fit_split}, which appears in neither row above."
        )
    print(
        "ECE@prior reads the same scores against each set's own base rate; EER is "
        "identical either way, because a prior shift is monotone."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
