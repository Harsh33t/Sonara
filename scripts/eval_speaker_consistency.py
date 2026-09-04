#!/usr/bin/env python3
"""Measure ECAPA speaker consistency, per speaker, with disjoint enrollment.

    uv run python scripts/eval_speaker_consistency.py --condition clean
    uv run python scripts/eval_speaker_consistency.py --condition codec_unseen

In-the-Wild is unusually suited to this: all 54 speakers appear in *both* classes, so for
each one we can enroll on genuine clips and then ask whether that same speaker's fakes
score lower. That is the demo question exactly - a judge speaks, then a clone of their
voice speaks - measured on 31,779 real utterances rather than argued about.

The protocol, and the two ways it could lie:

**Enrollment clips are excluded from evaluation.** An utterance scored against a centroid
it helped build is compared partly with itself, which inflates the bonafide side and
would make the number meaningless. The split is by utterance id, seeded, and asserted.

**Every trial is same-speaker.** A spoof of speaker A is scored against A's enrollment,
never B's. Scoring against the wrong speaker would measure ordinary speaker verification,
which is a solved problem and not what Kavach is asking.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.data.asvspoof import Manifest
from kavach.data.dataset import DatasetConfig, SpoofDataset
from kavach.eval.matrix import CONDITIONS, condition_cache_dir
from kavach.eval.metrics import bootstrap_eer_ci, compute_eer
from kavach.signals.speaker import EcapaEmbedder, SpeakerConsistency
from kavach.utils.paths import cache_dir, data_dir, load_dotenv, models_dir


def embed_all(dataset: SpoofDataset, embedder: EcapaEmbedder, batch_size: int) -> pd.DataFrame:
    """Embed every utterance in the dataset, keeping identity alongside."""
    rows, batch, meta = [], [], []
    started = time.perf_counter()
    for index in range(len(dataset)):
        item = dataset[index]
        batch.append(item["waveform"].numpy())
        meta.append((item["utt_id"], item["speaker_id"], int(item["label"])))
        if len(batch) == batch_size:
            rows.append((embedder.embed_batch(batch), meta))
            batch, meta = [], []
        if index % 2000 == 0 and index:
            rate = index / max(time.perf_counter() - started, 1e-9)
            print(f"  {index}/{len(dataset)}  {rate:5.0f} utt/s", flush=True)
    if batch:
        rows.append((embedder.embed_batch(batch), meta))

    embeddings = np.vstack([e for e, _ in rows])
    records = [m for _, batch_meta in rows for m in batch_meta]
    frame = pd.DataFrame(records, columns=["utt_id", "speaker_id", "label"])
    return frame, embeddings


def run(
    frame: pd.DataFrame, embeddings: np.ndarray, n_enroll: int, seed: int, bootstrap: int
) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    scorer = SpeakerConsistency.__new__(SpeakerConsistency)
    scorer.enrollments = {}

    trials, skipped = [], []
    for speaker, group in frame.groupby("speaker_id"):
        bonafide = group[group.label == 1]
        if len(bonafide) < n_enroll + 1:
            skipped.append((speaker, len(bonafide)))
            continue

        chosen = rng.choice(bonafide.index.to_numpy(), size=n_enroll, replace=False)
        scorer.enroll_embeddings(
            str(speaker), embeddings[chosen], tuple(frame.loc[chosen, "utt_id"])
        )
        enrolled = set(chosen)

        # Everything not used for enrollment: this speaker's remaining genuine clips and
        # all of their spoofs.
        for index in group.index:
            if index in enrolled:
                continue
            result = scorer.score_embedding(embeddings[index], str(speaker))
            if not result.is_available:
                continue
            trials.append(
                {
                    "utt_id": frame.at[index, "utt_id"],
                    "speaker_id": speaker,
                    "label": int(frame.at[index, "label"]),
                    "score": result.score,
                    "cosine": result.features["cosine_similarity"],
                }
            )

    table = pd.DataFrame(trials)
    if table.empty:
        raise SystemExit("no trials built - check the manifest has speakers in both classes")

    # The guard that keeps the number meaningful.
    enrolled_ids = {u for e in scorer.enrollments.values() for u in e.utt_ids}
    overlap = enrolled_ids & set(table.utt_id)
    assert not overlap, f"{len(overlap)} enrollment utterances leaked into evaluation"

    scores = table.score.to_numpy()
    labels = table.label.to_numpy()
    eer, _ = compute_eer(scores[labels == 1], scores[labels == 0])
    lo, hi = (
        bootstrap_eer_ci(scores, labels, n_resamples=bootstrap)
        if bootstrap
        else (float("nan"), float("nan"))
    )
    summary = {
        "eer": float(eer),
        "eer_lo": lo,
        "eer_hi": hi,
        "n_trials": len(table),
        "n_speakers": len(scorer.enrollments),
        "n_bonafide": int((labels == 1).sum()),
        "n_spoof": int((labels == 0).sum()),
        "mean_cosine_bonafide": float(table[table.label == 1].cosine.mean()),
        "mean_cosine_spoof": float(table[table.label == 0].cosine.mean()),
        "skipped_speakers": len(skipped),
    }
    return summary, table


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="ECAPA speaker consistency")
    parser.add_argument("--condition", default="clean", choices=sorted(CONDITIONS))
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--corpus", default="in_the_wild")
    parser.add_argument(
        "--split-name",
        default="test",
        choices=["train", "validation", "test"],
        help="fusion weights are fitted on validation, so that split needs its own speaker scores",
    )
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--n-enroll", type=int, default=5, help="genuine clips per speaker")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else (data_dir() / "processed" / args.corpus / "manifest.csv")
    )
    manifest = Manifest.load(manifest_path).for_split(args.split_name)
    if args.limit:
        from kavach.training.loop import stratified_subset

        manifest = stratified_subset(manifest, args.limit, seed=0)

    cache_root = (
        Path(args.cache_root)
        if args.cache_root
        else (cache_dir() / args.corpus if args.corpus != "asvspoof2019" else cache_dir())
    )
    condition = CONDITIONS[args.condition]
    dataset = SpoofDataset(
        manifest,
        DatasetConfig(
            augment=condition.augment,
            augment_prob=condition.augment_prob,
            random_crop=False,
            cache_dir=condition_cache_dir(condition, cache_root),
            seed=condition.pool_seed,
        ),
    )

    print(f"corpus    : {args.corpus}:{args.split_name}  ({len(manifest)} utterances)")
    print(f"condition : {args.condition}  pool seed {condition.pool_seed}")
    print(f"enroll    : {args.n_enroll} genuine clips per speaker, excluded from trials\n")

    frame, embeddings = embed_all(dataset, EcapaEmbedder(), args.batch_size)
    summary, table = run(frame, embeddings, args.n_enroll, args.seed, args.bootstrap)

    out_dir = models_dir() / "reports" / "speaker"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.split_name == "test" else f"_{args.split_name}"
    table.to_parquet(
        out_dir / f"trials_{args.corpus}{suffix}_{args.condition}.parquet", index=False
    )

    print(
        f"\nspeakers enrolled : {summary['n_speakers']}"
        f"  (skipped {summary['skipped_speakers']} with too few genuine clips)"
    )
    print(
        f"trials            : {summary['n_trials']} "
        f"({summary['n_bonafide']} bonafide / {summary['n_spoof']} spoof)"
    )
    print(
        f"mean cosine       : bonafide {summary['mean_cosine_bonafide']:.3f}  "
        f"spoof {summary['mean_cosine_spoof']:.3f}"
    )
    print(
        f"EER               : {summary['eer'] * 100:.2f}%  "
        f"[{summary['eer_lo'] * 100:.2f}-{summary['eer_hi'] * 100:.2f}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
