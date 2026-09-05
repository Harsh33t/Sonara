#!/usr/bin/env python3
"""What the served bands actually do to real callers, before and after a prior shift.

    uv run python scripts/eval_operating_point.py --limit 3000

`evaluate.py` reports EER, which is the right summary of how well a checkpoint *ranks*
audio and is deliberately blind to where the thresholds sit. It therefore cannot answer
the only question an operator has: of the real humans who call, how many get challenged,
and of the clones, how many get through. Those depend entirely on the operating point -
the calibrator's base rate and the band floors - and are exactly what changed when the
serving path started passing a deployment prior.

So this scores In-the-Wild through the *serving* pipeline rather than a utterance-level
one: real windows, the real calibrator, the real EmaRiskAggregator, the real band floors.
The number reported per call is the peak smoothed risk, because that is what
`StreamingSession.summary()` bases its verdict on.

EER is printed alongside as a control. A prior shift is a constant in log-odds and cannot
change the ranking, so if EER moves between the two arms, something is wrong with this
script rather than interesting about the model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.data.asvspoof import Manifest
from kavach.data.dataset import DatasetConfig, SpoofDataset
from kavach.eval.chunks import ChunkedUtterances, score_chunks
from kavach.eval.metrics import compute_eer
from kavach.features.ssl import FrozenSslExtractor, SslConfig
from kavach.fusion.calibrate import ScoreFusion
from kavach.fusion.streaming import DEFAULT_DWELL, DEFAULT_HALF_LIFE_S, EmaRiskAggregator
from kavach.training.loop import load_checkpoint
from kavach.utils.paths import models_dir, project_root


def sample(manifest: Manifest, limit: int | None, seed: int) -> Manifest:
    """Stratified by label, so the spoof/bonafide mix survives subsampling."""
    frame = manifest.frame
    if limit is None or limit >= len(frame):
        return manifest
    rng = np.random.default_rng(seed)
    share = limit / len(frame)
    keep = [
        part.iloc[rng.permutation(len(part))[: max(1, round(len(part) * share))]]
        for _, part in frame.groupby("label", sort=True)
    ]
    return Manifest(pd.concat(keep).sort_index().reset_index(drop=True))


def peak_risk_per_call(chunks: pd.DataFrame, calibrator: ScoreFusion, prior: float | None):
    """Replay each utterance's windows through the serving aggregator.

    Returns one row per call: its label and the peak smoothed risk, which is the quantity
    `StreamingSession.summary()` reads its verdict from.
    """
    risks = 1.0 - calibrator.predict_proba(chunks[["artifact"]], prior=prior)
    frame = chunks.assign(risk=risks)
    rows = []
    for utt_id, group in frame.groupby("utt_id", sort=False):
        aggregator = EmaRiskAggregator(
            half_life_s=DEFAULT_HALF_LIFE_S, dwell_updates=DEFAULT_DWELL
        )
        peak = 0.0
        for risk, speech_s in zip(group["risk"], group["speech_s"], strict=True):
            if speech_s <= 0.0:
                continue
            peak = max(peak, aggregator.update(float(risk), float(speech_s)).smoothed)
        rows.append({"utt_id": utt_id, "label": int(group["label"].iloc[0]), "peak": peak})
    return pd.DataFrame(rows)


def sweep_and_report(chunks: pd.DataFrame, calibrator: ScoreFusion, args) -> list[dict]:
    """The whole trade-off surface, because one point on it is not a decision.

    Prior and floor are two knobs onto the same curve: raising the prior and lowering the
    floor move the operating point in opposite directions and largely cancel. What matters
    is where you land, so this prints the landing spot for every combination rather than
    arguing for one.
    """
    priors = [None, 0.5, 0.7, 0.8, 0.9, 0.95]
    floors = [0.5, 0.7, 0.9]
    rows: list[dict] = []

    print(f"\n{'prior':>8} | {'floor':>5} | {'humans flagged':>14} | {'clones caught':>13}")
    print(f"{'-' * 8}-+-{'-' * 5}-+-{'-' * 14}-+-{'-' * 13}")
    for prior in priors:
        calls = peak_risk_per_call(chunks, calibrator, prior)
        human = calls[calls["label"] == 1]["peak"]
        clone = calls[calls["label"] == 0]["peak"]
        for floor in floors:
            fpr, tpr = float((human >= floor).mean()), float((clone >= floor).mean())
            rows.append(
                {
                    "prior": prior,
                    "floor": floor,
                    "false_alarm_rate": fpr,
                    "detection_rate": tpr,
                    "n_human": len(human),
                    "n_clone": len(clone),
                }
            )
            label = "fitted" if prior is None else f"{prior:.2f}"
            print(f"{label:>8} | {floor:>5.2f} | {fpr:>13.1%} | {tpr:>12.1%}")

    eer, _ = compute_eer(
        -calls[calls["label"] == 1]["peak"].to_numpy(),
        -calls[calls["label"] == 0]["peak"].to_numpy(),
    )
    print(f"\nEER {eer:.2%} - identical at every row above, since neither knob reorders anything.")
    print("Both columns are properties of one curve: you slide along it, you do not leave it.")

    out_path = Path(args.out) if args.out else project_root() / "data/operating_point.json"
    out_path.write_text(json.dumps({"eer": float(eer), "grid": rows}, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default=str(project_root() / "data/processed/in_the_wild/manifest.csv"),
    )
    parser.add_argument("--checkpoint", default="models_store/codec_wideband/best.pt")
    parser.add_argument("--calibrator", default="chunk_clean_wideband")
    parser.add_argument("--limit", type=int, default=3000, help="stratified subsample")
    parser.add_argument("--window", type=float, default=4.0)
    parser.add_argument("--hop", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard", type=int, default=100, help="calls per shard")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--chunks",
        default="data/chunk_scores.parquet",
        help="cache of raw per-window logits; reused when present",
    )
    args = parser.parse_args()

    manifest = sample(Manifest.load(Path(args.manifest)), args.limit, args.seed)
    counts = manifest.frame["label"].value_counts().to_dict()
    calibrator = ScoreFusion.load(models_dir() / "calibrators" / f"{args.calibrator}.joblib")

    # The raw logits are the expensive part and they do not depend on the prior or the
    # band floors at all - those are pure arithmetic applied afterwards. Caching them
    # turns "what would threshold X do?" from a fifteen-minute rescore into an instant
    # answer, which is the difference between exploring an operating point and guessing
    # at one.
    chunk_path = Path(args.chunks)
    if not chunk_path.is_absolute():
        chunk_path = project_root() / chunk_path
    if chunk_path.exists():
        chunks = pd.read_parquet(chunk_path)
        print(f"reusing {len(chunks)} cached windows from {chunk_path}")
        sweep_and_report(chunks, calibrator, args)
        return

    print(f"scoring {len(manifest)} calls  ({counts.get(1, 0)} human, {counts.get(0, 0)} clone)")
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = project_root() / checkpoint
    model, payload = load_checkpoint(checkpoint)
    extractor = FrozenSslExtractor(
        SslConfig(model_name=payload["ssl_model"], layer=payload["ssl_layer"])
    )
    print(f"checkpoint {checkpoint.name} (epoch {payload['epoch']}, dev EER {payload['val_eer']:.2%})")

    # Scored in shards rather than one pass, for two reasons learned the hard way.
    #
    # Memory: on Apple unified memory the whole corpus in one DataLoader, with an
    # inference server holding a second copy of the same 300M model, exhausted the GPU -
    # MPS returns kIOGPUCommandBufferCallbackErrorOutOfMemory and the run neither
    # progresses nor dies, it just sits there. A shard bounds the working set and the
    # cache is dropped between them.
    #
    # Observability: score_chunks prints nothing until it returns, so a long run is
    # indistinguishable from a hung one - which is exactly how two hours went missing.
    # Per-shard timing also makes the ETA real rather than extrapolated from a smoke test.
    frame = manifest.frame
    shards = [frame.iloc[i : i + args.shard] for i in range(0, len(frame), args.shard)]
    started = time.perf_counter()
    scored: list[pd.DataFrame] = []
    done = 0

    for i, part in enumerate(shards, 1):
        shard_manifest = Manifest(part.reset_index(drop=True))
        base = SpoofDataset(
            shard_manifest,
            DatasetConfig(
                crop_seconds=args.window, augment=False, random_crop=False, seed=args.seed
            ),
        )
        scored.append(
            score_chunks(
                model,
                extractor,
                ChunkedUtterances(shard_manifest, base, args.window, args.hop, use_vad=True),
                batch_size=args.batch_size,
                workers=args.workers,
                amp=False,
            )
        )
        done += len(part)
        elapsed = time.perf_counter() - started
        eta = elapsed / done * (len(frame) - done)
        print(
            f"  shard {i}/{len(shards)}  {done}/{len(frame)} calls  "
            f"{sum(len(s) for s in scored)} windows  "
            f"{elapsed / 60:.1f}m elapsed, ~{eta / 60:.1f}m left",
            flush=True,
        )
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    chunks = pd.concat(scored, ignore_index=True)
    print(f"scored {len(chunks)} windows in {time.perf_counter() - started:.0f}s")
    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    chunks.to_parquet(chunk_path)
    print(f"cached raw window logits to {chunk_path}")

    sweep_and_report(chunks, calibrator, args)


if __name__ == "__main__":
    main()
