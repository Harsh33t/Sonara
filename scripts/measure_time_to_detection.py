#!/usr/bin/env python3
"""Time-to-detection: seconds of speech before the risk score becomes convincing.

    uv run python scripts/measure_time_to_detection.py \
        --checkpoint codec_augmented=models_store/codec_augmented/best.pt \
        --manifest data/processed/in_the_wild/manifest.csv \
        --cache-root data/cache/in_the_wild \
        --conditions clean codec_unseen --min-duration 8

This is the headline metric of the whole system and the one nobody else reports, so the
ways it can be quietly inflated are worth naming.

**It cannot be measured on ASVspoof utterances.** Measured on the eval split: median
duration 2.82 s, p90 5.06 s, and 0.9% of files reach 8 s. At a 2 s window on a 1 s hop
that is one or two chunks, so "did it cross within 3 s" would be answering "was the file
longer than 3 s". In-the-Wild has 3,481 files of 8 s or more across 54 speakers - real
continuous audio rather than utterances spliced end to end, which would put a synthetic
discontinuity every few seconds into the exact signal the detector reads.

**The threshold is on a calibrated probability, so the calibration must not see the
speakers it is reported on.** Chunk scores are raw logits; crossing "90% confidence"
means nothing until they are mapped to probabilities. That mapping is fitted on one half
of the speakers and applied to the other, the same discipline Phase 4 fusion uses, for
the same reason: an earlier rank-mean probe scanned its weight over the set it reported
on and produced a number that was an upper bound rather than a measurement.

**A latency is meaningless without the false-alarm rate beside it.** Any threshold
detects instantly if it is willing to flag everybody, which is why `time_to_detection`
returns both and this report prints both. Kavach recommends verification rather than
rejection, but a false alarm still sends a real person through a challenge they did not
need.

**The window length is a real choice, not a detail.** The AASIST head was trained on 4 s
crops. A 2 s window halves the latency floor and shifts the model off its training
distribution at the same time, so the report prints chunk-level EER at whatever window
was used - a fast detection from a detector that has stopped working is not a result.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.audio.chunker import DEFAULT_HOP_S
from kavach.data.asvspoof import Manifest
from kavach.data.dataset import DatasetConfig, SpoofDataset
from kavach.eval.chunks import ChunkedUtterances, collate, score_chunks  # noqa: F401
from kavach.eval.matrix import CONDITIONS, condition_cache_dir
from kavach.eval.metrics import compute_eer
from kavach.features.ssl import FrozenSslExtractor, SslConfig
from kavach.fusion.calibrate import ScoreFusion, expected_calibration_error
from kavach.fusion.streaming import DEFAULT_HALF_LIFE_S, EmaRiskAggregator
from kavach.training.loop import load_checkpoint
from kavach.utils.paths import cache_dir, data_dir, load_dotenv, models_dir

THRESHOLDS = (0.80, 0.90, 0.95)


def speaker_split(frame: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Halve the speakers, so calibration never sees a speaker it is reported on."""
    speakers = np.array(sorted(frame["speaker_id"].unique()))
    np.random.default_rng(seed).shuffle(speakers)
    cut = len(speakers) // 2
    return speakers[:cut], speakers[cut:]


def streams_from(frame: pd.DataFrame) -> tuple[list, list]:
    """Group calibrated chunk risks back into per-call sequences, in chunk order."""
    streams, durations = [], []
    for _, group in frame.sort_values(["utt_id", "chunk"]).groupby("utt_id", sort=False):
        streams.append((int(group["label"].iloc[0]), group["risk"].to_numpy()))
        durations.append(group["speech_s"].to_numpy())
    return streams, durations


def measure(frame: pd.DataFrame, half_life_s: float, use_vad: bool) -> list[dict]:
    """Latency at each threshold, over calls whose windows are already calibrated."""
    streams, durations = streams_from(frame)
    results = []
    # Variable per-window speech means the aggregator is stepped per call here rather than
    # going through `time_to_detection`, which assumes one duration for the whole set.
    for threshold in THRESHOLDS:
        spoof, bonafide = [], []
        n_spoof = n_bonafide = 0
        for (label, risks), speech in zip(streams, durations, strict=True):
            aggregator = EmaRiskAggregator(half_life_s=half_life_s, threshold=threshold)
            for risk, seconds in zip(risks, speech, strict=True):
                if seconds <= 0.0:
                    continue  # a window with no speech carries no evidence
                aggregator.update(float(risk), float(seconds))
            if label == 1:
                n_bonafide += 1
                target = bonafide
            else:
                n_spoof += 1
                target = spoof
            if aggregator.declared_at is not None:
                target.append(aggregator.declared_at)

        results.append(
            {
                "threshold": threshold,
                "half_life_s": half_life_s,
                "speech_clock": "vad" if use_vad else "window",
                "n_spoof": n_spoof,
                "n_bonafide": n_bonafide,
                "n_detected": len(spoof),
                "detection_rate": len(spoof) / n_spoof if n_spoof else 0.0,
                "median_s": float(np.median(spoof)) if spoof else None,
                "p90_s": float(np.quantile(spoof, 0.9)) if spoof else None,
                "n_false_alarm": len(bonafide),
                "false_alarm_rate": len(bonafide) / n_bonafide if n_bonafide else 0.0,
            }
        )
    return results


def render(report: dict) -> str:
    lines = [
        "# Time-to-detection",
        "",
        (
            f"Seconds of speech before the smoothed risk crosses a threshold and holds it. "
            f"Corpus `{report['corpus']}`, {report['n_utterances']} calls of "
            f"{report['min_duration_s']} s or longer, {report['n_speakers']} speakers."
        ),
        "",
        (
            f"Windows are {report['window_s']} s on a {report['hop_s']} s hop. Calibration "
            f"was fitted on {report['n_calibration_speakers']} speakers and every number "
            f"below is reported on the {report['n_report_speakers']} speakers it never saw. "
            f"The speech clock is `{report['speech_clock']}`."
        ),
        "",
    ]
    for name, block in report["models"].items():
        lines += [f"## {name}", ""]
        for condition, cell in block.items():
            lines += [
                f"### {condition}",
                "",
                (
                    f"Chunk-level EER at this window: **{cell['chunk_eer'] * 100:.2f}%** "
                    f"over {cell['n_chunks']} windows. Calibration ECE {cell['ece']:.3f}."
                ),
                "",
                "| threshold | median | p90 | detected | false alarms |",
                "|---|---|---|---|---|",
            ]
            for row in cell["latency"]:
                median = "never" if row["median_s"] is None else f"{row['median_s']:.2f} s"
                p90 = "never" if row["p90_s"] is None else f"{row['p90_s']:.2f} s"
                lines.append(
                    f"| {row['threshold']:.2f} | {median} | {p90} | "
                    f"{row['n_detected']}/{row['n_spoof']} ({row['detection_rate']:.1%}) | "
                    f"{row['n_false_alarm']}/{row['n_bonafide']} "
                    f"({row['false_alarm_rate']:.1%}) |"
                )
            lines.append("")
    lines += [
        "## How to read this",
        "",
        (
            "A median latency is quoted over the calls that were detected at all; the "
            "detection rate beside it is what stops a fast median over a third of the calls "
            "reading as a fast median over all of them. Undetected calls are censored, not "
            "dropped and not counted as the maximum."
        ),
        "",
        (
            "The false-alarm column is the price of the threshold. Kavach recommends "
            "verification rather than rejection, so a false alarm costs a real caller an "
            "unnecessary challenge rather than a blocked call - but it is still a cost, and "
            "a latency without it is not a measurement."
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Time-to-detection over long calls")
    parser.add_argument("--checkpoint", action="append", required=True, help="name=path")
    parser.add_argument(
        "--manifest", default=str(data_dir() / "processed" / "in_the_wild" / "manifest.csv")
    )
    parser.add_argument("--split", default=None)
    parser.add_argument(
        "--conditions", nargs="+", default=["clean", "codec_unseen"], choices=sorted(CONDITIONS)
    )
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--min-duration", type=float, default=8.0)
    parser.add_argument(
        "--window", type=float, default=4.0, help="analysis window; 4.0 matches the training crop"
    )
    parser.add_argument("--hop", type=float, default=DEFAULT_HOP_S)
    parser.add_argument("--half-life", type=float, default=DEFAULT_HALF_LIFE_S)
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="clock latency in window seconds instead of speech seconds",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest = Manifest.load(manifest_path)
    if args.split:
        manifest = manifest.for_split(args.split)
    corpus = manifest_path.parent.name

    # Long files only. A 2.8 s median utterance answers "was the file longer than 3 s",
    # not "how fast does the score diverge" - see the module docstring.
    frame = manifest.frame
    frame = frame[frame["duration_s"] >= args.min_duration]
    if frame.empty:
        raise SystemExit(
            f"no utterance in {manifest_path} reaches {args.min_duration} s; "
            "time-to-detection needs continuous calls, not single utterances"
        )
    if args.limit and len(frame) > args.limit:
        frame = frame.sample(n=args.limit, random_state=args.seed).sort_index()
    manifest = Manifest(frame)

    cache_root = Path(args.cache_root) if args.cache_root else cache_dir()
    out_dir = Path(args.out_dir) if args.out_dir else models_dir() / "reports" / "time_to_detection"
    out_dir.mkdir(parents=True, exist_ok=True)

    speakers = sorted(frame["speaker_id"].unique())
    print(
        f"corpus     : {corpus}  ({len(manifest)} calls >= {args.min_duration}s, "
        f"{len(speakers)} speakers)"
    )
    print(
        f"windows    : {args.window}s window, {args.hop}s hop, "
        f"speech clock {'window' if args.no_vad else 'vad'}"
    )
    print(f"half-life  : {args.half_life}s\n")

    checkpoints = []
    for spec in args.checkpoint:
        name, _, path = spec.partition("=")
        path = Path(path or name)
        if not path.exists():
            raise SystemExit(f"checkpoint not found for {name!r}: {path}")
        checkpoints.append((name, path))

    extractor = None
    report: dict = {
        "corpus": corpus,
        "n_utterances": len(manifest),
        "n_speakers": len(speakers),
        "min_duration_s": args.min_duration,
        "window_s": args.window,
        "hop_s": args.hop,
        "half_life_s": args.half_life,
        "speech_clock": "window" if args.no_vad else "vad",
        "models": {},
    }

    for name, path in checkpoints:
        model, payload = load_checkpoint(path)
        if extractor is None:
            extractor = FrozenSslExtractor(
                SslConfig(model_name=payload["ssl_model"], layer=payload["ssl_layer"])
            )
        print(f"{name}: epoch {payload['epoch']}, dev EER {payload['val_eer']:.2%}")
        report["models"][name] = {}

        for condition_name in args.conditions:
            condition = CONDITIONS[condition_name]
            base = SpoofDataset(
                manifest,
                DatasetConfig(
                    crop_seconds=args.window,
                    augment=condition.augment,
                    augment_prob=condition.augment_prob,
                    random_crop=False,
                    cache_dir=condition_cache_dir(condition, cache_root),
                    seed=condition.pool_seed,
                ),
            )
            started = time.perf_counter()
            frame = score_chunks(
                model,
                extractor,
                ChunkedUtterances(manifest, base, args.window, args.hop, not args.no_vad),
                batch_size=args.batch_size,
                workers=args.workers,
            )

            fit_speakers, report_speakers = speaker_split(frame, args.seed)
            fit = frame[frame["speaker_id"].isin(fit_speakers)]
            held = frame[frame["speaker_id"].isin(report_speakers)].copy()

            fusion = ScoreFusion(["artifact"]).fit(fit[["artifact", "label"]])
            held["risk"] = 1.0 - fusion.predict_proba(held[["artifact"]])

            bonafide = held.loc[held["label"] == 1, "artifact"].to_numpy()
            spoof = held.loc[held["label"] == 0, "artifact"].to_numpy()
            chunk_eer = (
                float(compute_eer(bonafide, spoof)[0])
                if len(spoof) and len(bonafide)
                else float("nan")
            )

            cell = {
                "chunk_eer": chunk_eer,
                "n_chunks": len(held),
                "ece": float(
                    expected_calibration_error(
                        1.0 - held["risk"].to_numpy(), held["label"].to_numpy()
                    )
                ),
                "latency": measure(held, args.half_life, not args.no_vad),
            }
            report["models"][name][condition_name] = cell
            report["n_calibration_speakers"] = len(fit_speakers)
            report["n_report_speakers"] = len(report_speakers)

            elapsed = time.perf_counter() - started
            print(
                f"  {condition_name:<14} chunk EER {chunk_eer:6.2%}  "
                f"{len(held)} windows  {elapsed / 60:.1f} min"
            )
            for row in cell["latency"]:
                median = "never" if row["median_s"] is None else f"{row['median_s']:.2f}s"
                print(
                    f"    p>={row['threshold']:.2f}  median {median:>7}  "
                    f"detected {row['detection_rate']:6.1%}  "
                    f"false alarms {row['false_alarm_rate']:6.1%}"
                )

    stem = f"ttd_{corpus}_{int(args.window * 10):03d}w"
    (out_dir / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / f"{stem}.md").write_text(render(report), encoding="utf-8")
    print(f"\nwrote {out_dir / f'{stem}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
