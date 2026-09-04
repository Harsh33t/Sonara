#!/usr/bin/env python3
"""Fit and save the chunk-level calibrator the live demo needs.

    uv run python scripts/fit_chunk_calibrator.py \
        --checkpoint models_store/codec_augmented/best.pt --condition codec_unseen

The artifact model emits a raw logit, measured across roughly -46 to +12. A demo that
showed that to an operator, or thresholded it at "90% confidence", would be inventing a
probability. This fits the mapping once, on a split that is never evaluated, and saves it
so the demo loads a fixed calibration rather than deriving one from the audio in front of
it - which would be the matched-condition mistake in its purest form.

Fitted on the ASVspoof **validation** split. That is in-domain, and it is the honest choice
available: In-the-Wild is the evaluation corpus, so fitting there and reporting there would
leak. The consequence has to be stated wherever the probability is shown - expected
calibration error is 0.0701 in-domain but **0.26** on In-the-Wild, because prior correction
fixes a base-rate mismatch and does nothing about domain shift. The ranking is unaffected;
what the number *means* is.

Only utterances long enough to fill a window are used. ASVspoof's median duration is under
3 s, so most files would otherwise contribute padded or tiled windows, and the calibration
would be fitted on a window shape the streaming path never produces.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.audio.chunker import DEFAULT_HOP_S
from kavach.data.asvspoof import Manifest
from kavach.data.dataset import DatasetConfig, SpoofDataset
from kavach.eval.chunks import ChunkedUtterances, score_chunks
from kavach.eval.matrix import CONDITIONS, condition_cache_dir
from kavach.eval.metrics import compute_eer
from kavach.features.ssl import FrozenSslExtractor, SslConfig
from kavach.fusion.calibrate import ScoreFusion, expected_calibration_error
from kavach.training.loop import load_checkpoint
from kavach.utils.paths import cache_dir, data_dir, load_dotenv, models_dir


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Fit the chunk-level calibrator")
    parser.add_argument("--checkpoint", default="models_store/codec_augmented/best.pt")
    parser.add_argument(
        "--manifest", default=str(data_dir() / "processed" / "asvspoof2019" / "manifest.csv")
    )
    parser.add_argument("--split", default="validation")
    parser.add_argument("--condition", default="codec_unseen", choices=sorted(CONDITIONS))
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--window", type=float, default=4.0)
    parser.add_argument("--hop", type=float, default=DEFAULT_HOP_S)
    parser.add_argument("--min-duration", type=float, default=4.0)
    parser.add_argument("--limit", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    manifest = Manifest.load(Path(args.manifest)).for_split(args.split)
    frame = manifest.frame
    frame = frame[frame["duration_s"] >= args.min_duration]
    if frame.empty:
        raise SystemExit(f"no {args.split} utterance reaches {args.min_duration}s")
    if args.limit and len(frame) > args.limit:
        frame = frame.sample(n=args.limit, random_state=args.seed).sort_index()
    manifest = Manifest(frame)

    condition = CONDITIONS[args.condition]
    cache_root = Path(args.cache_root) if args.cache_root else cache_dir()
    counts = manifest.label_counts()
    print(f"split      : {args.split}  ({len(manifest)} utterances >= {args.min_duration}s)")
    print(f"            bonafide {counts['bonafide']}, spoof {counts['spoof']}")
    print(f"condition  : {args.condition}  pool seed {condition.pool_seed}")

    model, payload = load_checkpoint(Path(args.checkpoint))
    extractor = FrozenSslExtractor(
        SslConfig(model_name=payload["ssl_model"], layer=payload["ssl_layer"])
    )
    print(f"checkpoint : epoch {payload['epoch']}, dev EER {payload['val_eer']:.2%}\n")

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
    chunks = score_chunks(
        model,
        extractor,
        ChunkedUtterances(manifest, base, args.window, args.hop, use_vad=False),
        batch_size=args.batch_size,
        workers=args.workers,
    )
    print(f"scored {len(chunks)} windows")

    fusion = ScoreFusion(["artifact"]).fit(chunks[["artifact", "label"]])
    probabilities = fusion.predict_proba(chunks[["artifact"]])
    labels = chunks["label"].to_numpy()

    bonafide = chunks.loc[chunks["label"] == 1, "artifact"].to_numpy()
    spoof = chunks.loc[chunks["label"] == 0, "artifact"].to_numpy()
    chunk_eer = float(compute_eer(bonafide, spoof)[0])
    ece = float(expected_calibration_error(probabilities, labels))

    out = (
        Path(args.out)
        if args.out
        else (models_dir() / "calibrators" / f"chunk_{args.condition}.joblib")
    )
    fusion.save(out)
    summary = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "condition": args.condition,
        "window_s": args.window,
        "hop_s": args.hop,
        "n_windows": len(chunks),
        "n_utterances": len(manifest),
        "chunk_eer": chunk_eer,
        "ece_in_domain": ece,
        "note": (
            "Fitted on a split that is never evaluated. In-domain ECE is reported here; "
            "measured cross-dataset ECE on In-the-Wild is 0.26, so a probability shown "
            "for out-of-domain audio is a ranking with a number attached, not a "
            "frequency. Say so wherever it is displayed."
        ),
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"chunk EER  : {chunk_eer:.2%}")
    print(f"ECE        : {ece:.4f}  (in-domain; In-the-Wild measures 0.26)")
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
