#!/usr/bin/env python3
"""Evaluate trained checkpoints and emit the 2x2 codec matrix.

    uv run python scripts/evaluate.py \
        --checkpoint clean=models_store/clean/best.pt \
        --checkpoint codec_augmented=models_store/codec_augmented/best.pt \
        --conditions clean codec

Writes a markdown report and a JSON of every cell. Every model sees byte-identical
audio per condition - see kavach.eval.matrix for why that matters.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.data.asvspoof import Manifest
from kavach.eval.matrix import (
    CONDITIONS,
    build_cell,
    cells_to_dict,
    render_matrix,
    render_per_attack,
    score_model,
)
from kavach.features.ssl import FrozenSslExtractor, SslConfig
from kavach.training.loop import load_checkpoint
from kavach.utils.paths import cache_dir, data_dir, load_dotenv, models_dir


def parse_checkpoint(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise SystemExit(f"--checkpoint expects name=path, got {spec!r}")
    name, _, path = spec.partition("=")
    return name, Path(path)


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Kavach evaluation matrix")
    parser.add_argument("--checkpoint", action="append", required=True, help="name=path")
    parser.add_argument("--conditions", nargs="+", default=["clean", "codec"],
                        choices=sorted(CONDITIONS))
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--limit", type=int, default=None, help="subsample for a quick check")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()

    manifest_path = Path(args.manifest) if args.manifest else (
        data_dir() / "processed" / "asvspoof2019" / "manifest.csv"
    )
    manifest = Manifest.load(manifest_path).for_split(args.split)
    if args.limit:
        from kavach.training.loop import stratified_subset

        manifest = stratified_subset(manifest, args.limit, seed=0)

    out_dir = Path(args.out_dir) if args.out_dir else models_dir() / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir() / "degraded_eval"

    checkpoints = [parse_checkpoint(c) for c in args.checkpoint]
    for name, path in checkpoints:
        if not path.exists():
            raise SystemExit(f"checkpoint not found for {name!r}: {path}")

    print(f"split      : {args.split}  ({len(manifest)} utterances)")
    print(f"conditions : {', '.join(args.conditions)}")
    print(f"models     : {', '.join(n for n, _ in checkpoints)}\n")

    extractor = None
    cells = []
    for name, path in checkpoints:
        model, payload = load_checkpoint(path)
        if extractor is None:
            extractor = FrozenSslExtractor(
                SslConfig(model_name=payload["ssl_model"], layer=payload["ssl_layer"])
            )
        print(f"{name}: epoch {payload['epoch']}, dev EER {payload['val_eer']:.2%}")

        for condition_name in args.conditions:
            condition = CONDITIONS[condition_name]
            started = time.perf_counter()
            scores, labels, systems = score_model(
                model, extractor, manifest, condition, cache_dir=cache,
                batch_size=args.batch_size, workers=args.workers,
            )
            cell = build_cell(name, condition, scores, labels, systems, bootstrap=args.bootstrap)
            cells.append(cell)
            lo, hi = cell.eer_ci
            print(f"  {condition_name:<6} EER {cell.eer_pct:6.2f}%  "
                  f"[{lo * 100:.2f}-{hi * 100:.2f}]  min-tDCF {cell.min_tdcf:.4f}  "
                  f"({time.perf_counter() - started:.0f}s)")

    matrix = render_matrix(cells)
    attacks = render_per_attack(cells)

    from kavach.data.dataset import DatasetConfig, build_augmentation_pool

    pool_cfg = DatasetConfig()
    eval_pool = build_augmentation_pool(pool_cfg.pool_size, pool_cfg.seed)
    method = "\n".join([
        "## Method and caveats",
        "",
        (
            f"- Split `{args.split}`, {len(manifest)} utterances. Attacks A07-A19 and the "
            "eval speakers are unseen in training."
        ),
        (
            "- Each utterance is scored on a **deterministic 4 s centre crop**, not the "
            "full utterance. Identical across models so the comparison is fair, but it is "
            "not full-utterance scoring."
        ),
        (
            "- min-tDCF uses a **fixed ASV operating point**, not the organisers' per-trial "
            "score file. Do not present it as the official metric."
        ),
        (
            f"- The `codec` condition draws from a pool of {len(eval_pool)} telephony paths "
            f"built from seed {pool_cfg.seed}. **A codec-augmented model trains on that same "
            "pool**, so its codec-condition EER reflects *matched* channel conditions: "
            "unseen attacks and unseen speakers, but seen codec configurations. It is "
            "therefore an optimistic estimate of performance over an arbitrary real "
            "carrier path."
        ),
    ])

    report = "\n\n".join(
        [
            "# Kavach evaluation report",
            (f"Split: `{args.split}` ({len(manifest)} utterances). "
            f"min-tDCF uses a fixed ASV operating point, not the official per-trial score file."),
            "## Codec matrix",
            matrix,
            method,
            "## Per-attack breakdown" if attacks else "",
            attacks,
        ]
    ).strip()

    report_path = out_dir / f"eval_{args.split}.md"
    report_path.write_text(report + "\n", encoding="utf-8")
    (out_dir / f"eval_{args.split}.json").write_text(
        json.dumps(cells_to_dict(cells), indent=2), encoding="utf-8"
    )

    print("\n" + matrix)
    print(f"\nreport: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
