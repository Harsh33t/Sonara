#!/usr/bin/env python3
"""Train the AASIST head on frozen XLS-R features.

    uv run python scripts/train.py --config configs/train_clean.yaml
    uv run python scripts/train.py --config configs/train_codec.yaml
    uv run python scripts/train.py --config configs/train_codec.yaml --epochs 1 --limit 2000

--limit subsamples the training split, for smoke-testing the loop without committing to
a full run. Any config field can be overridden from the command line.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.data.asvspoof import Manifest
from kavach.training.loop import TrainConfig, Trainer, stratified_subset
from kavach.utils.paths import cache_dir, data_dir, load_dotenv, models_dir


def load_config(path: Path, overrides: dict) -> TrainConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    known = set(TrainConfig.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise SystemExit(f"unknown config keys in {path.name}: {sorted(unknown)}")
    raw.update({k: v for k, v in overrides.items() if v is not None})
    if "class_weights" in raw:
        raw["class_weights"] = tuple(raw["class_weights"])
    return TrainConfig(**raw)


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Train the Kavach spoof detector")
    parser.add_argument("--config", required=True, help="path to a training yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--limit", type=int, default=None, help="subsample the train split")
    parser.add_argument("--no-tensorboard", action="store_true")
    # Config overrides
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--val-subset", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(
        Path(args.config),
        {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "workers": args.workers,
            "val_subset": args.val_subset,
            "patience": args.patience,
            "seed": args.seed,
        },
    )

    manifest_path = Path(args.manifest) if args.manifest else (
        data_dir() / "processed" / "asvspoof2019" / "manifest.csv"
    )
    manifest = Manifest.load(manifest_path)

    if args.limit:
        train = stratified_subset(manifest.for_split("train"), args.limit, config.seed)
        rest = manifest.frame[manifest.frame["split"] != "train"]
        import pandas as pd

        manifest = Manifest(pd.concat([train.frame, rest], ignore_index=True))
        print(f"[smoke test] train split limited to {len(train)} utterances\n")

    out_dir = Path(args.out_dir) if args.out_dir else models_dir() / config.name
    cache = Path(args.cache_dir) if args.cache_dir else cache_dir() / "degraded"

    print(f"manifest   : {manifest_path}")
    print(f"output     : {out_dir}")
    print(f"cache      : {cache if config.augment else '(unused, clean config)'}")

    trainer = Trainer(config, manifest, out_dir, cache_dir=cache if config.augment else None)
    trainer.fit(tensorboard=not args.no_tensorboard)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
