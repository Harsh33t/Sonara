#!/usr/bin/env python3
"""Train the AASIST head on frozen XLS-R features.

    uv run python scripts/train.py --config configs/train_clean.yaml
    uv run python scripts/train.py --config configs/train_codec.yaml
    uv run python scripts/train.py --config configs/train_codec.yaml --epochs 1 --limit 2000
    uv run python scripts/train.py --config configs/train_codec.yaml --resume

--limit subsamples the training split, for smoke-testing the loop without committing to
a full run. Any config field can be overridden from the command line.

--resume continues from <out-dir>/last.pt with the optimizer, scheduler, GradScaler and
epoch history intact. Without it, a run into a directory that already holds a best.pt is
refused rather than silently overwriting it at epoch 0 - pass --force if that is really
what you want.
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


def resolve_resume(flag: str | None, out_dir: Path) -> Path | None:
    """Turn --resume into a checkpoint path, or None for a fresh run."""
    if flag is None:
        return None
    path = (out_dir / "last.pt") if flag == "auto" else Path(flag)
    if not path.exists():
        raise SystemExit(
            f"--resume: {path} does not exist. Runs before resume support wrote no "
            "last.pt; drop --resume to train from scratch."
        )
    return path


def guard_existing_best(out_dir: Path, force: bool) -> None:
    """Refuse to start a fresh run on top of a best.pt that is still someone's result.

    History.best_val_eer starts at infinity, so epoch 0 of any new run unconditionally
    overwrites best.pt. That destroyed a measured checkpoint once already. A fresh run
    into a directory that already holds one now has to be asked for explicitly.
    """
    best = out_dir / "best.pt"
    if not best.exists() or force:
        return
    raise SystemExit(
        f"{best} already exists and a fresh run would overwrite it at epoch 0.\n"
        "  - continue that run instead:   --resume\n"
        "  - keep the old result:         move or rename the directory first\n"
        "  - overwrite on purpose:        --force"
    )


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Train the Kavach spoof detector")
    parser.add_argument("--config", required=True, help="path to a training yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--limit", type=int, default=None, help="subsample the train split")
    parser.add_argument("--no-tensorboard", action="store_true")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="continue a run: 'auto' (default) reads <out-dir>/last.pt, or give a path",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow a fresh run to overwrite an existing best.pt in --out-dir",
    )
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

    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else (data_dir() / "processed" / "asvspoof2019" / "manifest.csv")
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

    resume_path = resolve_resume(args.resume, out_dir)
    if resume_path is None:
        guard_existing_best(out_dir, force=args.force)

    print(f"manifest   : {manifest_path}")
    print(f"output     : {out_dir}")
    print(f"cache      : {cache if config.augment else '(unused, clean config)'}")
    print(f"resume     : {resume_path if resume_path else 'no, fresh run'}")

    trainer = Trainer(config, manifest, out_dir, cache_dir=cache if config.augment else None)
    if resume_path is not None:
        trainer.resume_from(resume_path)
    trainer.fit(tensorboard=not args.no_tensorboard)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
