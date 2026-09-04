#!/usr/bin/env python3
"""Evaluate trained checkpoints and emit the 2x2 codec matrix.

    uv run python scripts/evaluate.py \
        --checkpoint clean=models_store/clean/best.pt \
        --checkpoint codec_augmented=models_store/codec_augmented/best.pt \
        --conditions clean codec codec_unseen codec_unseen_b

Writes a markdown report and a JSON of every cell. Every model sees byte-identical
audio per condition - see kavach.eval.matrix for why that matters.

The `codec` condition reuses the telephony pool a codec-augmented model trained on, so
its EER is matched-channel and optimistic. `codec_unseen*` build their pools from other
seeds and are the numbers to quote. Each pool needs its own degradation cache; warm one
with

    uv run python scripts/warm_cache.py --split test --match-eval \
        --seed 20260827 --cache-dir data/cache/degraded_eval_seed20260827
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

from kavach.data.asvspoof import BONAFIDE_SYSTEM, UNSEEN_ATTACKS, Manifest
from kavach.eval.matrix import (
    CONDITIONS,
    TRAINING_POOL_SEED,
    build_cell,
    cells_to_dict,
    condition_cache_dir,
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


def describe_corpus(manifest) -> str:
    """One line about what is being scored, derived from the manifest, not assumed.

    The ASVspoof claim - unseen attacks A07-A19, unseen speakers - is a property of that
    corpus's eval split, not of evaluation in general. Asserting it over a corpus that has
    no A-codes would be a false statement in an otherwise honest report.
    """
    systems = set(manifest.systems)
    asvspoof_attacks = sorted(systems & UNSEEN_ATTACKS)
    if asvspoof_attacks:
        return (
            f"Attacks {asvspoof_attacks[0]}-{asvspoof_attacks[-1]} and the eval speakers "
            "are unseen in training."
        )
    spoof_systems = sorted(s for s in systems if s != BONAFIDE_SYSTEM)
    return (
        f"**Cross-dataset**: no utterance, speaker or synthesiser here was seen in "
        f"training. The corpus does not identify which system produced each spoof "
        f"({', '.join(spoof_systems) or 'none'}), so there is no per-attack breakdown."
    )


def render_method(args, manifest) -> str:
    """The caveats that keep every number in this report honestly readable."""
    return "\n".join(
        [
            "## Method and caveats",
            "",
            (f"- Split `{args.split}`, {len(manifest)} utterances. {describe_corpus(manifest)}"),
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
                f"- The `codec` condition draws from the pool seeded {TRAINING_POOL_SEED}, which "
                "is **the same pool a codec-augmented model trains on**. Its EER is therefore "
                "*matched-channel*: unseen attacks and unseen speakers, but seen codec "
                "configurations, and an optimistic estimate for an arbitrary carrier path. Each "
                "`codec_unseen*` condition uses a different seed, so those paths are genuinely "
                "held out - quote those."
            ),
            (
                "- A held-out pool differs in its channel *configurations* (bitrate, packet "
                "loss, burst length, concealment, SNR, hum), not in its codec families: there "
                "are only six real telephony families and both pools sample from them. This "
                "measures generalisation to unseen channel conditions, not to an unseen codec."
            ),
        ]
    )


def pool_difficulty(pool) -> str:
    """Coarse difficulty summary of a pool, so "harsher" is checkable, not asserted.

    A held-out pool that is also nastier would inflate the generalisation gap. Codec mix,
    mean SNR and mean packet loss are the three knobs that move EER most, so print them
    next to every pool and let the reader judge whether two pools are comparable.
    """
    from collections import Counter

    mix = ", ".join(f"{k}x{v}" for k, v in sorted(Counter(c.codec for c in pool).items()))
    snr = [c.snr_db for c in pool if c.snr_db is not None]
    mean_snr = sum(snr) / len(snr) if snr else float("nan")
    mean_loss = sum(c.packet_loss for c in pool) / len(pool)
    return f"Mix: {mix}. Mean SNR {mean_snr:.1f} dB, mean packet loss {mean_loss:.1%}."


def render_pools(condition_names: list[str]) -> str:
    """Print the exact telephony paths behind every augmented condition in this run.

    A held-out claim is only checkable if the reader can see both pools, so the report
    carries the configurations rather than just the seed that generated them.
    """
    from kavach.data.dataset import build_augmentation_pool, pool_fingerprint

    sections: list[str] = []
    seen: set[int] = set()
    for name in condition_names:
        condition = CONDITIONS[name]
        if not condition.augment or condition.pool_seed in seen:
            continue
        seen.add(condition.pool_seed)
        pool = build_augmentation_pool(8, condition.pool_seed)
        status = (
            "held out - unseen in training"
            if condition.is_held_out
            else ("matched - this is the training pool")
        )
        sections.append(
            "\n".join(
                [
                    f"### Pool seed {condition.pool_seed} (`{name}`, {status})",
                    "",
                    f"Fingerprint `{pool_fingerprint(pool)}`. {pool_difficulty(pool)}",
                    "",
                    *[f"{i}. {cfg.describe()}" for i, cfg in enumerate(pool)],
                ]
            )
        )
    if not sections:
        return ""
    return "\n\n".join(["## Telephony pools", *sections])


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Kavach evaluation matrix")
    parser.add_argument("--checkpoint", action="append", required=True, help="name=path")
    parser.add_argument(
        "--conditions", nargs="+", default=["clean", "codec"], choices=sorted(CONDITIONS)
    )
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--cache-root",
        default=None,
        help="root for degradation caches; give each corpus its own (default data/cache)",
    )
    parser.add_argument("--limit", type=int, default=None, help="subsample for a quick check")
    parser.add_argument(
        "--save-scores",
        action="store_true",
        help="write per-utterance scores to parquet, which Phase 4 fusion needs to align "
        "this model's output with the secondary signals on the same utterances",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()

    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else (data_dir() / "processed" / "asvspoof2019" / "manifest.csv")
    )
    manifest = Manifest.load(manifest_path).for_split(args.split)
    if args.limit:
        from kavach.training.loop import stratified_subset

        manifest = stratified_subset(manifest, args.limit, seed=0)

    out_dir = Path(args.out_dir) if args.out_dir else models_dir() / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_root) if args.cache_root else cache_dir()

    # Names the corpus by the directory its manifest lives in, e.g. "in_the_wild".
    corpus_tag = manifest_path.parent.name

    checkpoints = [parse_checkpoint(c) for c in args.checkpoint]
    for name, path in checkpoints:
        if not path.exists():
            raise SystemExit(f"checkpoint not found for {name!r}: {path}")

    print(f"split      : {args.split}  ({len(manifest)} utterances)")
    print(f"models     : {', '.join(n for n, _ in checkpoints)}")
    print("conditions :")
    for condition_name in args.conditions:
        condition = CONDITIONS[condition_name]
        cache_path = condition_cache_dir(condition, cache_root)
        tag = "HELD OUT" if condition.is_held_out else ("matched" if condition.augment else "-")
        print(
            f"  {condition_name:<15} pool seed {condition.pool_seed:<9} {tag:<9} "
            f"cache {cache_path.name if cache_path else '(none needed)'}"
        )
    print()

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
            scores, labels, systems, utt_ids = score_model(
                model,
                extractor,
                manifest,
                condition,
                cache_root=cache_root,
                batch_size=args.batch_size,
                workers=args.workers,
            )
            cell = build_cell(name, condition, scores, labels, systems, bootstrap=args.bootstrap)
            cells.append(cell)

            if args.save_scores:
                import pandas as pd

                # The corpus tag matters: two corpora share split and condition names,
                # and without it a second run silently overwrites the first one's scores.
                score_path = (
                    out_dir / f"scores_{corpus_tag}_{name}_{args.split}_{condition_name}.parquet"
                )
                pd.DataFrame(
                    {
                        "utt_id": list(utt_ids),
                        "system_id": systems,
                        "label": labels.astype(int),
                        "score": scores.astype(float),
                    }
                ).to_parquet(score_path, index=False)
            lo, hi = cell.eer_ci
            print(
                f"  {condition_name:<15} EER {cell.eer_pct:6.2f}%  "
                f"[{lo * 100:.2f}-{hi * 100:.2f}]  min-tDCF {cell.min_tdcf:.4f}  "
                f"({time.perf_counter() - started:.0f}s)",
                flush=True,
            )

    matrix = render_matrix(cells)
    attacks = render_per_attack(cells)

    method = "\n\n".join([render_method(args, manifest), render_pools(args.conditions)]).strip()

    report = "\n\n".join(
        [
            "# Kavach evaluation report",
            (
                f"Split: `{args.split}` ({len(manifest)} utterances). "
                f"min-tDCF uses a fixed ASV operating point, not the official per-trial score file."
            ),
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
