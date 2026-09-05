#!/usr/bin/env python3
"""Merge ASVspoof with locally generated modern spoofs into one training manifest.

    uv run python scripts/build_augmented_manifest.py

Produces `data/processed/asvspoof2019_modern/manifest.csv`: the full ASVspoof corpus plus
XTTS-v2 clones of the *train* and *validation* speakers, so a model can be trained against
2019 and 2024 attacks together.

The measured reason for doing this: against XTTS clones of its own eval speakers, the
codec-augmented detector goes from 12.12% to 23.33% EER under held-out telephony. Attack
age costs about eleven points, roughly half the gap between the in-domain number and the
In-the-Wild one. Phase 2 already showed that training through a distribution shift closes
most of a gap of that shape; this applies the same move to attack age rather than channel.

Three invariants, each of which would otherwise quietly invalidate the result:

**Modern spoofs go only into the split whose speakers they clone.** Train-speaker clones
are train rows, dev-speaker clones are validation rows. A clone of a test speaker must
never enter training - that is speaker leakage, and it is the usual cause of an
implausibly good ASVspoof number.

**Voice-reference clips stay out of nothing.** They remain ordinary bonafide training rows
here, unlike in the eval manifest: a reference clip is a real recording and there is no
trial being contaminated, only a model being fitted.

**Eval is untouched.** The test split is copied through unchanged so every number already
measured on it stays comparable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.data.asvspoof import MANIFEST_COLUMNS, Manifest, check_integrity
from kavach.utils.paths import data_dir, load_dotenv


def generated_rows(root: Path, split: str) -> pd.DataFrame:
    """Spoof rows from a generation run, tagged with the split they belong to."""
    meta = root / "generated.csv"
    if not meta.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    frame = pd.read_csv(meta)
    frame = frame[frame.label == 0]
    rows = []
    for record in frame.itertuples(index=False):
        rows.append(
            {
                "utt_id": record.utt_id,
                "speaker_id": record.speaker_id,
                "system_id": record.system_id,
                "label": 0,
                "split": split,
                "path": record.path,
                "duration_s": round(float(sf.info(record.path).duration), 4),
            }
        )
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def check_split_membership(rows: pd.DataFrame, base: pd.DataFrame, split: str) -> None:
    """Refuse clones of speakers who do not belong to the split they are joining.

    This is the guard that matters most in this script. A clone of a *test* speaker
    entering training means the model is fitted on a voice it will later be judged on,
    which is the usual cause of an implausibly good ASVspoof number and would invalidate
    every eval figure downstream. It raises rather than warns because a warning in a long
    build log is a finding nobody reads.
    """
    expected = set(base.loc[base.split == split, "speaker_id"])
    stray = set(rows.speaker_id) - expected
    if stray:
        raise SystemExit(
            f"clones of speakers absent from the {split} split: {sorted(stray)[:5]}. "
            "Adding them would leak speakers across splits."
        )


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Merge ASVspoof with modern spoofs")
    parser.add_argument("--asvspoof", default=None)
    parser.add_argument("--train-spoofs", default=None)
    parser.add_argument("--dev-spoofs", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    processed = data_dir() / "processed"
    base_path = (
        Path(args.asvspoof) if args.asvspoof else (processed / "asvspoof2019" / "manifest.csv")
    )
    base = Manifest.load(base_path).frame.copy()

    additions = []
    for root, split in (
        (
            Path(args.train_spoofs) if args.train_spoofs else processed / "modern_spoofs_train",
            "train",
        ),
        (
            Path(args.dev_spoofs) if args.dev_spoofs else processed / "modern_spoofs_dev",
            "validation",
        ),
    ):
        rows = generated_rows(root, split)
        if rows.empty:
            print(f"  no generated spoofs under {root}")
            continue
        check_split_membership(rows, base, split)
        print(
            f"  {len(rows)} {rows.system_id.iloc[0]} spoofs -> {split} "
            f"({rows.speaker_id.nunique()} speakers)"
        )
        additions.append(rows)

    if not additions:
        raise SystemExit("nothing to merge; generate spoofs first")

    merged = Manifest(pd.concat([base, *additions], ignore_index=True))
    out = Path(args.out) if args.out else processed / "asvspoof2019_modern" / "manifest.csv"
    merged.save(out)

    print(f"\n{'split':<12} {'utts':>7} {'bonafide':>9} {'spoof':>7} {'systems'}")
    for split in ("train", "validation", "test"):
        part = merged.for_split(split)
        counts = part.label_counts()
        systems = sorted(part.systems)
        modern = [s for s in systems if not (s.startswith("A") and s[1:].isdigit())]
        print(
            f"{split:<12} {len(part):>7} {counts['bonafide']:>9} {counts['spoof']:>7} "
            f"{len(systems)} total"
            f"{', modern: ' + ', '.join(modern) if modern else ''}"
        )

    # strict_counts off: the official per-split totals no longer apply once modern spoofs
    # are added. The checks that matter here - speaker leakage across splits, attacks
    # shared between training and eval - still run and still decide the exit code.
    report = check_integrity(merged, strict_counts=False)
    print(f"\n{report.render()}")
    print(f"\nmanifest: {out}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
