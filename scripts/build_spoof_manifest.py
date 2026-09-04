#!/usr/bin/env python3
"""Turn generated clones into a Kavach manifest, paired with genuine audio of the same speakers.

    uv run python scripts/build_spoof_manifest.py

Runs in the *main* venv. `generate_spoofs.py` runs in .venv-tts and knows nothing about
kavach; this is the seam between them.

The eval set it builds is deliberately narrow. It answers one question: **does a detector
tuned on 2019 attacks still work against a 2024 clone of the same speaker?** Everything
else is held fixed - same corpus, same speakers, same recording chain - so a drop here is
attributable to attack age rather than to the dozen things that differ between ASVspoof
and In-the-Wild.

Bonafide side: genuine ASVspoof utterances from exactly the speakers that were cloned,
excluding the clips used as voice references. A reference clip scored against a model
conditioned on it is not an independent trial.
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

from kavach.data.asvspoof import BONAFIDE_SYSTEM, MANIFEST_COLUMNS, Manifest
from kavach.utils.paths import data_dir, load_dotenv

# Not an ASVspoof A-code: per_attack_eer keys on A07-A19 and inventing one would corrupt
# that table. This is a 2024 system and says so. It is only the fallback - the generator
# records its own name and `spoof_system` prefers that, see below.
SPOOF_SYSTEM = "XTTS_v2"


def spoof_system(generated: pd.DataFrame, default: str = SPOOF_SYSTEM) -> str:
    """The name the generator recorded for itself, not the one this script prefers.

    This used to be the constant above, unconditionally. Run against the F5-TTS output it
    would have stamped `XTTS_v2` onto every F5 clone - silently merging the two generators
    in the one comparison built to keep them apart, and answering "can we detect this one
    generator" while reading as "can we detect modern cloning". Nothing would have raised;
    the per-attack table would simply have been wrong.

    A file mixing two generators is refused rather than guessed at: one manifest per
    generator is the whole point.
    """
    if "system_id" not in generated.columns:
        return default
    declared = sorted(
        {
            str(s)
            for s in generated.loc[generated.label == 0, "system_id"].dropna().unique()
            if str(s) not in ("", "-")
        }
    )
    if not declared:
        return default
    if len(declared) > 1:
        raise SystemExit(
            f"generated.csv mixes generators {declared}; build one manifest per generator"
        )
    return declared[0]


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Build the modern-spoof manifest")
    parser.add_argument("--generated", default=None)
    parser.add_argument("--asvspoof", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--reference-seconds",
        type=float,
        default=12.0,
        help="must match generate_spoofs.py, used only to reconstruct which clips were "
        "references when references.csv is absent",
    )
    parser.add_argument(
        "--bonafide-per-speaker",
        type=int,
        default=60,
        help="genuine clips kept per speaker, matching the generated count so the set is "
        "roughly balanced",
    )
    args = parser.parse_args()

    root = Path(args.generated) if args.generated else data_dir() / "processed" / "modern_spoofs"
    generated = pd.read_csv(root / "generated.csv")
    asvspoof_path = (
        Path(args.asvspoof)
        if args.asvspoof
        else (data_dir() / "processed" / "asvspoof2019" / "manifest.csv")
    )
    source = Manifest.load(asvspoof_path).for_split(args.split).frame

    cloned = sorted(generated.loc[generated.label == 0, "speaker_id"].unique())
    spoofs = generated[generated.label == 0].copy()
    system = spoof_system(generated)

    # Reference clips conditioned the generator, so they cannot also be trials.
    reference_ids: set[str] = set()
    references = root / "references.csv"
    if references.exists():
        reference_ids = set(pd.read_csv(references)["utt_id"])
    else:
        # Runs before the generator recorded them. Its rule is deterministic - the first
        # genuine clips of a speaker, in manifest order, until the reference duration is
        # met - so it can be reproduced exactly. references.csv supersedes this whenever
        # it exists, so the two cannot drift apart unnoticed.
        print("references.csv absent; reconstructing from the generator's selection rule")
        for speaker in cloned:
            total = 0.0
            for record in source[(source.speaker_id == speaker) & (source.label == 1)].itertuples(
                index=False
            ):
                reference_ids.add(record.utt_id)
                total += float(record.duration_s)
                if total >= args.reference_seconds:
                    break

    genuine = source[
        (source.speaker_id.isin(cloned))
        & (source.label == 1)
        & (~source.utt_id.isin(reference_ids))
    ]
    genuine = genuine.groupby("speaker_id", group_keys=False).head(args.bonafide_per_speaker).copy()

    rows = []
    for record in spoofs.itertuples(index=False):
        info = sf.info(record.path)
        rows.append(
            {
                "utt_id": record.utt_id,
                "speaker_id": record.speaker_id,
                "system_id": system,
                "label": 0,
                "split": "test",
                "path": record.path,
                "duration_s": round(float(info.duration), 4),
            }
        )
    for record in genuine.itertuples(index=False):
        rows.append(
            {
                "utt_id": record.utt_id,
                "speaker_id": record.speaker_id,
                "system_id": BONAFIDE_SYSTEM,
                "label": 1,
                "split": "test",
                "path": record.path,
                "duration_s": float(record.duration_s),
            }
        )

    manifest = Manifest(pd.DataFrame(rows, columns=MANIFEST_COLUMNS))
    out = manifest.save(root / "manifest.csv")

    counts = manifest.label_counts()
    print(f"speakers          : {len(cloned)} (cloned from ASVspoof {args.split})")
    print(f"spoof   ({system}) : {counts['spoof']}")
    print(f"bonafide (genuine): {counts['bonafide']}")
    print(f"duration          : {manifest.total_hours():.2f} h")
    print(f"reference clips excluded from trials: {len(reference_ids)}")
    print(f"\nmanifest: {out}")

    problems = []
    if counts["bonafide"] == 0 or counts["spoof"] == 0:
        problems.append("one class is empty - EER is undefined")
    overlap = set(spoofs.utt_id) & set(genuine.utt_id)
    if overlap:
        problems.append(f"{len(overlap)} utterance ids appear in both classes")
    stray = {s for s in manifest.systems if s.startswith("A") and s[1:].isdigit()}
    if stray:
        problems.append(f"ASVspoof-style system ids {sorted(stray)} must not appear here")
    if problems:
        print("\nPROBLEMS:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print("\nno problems found")
    print(
        "\nRead any clean-condition number against the resampling confound: XTTS writes\n"
        "24 kHz resampled to 16 kHz while genuine audio is natively 16 kHz. Score the\n"
        "codec conditions, which band-limit both sides, and use the RESAMPLED_* controls."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
