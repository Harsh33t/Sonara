"""ASVspoof 2019 LA manifests, with the integrity checks that catch data leakage.

Label convention, fixed here and used everywhere downstream:

    label 1 = bonafide      label 0 = spoof

This deliberately matches `kavach.eval.metrics` (higher score = more bonafide) and the
AASIST output ordering (logit index 1 = bonafide). Note that the parquet mirror uses the
*opposite* encoding in its `key` column (0 = bonafide), so the mapping happens once, at
ingest, and is asserted by tests.

The integrity report exists because ASVspoof numbers that look too good are usually
leakage. In a correct LA setup, train/dev and eval share no speakers, and the eval
attacks (A07-A19) are entirely unseen during training (A01-A06). If either of those
stops being true, every generalisation claim we make is void.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Canonical split names in the parquet mirror, and the ASVspoof names they correspond to.
SPLIT_TO_ASVSPOOF = {"train": "train", "validation": "dev", "test": "eval"}
ASVSPOOF_TO_SPLIT = {v: k for k, v in SPLIT_TO_ASVSPOOF.items()}

# Official utterance counts. Used as a hard check that the mirror is complete.
EXPECTED_COUNTS = {"train": 25_380, "validation": 24_844, "test": 71_237}

# Attacks seen in training/dev versus the unseen ones held for eval.
KNOWN_ATTACKS = {f"A{i:02d}" for i in range(1, 7)}  # A01-A06
UNSEEN_ATTACKS = {f"A{i:02d}" for i in range(7, 20)}  # A07-A19

BONAFIDE_SYSTEM = "-"
MANIFEST_COLUMNS = ["utt_id", "speaker_id", "system_id", "label", "split", "path", "duration_s"]


@dataclass(frozen=True)
class Utterance:
    utt_id: str
    speaker_id: str
    system_id: str
    label: int  # 1 = bonafide, 0 = spoof
    split: str
    path: Path
    duration_s: float

    @property
    def is_bonafide(self) -> bool:
        return self.label == 1

    @property
    def is_unseen_attack(self) -> bool:
        return self.system_id in UNSEEN_ATTACKS


class Manifest:
    """A table of utterances. Thin wrapper over a DataFrame with meaningful accessors."""

    def __init__(self, frame: pd.DataFrame):
        missing = set(MANIFEST_COLUMNS) - set(frame.columns)
        if missing:
            raise ValueError(f"manifest missing columns: {sorted(missing)}")
        self.frame = frame.reset_index(drop=True)

    # -- construction --------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path) -> Manifest:
        return cls(pd.read_csv(path))

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.frame.to_csv(out, index=False)
        return out

    def for_split(self, split: str) -> Manifest:
        split = ASVSPOOF_TO_SPLIT.get(split, split)
        return Manifest(self.frame[self.frame["split"] == split])

    def bonafide_only(self) -> Manifest:
        return Manifest(self.frame[self.frame["label"] == 1])

    def spoof_only(self) -> Manifest:
        return Manifest(self.frame[self.frame["label"] == 0])

    # -- access --------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> Utterance:
        row = self.frame.iloc[index]
        return Utterance(
            utt_id=str(row["utt_id"]),
            speaker_id=str(row["speaker_id"]),
            system_id=str(row["system_id"]),
            label=int(row["label"]),
            split=str(row["split"]),
            path=Path(str(row["path"])),
            duration_s=float(row["duration_s"]),
        )

    def __iter__(self) -> Iterator[Utterance]:
        for i in range(len(self)):
            yield self[i]

    # -- summaries -----------------------------------------------------------------

    @property
    def speakers(self) -> set[str]:
        return set(self.frame["speaker_id"].astype(str))

    @property
    def systems(self) -> set[str]:
        return set(self.frame["system_id"].astype(str)) - {BONAFIDE_SYSTEM}

    def label_counts(self) -> dict[str, int]:
        return {
            "bonafide": int((self.frame["label"] == 1).sum()),
            "spoof": int((self.frame["label"] == 0).sum()),
        }

    def system_counts(self) -> dict[str, int]:
        return self.frame["system_id"].value_counts().to_dict()

    def total_hours(self) -> float:
        return float(self.frame["duration_s"].sum() / 3600.0)


@dataclass
class IntegrityReport:
    ok: bool
    problems: list[str]
    notes: list[str]

    def render(self) -> str:
        lines = ["INTEGRITY: " + ("PASS" if self.ok else "FAIL")]
        lines += [f"  note    : {n}" for n in self.notes]
        lines += [f"  PROBLEM : {p}" for p in self.problems]
        return "\n".join(lines)


def check_integrity(manifest: Manifest, strict_counts: bool = True) -> IntegrityReport:
    """Verify the split is what ASVspoof 2019 LA is supposed to be.

    Catches the failure modes that would silently inflate our numbers: shared speakers
    across train and eval, attack systems leaking from eval into training, or a
    truncated mirror.
    """
    problems: list[str] = []
    notes: list[str] = []

    train = manifest.for_split("train")
    dev = manifest.for_split("validation")
    test = manifest.for_split("test")

    for name, split in (("train", train), ("validation", dev), ("test", test)):
        counts = split.label_counts()
        notes.append(
            f"{name}: {len(split)} utts, {counts['bonafide']} bonafide / "
            f"{counts['spoof']} spoof, {len(split.speakers)} speakers, "
            f"{split.total_hours():.1f} h"
        )
        if strict_counts and len(split) != EXPECTED_COUNTS[name]:
            problems.append(
                f"{name} has {len(split)} utterances, expected {EXPECTED_COUNTS[name]} "
                "- the mirror may be incomplete"
            )

    # The one that matters most: no speaker may appear in both training and eval.
    leaked = (train.speakers | dev.speakers) & test.speakers
    if leaked:
        problems.append(
            f"SPEAKER LEAKAGE: {len(leaked)} speaker(s) in both train/dev and eval "
            f"({sorted(leaked)[:5]}...). Every generalisation number would be invalid."
        )
    else:
        notes.append("no speaker overlap between train/dev and eval")

    # Attack systems must be disjoint: A01-A06 for train/dev, A07-A19 for eval.
    train_attacks = train.systems | dev.systems
    test_attacks = test.systems
    overlap = train_attacks & test_attacks
    if overlap:
        problems.append(
            f"ATTACK LEAKAGE: system(s) {sorted(overlap)} appear in both training and eval "
            "- eval attacks are supposed to be unseen"
        )
    else:
        notes.append(
            f"attacks disjoint: train/dev {sorted(train_attacks)}, eval {sorted(test_attacks)}"
        )

    # An ASVspoof A-code in training that is not one of A01-A06 means the split boundary
    # has moved and the corpus is not what it claims to be. A non-A-code means locally
    # generated material was added deliberately - which is the point of the modern-spoof
    # work - and the invariant that matters for it, that it never appears in eval, is the
    # leakage check above.
    unexpected = {
        s for s in train_attacks - KNOWN_ATTACKS if s.startswith("A") and s[1:].isdigit()
    }
    if unexpected:
        problems.append(f"unexpected ASVspoof training attacks: {sorted(unexpected)}")
    added = sorted(train_attacks - KNOWN_ATTACKS - unexpected)
    if added:
        notes.append(f"locally generated training systems: {added}")
    if test_attacks and not test_attacks <= UNSEEN_ATTACKS:
        problems.append(f"unexpected eval attacks: {sorted(test_attacks - UNSEEN_ATTACKS)}")

    missing = [p for p in manifest.frame["path"].head(200) if not Path(str(p)).exists()]
    if missing:
        problems.append(f"{len(missing)} of the first 200 audio paths do not exist")

    return IntegrityReport(ok=not problems, problems=problems, notes=notes)
