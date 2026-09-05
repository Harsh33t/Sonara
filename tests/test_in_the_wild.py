"""In-the-Wild ingest, and the report claims that must not follow the corpus across.

The cross-dataset number is the one that decides whether Kavach means anything on a real
call, so the two ways it could be quietly wrong are pinned here: a flipped label, which
would invert every EER, and a report that keeps asserting ASVspoof's "attacks A07-A19 are
unseen" over a corpus that has no A-codes at all.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from kavach.data.asvspoof import BONAFIDE_SYSTEM, MANIFEST_COLUMNS, Manifest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def itw():
    return _load("kavach_itw_cli", _SCRIPTS / "prepare_in_the_wild.py")


@pytest.fixture(scope="module")
def evaluate_cli():
    return _load("kavach_evaluate_cli", _SCRIPTS / "evaluate.py")


# -- label polarity -------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["bona-fide", "bona_fide", "bonafide", "real", "  Bona-Fide  "])
def test_bonafide_maps_to_one(itw, raw):
    """Kavach fixes label 1 = bonafide so higher score always means more bonafide."""
    assert itw.to_label(raw) == 1


@pytest.mark.parametrize("raw", ["spoof", "fake", "deepfake", "SPOOF"])
def test_spoof_maps_to_zero(itw, raw):
    assert itw.to_label(raw) == 0


def test_unknown_label_refuses_rather_than_guessing(itw):
    """A silently mis-mapped label would invert the entire cross-dataset result."""
    with pytest.raises(SystemExit, match="refusing to guess"):
        itw.to_label("probably real")


# -- metadata ------------------------------------------------------------------------


def test_read_metadata_accepts_the_columns_the_corpus_ships(itw, tmp_path):
    meta = tmp_path / "meta.csv"
    meta.write_text("file,speaker,label\n0.wav,Alec Guinness,bona-fide\n", encoding="utf-8")
    frame = itw.read_metadata(meta)
    assert list(frame.columns) == ["file", "speaker", "label"]
    assert frame.iloc[0]["speaker"] == "Alec Guinness"


def test_read_metadata_tolerates_alternative_column_names(itw, tmp_path):
    meta = tmp_path / "meta.csv"
    meta.write_text("filename,name,class\n0.wav,Someone,spoof\n", encoding="utf-8")
    assert list(itw.read_metadata(meta).columns) == ["file", "speaker", "label"]


def test_read_metadata_fails_loudly_on_an_unrecognised_schema(itw, tmp_path):
    meta = tmp_path / "meta.csv"
    meta.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="expected one of"):
        itw.read_metadata(meta)


# -- system ids ----------------------------------------------------------------------


def test_spoof_system_is_not_an_asvspoof_attack_code(itw):
    """A07-A19 mean something specific; reusing one here corrupts the per-attack table."""
    assert not itw.SPOOF_SYSTEM.startswith("A")
    assert itw.SPOOF_SYSTEM != BONAFIDE_SYSTEM


def test_report_flags_stray_asvspoof_attack_codes(itw):
    frame = pd.DataFrame(
        [
            {
                "utt_id": "x",
                "speaker_id": "s",
                "system_id": "A10",
                "label": 0,
                "split": "test",
                "path": "x.wav",
                "duration_s": 4.0,
            },
            {
                "utt_id": "y",
                "speaker_id": "s",
                "system_id": BONAFIDE_SYSTEM,
                "label": 1,
                "split": "test",
                "path": "y.wav",
                "duration_s": 4.0,
            },
        ],
        columns=MANIFEST_COLUMNS,
    )
    problems = itw.report(Manifest(frame), strict=False)
    assert any("A10" in p for p in problems)


def test_report_rejects_a_single_class_manifest(itw):
    frame = pd.DataFrame(
        [
            {
                "utt_id": "x",
                "speaker_id": "s",
                "system_id": BONAFIDE_SYSTEM,
                "label": 1,
                "split": "test",
                "path": "x.wav",
                "duration_s": 4.0,
            }
        ],
        columns=MANIFEST_COLUMNS,
    )
    problems = itw.report(Manifest(frame), strict=False)
    assert any("EER is undefined" in p for p in problems)


# -- report claims must not follow the corpus across ---------------------------------


def _manifest(system_ids: list[str]) -> Manifest:
    rows = [
        {
            "utt_id": f"u{i}",
            "speaker_id": "s",
            "system_id": s,
            "label": 1 if s == BONAFIDE_SYSTEM else 0,
            "split": "test",
            "path": f"u{i}.wav",
            "duration_s": 4.0,
        }
        for i, s in enumerate(system_ids)
    ]
    return Manifest(pd.DataFrame(rows, columns=MANIFEST_COLUMNS))


def test_asvspoof_manifest_still_states_the_unseen_attack_range(evaluate_cli):
    text = evaluate_cli.describe_corpus(_manifest([BONAFIDE_SYSTEM, "A07", "A19"]))
    assert "A07-A19" in text


def test_cross_dataset_manifest_does_not_claim_asvspoof_attacks(evaluate_cli):
    """The bug this guards: asserting A07-A19 over a corpus that has no A-codes."""
    text = evaluate_cli.describe_corpus(_manifest([BONAFIDE_SYSTEM, "itw_spoof"]))
    assert "A07" not in text
    assert "Cross-dataset" in text
    assert "itw_spoof" in text
    assert "no per-attack breakdown" in text
