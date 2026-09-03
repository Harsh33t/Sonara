"""The 2x2 codec matrix: trained-on {clean, codec} x evaluated-on {clean, codec}.

This is the centrepiece result. The claim it tests is specific and falsifiable: a
detector trained only on pristine audio degrades badly when the eval audio has been
through a phone, and training through the same codec chain recovers most of that loss.

Fairness note: every model is evaluated on byte-identical audio for a given condition.
Degradation is seeded from (utt_id, variant, seed) and the eval loaders use
random_crop=False, so the codec condition presents exactly the same waveforms to every
checkpoint. Without that, a matrix comparison would be meaningless.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from kavach.data.asvspoof import UNSEEN_ATTACKS, Manifest
from kavach.data.dataset import DatasetConfig, SpoofDataset, collate
from kavach.eval.metrics import bootstrap_eer_ci, compute_eer, summarise


@dataclass(frozen=True)
class EvalCondition:
    name: str
    augment: bool
    augment_prob: float
    description: str


CONDITIONS: dict[str, EvalCondition] = {
    "clean": EvalCondition(
        "clean", False, 0.0, "pristine 16 kHz studio audio, exactly as distributed"
    ),
    "codec": EvalCondition(
        "codec", True, 1.0, "every utterance through a telephony path (p=1.0)"
    ),
}


@dataclass
class CellResult:
    model: str
    condition: str
    eer: float
    eer_ci: tuple[float, float]
    min_tdcf: float
    n_bonafide: int
    n_spoof: int
    per_attack_eer: dict[str, float] = field(default_factory=dict)

    @property
    def eer_pct(self) -> float:
        return self.eer * 100.0


def per_attack_eer(
    scores: np.ndarray, labels: np.ndarray, systems: list[str]
) -> dict[str, float]:
    """EER of each attack system against the full bonafide pool.

    Standard ASVspoof practice: an attack is only meaningful relative to the same set of
    genuine trials, so the bonafide side is held constant across every attack.
    """
    systems_arr = np.asarray(systems)
    bonafide = scores[labels == 1]
    out: dict[str, float] = {}
    for attack in sorted(set(systems) & UNSEEN_ATTACKS):
        spoof = scores[(labels == 0) & (systems_arr == attack)]
        if spoof.size and bonafide.size:
            out[attack] = float(compute_eer(bonafide, spoof)[0])
    return out


def score_model(
    model,
    extractor,
    manifest: Manifest,
    condition: EvalCondition,
    cache_dir: Path | None,
    batch_size: int = 32,
    workers: int = 12,
    crop_seconds: float = 4.0,
    seed: int = 1234,
    amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    dataset = SpoofDataset(
        manifest,
        DatasetConfig(
            crop_seconds=crop_seconds,
            augment=condition.augment,
            augment_prob=condition.augment_prob,
            random_crop=False,  # deterministic centre crop: same audio for every model
            cache_dir=cache_dir,
            seed=seed,
        ),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate,
        pin_memory=True,
    )

    device = next(model.parameters()).device
    model.eval()
    scores: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    systems: list[str] = []

    with torch.no_grad():
        for batch in loader:
            features = extractor(batch["waveform"].to(device, non_blocking=True)).float()
            with torch.amp.autocast("cuda", enabled=amp):
                batch_scores = model.score(features)
            scores.append(batch_scores.float().cpu().numpy())
            labels.append(batch["label"].numpy())
            systems.extend(batch["system_id"])

    return np.concatenate(scores), np.concatenate(labels), systems


def build_cell(
    model_name: str,
    condition: EvalCondition,
    scores: np.ndarray,
    labels: np.ndarray,
    systems: list[str],
    bootstrap: int = 500,
) -> CellResult:
    report = summarise(scores, labels)
    ci = (
        bootstrap_eer_ci(scores, labels, n_resamples=bootstrap)
        if bootstrap
        else (float("nan"), float("nan"))
    )
    return CellResult(
        model=model_name,
        condition=condition.name,
        eer=report.eer,
        eer_ci=ci,
        min_tdcf=report.min_tdcf,
        n_bonafide=report.n_bonafide,
        n_spoof=report.n_spoof,
        per_attack_eer=per_attack_eer(scores, labels, systems),
    )


def render_matrix(cells: list[CellResult]) -> str:
    """Markdown 2x2 (or NxM) of EER with bootstrap intervals."""
    models = sorted({c.model for c in cells})
    conditions = sorted({c.condition for c in cells}, key=lambda c: c != "clean")
    lookup = {(c.model, c.condition): c for c in cells}

    header = "| trained on \\ evaluated on | " + " | ".join(f"**{c}**" for c in conditions) + " |"
    sep = "|---" * (len(conditions) + 1) + "|"
    lines = [header, sep]
    for model in models:
        row = [f"**{model}**"]
        for cond in conditions:
            cell = lookup.get((model, cond))
            if cell is None:
                row.append("-")
            else:
                lo, hi = cell.eer_ci
                row.append(f"{cell.eer_pct:.2f}%  [{lo * 100:.2f}-{hi * 100:.2f}]")
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append("EER, lower is better. Brackets are 95% bootstrap confidence intervals.")

    clean_model = lookup.get(("clean", "codec"))
    codec_model = lookup.get(("codec_augmented", "codec"))
    if clean_model and codec_model:
        delta = clean_model.eer - codec_model.eer
        relative = delta / clean_model.eer if clean_model.eer > 0 else 0.0
        lines.append("")
        if delta > 0:
            lines.append(
                f"On codec-degraded audio, codec-augmented training cuts EER from "
                f"{clean_model.eer_pct:.2f}% to {codec_model.eer_pct:.2f}% "
                f"({relative:.0%} relative reduction)."
            )
        else:
            lines.append(
                f"Codec-augmented training did NOT help on degraded audio "
                f"({codec_model.eer_pct:.2f}% vs {clean_model.eer_pct:.2f}%). "
                "The central hypothesis is not supported by this run."
            )
    return "\n".join(lines)


def render_per_attack(cells: list[CellResult]) -> str:
    attacks = sorted({a for c in cells for a in c.per_attack_eer})
    if not attacks:
        return ""
    lines = ["| model / condition | " + " | ".join(attacks) + " |", "|---" * (len(attacks) + 1) + "|"]
    for cell in cells:
        values = [
            f"{cell.per_attack_eer[a] * 100:.1f}" if a in cell.per_attack_eer else "-"
            for a in attacks
        ]
        lines.append(f"| {cell.model} / {cell.condition} | " + " | ".join(values) + " |")
    lines.append("")
    lines.append("Per-attack EER (%) on unseen eval systems A07-A19.")
    return "\n".join(lines)


def cells_to_dict(cells: list[CellResult]) -> list[dict]:
    return [asdict(c) for c in cells]
