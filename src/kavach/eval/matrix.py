"""The 2x2 codec matrix: trained-on {clean, codec} x evaluated-on {clean, codec}.

This is the centrepiece result. The claim it tests is specific and falsifiable: a
detector trained only on pristine audio degrades badly when the eval audio has been
through a phone, and training through the same codec chain recovers most of that loss.

Fairness note: every model is evaluated on byte-identical audio for a given condition.
Degradation is seeded from (utt_id, variant, seed) and the eval loaders use
random_crop=False, so the codec condition presents exactly the same waveforms to every
checkpoint. Without that, a matrix comparison would be meaningless.

Held-out pools: the plain `codec` condition draws from the *same* 8 telephony paths a
codec-augmented model trained on, so its EER is matched-channel - unseen attacks and
unseen speakers, but seen codec configurations. The `codec_unseen*` conditions build
their pool from a different seed, so the channel configurations are genuinely new. The
gap between them is the honest telephony generalisation number.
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

# The pool seed every training run has used so far (configs/train_codec.yaml). A codec
# condition on this seed is matched-channel; any other seed is held out.
TRAINING_POOL_SEED = 1234


@dataclass(frozen=True)
class EvalCondition:
    name: str
    augment: bool
    augment_prob: float
    description: str
    pool_seed: int = TRAINING_POOL_SEED
    cache_name: str = "degraded_eval"

    @property
    def is_held_out(self) -> bool:
        """True when these telephony paths were never in a training augmentation pool."""
        return self.augment and self.pool_seed != TRAINING_POOL_SEED


def held_out_codec(name: str, seed: int) -> EvalCondition:
    """A codec condition whose telephony paths are unseen by any trained model.

    Gets its own cache directory, because degraded audio is keyed by (variant index,
    utt_id) and carries no record of which pool that index meant - see
    condition_cache_dir.
    """
    if seed == TRAINING_POOL_SEED:
        raise ValueError(
            f"seed {seed} is the training pool seed; a held-out pool must differ from it"
        )
    return EvalCondition(
        name=name,
        augment=True,
        augment_prob=1.0,
        description=(
            f"every utterance through a telephony path drawn from held-out pool "
            f"seed {seed} (p=1.0), unseen in training"
        ),
        pool_seed=seed,
        cache_name=f"degraded_eval_seed{seed}",
    )


CONDITIONS: dict[str, EvalCondition] = {
    "clean": EvalCondition(
        "clean", False, 0.0, "pristine 16 kHz studio audio, exactly as distributed"
    ),
    "codec": EvalCondition(
        "codec",
        True,
        1.0,
        "every utterance through a telephony path (p=1.0) from the *training* pool",
    ),
    # Two held-out pools, not one. A single pool cannot separate "the model fails to
    # generalise" from "this pool happens to be harsher"; two give a spread, and the
    # clean-trained row is the control for absolute channel difficulty.
    "codec_unseen": held_out_codec("codec_unseen", 20260827),
    "codec_unseen_b": held_out_codec("codec_unseen_b", 4242),
}


def condition_cache_dir(condition: EvalCondition, cache_root: Path | None) -> Path | None:
    """Directory holding this condition's degraded audio, or None if it needs none.

    Each pool gets its own directory. Cache entries are keyed by (variant index, utt_id)
    and carry no record of *which* pool that index referred to, so two differently seeded
    pools sharing a directory would silently serve each other's audio. SpoofDataset stamps
    and verifies pool identity per directory, turning that into a hard error rather than a
    confidently wrong number - but only because each pool is given its own directory here.
    """
    if cache_root is None or not condition.augment:
        return None
    return Path(cache_root) / condition.cache_name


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
    pool_seed: int | None = None

    @property
    def eer_pct(self) -> float:
        return self.eer * 100.0


def per_attack_eer(scores: np.ndarray, labels: np.ndarray, systems: list[str]) -> dict[str, float]:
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
    cache_root: Path | None,
    batch_size: int = 32,
    workers: int = 12,
    crop_seconds: float = 4.0,
    amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Score one checkpoint under one condition. Returns (scores, labels, systems, utt_ids).

    The condition owns both its pool seed and its cache directory, and nothing here takes
    a seed argument, so a caller cannot pair one pool's audio with another pool's cache.
    """
    dataset = SpoofDataset(
        manifest,
        DatasetConfig(
            crop_seconds=crop_seconds,
            augment=condition.augment,
            augment_prob=condition.augment_prob,
            random_crop=False,  # deterministic centre crop: same audio for every model
            cache_dir=condition_cache_dir(condition, cache_root),
            seed=condition.pool_seed,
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
    utt_ids: list[str] = []

    with torch.no_grad():
        for batch in loader:
            features = extractor(batch["waveform"].to(device, non_blocking=True)).float()
            with torch.amp.autocast("cuda", enabled=amp):
                batch_scores = model.score(features)
            scores.append(batch_scores.float().cpu().numpy())
            labels.append(batch["label"].numpy())
            systems.extend(batch["system_id"])
            # Carried so a per-utterance score can be joined to the secondary signals;
            # the loader is unshuffled, but joining on position would be fragile.
            utt_ids.extend(batch["utt_id"])

    return np.concatenate(scores), np.concatenate(labels), systems, utt_ids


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
        pool_seed=condition.pool_seed if condition.augment else None,
    )


def _condition_order(name: str) -> tuple[int, str]:
    """clean first, then the matched codec pool, then held-out pools alphabetically.

    Explicit, because sorting a set on a bare boolean leaves the ties to set iteration
    order, which varies with PYTHONHASHSEED and would reorder columns between runs.
    """
    rank = {"clean": 0, "codec": 1}.get(name, 2)
    return rank, name


def render_matrix(cells: list[CellResult]) -> str:
    """Markdown matrix of EER with bootstrap intervals, plus what it means."""
    models = sorted({c.model for c in cells})
    conditions = sorted({c.condition for c in cells}, key=_condition_order)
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

    for cond in conditions:
        line = _hypothesis_line(lookup, cond)
        if line:
            lines += ["", line]

    generalisation = _generalisation_lines(lookup, conditions)
    if generalisation:
        lines += ["", *generalisation]

    return "\n".join(lines)


def _hypothesis_line(lookup: dict, condition: str) -> str:
    """Whether codec augmentation helps on this degraded condition, and by how much."""
    if condition == "clean":
        return ""
    clean_model = lookup.get(("clean", condition))
    codec_model = lookup.get(("codec_augmented", condition))
    if not (clean_model and codec_model):
        return ""

    delta = clean_model.eer - codec_model.eer
    if delta <= 0:
        return (
            f"On `{condition}`, codec-augmented training did NOT help "
            f"({codec_model.eer_pct:.2f}% vs {clean_model.eer_pct:.2f}%). "
            "The central hypothesis is not supported by this run."
        )
    relative = delta / clean_model.eer if clean_model.eer > 0 else 0.0
    return (
        f"On `{condition}`, codec-augmented training cuts EER from "
        f"{clean_model.eer_pct:.2f}% to {codec_model.eer_pct:.2f}% "
        f"({relative:.0%} relative reduction)."
    )


def _generalisation_lines(lookup: dict, conditions: list[str]) -> list[str]:
    """Matched-pool vs held-out-pool EER for the codec-augmented model.

    The clean-trained row on the same held-out pool is the control: it never saw any
    augmentation pool, so its EER moves only with the absolute difficulty of the channel.
    If both rows rise together the held-out pool is simply harsher; if only the
    codec-augmented row rises, that is a real generalisation gap.
    """
    matched = lookup.get(("codec_augmented", "codec"))
    held_out = [c for c in conditions if c.startswith("codec_unseen")]
    if matched is None or not held_out:
        return []

    matched_control = lookup.get(("clean", "codec"))
    matched_control_pct = f"{matched_control.eer_pct:.2f}%" if matched_control else "-"
    lines = [
        (
            "**Codec generalisation.** `codec` reuses the 8 telephony paths the "
            "codec-augmented model trained on; every `codec_unseen*` pool is built from a "
            "different seed and is genuinely unseen."
        ),
        "",
        "| pool | codec_augmented EER | gap vs matched | clean-trained EER (difficulty control) |",
        "|---|---|---|---|",
        (
            f"| codec (matched, seed {matched.pool_seed}) | {matched.eer_pct:.2f}% | - | "
            f"{matched_control_pct} |"
        ),
    ]
    for name in held_out:
        cell = lookup.get(("codec_augmented", name))
        if cell is None:
            continue
        control = lookup.get(("clean", name))
        control_pct = f"{control.eer_pct:.2f}%" if control else "-"
        lines.append(
            f"| {name} (held out, seed {cell.pool_seed}) | {cell.eer_pct:.2f}% | "
            f"{cell.eer_pct - matched.eer_pct:+.2f} pts | {control_pct} |"
        )

    worst = max(
        (lookup[("codec_augmented", n)] for n in held_out if ("codec_augmented", n) in lookup),
        key=lambda c: c.eer,
        default=None,
    )
    if worst is not None:
        lines += [
            "",
            (
                "**Quote the held-out figure, not the matched one.** The defensible "
                f"telephony number for an arbitrary carrier path is {worst.eer_pct:.2f}% "
                f"EER (worst held-out pool, seed {worst.pool_seed}), not "
                f"{matched.eer_pct:.2f}%."
            ),
        ]
    return lines


def render_per_attack(cells: list[CellResult]) -> str:
    attacks = sorted({a for c in cells for a in c.per_attack_eer})
    if not attacks:
        return ""
    lines = [
        "| model / condition | " + " | ".join(attacks) + " |",
        "|---" * (len(attacks) + 1) + "|",
    ]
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
