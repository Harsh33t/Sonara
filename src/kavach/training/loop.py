"""Training loop for the AASIST head on frozen XLS-R features.

VRAM discipline, per CLAUDE.md: the SSL front-end never trains, features are extracted
under inference_mode in fp16, and only the head sees an optimizer. Peak VRAM is logged
every epoch so creep is caught early rather than at hour three of a run.

Class imbalance is real here - ASVspoof LA train is roughly 9:1 spoof:bonafide - so the
loss is weighted. Without that the model can reach 90% "accuracy" by always answering
spoof, which is exactly the meaningless number CLAUDE.md forbids reporting.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from kavach.data.asvspoof import Manifest
from kavach.data.dataset import DatasetConfig, SpoofDataset, collate
from kavach.eval.metrics import compute_eer, summarise
from kavach.features.ssl import FrozenSslExtractor, SslConfig
from kavach.models.aasist import AASIST, AasistConfig
from kavach.utils.paths import resolve_device


@dataclass
class TrainConfig:
    name: str = "clean"
    augment: bool = False
    augment_prob: float = 0.7
    pool_size: int = 8
    preset_family: str = "narrowband"
    epochs: int = 40
    batch_size: int = 8
    accum_steps: int = 4  # effective batch 32, per the VRAM plan
    lr: float = 1e-4
    weight_decay: float = 1e-4
    workers: int = 12
    val_subset: int = 6000
    patience: int = 7
    crop_seconds: float = 4.0
    seed: int = 1234
    ssl_model: str = "facebook/wav2vec2-xls-r-300m"
    ssl_layer: int | None = None
    amp: bool = True
    grad_clip: float = 5.0
    # Loss weights for [spoof, bonafide]; bonafide is the rare class.
    class_weights: tuple[float, float] = (0.1, 0.9)

    @property
    def effective_batch(self) -> int:
        return self.batch_size * self.accum_steps


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    val_eer: float
    val_min_tdcf: float
    lr: float
    seconds: float
    peak_vram_gb: float


@dataclass
class History:
    config: dict
    records: list[EpochRecord] = field(default_factory=list)
    best_epoch: int = -1
    best_val_eer: float = float("inf")

    def to_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.config,
            "best_epoch": self.best_epoch,
            "best_val_eer": self.best_val_eer,
            "records": [asdict(r) for r in self.records],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


def _normalise(value):
    """Compare config values across a save/load round trip.

    A tuple field such as class_weights comes back as a list from some serialisations, and
    a spurious mismatch there would block a legitimate resume.
    """
    if isinstance(value, (list, tuple)):
        return tuple(_normalise(v) for v in value)
    return value


# Config fields that define what the model is being trained *on*. Resuming across a
# change in any of them would produce a model whose history is half one experiment and
# half another, and whose reported dev EER belongs to neither.
RESUME_CRITICAL = (
    "augment",
    "augment_prob",
    "pool_size",
    "preset_family",
    "crop_seconds",
    "seed",
    "ssl_model",
    "ssl_layer",
    "class_weights",
)

RESUME_REQUIRED_KEYS = ("optimizer", "scheduler", "scaler", "history")


def cosine_lr(base_lr: float, eta_min: float, epoch: int, t_max: int) -> float:
    """CosineAnnealingLR's closed form, so a resumed run can be re-anchored explicitly.

    scheduler.load_state_dict restores T_max from the checkpoint, which means resuming
    with a larger --epochs would otherwise keep the *old* horizon: the schedule would
    already be finished and every extra epoch would train at eta_min while the log
    happily showed the run continuing. Recomputing position directly avoids depending on
    the scheduler's recursive update, which is not defined past its own horizon.
    """
    if t_max <= 0:
        return eta_min
    position = min(max(epoch, 0), t_max)
    return eta_min + (base_lr - eta_min) * (1 + math.cos(math.pi * position / t_max)) / 2


def validate_resume_payload(payload: dict, config: TrainConfig, path) -> None:
    """Refuse a checkpoint that cannot honestly continue this run.

    Two ways that goes wrong. A checkpoint written before resume support holds weights
    only, so continuing from it would restart AdamW cold and re-enter the cosine schedule
    at the wrong learning rate while reporting itself as epoch N. And a checkpoint from a
    different data configuration would splice two experiments into one history.
    """
    missing = [k for k in RESUME_REQUIRED_KEYS if k not in payload]
    if missing:
        raise ValueError(
            f"{path} predates resume support and is missing {missing}. It holds weights "
            "only, so continuing from it would restart the optimiser cold at the wrong "
            "learning rate. Train from scratch instead."
        )

    saved = payload.get("train_config", {})
    drift = {
        key: (saved.get(key), getattr(config, key))
        for key in RESUME_CRITICAL
        if key in saved and _normalise(saved[key]) != _normalise(getattr(config, key))
    }
    if drift:
        detail = "\n".join(
            f"  {k}: checkpoint {v[0]!r} != config {v[1]!r}" for k, v in drift.items()
        )
        raise ValueError(
            f"cannot resume {path}: the config differs in fields that define the training "
            f"data or the model.\n{detail}"
        )


def stratified_subset(manifest: Manifest, n: int, seed: int = 0) -> Manifest:
    """Label-stratified subsample, so a smaller dev set keeps its bonafide/spoof ratio."""
    if n <= 0 or n >= len(manifest):
        return manifest
    frame = manifest.frame
    fraction = n / len(frame)
    parts = [
        group.sample(n=max(round(len(group) * fraction), 1), random_state=seed)
        for _, group in frame.groupby("label")
    ]
    import pandas as pd

    return Manifest(pd.concat(parts).sample(frac=1.0, random_state=seed))


class Trainer:
    def __init__(
        self,
        config: TrainConfig,
        manifest: Manifest,
        out_dir: Path,
        cache_dir: Path | None = None,
        device: str | None = None,
    ):
        self.config = config
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(resolve_device(device))

        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        self.extractor = FrozenSslExtractor(
            SslConfig(model_name=config.ssl_model, layer=config.ssl_layer, device=device)
        )
        self.model = AASIST(AasistConfig(ssl_dim=self.extractor.hidden_size)).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.epochs, eta_min=config.lr * 0.01
        )
        self.criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(config.class_weights, dtype=torch.float32, device=self.device)
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=config.amp)

        train_manifest = manifest.for_split("train")
        val_manifest = stratified_subset(
            manifest.for_split("validation"), config.val_subset, config.seed
        )

        self.train_loader = self._loader(train_manifest, cache_dir, train=True)
        self.val_loader = self._loader(val_manifest, cache_dir, train=False)

        self.history = History(config={**asdict(config), "ssl_hidden": self.extractor.hidden_size})
        self.writer = None
        # Where fit() begins. Non-zero only after resume_from().
        self.start_epoch = 0
        self.bad_epochs = 0

    def _loader(self, manifest: Manifest, cache_dir: Path | None, train: bool) -> DataLoader:
        cfg = self.config
        dataset = SpoofDataset(
            manifest,
            DatasetConfig(
                crop_seconds=cfg.crop_seconds,
                augment=cfg.augment,
                augment_prob=cfg.augment_prob,
                pool_size=cfg.pool_size,
                preset_family=cfg.preset_family,
                random_crop=train,
                cache_dir=cache_dir,
                seed=cfg.seed,
            ),
        )
        return DataLoader(
            dataset,
            batch_size=cfg.batch_size if train else cfg.batch_size * 4,
            shuffle=train,
            num_workers=cfg.workers,
            collate_fn=collate,
            persistent_workers=cfg.workers > 0,
            pin_memory=True,
            drop_last=train,
        )

    # -- core ----------------------------------------------------------------------

    def _features(self, waveform: torch.Tensor) -> torch.Tensor:
        """Frozen SSL forward. No grad ever flows back through here."""
        return self.extractor(waveform.to(self.device, non_blocking=True)).float()

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        n_batches = 0

        for step, batch in enumerate(self.train_loader):
            features = self._features(batch["waveform"])
            labels = batch["label"].to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.config.amp):
                loss = self.criterion(self.model(features), labels) / self.config.accum_steps

            self.scaler.scale(loss).backward()
            total_loss += float(loss.item()) * self.config.accum_steps
            n_batches += 1

            if (step + 1) % self.config.accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            if self.writer is not None and step % 100 == 0:
                self.writer.add_scalar(
                    "train/loss_step",
                    float(loss.item()) * self.config.accum_steps,
                    epoch * len(self.train_loader) + step,
                )

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def score_loader(self, loader: DataLoader) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Returns (scores, labels, system_ids). Higher score = more bonafide."""
        self.model.eval()
        scores: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        systems: list[str] = []
        for batch in loader:
            features = self._features(batch["waveform"])
            with torch.amp.autocast("cuda", enabled=self.config.amp):
                batch_scores = self.model.score(features)
            scores.append(batch_scores.float().cpu().numpy())
            labels.append(batch["label"].numpy())
            systems.extend(batch["system_id"])
        return np.concatenate(scores), np.concatenate(labels), systems

    def validate(self) -> tuple[float, float]:
        scores, labels, _ = self.score_loader(self.val_loader)
        report = summarise(scores, labels)
        return report.eer, report.min_tdcf

    def fit(self, tensorboard: bool = True) -> History:
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(self.out_dir / "tb")

        cfg = self.config
        print(f"config     : {cfg.name}  augment={cfg.augment} p={cfg.augment_prob}")
        print(
            f"batch      : {cfg.batch_size} x {cfg.accum_steps} accum "
            f"= effective {cfg.effective_batch}"
        )
        print(f"train/val  : {len(self.train_loader.dataset)} / {len(self.val_loader.dataset)}")
        print(f"head params: {self.model.num_parameters():,}")
        if self.start_epoch:
            print(
                f"resumed    : starting at epoch {self.start_epoch}, best dev EER so far "
                f"{self.history.best_val_eer:.2%} at epoch {self.history.best_epoch}, "
                f"{self.bad_epochs}/{cfg.patience} epochs without improvement"
            )
        print()

        header = f"{'epoch':>5} {'loss':>9} {'val EER':>9} {'min-tDCF':>9} {'lr':>9} {'vram':>7} {'sec':>6}"
        print(header)
        print("-" * len(header))

        if self.start_epoch >= cfg.epochs:
            print(
                f"nothing to do: checkpoint is already at epoch {self.start_epoch - 1} "
                f"and epochs={cfg.epochs}. Raise --epochs to continue training."
            )
            return self.history

        for epoch in range(self.start_epoch, cfg.epochs):
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()

            # Read before stepping: this is the rate the epoch actually trains at. Read
            # after, and the column silently logs the *next* epoch's rate instead.
            lr = self.optimizer.param_groups[0]["lr"]

            loss = self.train_epoch(epoch)
            val_eer, val_tdcf = self.validate()
            self.scheduler.step()

            elapsed = time.perf_counter() - started
            peak_vram = torch.cuda.max_memory_allocated() / 1024**3

            record = EpochRecord(epoch, loss, val_eer, val_tdcf, lr, elapsed, peak_vram)
            self.history.records.append(record)
            print(
                f"{epoch:>5} {loss:>9.4f} {val_eer:>8.2%} {val_tdcf:>9.4f} "
                f"{lr:>9.2e} {peak_vram:>6.2f}G {elapsed:>6.0f}",
                flush=True,
            )

            if self.writer is not None:
                self.writer.add_scalar("train/loss", loss, epoch)
                self.writer.add_scalar("val/eer", val_eer, epoch)
                self.writer.add_scalar("val/min_tdcf", val_tdcf, epoch)
                self.writer.add_scalar("sys/peak_vram_gb", peak_vram, epoch)
                self.writer.add_scalar("opt/lr", lr, epoch)

            if val_eer < self.history.best_val_eer:
                self.history.best_val_eer = val_eer
                self.history.best_epoch = epoch
                self.save_checkpoint("best.pt", epoch, val_eer)
                self.bad_epochs = 0
            else:
                self.bad_epochs += 1

            # Written every epoch, not only on improvement: last.pt is what --resume
            # reads, so an interrupted run must be able to restart from the epoch it
            # actually reached rather than from the last epoch that happened to improve.
            self.save_checkpoint("last.pt", epoch, val_eer)

            if self.bad_epochs >= cfg.patience:
                print(f"\nearly stop: no dev EER improvement for {cfg.patience} epochs")
                break

        self.history.to_json(self.out_dir / "history.json")
        if self.writer is not None:
            self.writer.close()

        print(f"\nbest dev EER {self.history.best_val_eer:.2%} at epoch {self.history.best_epoch}")
        return self.history

    def save_checkpoint(self, filename: str, epoch: int, val_eer: float) -> Path:
        """Persist everything a restart needs, not just the weights.

        Optimizer, scheduler and GradScaler state are saved because a checkpoint without
        them cannot resume: AdamW moments and the cosine schedule position are part of
        the run, and reloading weights alone silently restarts the optimisation from a
        cold start at the wrong learning rate.
        """
        path = self.out_dir / filename
        torch.save(
            {
                "model": self.model.state_dict(),
                "aasist_config": asdict(self.model.config),
                "train_config": asdict(self.config),
                "epoch": epoch,
                "val_eer": val_eer,
                "ssl_model": self.config.ssl_model,
                "ssl_layer": self.config.ssl_layer,
                "ssl_hidden": self.extractor.hidden_size,
                # Resume state.
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(),
                "bad_epochs": self.bad_epochs,
                "history": {
                    "best_epoch": self.history.best_epoch,
                    "best_val_eer": self.history.best_val_eer,
                    "records": [asdict(r) for r in self.history.records],
                },
            },
            path,
        )
        return path

    def resume_from(self, path: str | Path) -> int:
        """Restore optimizer, scheduler, scaler and history. Returns the next epoch.

        Not bit-exact: in training mode the augmentation RNG is seeded from OS entropy
        per item (deliberately - see SpoofDataset.__getitem__), so a resumed run sees a
        different augmentation draw than an uninterrupted one would have. It continues
        the same optimisation; it does not reproduce it exactly.
        """
        path = Path(path)
        payload = torch.load(path, map_location=self.device, weights_only=False)
        validate_resume_payload(payload, self.config, path)

        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        self.scaler.load_state_dict(payload["scaler"])

        saved_history = payload["history"]
        self.history.records = [EpochRecord(**r) for r in saved_history["records"]]
        self.history.best_epoch = saved_history["best_epoch"]
        self.history.best_val_eer = saved_history["best_val_eer"]
        self.bad_epochs = payload.get("bad_epochs", 0)
        self.start_epoch = int(payload["epoch"]) + 1
        self._reanchor_schedule()
        return self.start_epoch

    def _reanchor_schedule(self) -> None:
        """Make --epochs and --lr mean what they say on a resumed run.

        Both live inside the restored scheduler state, so without this the flags would be
        accepted, printed, and then quietly ignored - the worst of the three outcomes.
        """
        cfg = self.config
        eta_min = cfg.lr * 0.01
        old = (self.scheduler.T_max, list(self.scheduler.base_lrs))

        self.scheduler.T_max = cfg.epochs
        self.scheduler.eta_min = eta_min
        self.scheduler.base_lrs = [cfg.lr for _ in self.optimizer.param_groups]

        lr = cosine_lr(cfg.lr, eta_min, self.start_epoch, cfg.epochs)
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        if old != (cfg.epochs, self.scheduler.base_lrs):
            print(
                f"resume     : re-anchored cosine schedule to epochs={cfg.epochs} "
                f"lr={cfg.lr:.2e} (was T_max={old[0]}, base lr={old[1][0]:.2e}); "
                f"epoch {self.start_epoch} will train at {lr:.2e}"
            )


def load_checkpoint(path: str | Path, device: str | None = None) -> tuple[AASIST, dict]:
    """Rebuild a trained head from a checkpoint, on whatever device this machine has."""
    device = resolve_device(device)
    payload = torch.load(path, map_location=device, weights_only=False)
    model = AASIST(AasistConfig(**payload["aasist_config"]))
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    return model, payload


__all__ = [
    "RESUME_CRITICAL",
    "EpochRecord",
    "History",
    "TrainConfig",
    "Trainer",
    "compute_eer",
    "cosine_lr",
    "load_checkpoint",
    "stratified_subset",
    "validate_resume_payload",
]
