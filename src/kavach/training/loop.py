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


@dataclass
class TrainConfig:
    name: str = "clean"
    augment: bool = False
    augment_prob: float = 0.7
    pool_size: int = 8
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
        device: str = "cuda",
    ):
        self.config = config
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)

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

    def _loader(self, manifest: Manifest, cache_dir: Path | None, train: bool) -> DataLoader:
        cfg = self.config
        dataset = SpoofDataset(
            manifest,
            DatasetConfig(
                crop_seconds=cfg.crop_seconds,
                augment=cfg.augment,
                augment_prob=cfg.augment_prob,
                pool_size=cfg.pool_size,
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
        print(f"batch      : {cfg.batch_size} x {cfg.accum_steps} accum "
              f"= effective {cfg.effective_batch}")
        print(f"train/val  : {len(self.train_loader.dataset)} / {len(self.val_loader.dataset)}")
        print(f"head params: {self.model.num_parameters():,}\n")

        header = f"{'epoch':>5} {'loss':>9} {'val EER':>9} {'min-tDCF':>9} {'lr':>9} {'vram':>7} {'sec':>6}"
        print(header)
        print("-" * len(header))

        bad_epochs = 0
        for epoch in range(cfg.epochs):
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()

            loss = self.train_epoch(epoch)
            val_eer, val_tdcf = self.validate()
            self.scheduler.step()

            elapsed = time.perf_counter() - started
            peak_vram = torch.cuda.max_memory_allocated() / 1024**3
            lr = self.optimizer.param_groups[0]["lr"]

            record = EpochRecord(epoch, loss, val_eer, val_tdcf, lr, elapsed, peak_vram)
            self.history.records.append(record)
            print(f"{epoch:>5} {loss:>9.4f} {val_eer:>8.2%} {val_tdcf:>9.4f} "
                  f"{lr:>9.2e} {peak_vram:>6.2f}G {elapsed:>6.0f}", flush=True)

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
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    print(f"\nearly stop: no dev EER improvement for {cfg.patience} epochs")
                    break

        self.save_checkpoint("last.pt", len(self.history.records) - 1, self.history.records[-1].val_eer)
        self.history.to_json(self.out_dir / "history.json")
        if self.writer is not None:
            self.writer.close()

        print(f"\nbest dev EER {self.history.best_val_eer:.2%} at epoch {self.history.best_epoch}")
        return self.history

    def save_checkpoint(self, filename: str, epoch: int, val_eer: float) -> Path:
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
            },
            path,
        )
        return path


def load_checkpoint(path: str | Path, device: str = "cuda") -> tuple[AASIST, dict]:
    """Rebuild a trained head from a checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=False)
    model = AASIST(AasistConfig(**payload["aasist_config"]))
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    return model, payload


__all__ = [
    "EpochRecord",
    "History",
    "TrainConfig",
    "Trainer",
    "compute_eer",
    "load_checkpoint",
    "stratified_subset",
]
