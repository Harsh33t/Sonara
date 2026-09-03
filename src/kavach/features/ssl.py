"""Frozen XLS-R front-end.

Non-negotiable per the VRAM budget: XLS-R 300m stays frozen and in eval mode, and only
the AASIST head trains. Unfreezing it would OOM a 12 GB card and is explicitly out of
scope for v1. `assert_frozen()` exists so that constraint is checked rather than assumed.

Layer choice matters more than it looks. The last transformer layer of a self-supervised
model is specialised toward its pretraining objective; for anti-spoofing, middle layers
often carry more phonetic/articulatory detail. `layer` is therefore configurable and the
choice gets recorded in every checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from kavach.audio.io import TARGET_SR

DEFAULT_MODEL = "facebook/wav2vec2-xls-r-300m"
FALLBACK_MODEL = "facebook/wav2vec2-base"  # VRAM escape hatch, 768-dim


@dataclass(frozen=True)
class SslConfig:
    model_name: str = DEFAULT_MODEL
    layer: int | None = None  # None = last hidden state
    device: str = "cuda"
    dtype: str = "float16"
    normalize: bool = True  # XLS-R was pretrained on zero-mean unit-variance input

    def torch_dtype(self) -> torch.dtype:
        return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[
            self.dtype
        ]


class FrozenSslExtractor:
    """Wraps a HuggingFace wav2vec2-family model as a fixed feature function."""

    def __init__(self, config: SslConfig | None = None):
        from transformers import AutoConfig, AutoModel

        self.config = config or SslConfig()
        device = self.config.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable - run scripts/doctor.py")

        self.device = torch.device(device)
        self.dtype = self.config.torch_dtype()

        model = AutoModel.from_pretrained(self.config.model_name)
        model.eval()
        model.requires_grad_(False)
        self.model = model.to(self.device, dtype=self.dtype)

        hf_cfg = AutoConfig.from_pretrained(self.config.model_name)
        self.hidden_size: int = hf_cfg.hidden_size
        self.num_layers: int = hf_cfg.num_hidden_layers
        if self.config.layer is not None and not -1 <= self.config.layer <= self.num_layers:
            raise ValueError(
                f"layer {self.config.layer} out of range for a {self.num_layers}-layer model"
            )
        self.assert_frozen()

    def assert_frozen(self) -> None:
        trainable = [n for n, p in self.model.named_parameters() if p.requires_grad]
        if trainable:
            raise RuntimeError(
                f"SSL front-end has {len(trainable)} trainable parameters "
                f"(first: {trainable[0]}). It must stay frozen - see CLAUDE.md."
            )
        if self.model.training:
            raise RuntimeError("SSL front-end must be in eval mode")

    @staticmethod
    def _normalize(batch: torch.Tensor) -> torch.Tensor:
        """Per-utterance zero mean, unit variance - matches Wav2Vec2FeatureExtractor."""
        mean = batch.mean(dim=-1, keepdim=True)
        var = batch.var(dim=-1, keepdim=True, unbiased=True)
        return (batch - mean) / torch.sqrt(var + 1e-7)

    @torch.inference_mode()
    def __call__(self, waveforms: torch.Tensor) -> torch.Tensor:
        """(B, N) waveform at 16 kHz -> (B, T, hidden_size) features, in self.dtype."""
        if waveforms.dim() == 1:
            waveforms = waveforms.unsqueeze(0)
        if waveforms.dim() != 2:
            raise ValueError(f"expected (B, N) waveforms, got {tuple(waveforms.shape)}")

        batch = waveforms.to(self.device, dtype=torch.float32)
        if self.config.normalize:
            batch = self._normalize(batch)
        batch = batch.to(self.dtype)

        if self.config.layer is None:
            return self.model(batch).last_hidden_state
        outputs = self.model(batch, output_hidden_states=True)
        return outputs.hidden_states[self.config.layer]

    def extract(self, audio: np.ndarray, sample_rate: int = TARGET_SR) -> np.ndarray:
        """Single-utterance convenience. Returns (T, D) float16 numpy."""
        if sample_rate != TARGET_SR:
            raise ValueError(f"SSL front-end expects {TARGET_SR} Hz, got {sample_rate}")
        tensor = torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)
        return self(tensor)[0].cpu().numpy()

    def peak_vram_gb(self) -> float:
        if self.device.type != "cuda":
            return 0.0
        return torch.cuda.max_memory_allocated(self.device) / 1024**3


def frames_for_duration(seconds: float) -> int:
    """XLS-R downsamples 16 kHz audio by 320x (20 ms stride), minus the receptive field."""
    return max(int(seconds * TARGET_SR) // 320 - 1, 1)
