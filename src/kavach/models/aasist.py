"""AASIST spoof-detection head operating on frozen SSL features.

This is the SSL front-end variant: XLS-R stays frozen and only this head trains, which
is what keeps the whole thing inside 12 GB of VRAM. The head sees (B, T, 1024) XLS-R
features, projects to 128, builds a 2-D map, and runs the spectro-temporal graph
attention stack from the AASIST paper over it.

Two parallel branches with different graph-pooling ratios, each with its own master
node, are combined by taking an elementwise max. The paper's motivation is that
different pooling ratios surface artifacts at different granularities; the max keeps
whichever branch found the stronger evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from kavach.models.graph_layers import (
    GraphAttentionLayer,
    GraphPool,
    HtrgGraphAttentionLayer,
    ResidualBlock,
)


@dataclass
class AasistConfig:
    ssl_dim: int = 1024  # XLS-R 300m hidden size
    proj_dim: int = 128
    channels: tuple[int, ...] = (32, 32, 64, 64)
    gat_dims: tuple[int, int] = (64, 32)
    pool_ratios: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.5)
    temperatures: tuple[float, float, float, float] = (2.0, 2.0, 100.0, 100.0)
    n_classes: int = 2
    dropout: float = 0.5
    freq_pool: int = 3
    time_pool: int = 3
    encoder_blocks: tuple[int, ...] = field(default_factory=lambda: (0, 1, 2, 3, 3, 3))


class AASIST(nn.Module):
    """Spectro-temporal graph attention head. Outputs 2 logits: [spoof, bonafide]."""

    def __init__(self, config: AasistConfig | None = None):
        super().__init__()
        cfg = config or AasistConfig()
        self.config = cfg

        self.ssl_proj = nn.Linear(cfg.ssl_dim, cfg.proj_dim)
        self.first_bn = nn.BatchNorm2d(1)
        self.selu = nn.SELU(inplace=True)

        chans = cfg.channels
        blocks: list[nn.Module] = []
        in_ch = 1
        for i, block_idx in enumerate(cfg.encoder_blocks):
            out_ch = chans[block_idx]
            blocks.append(ResidualBlock(in_ch, out_ch, first=(i == 0)))
            in_ch = out_ch
        self.encoder = nn.Sequential(*blocks)
        enc_dim = in_ch

        # Frequency axis after the initial max-pool. The residual blocks are
        # shape-preserving on both axes, so this is the node count for the spectral graph.
        n_freq_nodes = cfg.proj_dim // cfg.freq_pool
        self.pos_S = nn.Parameter(torch.randn(1, n_freq_nodes, enc_dim) * 0.02)
        self.master1 = nn.Parameter(torch.randn(1, 1, cfg.gat_dims[0]) * 0.02)
        self.master2 = nn.Parameter(torch.randn(1, 1, cfg.gat_dims[0]) * 0.02)

        g0, g1 = cfg.gat_dims
        t0, t1, t2, _ = cfg.temperatures
        self.gat_S = GraphAttentionLayer(enc_dim, g0, temperature=t0)
        self.gat_T = GraphAttentionLayer(enc_dim, g0, temperature=t1)

        self.htrg_ST11 = HtrgGraphAttentionLayer(g0, g1, temperature=t2)
        self.htrg_ST12 = HtrgGraphAttentionLayer(g1, g1, temperature=t2)
        self.htrg_ST21 = HtrgGraphAttentionLayer(g0, g1, temperature=t2)
        self.htrg_ST22 = HtrgGraphAttentionLayer(g1, g1, temperature=t2)

        p0, p1, p2, p3 = cfg.pool_ratios
        self.pool_S = GraphPool(p0, g0, 0.3)
        self.pool_T = GraphPool(p1, g0, 0.3)
        self.pool_hS1 = GraphPool(p2, g1, 0.3)
        self.pool_hT1 = GraphPool(p2, g1, 0.3)
        self.pool_hS2 = GraphPool(p3, g1, 0.3)
        self.pool_hT2 = GraphPool(p3, g1, 0.3)

        self.drop = nn.Dropout(cfg.dropout)
        self.drop_way = nn.Dropout(0.2)
        self.out_layer = nn.Linear(5 * g1, cfg.n_classes)

    # -- forward ------------------------------------------------------------------

    def forward(self, features: torch.Tensor, return_embedding: bool = False):
        """features: (B, T, ssl_dim) frozen SSL output."""
        if features.dim() != 3:
            raise ValueError(f"expected (B, T, D) SSL features, got {tuple(features.shape)}")

        x = self.ssl_proj(features)  # (B, T, P)
        x = x.transpose(1, 2).unsqueeze(1)  # (B, 1, P, T)
        x = F.max_pool2d(x, (self.config.freq_pool, self.config.time_pool))
        x = self.selu(self.first_bn(x))
        e = self.encoder(x)  # (B, C, F', T')

        # Spectral nodes: collapse time. Temporal nodes: collapse frequency.
        e_S = torch.max(torch.abs(e), dim=3)[0].transpose(1, 2) + self.pos_S
        e_T = torch.max(torch.abs(e), dim=2)[0].transpose(1, 2)

        gat_S = self.pool_S(self.gat_S(e_S))
        gat_T = self.pool_T(self.gat_T(e_T))

        branch1 = self._branch(gat_T, gat_S, self.master1, self.htrg_ST11, self.htrg_ST12,
                               self.pool_hT1, self.pool_hS1)
        branch2 = self._branch(gat_T, gat_S, self.master2, self.htrg_ST21, self.htrg_ST22,
                               self.pool_hT2, self.pool_hS2)

        out_T = torch.max(branch1[0], branch2[0])
        out_S = torch.max(branch1[1], branch2[1])
        master = torch.max(branch1[2], branch2[2])

        embedding = torch.cat(
            (
                torch.max(torch.abs(out_T), dim=1)[0],
                torch.mean(out_T, dim=1),
                torch.max(torch.abs(out_S), dim=1)[0],
                torch.mean(out_S, dim=1),
                master.squeeze(1),
            ),
            dim=1,
        )
        logits = self.out_layer(self.drop(embedding))
        return (logits, embedding) if return_embedding else logits

    def _branch(self, gat_T, gat_S, master, htrg_a, htrg_b, pool_T, pool_S):
        expanded = master.expand(gat_T.size(0), -1, -1)
        out_T, out_S, m = htrg_a(gat_T, gat_S, master=expanded)
        out_T = pool_T(out_T)
        out_S = pool_S(out_S)
        res_T, res_S = out_T, out_S
        out_T, out_S, m = htrg_b(out_T, out_S, master=m)
        return out_T + res_T, out_S + res_S, m

    # -- convenience ---------------------------------------------------------------

    @torch.no_grad()
    def score(self, features: torch.Tensor) -> torch.Tensor:
        """Bonafide log-likelihood-ratio style score. Higher = more likely genuine.

        Uses the log-softmax difference rather than a raw logit so the value is on a
        stable scale across checkpoints, which matters for the Phase 4 calibration.
        """
        logits = self.forward(features)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs[:, 1] - log_probs[:, 0]

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters()
        return sum(p.numel() for p in params if p.requires_grad or not trainable_only)
