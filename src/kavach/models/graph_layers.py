"""Graph attention primitives for AASIST (Jung et al., ICASSP 2022).

AASIST models a spoofing cue as a graph over spectral bins and temporal frames, then
lets attention find which node pairs matter. The heterogeneous layer is the interesting
one: it attends *across* the two node types with separate weights for spectral-spectral,
temporal-temporal, and spectral-temporal edges, plus a master node that aggregates the
whole graph. That cross-domain edge is what catches artifacts which are neither purely
spectral nor purely temporal - which is most vocoder artifacts.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _new_param(*size: int) -> nn.Parameter:
    param = nn.Parameter(torch.empty(*size))
    nn.init.xavier_normal_(param)
    return param


class GraphAttentionLayer(nn.Module):
    """Homogeneous graph attention over a single node type."""

    def __init__(self, in_dim: int, out_dim: int, temperature: float = 1.0, dropout: float = 0.2):
        super().__init__()
        self.temp = temperature
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = _new_param(out_dim, 1)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=dropout)
        self.act = nn.SELU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_drop(x)
        att_map = self._derive_att_map(x)
        x = self._project(x, att_map)
        x = _apply_bn(self.bn, x)
        return self.act(x)

    @staticmethod
    def _pairwise_mul_nodes(x: torch.Tensor) -> torch.Tensor:
        """Outer product over the node axis: (B, N, D) -> (B, N, N, D)."""
        n_nodes = x.size(1)
        expanded = x.unsqueeze(2).expand(-1, -1, n_nodes, -1)
        return expanded * expanded.transpose(1, 2)

    def _derive_att_map(self, x: torch.Tensor) -> torch.Tensor:
        att_map = self._pairwise_mul_nodes(x)
        att_map = torch.tanh(self.att_proj(att_map))
        att_map = torch.matmul(att_map, self.att_weight) / self.temp
        return F.softmax(att_map, dim=-2)

    def _project(self, x: torch.Tensor, att_map: torch.Tensor) -> torch.Tensor:
        with_att = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        return with_att + self.proj_without_att(x)


class HtrgGraphAttentionLayer(nn.Module):
    """Heterogeneous attention across two node types, with a master node.

    Separate attention weights per edge kind (1-1, 2-2, 1-2) so spectral-temporal
    interactions are not forced to share parameters with within-domain ones.
    """

    def __init__(self, in_dim: int, out_dim: int, temperature: float = 1.0, dropout: float = 0.2):
        super().__init__()
        self.temp = temperature
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)

        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)

        self.att_weight11 = _new_param(out_dim, 1)
        self.att_weight22 = _new_param(out_dim, 1)
        self.att_weight12 = _new_param(out_dim, 1)
        self.att_weightM = _new_param(out_dim, 1)

        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)

        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=dropout)
        self.act = nn.SELU(inplace=True)

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor, master: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n1, n2 = x1.size(1), x2.size(1)
        x = torch.cat((self.proj_type1(x1), self.proj_type2(x2)), dim=1)
        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)

        x = self.input_drop(x)
        att_map = self._derive_att_map(x, n1, n2)
        master = self._update_master(x, master)
        x = self._project(x, att_map)
        x = _apply_bn(self.bn, x)
        x = self.act(x)
        return x.narrow(1, 0, n1), x.narrow(1, n1, n2), master

    def _update_master(self, x: torch.Tensor, master: torch.Tensor) -> torch.Tensor:
        att_map = torch.tanh(self.att_projM(x * master))
        att_map = torch.matmul(att_map, self.att_weightM) / self.temp
        att_map = F.softmax(att_map, dim=-2)
        with_att = self.proj_with_attM(torch.matmul(att_map.squeeze(-1).unsqueeze(1), x))
        return with_att + self.proj_without_attM(master)

    def _derive_att_map(self, x: torch.Tensor, n1: int, n2: int) -> torch.Tensor:
        att_map = GraphAttentionLayer._pairwise_mul_nodes(x)
        att_map = torch.tanh(self.att_proj(att_map))

        board = torch.zeros_like(att_map[:, :, :, 0]).unsqueeze(-1)
        board[:, :n1, :n1, :] = torch.matmul(att_map[:, :n1, :n1, :], self.att_weight11)
        board[:, n1:, n1:, :] = torch.matmul(att_map[:, n1:, n1:, :], self.att_weight22)
        board[:, :n1, n1:, :] = torch.matmul(att_map[:, :n1, n1:, :], self.att_weight12)
        board[:, n1:, :n1, :] = torch.matmul(att_map[:, n1:, :n1, :], self.att_weight12)
        return F.softmax(board / self.temp, dim=-2)

    def _project(self, x: torch.Tensor, att_map: torch.Tensor) -> torch.Tensor:
        with_att = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        return with_att + self.proj_without_att(x)


class GraphPool(nn.Module):
    """Learned top-k node selection. Keeps the k fraction of nodes scoring highest."""

    def __init__(self, k: float, in_dim: int, dropout: float = 0.3):
        super().__init__()
        if not 0.0 < k <= 1.0:
            raise ValueError(f"pool ratio k must be in (0, 1], got {k}")
        self.k = k
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        scores = torch.sigmoid(self.proj(self.drop(h)))
        n_nodes = max(int(h.size(1) * self.k), 1)
        _, idx = torch.topk(scores, n_nodes, dim=1)
        idx = idx.expand(-1, -1, h.size(-1))
        return torch.gather(h * scores, 1, idx)


class ResidualBlock(nn.Module):
    """2-D residual block over the (frequency, time) feature map."""

    def __init__(self, in_ch: int, out_ch: int, first: bool = False):
        super().__init__()
        self.first = first
        if not first:
            self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=(2, 3), padding=(1, 1))
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=(2, 3), padding=(0, 1))
        self.selu = nn.SELU(inplace=True)
        self.downsample = in_ch != out_ch
        if self.downsample:
            self.conv_downsample = nn.Conv2d(in_ch, out_ch, kernel_size=(1, 3), padding=(0, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = x if self.first else self.selu(self.bn1(x))
        out = self.conv1(out)
        out = self.conv2(self.selu(self.bn2(out)))
        if self.downsample:
            identity = self.conv_downsample(identity)
        return out + identity


def _apply_bn(bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
    """BatchNorm1d over the feature axis of a (B, N, D) tensor."""
    shape = x.size()
    return bn(x.reshape(-1, shape[-1])).view(shape)
