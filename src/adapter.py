"""Adapter modules for HyC-TSFM.

Implements:
- HyCLorentzAdapter: Lorentz hyperbolic adapter with dynamic graph + curvature
- EuclideanAdapter: Parameter-matched Euclidean control
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.hyperbolic import (
    LearnableCurvature,
    clamp_lorentz,
    euclidean_to_tangent,
    exp_map,
    log_map,
    lorentz_distance,
    lorentz_inner,
    lorentz_midpoint,
    tangent_to_euclidean,
    euclidean_to_tangent as e2t,
)
from src.graph import DynamicTopKGraph


class HyperbolicMessagePassing(nn.Module):
    """Hyperbolic graph message passing using Lorentz model operations.

    1. Map Euclidean features to the hyperboloid via exp_map
    2. Compute pairwise hyperbolic distances for message weighting
    3. Aggregate neighbors using Lorentz midpoint (Frechet mean approximation)
    4. Map aggregated features back to Euclidean tangent space
    """

    def __init__(self, dim: int):
        super().__init__()
        self.msg_proj = nn.Linear(dim, dim)
        self.agg_proj = nn.Linear(dim * 2, dim)
        self.norm = nn.LayerNorm(dim)
        self.dim = dim

    def forward(
        self, h: torch.Tensor, adj: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        batch, n, d = h.shape

        # Step 1: Map to hyperboloid
        origin = torch.zeros(batch, n, d + 1, device=h.device, dtype=h.dtype)
        origin[..., 0] = 1.0 / torch.sqrt(c).squeeze()
        v = e2t(h, c, origin)
        h_hyp = exp_map(origin, v, c)

        # Step 2: Compute hyperbolic distances only for graph neighbors (sparse)
        # Use graph adjacency to reweight: higher distance = lower attention
        # For memory efficiency, compute distances using bmm instead of full expansion
        msg = self.msg_proj(h)
        msg_hyp = exp_map(origin, e2t(msg, c, origin), c)

        # Compute pairwise Lorentz inner products efficiently via bmm
        # <x_i, x_j>_L = sum(x_i[1:]*x_j[1:]) - x_i[0]*x_j[0]
        h_space = h_hyp[..., 1:]  # spatial components
        h_time = h_hyp[..., 0:1]  # time component
        space_inner = torch.bmm(h_space, h_space.transpose(1, 2))
        time_inner = torch.bmm(h_time, h_time.transpose(1, 2))
        lorentz_inner = space_inner - time_inner  # (batch, n, n)
        dist_approx = torch.acosh((-c * lorentz_inner).clamp(min=1.0 + 1e-7)) / torch.sqrt(c)
        dist_weights = F.softmax(-dist_approx, dim=-1)

        # Combine graph adjacency with hyperbolic distance attention
        combined_attn = 0.5 * (adj + dist_weights)

        # Step 3: Aggregate using Lorentz midpoint (weighted sum + project)
        agg_hyp = torch.bmm(combined_attn, msg_hyp)
        agg_hyp = clamp_lorentz(agg_hyp, c)

        # Step 4: Map back to Euclidean tangent space
        v_agg = log_map(origin, agg_hyp, c)
        agg_euc = tangent_to_euclidean(v_agg, c)

        combined = torch.cat([h, agg_euc], dim=-1)
        out = self.agg_proj(combined)
        return self.norm(h + out)


class EuclideanMessagePassing(nn.Module):
    """Euclidean graph message passing (control)."""

    def __init__(self, dim: int):
        super().__init__()
        self.msg_proj = nn.Linear(dim, dim)
        self.agg_proj = nn.Linear(dim * 2, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        msg = self.msg_proj(h)
        agg = torch.bmm(adj, msg)
        combined = torch.cat([h, agg], dim=-1)
        out = self.agg_proj(combined)
        return self.norm(h + out)


class HyCLorentzAdapter(nn.Module):
    """Lorentz Hyperbolic Adapter for frozen time-series foundation models.

    Architecture:
    1. Project backbone embeddings to adapter dimension
    2. Build dynamic top-k relation graph
    3. Map to Lorentz hyperboloid via exponential map
    4. Hyperbolic message passing with Lorentz distance attention
    5. Map back to Euclidean tangent space
    6. Project back to backbone embedding dimension
    """

    def __init__(
        self,
        backbone_dim: int,
        adapter_dim: int = 128,
        num_layers: int = 2,
        top_k: int = 16,
        dropout: float = 0.1,
        init_curvature: float = 1.0,
    ):
        super().__init__()
        self.backbone_dim = backbone_dim
        self.adapter_dim = adapter_dim

        self.input_proj = nn.Sequential(
            nn.Linear(backbone_dim, adapter_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output_proj = nn.Sequential(
            nn.Linear(adapter_dim, backbone_dim),
            nn.Dropout(dropout),
        )

        self.graph = DynamicTopKGraph(adapter_dim, top_k)
        self.curvature = LearnableCurvature(init_curvature)

        self.hyperbolic_layers = nn.ModuleList(
            [HyperbolicMessagePassing(adapter_dim) for _ in range(num_layers)]
        )

        self.to_hyperboloid = nn.Linear(adapter_dim, adapter_dim)
        self.from_hyperboloid = nn.Linear(adapter_dim, adapter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        adj = self.graph(h)
        c = self.curvature()

        h = self.to_hyperboloid(h)
        for layer in self.hyperbolic_layers:
            h = layer(h, adj, c)
        h = self.from_hyperboloid(h)

        residual = self.output_proj(h)
        return x + residual

    def get_curvature(self) -> float:
        return self.curvature().item()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_curvature(self):
        return None


class EuclideanAdapter(nn.Module):
    """Parameter-matched Euclidean Adapter (fairness control).

    Same architecture structure as HyCLorentzAdapter but replaces hyperbolic
    operations with standard Euclidean equivalents.
    """

    def __init__(
        self,
        backbone_dim: int,
        adapter_dim: int = 128,
        num_layers: int = 2,
        top_k: int = 16,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.backbone_dim = backbone_dim
        self.adapter_dim = adapter_dim

        self.input_proj = nn.Sequential(
            nn.Linear(backbone_dim, adapter_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output_proj = nn.Sequential(
            nn.Linear(adapter_dim, backbone_dim),
            nn.Dropout(dropout),
        )

        self.graph = DynamicTopKGraph(adapter_dim, top_k)

        self.euclidean_layers = nn.ModuleList(
            [EuclideanMessagePassing(adapter_dim) for _ in range(num_layers)]
        )

        self.pre_proj = nn.Linear(adapter_dim, adapter_dim)
        self.post_proj = nn.Linear(adapter_dim, adapter_dim)
        self.dummy_scalar = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        adj = self.graph(h)

        h = self.pre_proj(h)
        for layer in self.euclidean_layers:
            h = layer(h, adj)
        h = self.post_proj(h)

        residual = self.output_proj(h)
        return x + residual

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)



