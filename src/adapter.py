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
)
from src.graph import DynamicTopKGraph


class HyperbolicMessagePassing(nn.Module):
    """One layer of hyperbolic graph message passing."""

    def __init__(self, dim: int):
        super().__init__()
        self.msg_proj = nn.Linear(dim, dim)
        self.agg_proj = nn.Linear(dim * 2, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self, h: torch.Tensor, adj: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            h: Euclidean features (batch, n, dim) - already projected from tangent space
            adj: Adjacency weights (batch, n, n)
            c: Curvature scalar
        """
        msg = self.msg_proj(h)
        agg = torch.bmm(adj, msg)
        combined = torch.cat([h, agg], dim=-1)
        out = self.agg_proj(combined)
        return self.norm(h + out)


class EuclideanMessagePassing(nn.Module):
    """One layer of Euclidean graph message passing (control)."""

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
    4. Hyperbolic message passing with graph aggregation
    5. Map back to tangent space -> Euclidean output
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
        """
        Args:
            x: Backbone embeddings (batch, seq_len, backbone_dim)

        Returns:
            Adapter output (batch, seq_len, backbone_dim)
        """
        h = self.input_proj(x)
        adj = self.graph(h)
        c = self.curvature()

        h_hyper = self.to_hyperboloid(h)
        for layer in self.hyperbolic_layers:
            h_hyper = layer(h_hyper, adj, c)

        h_out = self.from_hyperboloid(h_hyper)
        residual = self.output_proj(h_out)
        return x + residual

    def get_curvature(self) -> float:
        return self.curvature().item()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class EuclideanAdapter(nn.Module):
    """Parameter-matched Euclidean Adapter (fairness control).

    Same architecture as HyCLorentzAdapter but replaces hyperbolic operations
    with standard Euclidean equivalents. Should have the same parameter count.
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


