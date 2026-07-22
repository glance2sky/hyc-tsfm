"""Dynamic relation graph builder for multivariate time series.

Builds a dynamic sparse (top-k) relation graph from input features,
used as the adjacency for hyperbolic message passing.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicTopKGraph(nn.Module):
    """Builds a dynamic sparse adjacency matrix using top-k attention."""

    def __init__(self, input_dim: int, top_k: int = 16):
        super().__init__()
        self.top_k = top_k
        self.query_proj = nn.Linear(input_dim, input_dim)
        self.key_proj = nn.Linear(input_dim, input_dim)
        self.scale = input_dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Build adjacency from (batch, num_series, dim) features.

        Returns:
            Sparse adjacency weights: (batch, num_series, num_series)
        """
        batch, n, d = x.shape
        q = self.query_proj(x)
        k = self.key_proj(x)
        attn = torch.bmm(q, k.transpose(1, 2)) * self.scale

        top_k = min(self.top_k, n)
        topk_vals, topk_idx = torch.topk(attn, top_k, dim=-1)
        topk_weights = F.softmax(topk_vals, dim=-1)

        adj = torch.zeros(batch, n, n, device=x.device, dtype=x.dtype)
        row_idx = torch.arange(n, device=x.device).unsqueeze(0).expand(batch, -1)
        adj.scatter_(2, topk_idx, topk_weights)
        adj = adj * (1.0 - torch.eye(n, device=x.device).unsqueeze(0))
        return adj
