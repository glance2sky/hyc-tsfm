"""Lorentz model of hyperbolic geometry.

Implements core operations for the hyperboloid model with learnable curvature.
All points lie on the upper sheet of the two-sheeted hyperboloid in Minkowski space.
"""

import math
from typing import Optional

import torch
import torch.nn as nn


EPS = 1e-7
MAX_TANH = 15.0


def clamp_lorentz(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Project a point back onto the Lorentz hyperboloid with curvature c."""
    d = x.shape[-1] - 1
    spatial = x[..., 1:]
    x0_sq = 1.0 / c + torch.sum(spatial * spatial, dim=-1, keepdim=True)
    x0 = torch.sqrt(x0_sq.clamp(min=EPS))
    return torch.cat([x0, spatial], dim=-1)


def lorentz_inner(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Minkowski inner product: -x0*y0 + sum(xi*yi)."""
    d = x.shape[-1]
    time = x[..., 0:1] * y[..., 0:1]
    space = torch.sum(x[..., 1:] * y[..., 1:], dim=-1, keepdim=True)
    return space - time


def lorentz_distance(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Geodesic distance on the hyperboloid: d = acosh(-c * <x, y>_L)."""
    inner = lorentz_inner(x, y)
    clamped = (-c * inner).clamp(min=1.0 + EPS)
    return torch.acosh(clamped) / torch.sqrt(c)


def exp_map(x: torch.Tensor, v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Exponential map from tangent space at x along v to the hyperboloid."""
    v_norm_sq = torch.sum(v[..., 1:] * v[..., 1:], dim=-1, keepdim=True)
    v_norm = torch.sqrt(v_norm_sq.clamp(min=EPS))
    sqrt_c = torch.sqrt(c)
    theta = sqrt_c * v_norm
    theta = theta.clamp(min=EPS)
    sinh_t = torch.sinh(theta) / theta
    cosh_t = torch.cosh(theta)
    out = x * cosh_t + v * sinh_t / sqrt_c
    return clamp_lorentz(out, c)


def log_map(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Logarithmic map from hyperboloid point y to tangent space at x."""
    dist = lorentz_distance(x, y, c)
    dist = dist.clamp(min=EPS)
    sqrt_c = torch.sqrt(c)
    alpha = -c * lorentz_inner(x, y)
    alpha = alpha.clamp(min=1.0 + EPS)
    factor = torch.acosh(alpha) / (sqrt_c * dist)
    return factor * (y - alpha * x)


def tangent_to_euclidean(v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Map a tangent vector to Euclidean space (drop time dim, scale by sqrt(c))."""
    sqrt_c = torch.sqrt(c)
    return v[..., 1:] * sqrt_c


def euclidean_to_tangent(e: torch.Tensor, c: torch.Tensor, origin: torch.Tensor) -> torch.Tensor:
    """Lift a Euclidean vector to the tangent space at origin."""
    sqrt_c = torch.sqrt(c)
    scaled = e / sqrt_c.clamp(min=EPS)
    time = torch.zeros(*scaled.shape[:-1], 1, device=scaled.device, dtype=scaled.dtype)
    return torch.cat([time, scaled], dim=-1)


def lorentz_midpoint(points: torch.Tensor, c: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute weighted Frechet mean (approximate) on the hyperboloid."""
    if weights is None:
        weighted = points
    else:
        weighted = points * weights.unsqueeze(-1)
    agg = weighted.sum(dim=-2)
    return clamp_lorentz(agg, c)


class LorentzParameter(nn.Module):
    """A learnable parameter constrained to the Lorentz hyperboloid."""

    def __init__(self, dim: int, curvature: float = 1.0):
        super().__init__()
        self.dim = dim
        spatial = nn.Parameter(torch.randn(dim - 1) * 0.01)
        self.register_parameter("spatial", spatial)
        self.register_buffer("curvature_init", torch.tensor(curvature))

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        x0 = torch.sqrt(1.0 / c + torch.sum(self.spatial ** 2, dim=-1, keepdim=True))
        return torch.cat([x0, self.spatial], dim=-1)


class LearnableCurvature(nn.Module):
    """Learnable scalar curvature parameter."""

    def __init__(self, init_c: float = 1.0):
        super().__init__()
        self.log_c = nn.Parameter(torch.tensor(math.log(init_c)))

    def forward(self) -> torch.Tensor:
        return torch.exp(self.log_c).clamp(min=0.01, max=100.0)
