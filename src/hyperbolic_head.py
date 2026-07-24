"""Poincaré ball model operations for hyperbolic neural networks.

Based on:
- Ganea et al. (2018) "Hyperbolic Neural Networks"
- Nickel & Kiela (2017) "Poincaré Embeddings for Learning Hierarchical Representations"

Key operations:
- project: Project point to ball boundary
- expmap/logmap: Exponential/logarithmic maps
- mobius_add/matmul: Hyperbolic arithmetic
- einstein_midpoint: Hierarchical aggregation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def project(x, c=1.0, eps=1e-5):
    """Project x to Poincaré ball of curvature c.
    
    Args:
        x: Points in R^n
        c: Curvature (ball radius = 1/sqrt(c))
        eps: Small constant for numerical stability
    
    Returns:
        Projected points with ||x|| < 1/sqrt(c)
    """
    norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), eps)
    maxnorm = (1 - eps) / math.sqrt(c)
    cond = norm > maxnorm
    projected = x / norm * maxnorm
    return torch.where(cond, projected, x)


def expmap(x, v, c=1.0, eps=1e-5):
    """Exponential map: tangent space at x -> Poincaré ball.
    
    Maps vector v from tangent space at x to the ball.
    
    Args:
        x: Base point on ball
        v: Vector in tangent space
        c: Curvature
    
    Returns:
        Point on ball
    """
    sqrt_c = math.sqrt(c)
    v_norm = torch.clamp_min(v.norm(dim=-1, keepdim=True, p=2), eps)
    gamma = 1.0 / torch.clamp_min(1.0 - c * x.pow(2).sum(dim=-1, keepdim=True), eps)
    
    # Second term in expmap formula
    second_term = torch.tanh(sqrt_c * v_norm * gamma / 2.0) * v / (sqrt_c * v_norm)
    
    # Möbius addition
    return mobius_add(x, second_term, c)


def logmap(x, y, c=1.0, eps=1e-5):
    """Logarithmic map: Poincaré ball -> tangent space at x.
    
    Maps point y on ball to tangent space at x.
    
    Args:
        x: Base point on ball
        y: Point on ball
        c: Curvature
    
    Returns:
        Vector in tangent space at x
    """
    sqrt_c = math.sqrt(c)
    
    # Compute Möbius subtraction: y ⊖ x
    sub = mobius_add(-x, y, c)
    
    # Norm of subtraction
    sub_norm = torch.clamp_min(sub.norm(dim=-1, keepdim=True, p=2), eps)
    
    # Gamma factor
    gamma = 1.0 / torch.clamp_min(1.0 - c * x.pow(2).sum(dim=-1, keepdim=True), eps)
    
    # Logmap formula
    return 2.0 / (sqrt_c * gamma) * torch.arctanh(sqrt_c * sub_norm) * sub / sub_norm


def mobius_add(x, y, c=1.0, eps=1e-5):
    """Möbius addition in Poincaré ball.
    
    Generalized addition that preserves ball structure.
    
    Args:
        x, y: Points on ball
        c: Curvature
        eps: Numerical stability
    
    Returns:
        x ⊕ y on ball
    """
    x2 = x.pow(2).sum(dim=-1, keepdim=True)
    y2 = y.pow(2).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)
    
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = 1 + 2 * c * xy + c**2 * x2 * y2
    
    return project(num / torch.clamp_min(denom, eps), c, eps)


def mobius_matvec(M, x, c=1.0, eps=1e-5):
    """Möbius matrix-vector multiplication.
    
    Generalized linear transformation in Poincaré ball.
    
    Args:
        M: Matrix (out_features, in_features)
        x: Vector on ball (..., in_features)
        c: Curvature
    
    Returns:
        M ⊗ x on ball (..., out_features)
    """
    sqrt_c = math.sqrt(c)
    
    # Map to tangent space at origin
    x_tan = logmap(torch.zeros_like(x), x, c, eps)
    
    # Apply linear transformation
    Mx = x_tan @ M.t()
    
    # Map back to ball
    return expmap(torch.zeros_like(Mx), Mx, c, eps)


def einstein_midpoint(x, c=1.0, weights=None, eps=1e-5):
    """Einstein midpoint: weighted aggregation in Poincaré ball.
    
    Computes hierarchical centroid of points in hyperbolic space.
    This is the natural way to aggregate in tree-like structures.
    
    Args:
        x: Points on ball (..., n_points, d)
        c: Curvature
        weights: Optional weights (..., n_points, 1)
        eps: Numerical stability
    
    Returns:
        Midpoint on ball (..., d)
    """
    if weights is None:
        weights = torch.ones(x.shape[:-1] + (1,), device=x.device, dtype=x.dtype)
    
    # Conformal factors: γ = 1 / (1 - c||x||²)
    gamma = 1.0 / torch.clamp_min(1.0 - c * x.pow(2).sum(dim=-1, keepdim=True), eps)
    
    # Weighted sum in tangent space
    weighted_sum = (weights * gamma * x).sum(dim=-2)
    weight_sum = (weights * gamma).sum(dim=-2)
    
    # Normalize
    midpoint = weighted_sum / torch.clamp_min(weight_sum, eps)
    
    # Project back to ball
    return project(midpoint, c, eps)


def hyperbolic_linear(x, W, b, c=1.0, eps=1e-5):
    """Hyperbolic linear layer.
    
    Applies linear transformation in hyperbolic space:
    y = W ⊗ x ⊕ b
    
    Args:
        x: Input on ball (..., in_features)
        W: Weight matrix (out_features, in_features)
        b: Bias on ball (out_features,)
        c: Curvature
    
    Returns:
        Output on ball (..., out_features)
    """
    # Möbius matrix multiplication
    Wx = mobius_matvec(W, x, c, eps)
    
    # Möbius addition of bias
    return mobius_add(Wx, b, c, eps)


class HyperbolicLinear(nn.Module):
    """Linear layer in Poincaré ball model.
    
    Applies: y = W ⊗ x ⊕ b
    """
    def __init__(self, in_features, out_features, c=1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.c = c
        
        # Euclidean weight matrix
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        
        # Bias in hyperbolic space (projected to ball)
        self.bias = nn.Parameter(torch.zeros(out_features))
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # Initialize bias to small values near origin
        nn.init.uniform_(self.bias, -0.1, 0.1)
    
    def forward(self, x):
        # Project bias to ball
        b_proj = project(self.bias, self.c)
        return hyperbolic_linear(x, self.weight, b_proj, self.c)


class HyperbolicForecastingHead(nn.Module):
    """Hyperbolic forecasting head for time series prediction.
    
    Architecture:
    1. Project embeddings to Poincaré ball
    2. Aggregate patches using Einstein midpoint (hierarchical)
    3. Apply hyperbolic linear layer
    4. Project back to Euclidean
    5. Final linear layer to horizon
    
    This exploits tree-like structure in embeddings without perturbing them.
    """
    def __init__(self, d_model, n_patches, horizon, n_layers=2, c=1.0):
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon
        self.c = c
        
        # Learnable curvature (optional)
        self.log_c = nn.Parameter(torch.tensor(0.0))
        
        # Learnable aggregation weights for Einstein midpoint
        self.patch_weights = nn.Parameter(torch.ones(n_patches))
        
        # Hyperbolic layers
        hidden_dim = d_model // 2
        self.hyp_layers = nn.ModuleList([
            HyperbolicLinear(d_model, hidden_dim, c),
            HyperbolicLinear(hidden_dim, horizon, c)
        ])
        
        # Final Euclidean projection
        self.euclidean_proj = nn.Linear(horizon, horizon)
    
    def _get_curvature(self):
        """Get current curvature (always positive)."""
        return torch.exp(self.log_c) + 0.1
    
    def forward(self, embeddings):
        """
        Args:
            embeddings: (B*D, n_patches, d_model) from backbone
        
        Returns:
            forecast: (B*D, horizon)
        """
        B_D, n_patches, d_model = embeddings.shape
        c = self._get_curvature()
        
        # 1. Project to Poincaré ball
        # Use tanh projection for stability
        x = torch.tanh(embeddings) * 0.99  # Scale to stay inside ball
        
        # 2. Aggregate patches using Einstein midpoint
        # This exploits hierarchical structure
        weights = F.softmax(self.patch_weights, dim=0).unsqueeze(-1)  # (n_patches, 1)
        weights = weights.unsqueeze(0).expand(B_D, -1, -1)  # (B*D, n_patches, 1)
        
        x_agg = einstein_midpoint(x, c, weights)  # (B*D, d_model)
        
        # 3. Apply hyperbolic linear layers
        for layer in self.hyp_layers:
            x_agg = layer(x_agg)
        
        # 4. Project back to Euclidean
        # Use logmap at origin (inverse of tanh)
        x_euc = torch.arctanh(torch.clamp(x_agg, -0.99, 0.99))
        
        # 5. Final Euclidean projection
        forecast = self.euclidean_proj(x_euc)
        
        return forecast


# Compatibility wrapper for Moment backbone
class HyperbolicHeadWrapper(nn.Module):
    """Wrapper to replace Moment's ForecastingHead.
    
    Moment's head expects: (B, D, n_patches, d_model) -> flatten -> Linear -> (B, D, horizon)
    Our hyperbolic head: (B*D, n_patches, d_model) -> aggregate -> (B*D, horizon)
    
    This wrapper handles the reshape.
    """
    def __init__(self, d_model, n_patches, horizon, **kwargs):
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon
        
        self.hyp_head = HyperbolicForecastingHead(
            d_model, n_patches, horizon, **kwargs
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, D, n_patches, d_model) or already flattened
        
        Returns:
            forecast: (B, D, horizon)
        """
        if x.dim() == 4:
            B, D, n_patches, d_model = x.shape
            # Reshape to (B*D, n_patches, d_model)
            x = x.reshape(B * D, n_patches, d_model)
            
            # Apply hyperbolic head
            forecast = self.hyp_head(x)  # (B*D, horizon)
            
            # Reshape back to (B, D, horizon)
            forecast = forecast.reshape(B, D, self.horizon)
        else:
            # Already flattened, apply directly
            forecast = self.hyp_head(x)
        
        return forecast
