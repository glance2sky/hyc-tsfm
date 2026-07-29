"""Adaptive Curvature Hyperbolic Head V3.

Key innovations:
1. Per-horizon adaptive curvature: each prediction step learns its own curvature
   - Short-term: near-Euclidean (low curvature, less hierarchical structure needed)
   - Long-term: higher curvature (more hyperbolic, handles uncertainty hierarchically)
2. Hyperbolic patch attention: uses Poincare distances between patches as attention weights
   - Patches closer in hyperbolic space attend more to each other
   - Different horizons use different curvature for distance computation
3. Geodesic auxiliary loss: encourages meaningful hyperbolic representations
   - Measures geodesic distance between predicted and target hyperbolic points
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from src.hyperbolic_head import (
    project, mobius_add, mobius_matvec,
    einstein_midpoint, HyperbolicLinear
)


def poincare_distance(x, y, c=1.0, eps=1e-5):
    """Compute Poincare ball distance between two points.
    
    d(x,y) = arccosh(1 + 2c||x-y||^2 / ((1-c||x||^2)(1-c||y||^2)))
    
    Args:
        x, y: Points in Poincare ball (..., d)
        c: Curvature
        eps: Numerical stability
    
    Returns:
        Distance (..., 1)
    """
    sq_dist = torch.sum((x - y) ** 2, dim=-1, keepdim=True)
    x_norm_sq = torch.sum(x ** 2, dim=-1, keepdim=True)
    y_norm_sq = torch.sum(y ** 2, dim=-1, keepdim=True)
    
    denom = (1 - c * x_norm_sq).clamp(min=eps) * (1 - c * y_norm_sq).clamp(min=eps)
    arg = 1 + 2 * c * sq_dist / denom.clamp(min=eps)
    arg = arg.clamp(min=1.0 + eps)
    
    return torch.acosh(arg)


class GeodesicLoss(nn.Module):
    """Geodesic auxiliary loss for hyperbolic predictions.
    
    Computes the average geodesic distance between hyperbolic predictions
    and hyperbolic targets (projected from Euclidean).
    """
    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps
    
    def forward(self, hyp_pred, target_euc, curvature):
        """
        Args:
            hyp_pred: Hyperbolic predictions in Poincare ball (..., d)
            target_euc: Euclidean targets (..., d)
            curvature: Curvature parameter (scalar)
        
        Returns:
            Geodesic loss (scalar)
        """
        c = curvature
        target_hyp = torch.tanh(target_euc) * 0.99
        hyp_pred_proj = project(hyp_pred, c)
        dist = poincare_distance(hyp_pred_proj, target_hyp, c, self.eps)
        return dist.mean()


class AdaptiveCurvatureHead(nn.Module):
    """V3: Per-horizon adaptive curvature with hyperbolic attention.
    
    Architecture:
    1. Project embeddings to Poincare ball
    2. Shared hyperbolic linear per-patch (dimensionality reduction)
    3. Per-horizon branches:
       a. Learnable curvature c_h (structured initialization)
       b. Compute pairwise Poincare distances between patches
       c. Distance-based attention (closer patches attend more)
       d. Aggregate in tangent space
       e. Linear projection to scalar prediction
    4. Geodesic auxiliary loss for representation quality
    """
    def __init__(self, d_model, n_patches, horizon, reduced_dim=128,
                 c_min=0.05, c_max=2.0):
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon
        self.reduced_dim = reduced_dim
        self.c_min = c_min
        self.c_max = c_max
        
        # Shared hyperbolic linear: per-patch dimensionality reduction
        self.shared_hyp_linear = HyperbolicLinear(d_model, reduced_dim)
        
        # Second shared layer for richer features
        self.shared_hyp_linear2 = HyperbolicLinear(reduced_dim, reduced_dim)
        
        # Per-horizon curvature parameters (log-space for positivity)
        # Initialize with linear schedule in log space: short-term low, long-term high
        init_log_c = torch.linspace(math.log(c_min + 0.05), math.log(c_max), horizon)
        self.log_curvatures = nn.Parameter(init_log_c)
        
        # Per-horizon attention temperature (log-space)
        self.log_temperatures = nn.Parameter(torch.zeros(horizon))
        
        # Per-horizon output projection
        self.horizon_linears = nn.ModuleList([
            nn.Linear(n_patches * reduced_dim, 1) for _ in range(horizon)
        ])
        
        # Residual gate: blend hyperbolic attention output with original
        self.residual_gate = nn.Parameter(torch.tensor(-1.0))
    
    def get_curvatures(self):
        """Get per-horizon curvatures (always positive, bounded)."""
        return torch.exp(self.log_curvatures).clamp(min=self.c_min, max=self.c_max)
    
    def get_temperatures(self):
        """Get per-horizon attention temperatures."""
        return torch.exp(self.log_temperatures).clamp(min=0.01, max=10.0)
    
    def forward(self, embeddings, return_hyp=False):
        """
        Args:
            embeddings: (B*D, n_patches, d_model) from frozen backbone
            return_hyp: If True, also return hyperbolic representations for geodesic loss
        
        Returns:
            forecast: (B*D, horizon)
            hyp_reps: (B*D, horizon, reduced_dim) - if return_hyp
            curvatures: (H,) - if return_hyp
        """
        B_D = embeddings.shape[0]
        
        # 1. Project to Poincare ball
        x_ball = torch.tanh(embeddings) * 0.99
        
        # 2. Shared hyperbolic transformations (per-patch)
        x_hyp = self.shared_hyp_linear(x_ball)
        x_hyp = project(x_hyp, 1.0)
        
        x_hyp2 = self.shared_hyp_linear2(x_hyp)
        x_hyp2 = project(x_hyp2, 1.0)
        
        # Get per-horizon parameters
        curvatures = self.get_curvatures()
        temperatures = self.get_temperatures()
        
        # 3. Per-horizon processing
        forecasts = []
        hyp_reps = []
        gate = torch.sigmoid(self.residual_gate)
        
        for h in range(self.horizon):
            c_h = curvatures[h]
            tau_h = temperatures[h]
            
            # Pairwise Poincare distances between patches
            x_i = x_hyp2.unsqueeze(2)  # (B_D, n_patches, 1, d)
            x_j = x_hyp2.unsqueeze(1)  # (B_D, 1, n_patches, d)
            dist_matrix = poincare_distance(x_i, x_j, c_h).squeeze(-1)
            
            # Distance-based attention
            attn_weights = F.softmax(-dist_matrix / tau_h, dim=-1)
            
            # Aggregate patches
            x_agg = torch.bmm(attn_weights, x_hyp2)  # (B_D, n_patches, reduced_dim)
            
            # Residual blend
            x_combined = gate * x_agg + (1 - gate) * x_hyp2
            
            # Store for geodesic loss
            hyp_reps.append(x_combined.mean(dim=1))  # (B_D, reduced_dim)
            
            # Project to Euclidean and flatten
            x_euc = torch.arctanh(torch.clamp(x_combined, -0.99, 0.99))
            x_flat = x_euc.reshape(B_D, -1)  # (B_D, n_patches * reduced_dim)
            pred_h = self.horizon_linears[h](x_flat)  # (B_D, 1)
            forecasts.append(pred_h)
        
        forecast = torch.cat(forecasts, dim=1)
        
        if return_hyp:
            hyp_reps = torch.stack(hyp_reps, dim=1)  # (B_D, H, reduced_dim)
            return forecast, hyp_reps, curvatures
        
        return forecast
    
    def count_params(self):
        return sum(p.numel() for p in self.parameters())


class AdaptiveCurvatureModel(nn.Module):
    """Wrapper: Frozen Moment-small + Adaptive Curvature Hyperbolic Head."""
    
    def __init__(
        self,
        n_features: int,
        context_length: int,
        horizon: int,
        d_model: int = 512,
        reduced_dim: int = 128,
        c_min: float = 0.05,
        c_max: float = 2.0,
    ):
        super().__init__()
        self.n_features = n_features
        self.context_length = context_length
        self.horizon = horizon
        self.d_model = d_model
        self.n_patches = context_length // 8
        
        # Load frozen backbone
        from src.hyp_head_model import HypHeadModel
        temp_model = HypHeadModel(n_features, context_length, horizon, d_model)
        self.backbone = temp_model.backbone
        
        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Create adaptive curvature head
        self.head = AdaptiveCurvatureHead(
            d_model=d_model,
            n_patches=self.n_patches,
            horizon=horizon,
            reduced_dim=reduced_dim,
            c_min=c_min,
            c_max=c_max,
        )
        
        # Mark head as trainable
        for param in self.head.parameters():
            param.requires_grad = True
        
        self._extract_embeddings = temp_model._extract_embeddings
    
    def forward(self, context: torch.Tensor, return_hyp=False):
        """
        Args:
            context: (B, L, D)
            return_hyp: If True, return hyperbolic representations for loss
        
        Returns:
            forecast: (B, H, D)
            hyp_reps, curvatures (if return_hyp)
        """
        x_ch = context.permute(0, 2, 1)
        
        embeddings = self._extract_embeddings(x_ch)
        
        B, D, n_patches, d_model = embeddings.shape
        embeddings_flat = embeddings.reshape(B * D, n_patches, d_model)
        
        if return_hyp:
            forecast_flat, hyp_reps, curvatures = self.head(embeddings_flat, return_hyp=True)
        else:
            forecast_flat = self.head(embeddings_flat)
        
        forecast_ch = forecast_flat.reshape(B, D, self.horizon)
        forecast_ch = self.backbone.normalizer(x=forecast_ch, mode='denorm')
        forecast = forecast_ch.permute(0, 2, 1)
        
        if return_hyp:
            return forecast, hyp_reps, curvatures
        return forecast
    
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
    
    def count_trainable(self):
        return sum(p.numel() for p in self.trainable_parameters())


def adaptive_curvature_loss(forecast, target, hyp_reps, curvatures,
                             alpha_geodesic=0.1, alpha_smooth=0.01):
    """Combined loss: MSE + Geodesic + Curvature Smoothness.
    
    Args:
        forecast: (B, H, D)
        target: (B, H, D)
        hyp_reps: (B*D, H, reduced_dim)
        curvatures: (H,)
        alpha_geodesic: Weight for geodesic loss
        alpha_smooth: Weight for curvature smoothness
    
    Returns:
        total_loss, mse_loss, geo_loss, smooth_loss
    """
    # Primary MSE
    mse_loss = F.mse_loss(forecast, target)
    
    # Geodesic auxiliary loss
    geo_fn = GeodesicLoss()
    B_D, H, d = hyp_reps.shape
    target_flat = target.permute(0, 2, 1).reshape(B_D, H)
    target_rep = target_flat.unsqueeze(-1).expand(-1, -1, d)
    geo_loss = geo_fn(hyp_reps, target_rep, curvatures.mean())
    
    # Curvature smoothness
    if len(curvatures) > 1:
        smooth_loss = torch.mean((curvatures[1:] - curvatures[:-1]) ** 2)
    else:
        smooth_loss = torch.tensor(0.0, device=curvatures.device)
    
    total_loss = mse_loss + alpha_geodesic * geo_loss + alpha_smooth * smooth_loss
    return total_loss, mse_loss.item(), geo_loss.item(), smooth_loss.item()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = AdaptiveCurvatureModel(
        n_features=7, context_length=96, horizon=96,
        d_model=512, reduced_dim=64,
    ).to(device)
    
    print(f"Trainable params: {model.count_trainable():,}")
    
    x = torch.randn(2, 96, 7).to(device)
    with torch.no_grad():
        out, hyp_reps, curvatures = model(x, return_hyp=True)
    
    print(f"Output shape: {out.shape}")
    print(f"Hyp reps shape: {hyp_reps.shape}")
    print(f"Curvatures: min={curvatures.min():.4f}, max={curvatures.max():.4f}")
    print(f"First 5: {[f'{c:.4f}' for c in curvatures[:5].tolist()]}")
    print(f"Last 5: {[f'{c:.4f}' for c in curvatures[-5:].tolist()]}")
    
    # Test loss
    target = torch.randn_like(out)
    total, mse, geo, smooth = adaptive_curvature_loss(out, target, hyp_reps, curvatures)
    print(f"\nLoss test: total={total:.4f}, mse={mse:.4f}, geo={geo:.4f}, smooth={smooth:.4f}")
