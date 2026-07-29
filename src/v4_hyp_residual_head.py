"""V4: Deep Hyperbolic Residual Head with Tangent Space Prediction.

Key innovations:
1. Mobius residual connections in hyperbolic space
   - Enables deeper hyperbolic networks without gradient vanishing
   - x_out = mobius_add(x_skip, layer(x_skip))
2. Tangent space features via logmap at origin
   - More principled than arctanh for Euclidean projection
   - Preserves directional information from hyperbolic geometry
3. Multi-layer hyperbolic transform with residual
   - Captures richer hierarchical patterns in embeddings
4. Optional: per-horizon curvature for prediction projection
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from src.hyperbolic_head import (
    project, mobius_add, logmap, HyperbolicLinear
)


class TangentSpaceProjection(nn.Module):
    """Map hyperbolic points to tangent space at origin, then to predictions."""
    def __init__(self, in_features, out_features, curvature=1.0):
        super().__init__()
        self.curvature = curvature
        self.linear = nn.Linear(in_features, out_features)
    
    def forward(self, x_hyp):
        """
        Args:
            x_hyp: Points in Poincare ball (..., d)
        Returns:
            Euclidean features (..., out_features)
        """
        origin = torch.zeros_like(x_hyp)
        tangent = logmap(origin, x_hyp, self.curvature)
        return self.linear(tangent)


class HyperbolicResidualBlock(nn.Module):
    """Hyperbolic residual block with Mobius addition skip connection.
    
    x_out = mobius_add(x, layer(x))
    This is the hyperbolic equivalent of x + f(x) in Euclidean space.
    """
    def __init__(self, in_features, out_features, curvature=1.0):
        super().__init__()
        self.hyp_linear = HyperbolicLinear(in_features, out_features)
        self.curvature = curvature
        # Dimension matching for residual if needed
        if in_features != out_features:
            self.skip_proj = HyperbolicLinear(in_features, out_features)
        else:
            self.skip_proj = None
    
    def forward(self, x):
        # Hyperbolic linear transform
        x_transformed = self.hyp_linear(x)
        x_transformed = project(x_transformed, self.curvature)
        
        # Skip connection
        if self.skip_proj is not None:
            x_skip = self.skip_proj(x)
            x_skip = project(x_skip, self.curvature)
        else:
            x_skip = x
        
        # Mobius residual addition
        x_out = mobius_add(x_skip, x_transformed, self.curvature)
        return project(x_out, self.curvature)


class V4ResidualHead(nn.Module):
    """V4: Deep hyperbolic residual with tangent space prediction.
    
    Architecture:
    1. Project embeddings to Poincare ball
    2. Multi-layer hyperbolic residual blocks (per-patch)
    3. Map to tangent space at origin (logmap)
    4. Per-horizon linear projection from tangent features
    5. No aggregation (preserve all patch info)
    """
    def __init__(self, d_model, n_patches, horizon, reduced_dim=128,
                 n_layers=3, curvature=1.0, fixed_curvature=True):
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon
        self.reduced_dim = reduced_dim
        
        # Curvature
        if fixed_curvature:
            self.register_buffer('curvature', torch.tensor(curvature))
        else:
            self.curvature = nn.Parameter(torch.tensor(curvature))
        
        # Initial projection to reduced dimension
        self.init_proj = HyperbolicLinear(d_model, reduced_dim)
        
        # Hyperbolic residual blocks
        self.res_blocks = nn.ModuleList([
            HyperbolicResidualBlock(reduced_dim, reduced_dim, curvature)
            for _ in range(n_layers)
        ])
        
        # Per-horizon tangent space projection
        # Each horizon gets its own linear from flattened tangent features
        self.horizon_linears = nn.ModuleList([
            nn.Linear(n_patches * reduced_dim, 1) for _ in range(horizon)
        ])
    
    def forward(self, embeddings):
        """
        Args:
            embeddings: (B*D, n_patches, d_model)
        Returns:
            forecast: (B*D, horizon)
        """
        B_D = embeddings.shape[0]
        c = self.curvature
        
        # 1. Project to Poincare ball
        x_ball = torch.tanh(embeddings) * 0.99
        
        # 2. Initial hyperbolic projection (per-patch)
        x_hyp = self.init_proj(x_ball)
        x_hyp = project(x_hyp, c)
        
        # 3. Hyperbolic residual blocks
        for block in self.res_blocks:
            x_hyp = block(x_hyp)
        
        # 4. Map to tangent space at origin
        origin = torch.zeros_like(x_hyp)
        x_tangent = logmap(origin, x_hyp, c)  # (B_D, n_patches, reduced_dim)
        
        # 5. Per-horizon prediction
        x_flat = x_tangent.reshape(B_D, -1)  # (B_D, n_patches * reduced_dim)
        
        forecasts = []
        for h in range(self.horizon):
            pred_h = self.horizon_linears[h](x_flat)  # (B_D, 1)
            forecasts.append(pred_h)
        
        return torch.cat(forecasts, dim=1)  # (B_D, horizon)


class V4SharedHead(nn.Module):
    """V4 variant: Shared horizon projection (like V2-B) instead of per-horizon.
    
    Uses a single linear layer for all horizons, which is more parameter-efficient.
    """
    def __init__(self, d_model, n_patches, horizon, reduced_dim=128,
                 n_layers=3, curvature=1.0, fixed_curvature=True):
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon
        self.reduced_dim = reduced_dim
        
        if fixed_curvature:
            self.register_buffer('curvature', torch.tensor(curvature))
        else:
            self.curvature = nn.Parameter(torch.tensor(curvature))
        
        # Initial projection
        self.init_proj = HyperbolicLinear(d_model, reduced_dim)
        
        # Residual blocks
        self.res_blocks = nn.ModuleList([
            HyperbolicResidualBlock(reduced_dim, reduced_dim, curvature)
            for _ in range(n_layers)
        ])
        
        # Shared forecast linear (like V2-B)
        self.forecast_linear = nn.Linear(n_patches * reduced_dim, horizon)
    
    def forward(self, embeddings):
        B_D = embeddings.shape[0]
        c = self.curvature
        
        x_ball = torch.tanh(embeddings) * 0.99
        x_hyp = self.init_proj(x_ball)
        x_hyp = project(x_hyp, c)
        
        for block in self.res_blocks:
            x_hyp = block(x_hyp)
        
        # Map to tangent space
        origin = torch.zeros_like(x_hyp)
        x_tangent = logmap(origin, x_hyp, c)
        
        # Flatten and project
        x_flat = x_tangent.reshape(B_D, -1)
        forecast = self.forecast_linear(x_flat)
        
        return forecast


class V4HybridHead(nn.Module):
    """V4 hybrid: Combine tangent space features with arctanh features.
    
    Uses both logmap and arctanh for complementary information.
    """
    def __init__(self, d_model, n_patches, horizon, reduced_dim=128,
                 n_layers=2, curvature=1.0, fixed_curvature=True):
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon
        self.reduced_dim = reduced_dim
        
        if fixed_curvature:
            self.register_buffer('curvature', torch.tensor(curvature))
        else:
            self.curvature = nn.Parameter(torch.tensor(curvature))
        
        # Initial projection
        self.init_proj = HyperbolicLinear(d_model, reduced_dim)
        
        # Residual blocks
        self.res_blocks = nn.ModuleList([
            HyperbolicResidualBlock(reduced_dim, reduced_dim, curvature)
            for _ in range(n_layers)
        ])
        
        # Dual features: tangent + arctanh = 2 * reduced_dim per patch
        dual_dim = n_patches * reduced_dim * 2
        self.forecast_linear = nn.Linear(dual_dim, horizon)
    
    def forward(self, embeddings):
        B_D = embeddings.shape[0]
        c = self.curvature
        
        x_ball = torch.tanh(embeddings) * 0.99
        x_hyp = self.init_proj(x_ball)
        x_hyp = project(x_hyp, c)
        
        for block in self.res_blocks:
            x_hyp = block(x_hyp)
        
        # Tangent space features
        origin = torch.zeros_like(x_hyp)
        x_tangent = logmap(origin, x_hyp, c)
        
        # Arctanh features (Euclidean projection)
        x_arctanh = torch.arctanh(torch.clamp(x_hyp, -0.99, 0.99))
        
        # Combine
        x_dual = torch.cat([x_tangent, x_arctanh], dim=-1)  # (B_D, n_patches, 2*reduced_dim)
        x_flat = x_dual.reshape(B_D, -1)
        forecast = self.forecast_linear(x_flat)
        
        return forecast


class V4Model(nn.Module):
    """Wrapper: Frozen Moment-small + V4 Hyperbolic Residual Head."""
    
    def __init__(
        self,
        n_features: int,
        context_length: int,
        horizon: int,
        d_model: int = 512,
        reduced_dim: int = 128,
        n_layers: int = 3,
        head_variant: str = 'per_horizon',
        curvature: float = 1.0,
        fixed_curvature: bool = True,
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
        
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Create V4 head
        if head_variant == 'per_horizon':
            self.head = V4ResidualHead(
                d_model, self.n_patches, horizon, reduced_dim,
                n_layers, curvature, fixed_curvature
            )
        elif head_variant == 'shared':
            self.head = V4SharedHead(
                d_model, self.n_patches, horizon, reduced_dim,
                n_layers, curvature, fixed_curvature
            )
        elif head_variant == 'hybrid':
            self.head = V4HybridHead(
                d_model, self.n_patches, horizon, reduced_dim,
                n_layers, curvature, fixed_curvature
            )
        else:
            raise ValueError(f"Unknown variant: {head_variant}")
        
        for param in self.head.parameters():
            param.requires_grad = True
        
        self._extract_embeddings = temp_model._extract_embeddings
    
    def forward(self, context: torch.Tensor) -> torch.Tensor:
        x_ch = context.permute(0, 2, 1)
        embeddings = self._extract_embeddings(x_ch)
        
        B, D, n_patches, d_model = embeddings.shape
        embeddings_flat = embeddings.reshape(B * D, n_patches, d_model)
        
        forecast_flat = self.head(embeddings_flat)
        forecast_ch = forecast_flat.reshape(B, D, self.horizon)
        forecast_ch = self.backbone.normalizer(x=forecast_ch, mode='denorm')
        
        return forecast_ch.permute(0, 2, 1)
    
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
    
    def count_trainable(self):
        return sum(p.numel() for p in self.trainable_parameters())


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for variant in ['per_horizon', 'shared', 'hybrid']:
        model = V4Model(
            n_features=7, context_length=96, horizon=96,
            d_model=512, reduced_dim=64, n_layers=2,
            head_variant=variant,
        ).to(device)
        
        x = torch.randn(2, 96, 7).to(device)
        with torch.no_grad():
            out = model(x)
        
        print(f"{variant}: output={out.shape}, params={model.count_trainable():,}")
