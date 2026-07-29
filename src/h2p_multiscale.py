"""H2P: Hierarchical Hyperbolic Pooling for Time Series Forecasting.

Multi-scale temporal decomposition in Poincaré ball:
- Level 0: 12 patches (fine-grained local patterns)
- Level 1: 6 pairs (short-term trends)
- Level 2: 3 groups (medium-term patterns)
- Level 3: 1 global (long-range statistics)

All computation stays in hyperbolic space until final output.
Cross-scale skip connections via param-free Mobius addition.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from src.hyperbolic_head import (
    project, mobius_add, einstein_midpoint, HyperbolicLinear
)


class MultiScaleHyperbolicPool(nn.Module):
    """Multi-scale pooling in Poincare ball using Einstein midpoints."""
    
    def __init__(self, n_patches):
        super().__init__()
        self.n_patches = n_patches
        self.scale_sizes = self._compute_scales(n_patches)
        self.n_levels = len(self.scale_sizes)
    
    def _compute_scales(self, n):
        """Compute scale sizes, e.g. 12 -> [12, 6, 3, 1]."""
        scales = [n]
        current = n
        while current > 1:
            current = current // 2
            scales.append(max(current, 1))
            if current <= 1:
                break
        return scales
    
    def _pool_level(self, x, target_size, c):
        """Pool patches to target size using Einstein midpoint on groups."""
        n = x.shape[1]
        group_size = max(math.ceil(n / target_size), 1)
        pooled_list = []
        for i in range(target_size):
            start = i * group_size
            end = min(start + group_size, n)
            if start >= n:
                break
            group = x[:, start:end, :]
            midpoint = einstein_midpoint(group, c)
            pooled_list.append(midpoint.unsqueeze(1))
        return torch.cat(pooled_list, dim=1)
    
    def forward(self, x, c):
        """Build multi-scale pyramid.
        
        Args:
            x: (B*D, n_patches, d) on Poincare ball
            c: curvature
        
        Returns:
            levels: list of (B*D, scale_size, d) tensors
        """
        levels = [x]
        for i in range(1, self.n_levels):
            pooled = self._pool_level(levels[-1], self.scale_sizes[i], c)
            levels.append(pooled)
        return levels


def _expand_coarse(coarse, fine_size):
    """Expand coarse level to fine resolution by repeating."""
    coarse_size = coarse.shape[1]
    if coarse_size == 1:
        return coarse.expand(-1, fine_size, -1)
    repeat_factor = math.ceil(fine_size / coarse_size)
    expanded = coarse.repeat(1, repeat_factor, 1)
    return expanded[:, :fine_size, :]


def apply_cross_scale_skip(levels, c):
    """Param-free top-down skip connections via Mobius addition.
    
    Coarse-level info is expanded and Mobius-added to fine levels.
    This is the hyperbolic analog of FPN top-down pathway.
    """
    enhanced = [l.clone() for l in levels]
    for i in range(len(enhanced) - 2, -1, -1):
        coarse = enhanced[i + 1]
        expanded = _expand_coarse(coarse, enhanced[i].shape[1])
        # Scale down coarse info to avoid overwhelming fine level
        scaled = expanded * 0.3
        enhanced[i] = mobius_add(enhanced[i], project(scaled, c), c)
    return enhanced


class H2PHead(nn.Module):
    """Hierarchical Hyperbolic Pooling forecasting head.
    
    Pipeline:
    1. Project embeddings to Poincare ball
    2. Multi-scale Einstein pooling (bottom-up)
    3. Cross-scale Mobius skip connections (top-down)
    4. Per-level hyperbolic linear layers
    5. Logmap to Euclidean, concatenate all scales
    6. MLP forecast
    """
    
    def __init__(self, d_model, n_patches, horizon,
                 hidden_dim=64, curvature=1.0, fixed_curvature=True,
                 use_skip=True, pool_each_level=True):
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon
        self.use_skip = use_skip
        self.pool_each_level = pool_each_level
        
        if fixed_curvature:
            self.register_buffer('curvature', torch.tensor(curvature))
        else:
            self.curvature = nn.Parameter(torch.tensor(curvature))
        
        # Multi-scale pooling
        self.pool = MultiScaleHyperbolicPool(n_patches)
        self.n_levels = self.pool.n_levels
        self.scale_sizes = self.pool.scale_sizes
        
        # Per-level hyperbolic linear layers
        self.level_layers = nn.ModuleList([
            HyperbolicLinear(d_model, hidden_dim, curvature)
            for _ in range(self.n_levels)
        ])
        
        # Compute output dimension
        if pool_each_level:
            # Mean-pool each level to single vector, then concat
            concat_dim = self.n_levels * hidden_dim
        else:
            # Flatten all tokens across levels
            total_tokens = sum(self.scale_sizes)
            concat_dim = total_tokens * hidden_dim
        
        # Final Euclidean MLP
        mlp_hidden = min(256, max(128, concat_dim // 2))
        self.forecast_mlp = nn.Sequential(
            nn.Linear(concat_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, horizon)
        )
    
    def forward(self, embeddings):
        """
        Args:
            embeddings: (B*D, n_patches, d_model) Euclidean
        Returns:
            forecast: (B*D, horizon)
        """
        c = self.curvature
        
        # 1. Project to Poincare ball
        x = torch.tanh(embeddings) * 0.99
        
        # 2. Multi-scale pooling (bottom-up)
        levels = self.pool(x, c)
        
        # 3. Cross-scale skip connections (top-down)
        if self.use_skip:
            levels = apply_cross_scale_skip(levels, c)
        
        # 4. Per-level hyperbolic linear layers
        level_outputs = []
        for i, (level, layer) in enumerate(zip(levels, self.level_layers)):
            out = layer(level)
            out = project(out, c)
            level_outputs.append(out)
        
        # 5. Logmap to Euclidean
        euc_outputs = []
        for out in level_outputs:
            euc = torch.arctanh(torch.clamp(out, -0.99, 0.99))
            if self.pool_each_level:
                # Mean-pool each level to single vector
                euc = euc.mean(dim=1)  # (B*D, hidden_dim)
            else:
                # Flatten all tokens
                euc = euc.reshape(euc.shape[0], -1)
            euc_outputs.append(euc)
        
        # 6. Concatenate and forecast
        concat = torch.cat(euc_outputs, dim=-1)
        forecast = self.forecast_mlp(concat)
        
        return forecast


class H2PModel(nn.Module):
    """Full model: frozen Moment-small + H2P forecasting head."""
    
    def __init__(
        self,
        n_features: int,
        context_length: int,
        horizon: int,
        d_model: int = 512,
        hidden_dim: int = 64,
        curvature: float = 1.0,
        fixed_curvature: bool = True,
        use_skip: bool = True,
        pool_each_level: bool = True,
    ):
        super().__init__()
        self.n_features = n_features
        self.context_length = context_length
        self.horizon = horizon
        self.d_model = d_model
        self.n_patches = context_length // 8
        
        # Load frozen backbone
        from src.hyp_head_model import HypHeadModel
        temp = HypHeadModel(n_features, context_length, horizon, d_model)
        self.backbone = temp.backbone
        self._extract_embeddings = temp._extract_embeddings
        
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # H2P head
        self.head = H2PHead(
            d_model=d_model,
            n_patches=self.n_patches,
            horizon=horizon,
            hidden_dim=hidden_dim,
            curvature=curvature,
            fixed_curvature=fixed_curvature,
            use_skip=use_skip,
            pool_each_level=pool_each_level,
        )
    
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
