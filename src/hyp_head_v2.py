"""Hyperbolic Forecasting Head V2 - Improved architectures.

V2 Improvements:
1. Attention-based aggregation (more flexible than Einstein midpoint)
2. No-aggregation version (preserve all patch info)
3. Fixed curvature option (avoid learning issues)
4. Better capacity control
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from src.hyperbolic_head import (
    project, mobius_add, mobius_matvec, 
    einstein_midpoint, HyperbolicLinear
)


class AttentionAggregationHead(nn.Module):
    """V2-A: Attention-based patch aggregation in hyperbolic space.
    
    Architecture:
    1. Project embeddings to Poincaré ball
    2. Learn attention weights over patches
    3. Weighted aggregation (in hyperbolic space)
    4. Hyperbolic linear layers
    5. Project to Euclidean for final prediction
    """
    def __init__(self, d_model, n_patches, horizon, n_layers=2, curvature=1.0, fixed_curvature=True):
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon
        
        # Curvature (fixed or learnable)
        if fixed_curvature:
            self.register_buffer('curvature', torch.tensor(curvature))
        else:
            self.curvature = nn.Parameter(torch.tensor(curvature))
        
        # Attention mechanism for patch aggregation
        # Query: learnable, Keys/Values: from embeddings
        self.attention_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.01)
        self.attention_key = nn.Linear(d_model, d_model, bias=False)
        self.attention_value = nn.Linear(d_model, d_model, bias=False)
        self.attention_scale = math.sqrt(d_model)
        
        # Hyperbolic linear layers
        hidden_dim = d_model // 2
        self.hyp_layers = nn.ModuleList([
            HyperbolicLinear(d_model, hidden_dim),
            HyperbolicLinear(hidden_dim, horizon)
        ])
        
        # Final Euclidean projection
        self.euclidean_proj = nn.Linear(horizon, horizon)
    
    def aggregate_patches(self, embeddings, curvature):
        """Attention-based aggregation in hyperbolic space.
        
        Args:
            embeddings: (B*D, n_patches, d_model) - already in Poincaré ball
            curvature: scalar
        
        Returns:
            aggregated: (B*D, d_model) - aggregated representation
        """
        # Compute attention scores
        keys = self.attention_key(embeddings)  # (B*D, n_patches, d_model)
        attention_scores = torch.matmul(self.attention_query, keys.transpose(-2, -1))  # (B*D, 1, n_patches)
        attention_scores = attention_scores / self.attention_scale
        
        # Softmax over patches
        attention_weights = F.softmax(attention_scores, dim=-1)  # (B*D, 1, n_patches)
        
        # Apply attention to values
        values = self.attention_value(embeddings)  # (B*D, n_patches, d_model)
        aggregated = torch.matmul(attention_weights, values).squeeze(1)  # (B*D, d_model)
        
        return aggregated
    
    def forward(self, embeddings):
        """
        Args:
            embeddings: (B*D, n_patches, d_model)
        
        Returns:
            forecast: (B*D, horizon)
        """
        c = self.curvature
        
        # 1. Project to Poincaré ball
        x = torch.tanh(embeddings) * 0.99  # Project to ball
        
        # 2. Attention-based aggregation in hyperbolic space
        x_agg = self.aggregate_patches(x, c)  # (B*D, d_model)
        
        # 3. Apply hyperbolic linear layers
        for layer in self.hyp_layers:
            x_agg = layer(x_agg)
            x_agg = project(x_agg, c)  # Re-project after each operation
        
        # 4. Project back to Euclidean
        # Use arctanh (inverse of tanh) to map from ball to Euclidean
        x_euc = torch.arctanh(torch.clamp(x_agg, -0.99, 0.99))
        
        # 5. Final Euclidean projection
        forecast = self.euclidean_proj(x_euc)
        
        return forecast


class NoAggregationHead(nn.Module):
    """V2-B: No aggregation - preserve all patch information.
    
    Architecture:
    1. Project each patch to hyperbolic space
    2. Apply hyperbolic linear to each patch independently
    3. Flatten all patches
    4. Euclidean projection to forecast horizon
    
    This avoids information loss from aggregation.
    """
    def __init__(self, d_model, n_patches, horizon, curvature=1.0, fixed_curvature=True):
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon
        
        # Curvature (fixed or learnable)
        if fixed_curvature:
            self.register_buffer('curvature', torch.tensor(curvature))
        else:
            self.curvature = nn.Parameter(torch.tensor(curvature))
        
        # Per-patch hyperbolic transformation
        reduced_dim = d_model // 4
        self.patch_transform = HyperbolicLinear(d_model, reduced_dim)
        
        # Final projection (flatten all patches)
        self.flatten_dim = n_patches * reduced_dim
        self.forecast_linear = nn.Linear(self.flatten_dim, horizon)
    
    def forward(self, embeddings):
        """
        Args:
            embeddings: (B*D, n_patches, d_model)
        
        Returns:
            forecast: (B*D, horizon)
        """
        B_D = embeddings.shape[0]
        c = self.curvature
        
        # 1. Project to Poincaré ball
        x = torch.tanh(embeddings) * 0.99
        
        # 2. Apply hyperbolic transformation to each patch
        x_hyp = self.patch_transform(x)  # (B*D, n_patches, reduced_dim)
        x_hyp = project(x_hyp, c)
        
        # 3. Project back to Euclidean
        x_euc = torch.arctanh(torch.clamp(x_hyp, -0.99, 0.99))
        
        # 4. Flatten and project to forecast
        x_flat = x_euc.reshape(B_D, -1)  # (B*D, n_patches * reduced_dim)
        forecast = self.forecast_linear(x_flat)  # (B*D, horizon)
        
        return forecast


class HypHeadV2Model(nn.Module):
    """Wrapper model with V2 hyperbolic head variants."""
    
    def __init__(
        self,
        n_features: int,
        context_length: int,
        horizon: int,
        head_version: str = 'attention',
        d_model: int = 512,
        n_layers: int = 2,
        curvature: float = 1.0,
        fixed_curvature: bool = True,
    ):
        super().__init__()
        self.n_features = n_features
        self.context_length = context_length
        self.horizon = horizon
        self.d_model = d_model
        self.n_patches = context_length // 8
        self.head_version = head_version
        
        # Load frozen backbone (reuse from V1)
        from src.hyp_head_model import HypHeadModel
        temp_model = HypHeadModel(n_features, context_length, horizon, d_model, n_layers, curvature)
        self.backbone = temp_model.backbone
        
        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Create V2 head
        if head_version == 'attention':
            self.head = AttentionAggregationHead(
                d_model, self.n_patches, horizon, n_layers,
                curvature=curvature, fixed_curvature=fixed_curvature
            )
        elif head_version == 'no_aggregation':
            self.head = NoAggregationHead(
                d_model, self.n_patches, horizon,
                curvature=curvature, fixed_curvature=fixed_curvature
            )
        else:
            raise ValueError(f"Unknown head_version: {head_version}")
        
        # Mark head as trainable
        for param in self.head.parameters():
            param.requires_grad = True
        
        # Copy embedding extraction method from V1
        self._extract_embeddings = temp_model._extract_embeddings
    
    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            context: (B, L, D)
        
        Returns:
            forecast: (B, H, D)
        """
        # Reshape for backbone
        x_ch = context.permute(0, 2, 1)  # (B, D, L)
        
        # Extract embeddings
        embeddings = self._extract_embeddings(x_ch)  # (B, D, n_patches, d_model)
        
        # Reshape for head: (B*D, n_patches, d_model)
        B, D, n_patches, d_model = embeddings.shape
        embeddings_flat = embeddings.reshape(B * D, n_patches, d_model)
        
        # Apply V2 head
        forecast_flat = self.head(embeddings_flat)  # (B*D, H)
        
        # Reshape back: (B, D, H)
        forecast_ch = forecast_flat.reshape(B, D, self.horizon)
        
        # Denormalize
        forecast_ch = self.backbone.normalizer(x=forecast_ch, mode='denorm')
        
        # Output: (B, H, D)
        return forecast_ch.permute(0, 2, 1)
    
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
    
    def count_trainable(self):
        return sum(p.numel() for p in self.trainable_parameters())


if __name__ == "__main__":
    # Quick test
    import sys
    sys.path.insert(0, '.')
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test attention version
    print("Testing Attention Aggregation Head...")
    model_att = HypHeadV2Model(
        n_features=7,
        context_length=96,
        horizon=96,
        head_version='attention',
        fixed_curvature=True
    ).to(device)
    
    x = torch.randn(2, 96, 7).to(device)
    with torch.no_grad():
        out = model_att(x)
    print(f"Output shape: {out.shape}")
    print(f"Trainable params: {model_att.count_trainable():,}")
    
    # Test no-aggregation version
    print("\nTesting No Aggregation Head...")
    model_noagg = HypHeadV2Model(
        n_features=7,
        context_length=96,
        horizon=96,
        head_version='no_aggregation',
        fixed_curvature=True
    ).to(device)
    
    with torch.no_grad():
        out = model_noagg(x)
    print(f"Output shape: {out.shape}")
    print(f"Trainable params: {model_noagg.count_trainable():,}")
    
    print("\nV2 implementations ready!")
