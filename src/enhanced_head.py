"""Enhanced V2-B Head: No aggregation + tangent space feature blending.

Based on V2-B (proven stable), adds:
1. Tangent space features via logmap (complementary to arctanh)
2. Learnable per-dimension blend gate (initialized to favor arctanh)
3. Same parameter count as V2-B (just a small gate vector)

The key insight: arctanh gives Euclidean projection, but logmap gives
tangent space features that preserve directional/hierarchical info.
The gate learns which is better per dimension per horizon.
"""
import torch
import torch.nn as nn
import math
from src.hyperbolic_head import project, HyperbolicLinear, logmap


class EnhancedNoAggregationHead(nn.Module):
    """V2-B enhanced: adds learnable tangent space feature blending.

    Architecture:
    1. Project to Poincare ball (same as V2-B)
    2. Per-patch hyperbolic linear (same as V2-B)
    3. Dual Euclidean projection: arctanh + logmap
    4. Learnable blend gate per dimension
    5. Flatten + linear forecast (same as V2-B)
    """
    def __init__(self, d_model, n_patches, horizon, curvature=1.0, fixed_curvature=True):
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon

        if fixed_curvature:
            self.register_buffer('curvature', torch.tensor(curvature))
        else:
            self.curvature = nn.Parameter(torch.tensor(curvature))

        # Per-patch hyperbolic transformation (same as V2-B)
        reduced_dim = d_model // 4  # 128
        self.patch_transform = HyperbolicLinear(d_model, reduced_dim)

        # Learnable blend gate: per-dimension weight between arctanh and tangent
        # sigmoid(0) = 0.5 (equal blend), initialized slightly negative to favor arctanh
        self.blend_gate = nn.Parameter(torch.full((reduced_dim,), -1.0))

        # Final projection (same as V2-B)
        self.flatten_dim = n_patches * reduced_dim
        self.forecast_linear = nn.Linear(self.flatten_dim, horizon)

    def forward(self, embeddings):
        B_D = embeddings.shape[0]
        c = self.curvature

        # 1. Project to Poincare ball
        x = torch.tanh(embeddings) * 0.99

        # 2. Per-patch hyperbolic transformation
        x_hyp = self.patch_transform(x)
        x_hyp = project(x_hyp, c)

        # 3a. Arctanh projection (V2-B original)
        x_arctanh = torch.arctanh(torch.clamp(x_hyp, -0.99, 0.99))

        # 3b. Tangent space projection via logmap at origin
        origin = torch.zeros_like(x_hyp)
        x_tangent = logmap(origin, x_hyp, c)

        # 4. Learnable blend: alpha=0 -> pure arctanh, alpha=1 -> pure tangent
        alpha = torch.sigmoid(self.blend_gate)  # (reduced_dim,)
        x_blended = (1 - alpha) * x_arctanh + alpha * x_tangent

        # 5. Flatten and project to forecast
        x_flat = x_blended.reshape(B_D, -1)
        forecast = self.forecast_linear(x_flat)

        return forecast

    def get_blend_weights(self):
        """Return current blend weights for analysis."""
        return torch.sigmoid(self.blend_gate).detach().cpu().numpy()


class EnhancedHypHeadV2Model(nn.Module):
    """Wrapper: Frozen Moment-small + Enhanced V2-B Head."""

    def __init__(self, n_features, context_length, horizon, d_model=512):
        super().__init__()
        self.n_features = n_features
        self.context_length = context_length
        self.horizon = horizon
        self.d_model = d_model
        self.n_patches = context_length // 8

        from src.hyp_head_model import HypHeadModel
        temp = HypHeadModel(n_features, context_length, horizon, d_model)
        self.backbone = temp.backbone

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.head = EnhancedNoAggregationHead(
            d_model, self.n_patches, horizon,
            curvature=1.0, fixed_curvature=True
        )
        for p in self.head.parameters():
            p.requires_grad = True

        self._extract_embeddings = temp._extract_embeddings

    def forward(self, context):
        x_ch = context.permute(0, 2, 1)
        emb = self._extract_embeddings(x_ch)
        B, D, np_, dm = emb.shape
        emb_flat = emb.reshape(B * D, np_, dm)
        forecast_flat = self.head(emb_flat)
        forecast_ch = forecast_flat.reshape(B, D, self.horizon)
        forecast_ch = self.backbone.normalizer(x=forecast_ch, mode='denorm')
        return forecast_ch.permute(0, 2, 1)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def count_trainable(self):
        return sum(p.numel() for p in self.trainable_parameters())
