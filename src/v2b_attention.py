"""V2-B with lightweight patch attention.

Keeps V2-B's no-aggregation philosophy but adds a lightweight
self-attention layer to capture inter-patch relationships before
the final linear projection.
"""
import torch
import torch.nn as nn
import math
from src.hyperbolic_head import project, HyperbolicLinear


class V2BAttentionHead(nn.Module):
    """V2-B + Lightweight Patch Attention.
    
    Architecture:
    1. Project to Poincare ball (same as V2-B)
    2. Per-patch hyperbolic linear (same as V2-B)
    3. Lightweight self-attention over patches (NEW)
    4. Arctanh projection (same as V2-B)
    5. Flatten + linear forecast (same as V2-B)
    """
    def __init__(self, d_model, n_patches, horizon, curvature=1.0, 
                 fixed_curvature=True, n_heads=4, attn_dim=64):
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

        # Lightweight self-attention (NEW)
        self.attn = nn.MultiheadAttention(
            embed_dim=reduced_dim,
            num_heads=n_heads,
            batch_first=True,
            dropout=0.1
        )
        self.attn_norm = nn.LayerNorm(reduced_dim)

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

        # 3. Project to Euclidean for attention
        x_euc = torch.arctanh(torch.clamp(x_hyp, -0.99, 0.99))

        # 4. Lightweight self-attention with residual
        attn_out, _ = self.attn(x_euc, x_euc, x_euc)
        x_attn = self.attn_norm(x_euc + attn_out)

        # 5. Flatten and project to forecast
        x_flat = x_attn.reshape(B_D, -1)
        forecast = self.forecast_linear(x_flat)

        return forecast


class V2BAttentionModel(nn.Module):
    """Wrapper: Frozen Moment-small + V2-B Attention Head."""

    def __init__(self, n_features, context_length, horizon, d_model=512,
                 n_heads=4, attn_dim=64):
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

        self.head = V2BAttentionHead(
            d_model, self.n_patches, horizon,
            curvature=1.0, fixed_curvature=True,
            n_heads=n_heads, attn_dim=attn_dim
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
