"""V5: V2-B enhanced with tangent space features.

Minimal extension of V2-B: adds logmap (tangent space) features
alongside arctanh features for richer geometric representation.

Architecture:
1. Project to Poincare ball (same as V2-B)
2. Per-patch hyperbolic linear (same as V2-B)
3. Dual features: tangent space (logmap) + Euclidean (arctanh)
4. Optional: learnable blend weight between tangent and arctanh
5. Flatten + linear forecast (like V2-B but wider input)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from src.hyperbolic_head import project, HyperbolicLinear, logmap


class V5TangentHead(nn.Module):
    """V5-A: V2-B + tangent features (no blending)."""
    
    def __init__(self, d_model, n_patches, horizon, curvature=1.0, fixed_curvature=True):
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon
        self.reduced_dim = d_model // 4  # Match V2-B
        
        if fixed_curvature:
            self.register_buffer('curvature', torch.tensor(curvature))
        else:
            self.curvature = nn.Parameter(torch.tensor(curvature))
        
        # Same as V2-B
        self.patch_transform = HyperbolicLinear(d_model, self.reduced_dim)
        
        # Dual features: tangent + arctanh = 2 * reduced_dim
        self.forecast_linear = nn.Linear(n_patches * self.reduced_dim * 2, horizon)
    
    def forward(self, embeddings):
        B_D = embeddings.shape[0]
        c = self.curvature
        
        # Same as V2-B
        x_ball = torch.tanh(embeddings) * 0.99
        x_hyp = self.patch_transform(x_ball)
        x_hyp = project(x_hyp, c)
        
        # Tangent space features (NEW)
        origin = torch.zeros_like(x_hyp)
        x_tangent = logmap(origin, x_hyp, c)
        
        # Arctanh features (same as V2-B)
        x_arctanh = torch.arctanh(torch.clamp(x_hyp, -0.99, 0.99))
        
        # Concatenate dual features
        x_dual = torch.cat([x_tangent, x_arctanh], dim=-1)  # (B_D, n_patches, 2*reduced_dim)
        
        # Flatten and forecast
        x_flat = x_dual.reshape(B_D, -1)
        forecast = self.forecast_linear(x_flat)
        
        return forecast


class V5BlendedHead(nn.Module):
    """V5-B: V2-B + learnable tangent blend.
    
    Uses a learnable gate to blend tangent and arctanh features.
    Initialized to favor arctanh (like V2-B), can learn to add tangent info.
    """
    
    def __init__(self, d_model, n_patches, horizon, curvature=1.0, fixed_curvature=True):
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon
        self.reduced_dim = d_model // 4
        
        if fixed_curvature:
            self.register_buffer('curvature', torch.tensor(curvature))
        else:
            self.curvature = nn.Parameter(torch.tensor(curvature))
        
        self.patch_transform = HyperbolicLinear(d_model, self.reduced_dim)
        
        # Learnable blend weight (per dimension)
        # Initialized to 0 -> sigmoid(0) = 0.5 -> equal blend initially
        self.blend_logit = nn.Parameter(torch.zeros(self.reduced_dim))
        
        # Forecast uses blended features (same width as V2-B)
        self.forecast_linear = nn.Linear(n_patches * self.reduced_dim, horizon)
    
    def forward(self, embeddings):
        B_D = embeddings.shape[0]
        c = self.curvature
        
        x_ball = torch.tanh(embeddings) * 0.99
        x_hyp = self.patch_transform(x_ball)
        x_hyp = project(x_hyp, c)
        
        # Tangent space features
        origin = torch.zeros_like(x_hyp)
        x_tangent = logmap(origin, x_hyp, c)
        
        # Arctanh features
        x_arctanh = torch.arctanh(torch.clamp(x_hyp, -0.99, 0.99))
        
        # Learnable blend
        alpha = torch.sigmoid(self.blend_logit)  # (reduced_dim,)
        x_blended = (1 - alpha) * x_arctanh + alpha * x_tangent  # (B_D, n_patches, reduced_dim)
        
        # Flatten and forecast
        x_flat = x_blended.reshape(B_D, -1)
        forecast = self.forecast_linear(x_flat)
        
        return forecast


class V5MultiScaleHead(nn.Module):
    """V5-C: Multi-scale tangent features at different curvatures.
    
    Projects to multiple curvature levels and extracts tangent features
    from each, capturing hierarchical patterns at different scales.
    """
    
    def __init__(self, d_model, n_patches, horizon, n_scales=3, curvature=1.0):
        super().__init__()
        self.d_model = d_model
        self.n_patches = n_patches
        self.horizon = horizon
        self.reduced_dim = d_model // 4
        self.n_scales = n_scales
        
        # Curvature scales
        self.register_buffer('curvatures', 
            torch.tensor([curvature * (0.5 ** i) for i in range(n_scales)]))
        
        # Shared patch transform
        self.patch_transform = HyperbolicLinear(d_model, self.reduced_dim)
        
        # Features per scale: tangent + arctanh = 2 * reduced_dim
        # Total: n_scales * 2 * reduced_dim per patch
        total_dim = n_patches * n_scales * self.reduced_dim * 2
        self.forecast_linear = nn.Linear(total_dim, horizon)
    
    def forward(self, embeddings):
        B_D = embeddings.shape[0]
        
        x_ball = torch.tanh(embeddings) * 0.99
        x_hyp = self.patch_transform(x_ball)
        
        scale_features = []
        for c in self.curvatures:
            x_proj = project(x_hyp, c)
            
            # Tangent features at this curvature
            origin = torch.zeros_like(x_proj)
            x_tan = logmap(origin, x_proj, c)
            
            # Arctanh features
            x_arc = torch.arctanh(torch.clamp(x_proj, -0.99, 0.99))
            
            # Dual features for this scale
            scale_feat = torch.cat([x_tan, x_arc], dim=-1)  # (B_D, n_patches, 2*reduced_dim)
            scale_features.append(scale_feat)
        
        # Concatenate across scales
        x_all = torch.cat(scale_features, dim=-1)  # (B_D, n_patches, n_scales * 2 * reduced_dim)
        x_flat = x_all.reshape(B_D, -1)
        forecast = self.forecast_linear(x_flat)
        
        return forecast


class V5Model(nn.Module):
    """Wrapper: Frozen Moment-small + V5 Tangent Head."""
    
    def __init__(self, n_features, context_length, horizon, d_model=512,
                 variant='tangent'):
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
        
        if variant == 'tangent':
            self.head = V5TangentHead(d_model, self.n_patches, horizon)
        elif variant == 'blended':
            self.head = V5BlendedHead(d_model, self.n_patches, horizon)
        elif variant == 'multiscale':
            self.head = V5MultiScaleHead(d_model, self.n_patches, horizon)
        else:
            raise ValueError(f"Unknown: {variant}")
        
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


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for variant in ['tangent', 'blended', 'multiscale']:
        m = V5Model(n_features=7, context_length=96, horizon=96,
                     d_model=512, variant=variant).to(device)
        x = torch.randn(2, 96, 7).to(device)
        with torch.no_grad():
            out = m(x)
        print(f"{variant}: output={out.shape}, params={m.count_trainable():,}")
