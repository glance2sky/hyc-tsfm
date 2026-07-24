"""Output-Side Conditioning (OSC) architecture.

Instead of applying adapters to the input (which conflicts with RevIN),
OSC applies adapters to the backbone's internal embeddings.

Flow:
1. input (B, L, D) -> backbone encoder -> embeddings (B*D, n_patches, d_model)
2. adapter transforms embeddings: (B*D, n_patches, d_model) -> (B*D, n_patches, d_model)
3. adapted embeddings -> head -> forecast (B, D, H)

Advantages:
- Adapter works in backbone's native feature space (no RevIN conflict)
- High-dimensional space (d_model=512) where hyperbolic geometry might help
- Can model patch-level temporal structure
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from src.moment_adapter import load_moment_small


class EmbeddingAdapter(nn.Module):
    """Adapter that operates on backbone embeddings."""
    
    def __init__(self, d_model: int, adapter_type: str = 'linear_ae', **kwargs):
        super().__init__()
        self.d_model = d_model
        
        if adapter_type == 'linear_ae':
            self.transform = nn.Linear(d_model, d_model, bias=False)
            self.adapter_type = 'linear'
        elif adapter_type == 'mlp':
            hidden = d_model * 2
            self.transform = nn.Sequential(
                nn.Linear(d_model, hidden),
                nn.GELU(),
                nn.Linear(hidden, d_model),
            )
            self.adapter_type = 'mlp'
        elif adapter_type == 'hyc':
            self.transform = HyCEmbeddingAdapter(d_model, **kwargs)
            self.adapter_type = 'hyc'
        else:
            raise ValueError(f'Unknown adapter type: {adapter_type}')
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B*D, n_patches, d_model) -> (B*D, n_patches, d_model)"""
        if self.adapter_type in ['linear', 'mlp']:
            return x + self.transform(x)
        elif self.adapter_type == 'hyc':
            return self.transform(x)


class HyCEmbeddingAdapter(nn.Module):
    """Hyperbolic adapter for high-dimensional embeddings."""
    
    def __init__(self, d_model: int, init_curvature: float = 1.0, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        
        reduced_dim = d_model // 4
        self.encode = nn.Sequential(
            nn.Linear(d_model, reduced_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        
        self.to_hyperboloid = nn.Linear(reduced_dim, reduced_dim + 1)
        
        self.decode = nn.Sequential(
            nn.Linear(reduced_dim + 1, reduced_dim),
            nn.Tanh(),
            nn.Linear(reduced_dim, d_model),
        )
        
        self.log_curvature = nn.Parameter(torch.tensor(0.0))
        self.hyperbolic_weight = 0.1
        self._last_hyp_loss = torch.tensor(0.0)
    
    def _get_curvature(self):
        return torch.exp(self.log_curvature) + 0.1
    
    def _lorentz_inner(self, x, y):
        time = x[..., 0:1] * y[..., 0:1]
        space = (x[..., 1:] * y[..., 1:]).sum(dim=-1, keepdim=True)
        return -time + space
    
    def _clamp_to_hyperboloid(self, x, c):
        x0 = x[..., 0:1]
        x_space = x[..., 1:]
        space_norm_sq = (x_space ** 2).sum(dim=-1, keepdim=True)
        x0_target = torch.sqrt(1.0 / c + space_norm_sq)
        x0_new = x0_target * torch.tanh(x0 / x0_target)
        return torch.cat([x0_new, x_space], dim=-1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.encode(x)
        c = self._get_curvature()
        h_raw = self.to_hyperboloid(h)
        h_hyp = self._clamp_to_hyperboloid(h_raw, c)
        self_inner = self._lorentz_inner(h_hyp, h_hyp)
        target = -1.0 / c
        self._last_hyp_loss = F.mse_loss(self_inner, target.expand_as(self_inner))
        out = self.decode(h_hyp)
        return residual + out
    
    def hyperbolic_loss(self):
        return self.hyperbolic_weight * self._last_hyp_loss


class OSCModel(nn.Module):
    """Output-Side Conditioning model."""
    
    def __init__(
        self,
        n_features: int,
        context_length: int,
        horizon: int,
        adapter_type: str = 'none',
        **adapter_kwargs,
    ):
        super().__init__()
        self.n_features = n_features
        self.context_length = context_length
        self.horizon = horizon
        self.adapter_type = adapter_type
        
        self.backbone = load_moment_small(seq_len=context_length, forecast_horizon=horizon)
        
        self.d_model = 512
        self.n_patches = context_length // 8
        
        if adapter_type != 'none':
            self.emb_adapter = EmbeddingAdapter(
                self.d_model, 
                adapter_type=adapter_type,
                **adapter_kwargs
            )
        else:
            self.emb_adapter = None
        
        for name, param in self.backbone.named_parameters():
            if 'head' not in name:
                param.requires_grad = False
    
    def _get_embeddings(self, x_enc: torch.Tensor):
        """Extract embeddings from backbone (before head).
        
        x_enc: (B, D, L)
        Returns: (embeddings, input_mask)
        """
        batch_size, n_channels, seq_len = x_enc.shape
        
        input_mask = torch.ones(batch_size, seq_len, device=x_enc.device, dtype=x_enc.dtype)
        
        x_enc_norm = self.backbone.normalizer(x=x_enc, mask=input_mask, mode="norm")
        x_enc_norm = torch.nan_to_num(x_enc_norm, nan=0, posinf=0, neginf=0)
        
        x_patches = self.backbone.tokenizer(x=x_enc_norm)
        
        x_emb = self.backbone.patch_embedding(x_patches, mask=torch.ones_like(input_mask))
        
        n_patches = x_emb.shape[2]
        enc_in = x_emb.reshape((batch_size * n_channels, n_patches, self.d_model))
        
        from momentfm.utils.masking import Masking
        patch_view_mask = Masking.convert_seq_to_patch_view(input_mask, self.backbone.patch_len)
        attention_mask = patch_view_mask.repeat_interleave(n_channels, dim=0)
        
        outputs = self.backbone.encoder(inputs_embeds=enc_in, attention_mask=attention_mask)
        embeddings = outputs.last_hidden_state
        
        return embeddings, input_mask
    
    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """context: (B, L, D) -> (B, H, D)"""
        x_ch = context.permute(0, 2, 1)
        
        batch_size = context.shape[0]
        
        embeddings, input_mask = self._get_embeddings(x_ch)
        
        if self.emb_adapter is not None:
            embeddings = self.emb_adapter(embeddings)
        
        n_patches = embeddings.shape[1]
        enc_out = embeddings.reshape((-1, self.n_features, n_patches, self.d_model))
        
        dec_out = self.backbone.head(enc_out)
        
        dec_out = self.backbone.normalizer(x=dec_out, mode="denorm")
        
        return dec_out.permute(0, 2, 1)
    
    def hyperbolic_loss(self):
        if self.adapter_type == 'hyc' and hasattr(self.emb_adapter.transform, 'hyperbolic_loss'):
            return self.emb_adapter.transform.hyperbolic_loss()
        return torch.tensor(0.0, device=next(self.parameters()).device)
    
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
    
    def count_trainable(self):
        return sum(p.numel() for p in self.trainable_parameters())
