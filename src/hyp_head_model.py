"""Hyperbolic Forecasting Head model.

Replaces Moment-small's standard linear head with a hyperbolic head
that exploits tree-like structure in embeddings.
"""
import torch
import torch.nn as nn
from momentfm import MOMENTPipeline
from momentfm.utils.masking import Masking

from src.hyperbolic_head import HyperbolicHeadWrapper


class HypHeadModel(nn.Module):
    """Frozen Moment-small with hyperbolic forecasting head.
    
    Architecture:
    - Backbone: frozen (normalizer -> tokenizer -> patch_embedding -> encoder)
    - Head: trainable hyperbolic head (Einstein midpoint aggregation + hyperbolic linear)
    """
    def __init__(
        self,
        n_features: int,
        context_length: int,
        horizon: int,
        d_model: int = 512,
        n_layers: int = 2,
        curvature: float = 1.0,
    ):
        super().__init__()
        self.n_features = n_features
        self.context_length = context_length
        self.horizon = horizon
        self.d_model = d_model
        self.n_patches = context_length // 8  # Moment uses patch_size=8
        
        # Load frozen backbone
        self.backbone = MOMENTPipeline.from_pretrained(
            'AutonLab/MOMENT-1-small',
            model_kwargs={
                'task_name': 'forecasting',
                'seq_len': context_length,
                'forecast_horizon': horizon,
            },
        )
        self.backbone.init()
        
        # Freeze all backbone parameters
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Replace head with hyperbolic head
        self.head = HyperbolicHeadWrapper(
            d_model=d_model,
            n_patches=self.n_patches,
            horizon=horizon,
            n_layers=n_layers,
            c=curvature,
        )
        
        # Mark head parameters as trainable
        for param in self.head.parameters():
            param.requires_grad = True
    
    def _extract_embeddings(self, x_enc: torch.Tensor):
        """Extract embeddings from backbone (before head).
        
        Args:
            x_enc: (B, D, L) - input time series
        
        Returns:
            embeddings: (B, D, n_patches, d_model)
            input_mask: (B, L)
        """
        batch_size, n_channels, seq_len = x_enc.shape
        
        # Create input mask (all ones = no missing values)
        input_mask = torch.ones(batch_size, seq_len, device=x_enc.device, dtype=x_enc.dtype)
        
        # Normalize
        x_enc_norm = self.backbone.normalizer(x=x_enc, mask=input_mask, mode='norm')
        x_enc_norm = torch.nan_to_num(x_enc_norm, nan=0, posinf=0, neginf=0)
        
        # Tokenize (patching)
        x_patches = self.backbone.tokenizer(x=x_enc_norm)
        
        # Embed patches
        x_emb = self.backbone.patch_embedding(x_patches, mask=torch.ones_like(input_mask))
        
        # Reshape for encoder
        n_patches = x_emb.shape[2]
        enc_in = x_emb.reshape((batch_size * n_channels, n_patches, self.d_model))
        
        # Create attention mask
        patch_view_mask = Masking.convert_seq_to_patch_view(input_mask, self.backbone.patch_len)
        attention_mask = patch_view_mask.repeat_interleave(n_channels, dim=0)
        
        # Encode
        outputs = self.backbone.encoder(inputs_embeds=enc_in, attention_mask=attention_mask)
        embeddings = outputs.last_hidden_state  # (B*D, n_patches, d_model)
        
        # Reshape to (B, D, n_patches, d_model)
        embeddings = embeddings.reshape(batch_size, n_channels, n_patches, self.d_model)
        
        return embeddings
    
    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            context: (B, L, D) - input time series
        
        Returns:
            forecast: (B, H, D) - predicted time series
        """
        # Reshape for backbone: (B, D, L)
        x_ch = context.permute(0, 2, 1)
        
        # Extract embeddings (frozen backbone)
        embeddings = self._extract_embeddings(x_ch)  # (B, D, n_patches, d_model)
        
        # Apply hyperbolic head (trainable)
        forecast_ch = self.head(embeddings)  # (B, D, H)
        
        # Denormalize
        forecast_ch = self.backbone.normalizer(x=forecast_ch, mode='denorm')
        
        # Output: (B, H, D)
        return forecast_ch.permute(0, 2, 1)
    
    def trainable_parameters(self):
        """Get trainable parameters (only head)."""
        return [p for p in self.parameters() if p.requires_grad]
    
    def count_trainable(self):
        """Count trainable parameters."""
        return sum(p.numel() for p in self.trainable_parameters())
    
    def count_total(self):
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def get_curvature(self):
        """Get current learned curvature."""
        return self.head.hyp_head._get_curvature().item()
    
    def get_patch_weights(self):
        """Get learned patch aggregation weights."""
        return self.head.hyp_head.patch_weights.detach().cpu().numpy()

