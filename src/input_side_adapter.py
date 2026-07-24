"""Input-side conditioning adapter v2.5: properly handle gradient flow."""
import warnings
from typing import Optional

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
from momentfm import MOMENTPipeline


def load_moment_small(seq_len: int, forecast_horizon: int) -> nn.Module:
    model = MOMENTPipeline.from_pretrained(
        "AutonLab/MOMENT-1-small",
        model_kwargs={
            "task_name": "forecasting",
            "seq_len": seq_len,
            "forecast_horizon": forecast_horizon,
        },
    )
    model.init()
    for p in model.parameters():
        p.requires_grad = False
    for p in model.head.parameters():
        p.requires_grad = True
    model.eval()
    return model


class InputSideAdapterV2(nn.Module):
    """Residual adapter on backbone embeddings with original head.

    Uses forward hooks to capture encoder hidden states (under no_grad),
    then applies adapter correction as a residual, and runs through
    the trainable original head.
    """

    def __init__(
        self,
        n_features: int,
        context_length: int,
        horizon: int,
        adapter_type: str = "hyc",
        adapter_dim: int = 128,
        top_k: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        residual_scale: float = 0.1,
    ):
        super().__init__()
        self.n_features = n_features
        self.context_length = context_length
        self.horizon = horizon
        self.adapter_type = adapter_type
        self.residual_scale = residual_scale

        self.backbone = load_moment_small(seq_len=context_length, forecast_horizon=horizon)
        d_model = 512

        if adapter_type == "hyc":
            from src.adapter import HyCLorentzAdapter
            self.adapter = HyCLorentzAdapter(
                backbone_dim=d_model, adapter_dim=adapter_dim,
                num_layers=num_layers, top_k=top_k, dropout=dropout,
            )
        elif adapter_type == "euclidean":
            from src.adapter import EuclideanAdapter
            self.adapter = EuclideanAdapter(
                backbone_dim=d_model, adapter_dim=adapter_dim,
                num_layers=num_layers, top_k=top_k, dropout=dropout,
            )
        else:
            self.adapter = None

        self._captured = {}
        self.backbone.encoder.register_forward_hook(self._hook)

    def _hook(self, module, inp, output):
        self._captured["hidden"] = output.last_hidden_state

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """context: (B, L, D) -> (B, H, D)"""
        x_ch = context.permute(0, 2, 1)  # (B, D, L)
        batch, d, seq = x_ch.shape

        # Get embeddings via hook (under no_grad for backbone)
        self._captured.clear()
        with torch.no_grad():
            _ = self.backbone(x_enc=x_ch)

        hidden = self._captured["hidden"]  # (B*D, n_patches, 512)
        n_patches = hidden.shape[1]

        if self.adapter is not None:
            # Reshape: (B, D, n_patches, 512)
            hidden = hidden.reshape(batch, d, n_patches, -1)
            # Pool over patches: (B, D, 512)
            pooled = hidden.mean(dim=2)
            # Adapter: (B, D, 512) -> (B, D, 512) [residual correction]
            correction = self.adapter(pooled)
            # Re-expand and add as scaled residual
            correction_expanded = correction.unsqueeze(2).expand_as(hidden)
            hidden = hidden + self.residual_scale * correction_expanded
            # Flatten back: (B*D, n_patches, 512)
            hidden = hidden.reshape(batch * d, n_patches, -1)

        # Run through original HEAD (trainable)
        forecast_flat = self.backbone.head(hidden)  # (B*D, H)
        forecast = forecast_flat.reshape(batch, d, self.horizon)  # (B, D, H)

        return forecast.permute(0, 2, 1)  # (B, H, D)

    def set_trainable(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
        if self.adapter is not None:
            for p in self.adapter.parameters():
                p.requires_grad = True
        for p in self.backbone.head.parameters():
            p.requires_grad = True

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def count_trainable(self):
        return sum(p.numel() for p in self.trainable_parameters())

    def count_total(self):
        return sum(p.numel() for p in self.parameters())
