"""AdaPTS-style model: frozen Moment-small + adapter + two-phase training."""
import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

from momentfm import MOMENTPipeline

from src.adapters import (
    BaseAdapter,
    NoAdapter,
    PCAAdapter,
    build_adapter,
)


def load_moment_small(seq_len: int, forecast_horizon: int) -> nn.Module:
    """Load frozen Moment-small with initialized forecasting head."""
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


def replace_forecast_head(backbone: nn.Module, n_components: int, forecast_horizon: int) -> None:
    """Replace the forecasting head to match the adapter's n_components."""
    from momentfm.models.heads import ForecastingHead
    # Head input: (batch, n_components * n_patches) -> (batch, n_components, forecast_horizon)
    # MOMENT patches: seq_len / 8 (patch size = 8 by default)
    # But we don't know n_patches here. The ForecastingHead flattens (n_components, n_patches).
    # Looking at original head: in_features=32768 for 1 channel at seq=512 -> 512/8=64 patches -> 64*512=32768
    # So for n_components channels at seq_len S: in_features = n_components * (S // 8)
    # We'll just recreate the head linear with proper dimensions.

    # Easier: monkey-patch the head's linear layer
    old_linear = backbone.head.linear
    in_features = old_linear.in_features
    # in_features = n_components * n_patches where n_patches = seq_len // patch_size
    # We need in_features = n_components * n_patches
    n_patches = in_features // (backbone.head.linear.out_features if False else 1)
    # Just compute: for original head with n_features channels, in_features = n_features * n_patches
    # We can infer n_patches from original head
    # Actually the head stores flatten(-2,-1), so input is (B, n_components, n_patches)
    # and flatten -> (B, n_components * n_patches), then linear -> (B, forecast_horizon)
    # But forecast_horizon != n_components in general. So head is: (B, n_components*n_patches) -> (B, H)
    # The head doesn't know about n_components vs n_features; it just maps (B, ?) -> (B, H).
    # So we can keep the same head as long as n_components * n_patches matches original in_features.
    # When D != D', we need to replace.

    # For simplicity: always replace the head when n_components changes
    new_head = ForecastingHead(
        flatten_dim=n_components * (in_features // max(1, old_linear.in_features // old_linear.in_features)),  # placeholder
        target_dim=forecast_horizon,
        dropout=0.1,
    )
    backbone.head = new_head


class MomentAdapterModel(nn.Module):
    """Frozen Moment-small backbone with AdaPTS-style adapter."""

    def __init__(
        self,
        n_features: int,
        context_length: int,
        horizon: int,
        adapter_name: str = "no_adapter",
        n_components: Optional[int] = None,
        **adapter_kwargs,
    ):
        super().__init__()
        self.n_features = n_features
        self.context_length = context_length
        self.horizon = horizon
        self.adapter_name = adapter_name
        self.n_components = n_components if n_components else n_features

        # Backbone (frozen except head in phase 1)
        self.backbone = load_moment_small(
            seq_len=context_length,
            forecast_horizon=horizon,
        )

        # If adapter reduces dimensions, rebuild the head to match
        if self.n_components != n_features:
            # Compute expected in_features for new head
            # Original: in_features = n_features * n_patches
            # New:      in_features = n_components * n_patches
            old_in = self.backbone.head.linear.in_features
            n_patches = old_in // n_features
            new_in = self.n_components * n_patches
            old_out = self.backbone.head.linear.out_features  # = horizon
            self.backbone.head.linear = nn.Linear(new_in, old_out, bias=True)
            # Mark head trainable
            for p in self.backbone.head.parameters():
                p.requires_grad = True

        # Adapter
        self.adapter = build_adapter(adapter_name, n_features, n_components, **adapter_kwargs)

    def _run_backbone(self, x: torch.Tensor) -> torch.Tensor:
        """Run backbone on (B, D', L). Returns (B, D', H).

        Gradients flow through x (from adapter encoder) but not through
        backbone parameters.
        """
        out = self.backbone(x_enc=x)
        return out.forecast

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """context: (B, L, D) -> (B, H, D)."""
        if isinstance(self.adapter, NoAdapter):
            x_ch = context.permute(0, 2, 1)  # (B, D, L)
            out = self.backbone(x_enc=x_ch)
            return out.forecast.permute(0, 2, 1)  # (B, H, D)

        # With adapter: encode -> backbone -> decode
        encoded = self.adapter.encode(context)            # (B, L, D')
        encoded_ch = encoded.permute(0, 2, 1)             # (B, D', L)
        forecast_ch = self._run_backbone(encoded_ch)      # (B, D', H)
        forecast = forecast_ch.permute(0, 2, 1)           # (B, H, D')
        return self.adapter.decode(forecast)              # (B, H, D)

    def set_phase(self, phase: int) -> None:
        """1=linear probing, 1.5=head retrain on encoded, 2=adapter."""
        if phase == 1:
            for n, p in self.backbone.named_parameters():
                p.requires_grad = "head" in n
            for p in self.adapter.parameters():
                p.requires_grad = False
        elif phase == 1.5:
            # Retrain head on adapter-encoded features; adapter frozen
            for n, p in self.backbone.named_parameters():
                p.requires_grad = "head" in n
            for p in self.adapter.parameters():
                p.requires_grad = False
        elif phase == 2:
            for p in self.backbone.parameters():
                p.requires_grad = False
            for p in self.adapter.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unknown phase: {phase}")

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def count_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def count_total(self) -> int:
        return sum(p.numel() for p in self.parameters())
