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
    # Freeze entire backbone (encoder, patch embedding, tokenizer, normalizer)
    for p in model.parameters():
        p.requires_grad = False
    # Unfreeze the head for Phase 1 (linear probing)
    for p in model.head.parameters():
        p.requires_grad = True
    model.eval()
    return model


class MomentAdapterModel(nn.Module):
    """Frozen Moment-small backbone with AdaPTS-style adapter.

    Flow (Phase 2 — adapter training):
        x: (B, L, D) raw multivariate window
        x_enc = adapter.encode(x)       -> (B, L, D')
        permute -> (B, D', L)
        forecast = MOMENT(x_enc)        -> (B, D', H)
        permute -> (B, H, D')
        y_hat = adapter.decode(forecast)-> (B, H, D)
        loss = MSE(y_hat, y_true)
    """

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

        # Backbone (frozen except head in phase 1)
        self.backbone = load_moment_small(
            seq_len=context_length,
            forecast_horizon=horizon,
        )

        # Adapter
        self.adapter = build_adapter(adapter_name, n_features, n_components, **adapter_kwargs)

    def _run_backbone(self, x: torch.Tensor) -> torch.Tensor:
        """Run frozen backbone on (B, D', L) input.

        Returns (B, D', H) forecast.
        Gradients flow through x (from adapter encoder) but NOT through
        backbone parameters (they have requires_grad=False).
        """
        # Backbone is in eval mode; no_grad would block adapter gradients.
        # We rely on p.requires_grad=False for backbone parameters instead.
        out = self.backbone(x_enc=x)
        return out.forecast

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """
        context: (B, L, D) — multivariate time series window
        returns: (B, H, D) — forecasts in original feature space
        """
        if isinstance(self.adapter, NoAdapter):
            # No adapter: (B, L, D) -> permute to (B, D, L)
            x_ch = context.permute(0, 2, 1)  # (B, D, L)
            # Run backbone: each feature as univariate
            # Need to unfreeze head for phase 1
            out = self.backbone(x_enc=x_ch)
            forecast = out.forecast  # (B, D, H)
            # Permute to (B, H, D)
            return forecast.permute(0, 2, 1)

        # With adapter
        # 1. Encode: (B, L, D) -> (B, L, D')
        encoded = self.adapter.encode(context)
        # 2. Permute to (B, D', L) for MOMENT
        encoded_ch = encoded.permute(0, 2, 1)
        # 3. Backbone forecast: (B, D', L) -> (B, D', H)
        forecast_ch = self._run_backbone(encoded_ch)
        # 4. Permute to (B, H, D')
        forecast = forecast_ch.permute(0, 2, 1)
        # 5. Decode: (B, H, D') -> (B, H, D)
        return self.adapter.decode(forecast)

    def set_phase(self, phase: int) -> None:
        """Set training phase (1=linear probing, 2=adapter training)."""
        if phase == 1:
            # Freeze backbone + train head only
            for n, p in self.backbone.named_parameters():
                p.requires_grad = "head" in n
            for p in self.adapter.parameters():
                p.requires_grad = False
        elif phase == 2:
            # Freeze backbone + head, train adapter only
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

