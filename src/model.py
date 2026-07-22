"""Frozen backbone wrapper with optional adapter injection.

Handles loading and freezing the backbone model, then applies the chosen
adapter (HyC Lorentz or Euclidean) via input-side conditioning.
"""

from typing import Optional

import torch
import torch.nn as nn


def load_backbone(backbone_name: str, cache_dir: Optional[str] = None) -> nn.Module:
    """Load a pretrained backbone model and freeze its parameters."""
    from transformers import AutoModel, AutoConfig

    try:
        config = AutoConfig.from_pretrained(backbone_name, cache_dir=cache_dir)
        model = AutoModel.from_pretrained(backbone_name, config=config, cache_dir=cache_dir)
    except Exception:
        model = AutoModel.from_pretrained(backbone_name, cache_dir=cache_dir)

    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    return model


def get_backbone_dim(model: nn.Module) -> int:
    """Infer the hidden dimension from a backbone model."""
    if hasattr(model, "config"):
        cfg = model.config
        for attr in ["d_model", "hidden_size", "n_embd"]:
            if hasattr(cfg, attr):
                return getattr(cfg, attr)
    for module in model.modules():
        if isinstance(module, nn.Linear):
            return module.out_features
    raise ValueError("Cannot infer backbone dimension from model")


class FrozenBackboneWithAdapter(nn.Module):
    """Wraps a frozen backbone with an adapter for input-side conditioning.

    The adapter processes the backbone's hidden representations to produce
    conditioned embeddings, which are then added as a residual to the
    original representations before the forecasting head.
    """

    def __init__(
        self,
        backbone: nn.Module,
        adapter: Optional[nn.Module] = None,
        backbone_dim: Optional[int] = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.adapter = adapter
        if backbone_dim is None:
            backbone_dim = get_backbone_dim(backbone)
        self.backbone_dim = backbone_dim

    def extract_embeddings(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Run the frozen backbone to get hidden representations."""
        with torch.no_grad():
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)

        if hasattr(outputs, "last_hidden_state"):
            return outputs.last_hidden_state
        elif hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
            return outputs.hidden_states[-1]
        else:
            return outputs[0]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass: backbone -> optional adapter -> conditioned output."""
        embeddings = self.extract_embeddings(input_ids, attention_mask)

        if self.adapter is not None:
            conditioned = self.adapter(embeddings)
        else:
            conditioned = embeddings

        return conditioned


class TimeSeriesForecaster(nn.Module):
    """Complete model: frozen backbone + adapter + forecasting head.

    For multivariate time series:
    1. Each univariate series is tokenized and passed through the backbone
    2. Backbone outputs are stacked: (batch, num_vars, seq, dim)
    3. Adapter processes multivariate relations across the variable dimension
    4. A linear head projects conditioned embeddings to forecast horizon
    """

    def __init__(
        self,
        backbone: nn.Module,
        adapter: Optional[nn.Module],
        backbone_dim: int,
        horizon: int,
        num_vars: int = 1,
    ):
        super().__init__()
        self.wrapper = FrozenBackboneWithAdapter(backbone, adapter, backbone_dim)
        self.horizon = horizon
        self.num_vars = num_vars
        self.forecast_head = nn.Linear(backbone_dim, horizon)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: (batch, num_vars, seq_len) tokenized inputs
            attention_mask: (batch, num_vars, seq_len) masks

        Returns:
            forecasts: (batch, num_vars, horizon)
        """
        if input_ids.dim() == 2:
            input_ids = input_ids.unsqueeze(1)
        if attention_mask is not None and attention_mask.dim() == 2:
            attention_mask = attention_mask.unsqueeze(1)

        batch, n_vars, seq_len = input_ids.shape
        flat_ids = input_ids.reshape(batch * n_vars, seq_len)
        flat_mask = None
        if attention_mask is not None:
            flat_mask = attention_mask.reshape(batch * n_vars, seq_len)

        conditioned = self.wrapper(flat_ids, flat_mask)
        conditioned = conditioned.reshape(batch, n_vars, seq_len, -1)
        pooled = conditioned.mean(dim=2)
        forecasts = self.forecast_head(pooled)
        return forecasts
