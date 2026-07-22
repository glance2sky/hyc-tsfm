"""Training loop for HyC-TSFM experiments.

Handles backbone loading, tokenization, adapter injection,
training, validation, early stopping, and metrics collection.
"""

import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.adapter import EuclideanAdapter, HyCLorentzAdapter


def load_backbone(backbone_name: str) -> nn.Module:
    """Load and freeze a pretrained backbone."""
    if "chronos" in backbone_name.lower() or "t5" in backbone_name.lower():
        from transformers import T5EncoderModel
        model = T5EncoderModel.from_pretrained(backbone_name)
    else:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(backbone_name)

    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    return model


def get_backbone_dim(model: nn.Module) -> int:
    """Get hidden dimension from backbone config."""
    if hasattr(model, "config"):
        cfg = model.config
        for attr in ("d_model", "hidden_size", "n_embd"):
            if hasattr(cfg, attr):
                return getattr(cfg, attr)
    for module in model.modules():
        if isinstance(module, nn.Linear):
            return module.out_features
    raise ValueError("Cannot infer backbone dimension")


def build_adapter(config: dict, backbone_dim: int) -> Optional[nn.Module]:
    """Build the adapter based on config."""
    adapter_type = config.get("adapter", "no_adapter")
    if adapter_type == "no_adapter":
        return None
    elif adapter_type == "hyc_lorentz_v1":
        return HyCLorentzAdapter(
            backbone_dim=backbone_dim,
            adapter_dim=config.get("adapter_dim", 128),
            num_layers=config.get("hyperbolic_layers", 2),
            top_k=config.get("top_k", 16),
            dropout=config.get("dropout", 0.1),
        )
    elif adapter_type == "euclidean_adapter":
        return EuclideanAdapter(
            backbone_dim=backbone_dim,
            adapter_dim=config.get("adapter_dim", 128),
            num_layers=config.get("layers", 2),
            top_k=config.get("top_k", 16),
            dropout=config.get("dropout", 0.1),
        )
    else:
        raise ValueError(f"Unknown adapter: {adapter_type}")


def tokenize_timeseries(values: torch.Tensor, vocab_size: int = 4096) -> torch.Tensor:
    """Tokenize continuous time series values to integer token IDs.

    Uses a simple quantile-based approach: normalize to [0, 1] then
    map to [1, vocab_size-1]. Special token 0 is reserved for padding.
    """
    batch_size = values.shape[0]
    token_ids = torch.zeros_like(values, dtype=torch.long)

    for b in range(batch_size):
        row = values[b]
        row_min = row.min()
        row_max = row.max()
        if row_max - row_min < 1e-8:
            token_ids[b] = torch.ones_like(row, dtype=torch.long) * (vocab_size // 2)
        else:
            normalized = (row - row_min) / (row_max - row_min + 1e-8)
            bins = (normalized * (vocab_size - 2)).long() + 1
            token_ids[b] = bins.clamp(1, vocab_size - 1)

    return token_ids


class Forecaster(nn.Module):
    """Frozen backbone + optional adapter + forecast head.

    Architecture:
    1. Tokenize continuous values -> input IDs
    2. Frozen backbone extracts embeddings
    3. Optional adapter conditions embeddings
    4. Pool over sequence dimension
    5. Linear head projects to forecast horizon
    """

    def __init__(self, backbone, adapter, backbone_dim, horizon, vocab_size=4096):
        super().__init__()
        self.backbone = backbone
        self.adapter = adapter
        self.backbone_dim = backbone_dim
        self.horizon = horizon
        self.vocab_size = vocab_size
        self.forecast_head = nn.Linear(backbone_dim, horizon)

    @torch.no_grad()
    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Run frozen backbone to get hidden states."""
        outputs = self.backbone(input_ids=token_ids)
        if hasattr(outputs, "last_hidden_state"):
            return outputs.last_hidden_state
        return outputs[0]

    def forward(self, context_values: torch.Tensor) -> torch.Tensor:
        """Full forward pass: tokenize -> backbone -> adapter -> forecast.

        Args:
            context_values: (batch, num_vars, context_len) raw time series

        Returns:
            forecasts: (batch, num_vars, horizon)
        """
        if context_values.dim() == 2:
            context_values = context_values.unsqueeze(1)

        batch, n_vars, ctx_len = context_values.shape
        flat = context_values.reshape(batch * n_vars, ctx_len)

        token_ids = tokenize_timeseries(flat, self.vocab_size)
        embeddings = self.encode(token_ids)

        if self.adapter is not None:
            embeddings = self.adapter(embeddings)

        embeddings = embeddings.reshape(batch, n_vars, ctx_len, self.backbone_dim)
        pooled = embeddings.mean(dim=2)
        forecasts = self.forecast_head(pooled)
        return forecasts

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class Trainer:
    """Training loop for frozen backbone + adapter experiments."""

    def __init__(self, config: dict, run_dir: Path, device: str = "cuda"):
        self.config = config
        self.run_dir = run_dir
        self.device = device if torch.cuda.is_available() else "cpu"

        backbone_name = config.get("backbone", "amazon/chronos-t5-small")
        self.backbone_name = backbone_name

        print(f"Loading backbone: {backbone_name}")
        backbone = load_backbone(backbone_name).to(self.device)
        backbone_dim = get_backbone_dim(backbone)

        adapter = build_adapter(config, backbone_dim)
        if adapter is not None:
            adapter = adapter.to(self.device)

        vocab_size = 4096
        if hasattr(backbone, "config") and hasattr(backbone.config, "vocab_size"):
            vocab_size = backbone.config.vocab_size

        self.model = Forecaster(
            backbone=backbone,
            adapter=adapter,
            backbone_dim=backbone_dim,
            horizon=config.get("horizon", 24),
            vocab_size=vocab_size,
        ).to(self.device)

        self.trainable_params = self.model.count_trainable_params()
        self.total_params = self.model.count_total_params()

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        if len(trainable) == 0:
            self.optimizer = None
            self.scheduler = None
        else:
            self.optimizer = torch.optim.AdamW(
                trainable,
                lr=config.get("lr", 1e-3),
                weight_decay=config.get("weight_decay", 0.01),
            )
            max_ep = config.get("max_epochs", 10)
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=max_ep,
            )

        self.max_epochs = config.get("max_epochs", 10)
        self.max_steps = config.get("max_steps", None)
        self.early_stopping = config.get("early_stopping", True)
        self.patience = config.get("patience", 3)

    def train_step(self, batch: dict) -> float:
        context = batch["context"].to(self.device)
        target = batch["target"].to(self.device)

        self.optimizer.zero_grad()
        forecasts = self.model(context)

        min_len = min(forecasts.shape[-1], target.shape[-1])
        loss = F.mse_loss(forecasts[..., :min_len], target[..., :min_len])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad], max_norm=1.0,
        )
        self.optimizer.step()
        return loss.item()

    @torch.no_grad()
    def eval_step(self, batch: dict) -> tuple:
        context = batch["context"].to(self.device)
        target = batch["target"].to(self.device)

        forecasts = self.model(context)
        min_len = min(forecasts.shape[-1], target.shape[-1])
        mse = F.mse_loss(forecasts[..., :min_len], target[..., :min_len]).item()
        mae = F.l1_loss(forecasts[..., :min_len], target[..., :min_len]).item()
        return mse, mae

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        losses = []
        for batch in loader:
            losses.append(self.train_step(batch))
        return float(np.mean(losses))

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> dict:
        self.model.eval()
        mses, maes = [], []
        for batch in loader:
            mse, mae = self.eval_step(batch)
            mses.append(mse)
            maes.append(mae)
        return {"mse": float(np.mean(mses)), "mae": float(np.mean(maes))}

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict:
        t0 = time.time()
        best_val_mse = float("inf")
        patience_counter = 0
        best_state = None
        total_steps = 0
        log_lines = []

        if self.optimizer is None:
            val = self.validate(val_loader)
            elapsed = (time.time() - t0) / 60
            return {
                "mse": val["mse"], "mae": val["mae"],
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else 0,
                "trainable_params_m": 0,
                "training_minutes": round(elapsed, 4),
                "epochs_trained": 0, "best_val_mse": val["mse"],
            }

        for epoch in range(self.max_epochs):
            train_loss = self.train_epoch(train_loader)
            val = self.validate(val_loader)
            self.scheduler.step()
            total_steps += len(train_loader)

            line = f"Epoch {epoch+1}/{self.max_epochs} | loss={train_loss:.6f} | val_mse={val['mse']:.6f} | val_mae={val['mae']:.6f}"
            log_lines.append(line)
            print(line)

            if val["mse"] < best_val_mse:
                best_val_mse = val["mse"]
                patience_counter = 0
                best_state = {
                    k: v.cpu().clone()
                    for k, v in self.model.state_dict().items()
                    if v.requires_grad
                }
            else:
                patience_counter += 1
                if self.early_stopping and patience_counter >= self.patience:
                    log_lines.append(f"Early stopping at epoch {epoch+1}")
                    break

            if self.max_steps and total_steps >= self.max_steps:
                log_lines.append(f"Reached max_steps={self.max_steps}")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state, strict=False)

        elapsed = (time.time() - t0) / 60
        final = self.validate(val_loader)

        peak_vram = 0.0
        if torch.cuda.is_available():
            peak_vram = torch.cuda.max_memory_allocated() / 1024**3

        (self.run_dir / "training.log").write_text("\n".join(log_lines), encoding="utf-8")

        return {
            "mse": final["mse"],
            "mae": final["mae"],
            "peak_vram_gb": round(peak_vram, 2),
            "trainable_params_m": round(self.trainable_params / 1e6, 3),
            "training_minutes": round(elapsed, 4),
            "epochs_trained": epoch + 1,
            "best_val_mse": best_val_mse,
            "total_steps": total_steps,
        }
