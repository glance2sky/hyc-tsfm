"""AdaPTS-aligned training loop.

Single-phase training: adapter + head trained end-to-end with frozen backbone.
Matches AdaPTS spirit: train adapter to improve frozen foundation model forecasts.
"""
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.moment_adapter import MomentAdapterModel
from src.adapters import (
    PCAAdapter, LinearVAEAdapter, VAEAdapter, NoAdapter, BaseAdapter,
)
from src.preprocessing import FeatureScaler


def adapter_is_identity(model) -> bool:
    return isinstance(model.adapter, NoAdapter)


def compute_metrics(pred: torch.Tensor, target: torch.Tensor):
    return F.mse_loss(pred, target).item(), F.l1_loss(pred, target).item()


def fit_pca(model: MomentAdapterModel, train_data: np.ndarray) -> None:
    """Fit PCA adapter on train data (no gradient)."""
    assert isinstance(model.adapter, PCAAdapter)
    model.adapter.fit(train_data)
    model.adapter.to(next(model.parameters()).device)


def train_epoch(model, loader, optimizer, device):
    model.train()
    model.backbone.eval()
    losses = []
    for batch in loader:
        ctx = batch["context"].to(device)
        tgt = batch["target"].to(device)
        optimizer.zero_grad()
        pred = model(ctx)
        loss = F.mse_loss(pred, tgt)
        if isinstance(model.adapter, (LinearVAEAdapter, VAEAdapter)):
            loss = loss + model.adapter.kl_loss()
        from src.adapters import HyCLorentzAdapter
        if isinstance(model.adapter, HyCLorentzAdapter):
            loss = loss + model.adapter.hyperbolic_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    mses, maes = [], []
    for batch in loader:
        ctx = batch["context"].to(device)
        tgt = batch["target"].to(device)
        pred = model(ctx)
        mse, mae = compute_metrics(pred, tgt)
        mses.append(mse)
        maes.append(mae)
    return float(np.mean(mses)), float(np.mean(maes))


def run_training(
    model: MomentAdapterModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    train_data: np.ndarray,
    max_epochs: int = 50,
    lr: float = 0.001,
    device: str = "cuda",
    early_stop_patience: int = 10,
    run_dir: Optional[Path] = None,
) -> dict:
    """Run single-phase end-to-end training."""
    model = model.to(device)
    logs = []

    # PCA: fit once, no training
    if isinstance(model.adapter, PCAAdapter):
        fit_pca(model, train_data)
        val_mse, val_mae = evaluate(model, val_loader, device)
        test_mse, test_mae = evaluate(model, test_loader, device)
        logs.append(f"PCA fit. val_mse={val_mse:.6f} test_mse={test_mse:.6f}")
        return {
            "val_mse": val_mse, "val_mae": val_mae,
            "test_mse": test_mse, "test_mae": test_mae,
            "epochs": 0,
            "trainable_params": model.count_trainable(),
            "total_params": model.count_total(),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated()/1024**3, 2) if torch.cuda.is_available() else 0,
            "log": "\n".join(logs),
        }

    # Enable all trainable params
    for p in model.adapter.parameters():
        p.requires_grad = True
    for n, p in model.backbone.named_parameters():
        p.requires_grad = "head" in n

    logs.append(f"Training: {model.count_trainable()} trainable params "
                f"(adapter={model.adapter.count_parameters()}, head={sum(p.numel() for p in model.backbone.head.parameters())})")

    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5,
    )

    best_val_mse = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(1, max_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_mse, val_mae = evaluate(model, val_loader, device)
        scheduler.step(val_mse)

        current_lr = optimizer.param_groups[0]["lr"]
        logs.append(f"  epoch {epoch}: loss={train_loss:.6f} val_mse={val_mse:.6f} "
                   f"val_mae={val_mae:.6f} lr={current_lr:.6f}")

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                logs.append(f"  Early stop at epoch {epoch}")
                break

        # Check for LR collapse (scheduler exhausted)
        if current_lr < 1e-6:
            logs.append(f"  LR too small ({current_lr}), stopping")
            break

    if best_state:
        model.load_state_dict(best_state)
    model = model.to(device)

    val_mse, val_mae = evaluate(model, val_loader, device)
    test_mse, test_mae = evaluate(model, test_loader, device)

    peak_vram = 0.0
    if torch.cuda.is_available():
        peak_vram = torch.cuda.max_memory_allocated() / 1024**3

    return {
        "val_mse": val_mse, "val_mae": val_mae,
        "test_mse": test_mse, "test_mae": test_mae,
        "epochs": epoch,
        "trainable_params": model.count_trainable(),
        "total_params": model.count_total(),
        "peak_vram_gb": round(peak_vram, 2),
        "log": "\n".join(logs),
    }

