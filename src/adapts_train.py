
def adapter_is_identity(model) -> bool:
    from src.adapters import NoAdapter
    return isinstance(model.adapter, NoAdapter)
"""AdaPTS-aligned two-phase training loop."""
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.moment_adapter import MomentAdapterModel
from src.adapters import PCAAdapter, LinearVAEAdapter, VAEAdapter
from src.preprocessing import FeatureScaler


def make_scheduler(optimizer: torch.optim.Optimizer, name: str, max_epochs: int):
    """Build LR scheduler matching AdaPTS Appendix C.2."""
    if name == "one_cycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=optimizer.param_groups[0]["lr"],
            epochs=max_epochs,
            steps_per_epoch=1,  # will be updated per epoch
        )
    elif name == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=3,
        )
    else:
        raise ValueError(f"Unknown scheduler: {name}")


def compute_mse_mae(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    """Compute MSE and MAE."""
    mse = F.mse_loss(pred, target).item()
    mae = F.l1_loss(pred, target).item()
    return mse, mae


def train_one_epoch(
    model: MomentAdapterModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    """Train one epoch, return average loss."""
    model.train()
    # Keep backbone in eval mode for dropout/batchnorm stability
    model.backbone.eval()
    losses = []
    for batch in loader:
        context = batch["context"].to(device)  # (B, L, D)
        target = batch["target"].to(device)    # (B, H, D)

        optimizer.zero_grad()
        pred = model(context)

        # MSE forecast loss
        loss = F.mse_loss(pred, target)

        # Add KL loss for VAE adapters during training
        if isinstance(model.adapter, (LinearVAEAdapter, VAEAdapter)):
            loss = loss + model.adapter.kl_loss()

        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())

    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def evaluate(
    model: MomentAdapterModel,
    loader: DataLoader,
    device: str,
) -> tuple[float, float]:
    """Evaluate model, return (mse, mae)."""
    model.eval()
    mses, maes = [], []
    for batch in loader:
        context = batch["context"].to(device)
        target = batch["target"].to(device)
        pred = model(context)
        mse, mae = compute_mse_mae(pred, target)
        mses.append(mse)
        maes.append(mae)
    return float(np.mean(mses)), float(np.mean(maes))


def fit_pca_adapter(
    model: MomentAdapterModel,
    train_data: np.ndarray,
) -> None:
    """Fit PCA adapter on train data (no gradient training)."""
    assert isinstance(model.adapter, PCAAdapter)
    model.adapter.fit(train_data)
    model.adapter.to(next(model.parameters()).device)


def run_two_phase_training(
    model: MomentAdapterModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    train_data: np.ndarray,
    phase1_epochs: int = 20,
    phase2_epochs: int = 50,
    lr: float = 0.001,
    device: str = "cuda",
    early_stop_patience: int = 5,
    run_dir: Optional[Path] = None,
) -> dict:
    """Run AdaPTS two-phase training.

    Phase 1: Linear probing (train head only, one-cycle scheduler)
    Phase 2: Adapter training (freeze head, train adapter, reduce-on-plateau)

    Returns metrics dict.
    """
    model = model.to(device)
    logs = []

    # --- PCA: fit once, skip phase training ---
    if isinstance(model.adapter, PCAAdapter):
        fit_pca_adapter(model, train_data)
        val_mse, val_mae = evaluate(model, val_loader, device)
        test_mse, test_mae = evaluate(model, test_loader, device)
        logs.append(f"PCA fit done. val_mse={val_mse:.6f} test_mse={test_mse:.6f}")
        return {
            "val_mse": val_mse, "val_mae": val_mae,
            "test_mse": test_mse, "test_mae": test_mae,
            "phase1_epochs": 0, "phase2_epochs": 0,
            "trainable_params": model.count_trainable(),
            "total_params": model.count_total(),
            "log": "\n".join(logs),
        }

    # --- Phase 1: Linear Probing ---
    model.set_phase(1)
    logs.append(f"Phase 1 (Linear Probing): {model.count_trainable()} trainable params")

    opt1 = torch.optim.Adam(model.trainable_parameters(), lr=lr)
    # For OneCycleLR we need steps_per_epoch
    steps_per_epoch = len(train_loader)
    sched1 = torch.optim.lr_scheduler.OneCycleLR(
        opt1,
        max_lr=lr,
        epochs=phase1_epochs,
        steps_per_epoch=steps_per_epoch,
    )

    best_val_mse = float("inf")
    patience_counter = 0
    best_state_p1 = None

    for epoch in range(1, phase1_epochs + 1):
        # Manual one-cycle step per batch
        model.train()
        model.backbone.eval()
        epoch_losses = []
        for batch in train_loader:
            context = batch["context"].to(device)
            target = batch["target"].to(device)
            opt1.zero_grad()
            pred = model(context)
            loss = F.mse_loss(pred, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
            opt1.step()
            sched1.step()
            epoch_losses.append(loss.item())

        val_mse, val_mae = evaluate(model, val_loader, device)
        logs.append(f"  P1 epoch {epoch}: loss={np.mean(epoch_losses):.6f} val_mse={val_mse:.6f}")

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            patience_counter = 0
            best_state_p1 = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                logs.append(f"  P1 early stop at epoch {epoch}")
                break

    # Restore best
    if best_state_p1:
        model.load_state_dict(best_state_p1)
    model = model.to(device)
    phase1_actual = epoch

    # --- Phase 2: Adapter Training ---
    if model.count_trainable() == 0 or isinstance(model.adapter, type(None)) or adapter_is_identity(model):
        logs.append("Phase 2 skipped: no adapter to train")
        val_mse, val_mae = evaluate(model, val_loader, device)
        test_mse, test_mae = evaluate(model, test_loader, device)
        peak_vram = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
        return {
            "val_mse": val_mse, "val_mae": val_mae,
            "test_mse": test_mse, "test_mae": test_mae,
            "phase1_epochs": phase1_actual, "phase2_epochs": 0,
            "trainable_params": model.count_trainable(),
            "total_params": model.count_total(),
            "peak_vram_gb": round(peak_vram, 2),
            "log": "\n".join(logs),
        }

    model.set_phase(2)
    logs.append(f"Phase 2 (Adapter Training): {model.count_trainable()} trainable params")

    opt2 = torch.optim.Adam(model.trainable_parameters(), lr=lr)
    sched2 = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt2, mode="min", factor=0.5, patience=3,
    )

    best_val_mse = float("inf")
    patience_counter = 0
    best_state_p2 = None

    for epoch in range(1, phase2_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, opt2, device)
        val_mse, val_mae = evaluate(model, val_loader, device)
        sched2.step(val_mse)
        logs.append(f"  P2 epoch {epoch}: loss={train_loss:.6f} val_mse={val_mse:.6f} val_mae={val_mae:.6f}")

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            patience_counter = 0
            best_state_p2 = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                logs.append(f"  P2 early stop at epoch {epoch}")
                break

    if best_state_p2:
        model.load_state_dict(best_state_p2)
    model = model.to(device)
    phase2_actual = epoch

    # Final evaluation
    val_mse, val_mae = evaluate(model, val_loader, device)
    test_mse, test_mae = evaluate(model, test_loader, device)

    peak_vram = 0.0
    if torch.cuda.is_available():
        peak_vram = torch.cuda.max_memory_allocated() / 1024**3

    return {
        "val_mse": val_mse, "val_mae": val_mae,
        "test_mse": test_mse, "test_mae": test_mae,
        "phase1_epochs": phase1_actual, "phase2_epochs": phase2_actual,
        "trainable_params": model.count_trainable(),
        "total_params": model.count_total(),
        "peak_vram_gb": round(peak_vram, 2),
        "log": "\n".join(logs),
    }





