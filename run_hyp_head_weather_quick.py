"""Quick test: Hyperbolic Head on Weather dataset (single seed)."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset
from src.preprocessing import FeatureScaler
from src.moment_adapter import MomentAdapterModel
from src.hyp_head_model import HypHeadModel


def create_windows(data, context_length, horizon, stride=1):
    windows, targets = [], []
    for i in range(0, len(data) - context_length - horizon + 1, stride):
        windows.append(data[i:i+context_length])
        targets.append(data[i+context_length:i+context_length+horizon])
    return np.array(windows), np.array(targets)


def train_and_evaluate(model, train_loader, val_loader, test_loader, device, epochs=20, lr=1e-3):
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    best_val_mse = float('inf')
    best_state = None
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = nn.MSELoss()(pred, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        model.eval()
        val_mse = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                pred = model(batch_x)
                val_mse += nn.MSELoss()(pred, batch_y).item()
        val_mse /= len(val_loader)
        
        scheduler.step(val_mse)
        
        print(f"Epoch {epoch+1}/{epochs}: train={train_loss:.4f}, val={val_mse:.4f}")
        
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    model.eval()
    test_mse = 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            pred = model(batch_x)
            test_mse += nn.MSELoss()(pred, batch_y).item()
    test_mse /= len(test_loader)
    
    return test_mse


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    dataset = 'weather'
    ctx = 96
    hz = 96
    seed = 42
    
    print(f"Testing Hyperbolic Head on {dataset} (ctx={ctx}, hz={hz})")
    print(f"{'='*70}")
    
    # Load data
    train_data, _, n_features = load_adapts_dataset(dataset, ctx, hz, split='train', normalize=False)
    val_data, _, _ = load_adapts_dataset(dataset, ctx, hz, split='val', normalize=False)
    test_data, _, _ = load_adapts_dataset(dataset, ctx, hz, split='test', normalize=False)
    
    scaler = FeatureScaler(mode='standard')
    scaler.fit(train_data)
    train_scaled = scaler.transform(train_data)
    val_scaled = scaler.transform(val_data)
    test_scaled = scaler.transform(test_data)
    
    print(f"Train: {train_scaled.shape}, Val: {val_scaled.shape}, Test: {test_scaled.shape}")
    print(f"Features: {n_features}")
    
    stride = 20  # Larger stride for faster processing
    train_windows, train_targets = create_windows(train_scaled, ctx, hz, stride)
    val_windows, val_targets = create_windows(val_scaled, ctx, hz, stride)
    test_windows, test_targets = create_windows(test_scaled, ctx, hz, stride=20)
    
    print(f"Windows - Train: {len(train_windows)}, Val: {len(val_windows)}, Test: {len(test_windows)}")
    
    train_dataset = TensorDataset(
        torch.tensor(train_windows, dtype=torch.float32),
        torch.tensor(train_targets, dtype=torch.float32)
    )
    val_dataset = TensorDataset(
        torch.tensor(val_windows, dtype=torch.float32),
        torch.tensor(val_targets, dtype=torch.float32)
    )
    test_dataset = TensorDataset(
        torch.tensor(test_windows, dtype=torch.float32),
        torch.tensor(test_targets, dtype=torch.float32)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Baseline
    print(f"\n{'='*70}")
    print("Training Baseline (Standard Linear Head)")
    print(f"{'='*70}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    baseline = MomentAdapterModel(
        n_features=n_features, context_length=ctx, horizon=hz, adapter_name='no_adapter'
    ).to(device)
    print(f"Trainable params: {baseline.count_trainable():,}")
    
    baseline_mse = train_and_evaluate(baseline, train_loader, val_loader, test_loader, device, epochs=20)
    print(f"\nBaseline Test MSE: {baseline_mse:.4f}")
    
    # Hyperbolic Head
    print(f"\n{'='*70}")
    print("Training Hyperbolic Head")
    print(f"{'='*70}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    hyp = HypHeadModel(
        n_features=n_features, context_length=ctx, horizon=hz, d_model=512, n_layers=2, curvature=1.0
    ).to(device)
    print(f"Trainable params: {hyp.count_trainable():,}")
    
    hyp_mse = train_and_evaluate(hyp, train_loader, val_loader, test_loader, device, epochs=20)
    print(f"\nHyperbolic Head Test MSE: {hyp_mse:.4f}")
    
    # Comparison
    print(f"\n{'='*70}")
    print("Results Comparison")
    print(f"{'='*70}")
    print(f"Baseline:    {baseline_mse:.4f} MSE ({baseline.count_trainable():,} params)")
    print(f"HypHead:     {hyp_mse:.4f} MSE ({hyp.count_trainable():,} params)")
    
    improvement = (baseline_mse - hyp_mse) / baseline_mse * 100
    print(f"\nImprovement: {improvement:+.2f}%")
    
    if improvement > 0:
        print("✓ Hyperbolic Head outperforms baseline")
    else:
        print("✗ Hyperbolic Head does not improve over baseline")
    
    # Analyze learned parameters
    print(f"\n{'='*70}")
    print("Learned Parameters Analysis")
    print(f"{'='*70}")
    
    curvature = hyp.get_curvature()
    patch_weights = hyp.get_patch_weights()
    
    print(f"Curvature: {curvature:.4f} (initial: 1.0)")
    print(f"Patch weights (top 5): {np.argsort(patch_weights)[-5:][::-1]}")
    print(f"Patch weights (bottom 5): {np.argsort(patch_weights)[:5]}")
    print(f"Patch weight range: [{patch_weights.min():.3f}, {patch_weights.max():.3f}]")


if __name__ == '__main__':
    main()
