"""Test V2-B (No Aggregation) on Weather dataset."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset
from src.preprocessing import FeatureScaler
from src.moment_adapter import MomentAdapterModel
from src.hyp_head_v2 import HypHeadV2Model


def create_windows(data, context_length, horizon, stride=1):
    """Create sliding windows from time series data."""
    windows, targets = [], []
    for i in range(0, len(data) - context_length - horizon + 1, stride):
        windows.append(data[i:i+context_length])
        targets.append(data[i+context_length:i+context_length+horizon])
    return np.array(windows), np.array(targets)


def train_epoch(model, train_loader, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    n_batches = 0
    
    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        
        optimizer.zero_grad()
        pred = model(batch_x)
        loss = nn.MSELoss()(pred, batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches


def evaluate(model, loader, device):
    """Evaluate model."""
    model.eval()
    total_mse = 0
    total_mae = 0
    n_batches = 0
    
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            pred = model(batch_x)
            total_mse += nn.MSELoss()(pred, batch_y).item()
            total_mae += nn.L1Loss()(pred, batch_y).item()
            n_batches += 1
    
    return total_mse / n_batches, total_mae / n_batches


def main():
    """Test V2-B on Weather."""
    dataset = 'weather'
    context_length = 96
    horizon = 96
    seed = 42
    epochs = 30
    
    print(f"Testing V2-B (No Aggregation) on Weather")
    print(f"{'='*70}")
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    train_data, _, n_features = load_adapts_dataset(
        dataset, context_length, horizon, split='train', normalize=False
    )
    val_data, _, _ = load_adapts_dataset(
        dataset, context_length, horizon, split='val', normalize=False
    )
    test_data, _, _ = load_adapts_dataset(
        dataset, context_length, horizon, split='test', normalize=False
    )
    
    print(f"Features: {n_features}")
    
    # Normalize
    scaler = FeatureScaler(mode='standard')
    scaler.fit(train_data)
    train_scaled = scaler.transform(train_data)
    val_scaled = scaler.transform(val_data)
    test_scaled = scaler.transform(test_data)
    
    # Create windows
    stride = 10
    train_windows, train_targets = create_windows(train_scaled, context_length, horizon, stride)
    val_windows, val_targets = create_windows(val_scaled, context_length, horizon, stride)
    test_windows, test_targets = create_windows(test_scaled, context_length, horizon, stride=1)
    
    print(f"Train: {len(train_windows)}, Val: {len(val_windows)}, Test: {len(test_windows)}")
    
    # Create data loaders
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
    
    results = {}
    
    # 1. Baseline
    print(f"\n{'='*70}")
    print("1. Baseline (Standard Linear Head)")
    print(f"{'='*70}")
    torch.manual_seed(seed)
    model_baseline = MomentAdapterModel(
        n_features=n_features,
        context_length=context_length,
        horizon=horizon,
        adapter_name='no_adapter'
    ).to(device)
    print(f"Trainable params: {model_baseline.count_trainable():,}")
    
    optimizer = torch.optim.AdamW(model_baseline.trainable_parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    best_val_mse = float('inf')
    best_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        train_loss = train_epoch(model_baseline, train_loader, optimizer, device)
        val_mse, val_mae = evaluate(model_baseline, val_loader, device)
        scheduler.step(val_mse)
        
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.clone() for k, v in model_baseline.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        print(f"  Epoch {epoch+1}/{epochs}: loss={train_loss:.4f}, val_mse={val_mse:.4f}")
        
        if patience_counter >= 5:
            print(f"  Early stopping at epoch {epoch+1}")
            break
    
    if best_state:
        model_baseline.load_state_dict(best_state)
    
    test_mse, test_mae = evaluate(model_baseline, test_loader, device)
    results['baseline'] = {'test_mse': test_mse, 'test_mae': test_mae}
    print(f"Test: MSE={test_mse:.4f}, MAE={test_mae:.4f}")
    
    # 2. V2-B (No Aggregation)
    print(f"\n{'='*70}")
    print("2. V2-B (No Aggregation - Per-Patch)")
    print(f"{'='*70}")
    torch.manual_seed(seed)
    model_v2 = HypHeadV2Model(
        n_features=n_features,
        context_length=context_length,
        horizon=horizon,
        head_version='no_aggregation',
        d_model=512,
        n_layers=2,
        curvature=1.0,
        fixed_curvature=True
    ).to(device)
    print(f"Trainable params: {model_v2.count_trainable():,}")
    
    optimizer = torch.optim.AdamW(model_v2.trainable_parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    best_val_mse = float('inf')
    best_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        train_loss = train_epoch(model_v2, train_loader, optimizer, device)
        val_mse, val_mae = evaluate(model_v2, val_loader, device)
        scheduler.step(val_mse)
        
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.clone() for k, v in model_v2.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        print(f"  Epoch {epoch+1}/{epochs}: loss={train_loss:.4f}, val_mse={val_mse:.4f}")
        
        if patience_counter >= 5:
            print(f"  Early stopping at epoch {epoch+1}")
            break
    
    if best_state:
        model_v2.load_state_dict(best_state)
    
    test_mse, test_mae = evaluate(model_v2, test_loader, device)
    results['v2_no_aggregation'] = {'test_mse': test_mse, 'test_mae': test_mae}
    print(f"Test: MSE={test_mse:.4f}, MAE={test_mae:.4f}")
    
    # Save results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / 'v2_weather.json'
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*70}")
    
    # Print comparison
    baseline_mse = results['baseline']['test_mse']
    v2_mse = results['v2_no_aggregation']['test_mse']
    improvement = (baseline_mse - v2_mse) / baseline_mse * 100
    
    print("\n" + "="*70)
    print("WEATHER RESULTS (ctx=96, hz=96)")
    print("="*70)
    print(f"{'Model':<25} {'Test MSE':<12} {'Test MAE':<12}")
    print("-"*70)
    for name, r in results.items():
        print(f"{name:<25} {r['test_mse']:<12.4f} {r['test_mae']:<12.4f}")
    
    print(f"\nImprovement vs Baseline: {improvement:+.2f}%")


if __name__ == '__main__':
    main()
