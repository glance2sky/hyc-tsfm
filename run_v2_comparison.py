"""Compare V2 hyperbolic head variants with V1 and baseline on ETTh1."""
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
from src.hyp_head_model import HypHeadModel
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


def train_model(model, train_loader, val_loader, device, epochs=30, lr=1e-3, patience=5):
    """Train with early stopping."""
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    best_val_mse = float('inf')
    best_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_mse, val_mae = evaluate(model, val_loader, device)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch+1}/{epochs}: loss={train_loss:.4f}, val_mse={val_mse:.4f}, lr={current_lr:.6f}")
        
        scheduler.step(val_mse)
        
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break
    
    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, best_val_mse, val_mae


def run_experiment(dataset, context_length, horizon, seed=42, epochs=30):
    """Run comparison experiment with all 4 models."""
    print(f"\n{'='*70}")
    print(f"Experiment: {dataset}, ctx={context_length}, hz={horizon}")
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
    
    # 1. Baseline (no adapter)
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
    
    model_baseline, best_val_mse, val_mae = train_model(
        model_baseline, train_loader, val_loader, device, epochs=epochs
    )
    test_mse, test_mae = evaluate(model_baseline, test_loader, device)
    
    results['baseline'] = {
        'val_mse': best_val_mse,
        'val_mae': val_mae,
        'test_mse': test_mse,
        'test_mae': test_mae,
        'trainable': model_baseline.count_trainable()
    }
    print(f"Test: MSE={test_mse:.4f}, MAE={test_mae:.4f}")
    
    # 2. V1 (Einstein midpoint aggregation)
    print(f"\n{'='*70}")
    print("2. V1 (Einstein Midpoint Aggregation)")
    print(f"{'='*70}")
    torch.manual_seed(seed)
    model_v1 = HypHeadModel(
        n_features=n_features,
        context_length=context_length,
        horizon=horizon,
        d_model=512,
        n_layers=2,
        curvature=1.0,
    ).to(device)
    print(f"Trainable params: {model_v1.count_trainable():,}")
    
    model_v1, best_val_mse, val_mae = train_model(
        model_v1, train_loader, val_loader, device, epochs=epochs
    )
    test_mse, test_mae = evaluate(model_v1, test_loader, device)
    
    results['v1_einstein'] = {
        'val_mse': best_val_mse,
        'val_mae': val_mae,
        'test_mse': test_mse,
        'test_mae': test_mae,
        'trainable': model_v1.count_trainable()
    }
    print(f"Test: MSE={test_mse:.4f}, MAE={test_mae:.4f}")
    
    # 3. V2-A (Attention aggregation)
    print(f"\n{'='*70}")
    print("3. V2-A (Attention Aggregation)")
    print(f"{'='*70}")
    torch.manual_seed(seed)
    model_v2_att = HypHeadV2Model(
        n_features=n_features,
        context_length=context_length,
        horizon=horizon,
        head_version='attention',
        d_model=512,
        n_layers=2,
        curvature=1.0,
        fixed_curvature=True
    ).to(device)
    print(f"Trainable params: {model_v2_att.count_trainable():,}")
    
    model_v2_att, best_val_mse, val_mae = train_model(
        model_v2_att, train_loader, val_loader, device, epochs=epochs
    )
    test_mse, test_mae = evaluate(model_v2_att, test_loader, device)
    
    results['v2_attention'] = {
        'val_mse': best_val_mse,
        'val_mae': val_mae,
        'test_mse': test_mse,
        'test_mae': test_mae,
        'trainable': model_v2_att.count_trainable()
    }
    print(f"Test: MSE={test_mse:.4f}, MAE={test_mae:.4f}")
    
    # 4. V2-B (No aggregation)
    print(f"\n{'='*70}")
    print("4. V2-B (No Aggregation - Per-Patch)")
    print(f"{'='*70}")
    torch.manual_seed(seed)
    model_v2_noagg = HypHeadV2Model(
        n_features=n_features,
        context_length=context_length,
        horizon=horizon,
        head_version='no_aggregation',
        d_model=512,
        n_layers=2,
        curvature=1.0,
        fixed_curvature=True
    ).to(device)
    print(f"Trainable params: {model_v2_noagg.count_trainable():,}")
    
    model_v2_noagg, best_val_mse, val_mae = train_model(
        model_v2_noagg, train_loader, val_loader, device, epochs=epochs
    )
    test_mse, test_mae = evaluate(model_v2_noagg, test_loader, device)
    
    results['v2_no_aggregation'] = {
        'val_mse': best_val_mse,
        'val_mae': val_mae,
        'test_mse': test_mse,
        'test_mae': test_mae,
        'trainable': model_v2_noagg.count_trainable()
    }
    print(f"Test: MSE={test_mse:.4f}, MAE={test_mae:.4f}")
    
    return results


def main():
    """Run V2 comparison experiment."""
    results = run_experiment('etth1', 96, 96, seed=42, epochs=30)
    
    # Save results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / 'v2_comparison.json'
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*70}")
    
    # Print comparison table
    print("\n" + "="*70)
    print("V2 COMPARISON RESULTS (ETTh1, ctx=96, hz=96)")
    print("="*70)
    print(f"{'Model':<25} {'Test MSE':<12} {'Test MAE':<12} {'Trainable':<12}")
    print("-"*70)
    for name, r in results.items():
        print(f"{name:<25} {r['test_mse']:<12.4f} {r['test_mae']:<12.4f} {r['trainable']:<12,}")
    
    # Calculate improvements vs baseline
    baseline_mse = results['baseline']['test_mse']
    print(f"\nImprovements vs Baseline:")
    for name, r in results.items():
        if name != 'baseline':
            improvement = (baseline_mse - r['test_mse']) / baseline_mse * 100
            print(f"  {name:<25} {improvement:+.2f}%")


if __name__ == '__main__':
    main()
