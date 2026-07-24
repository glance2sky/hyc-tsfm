"""Experiment: Hyperbolic Forecasting Head vs Standard Linear Head.

Compares:
- Baseline: Moment-small with standard linear head
- HypHead: Moment-small with hyperbolic head (Einstein midpoint + hyperbolic linear)
"""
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


def run_experiment(dataset, context_length, horizon, model_type, seed=42, epochs=20, lr=1e-3):
    """Run a single experiment.
    
    Args:
        model_type: 'baseline' or 'hyp_head'
    """
    print(f"\n{'='*70}")
    print(f"Experiment: {dataset}, ctx={context_length}, hz={horizon}, model={model_type}")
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
    
    print(f"Train windows: {len(train_windows)}")
    print(f"Val windows: {len(val_windows)}")
    print(f"Test windows: {len(test_windows)}")
    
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
    
    # Create model
    if model_type == 'baseline':
        # Standard Moment-small with linear head (no adapter)
        model = MomentAdapterModel(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
            adapter_name='no_adapter'
        ).to(device)
    elif model_type == 'hyp_head':
        # Hyperbolic head
        model = HypHeadModel(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
            d_model=512,
            n_layers=2,
            curvature=1.0,
        ).to(device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    print(f"Trainable params: {model.count_trainable():,}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    # Training loop
    best_val_mse = float('inf')
    best_state = None
    patience_counter = 0
    patience = 5
    
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_mse, val_mae = evaluate(model, val_loader, device)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{epochs}: loss={train_loss:.4f}, val_mse={val_mse:.4f}, lr={current_lr:.6f}")
        
        scheduler.step(val_mse)
        
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)
    
    # Test
    test_mse, test_mae = evaluate(model, test_loader, device)
    print(f"\nTest MSE: {test_mse:.4f}, Test MAE: {test_mae:.4f}")
    
    # Additional info for hyp_head
    if model_type == 'hyp_head':
        curvature = model.get_curvature()
        patch_weights = model.get_patch_weights()
        print(f"Learned curvature: {curvature:.4f}")
        print(f"Patch weights (top 5): {patch_weights.argsort()[-5:][::-1]}")
    
    return {
        'dataset': dataset,
        'ctx': context_length,
        'hz': horizon,
        'model': model_type,
        'nf': n_features,
        'val_mse': best_val_mse,
        'val_mae': val_mae,
        'test_mse': test_mse,
        'test_mae': test_mae,
        'trainable': model.count_trainable(),
        'epochs': epoch + 1
    }


def main():
    """Run hyperbolic head experiments."""
    results = []
    
    # Test on ETTh1 with horizon=96
    configs = [
        ('etth1', 96, 96, 'baseline'),
        ('etth1', 96, 96, 'hyp_head'),
    ]
    
    for dataset, ctx, hz, model_type in configs:
        result = run_experiment(dataset, ctx, hz, model_type, seed=42, epochs=20)
        results.append(result)
    
    # Save results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / 'hyp_head_experiments.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*70}")
    
    # Print comparison table
    print("\n" + "="*70)
    print("Hyperbolic Head Results Comparison (ETTh1, ctx=96, hz=96)")
    print("="*70)
    print(f"{'Model':<20} {'Test MSE':<12} {'Test MAE':<12} {'Trainable':<12}")
    print("-"*70)
    for r in results:
        print(f"{r['model']:<20} {r['test_mse']:<12.4f} {r['test_mae']:<12.4f} {r['trainable']:<12,}")
    
    # Calculate improvement
    if len(results) == 2:
        baseline_mse = results[0]['test_mse']
        hyp_mse = results[1]['test_mse']
        improvement = (baseline_mse - hyp_mse) / baseline_mse * 100
        print(f"\nImprovement: {improvement:+.2f}%")


if __name__ == '__main__':
    main()
