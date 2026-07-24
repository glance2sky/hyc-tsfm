"""OSC 实验：测试 Output-Side Conditioning 架构。"""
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
from src.output_side_conditioning import OSCModel


def create_windows(data, context_length, horizon, stride=1):
    """Create sliding windows from time series data."""
    windows = []
    targets = []
    
    for i in range(0, len(data) - context_length - horizon + 1, stride):
        windows.append(data[i:i+context_length])
        targets.append(data[i+context_length:i+context_length+horizon])
    
    return np.array(windows), np.array(targets)


def train_epoch(model, train_loader, optimizer, device, hyperbolic_weight=0.0):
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
        
        if hyperbolic_weight > 0 and hasattr(model, 'hyperbolic_loss'):
            loss = loss + hyperbolic_weight * model.hyperbolic_loss()
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches


def evaluate(model, val_loader, device):
    """Evaluate model on validation set."""
    model.eval()
    total_mse = 0
    total_mae = 0
    n_batches = 0
    
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            pred = model(batch_x)
            mse = nn.MSELoss()(pred, batch_y).item()
            mae = nn.L1Loss()(pred, batch_y).item()
            
            total_mse += mse
            total_mae += mae
            n_batches += 1
    
    return total_mse / n_batches, total_mae / n_batches


def run_experiment(dataset, context_length, horizon, adapter_type, seed=42, epochs=20, lr=1e-3):
    """Run a single OSC experiment."""
    print(f"\n{'='*70}")
    print(f"OSC Experiment: {dataset}, ctx={context_length}, hz={horizon}, adapter={adapter_type}")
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
    train_data_scaled = scaler.transform(train_data)
    val_data_scaled = scaler.transform(val_data)
    test_data_scaled = scaler.transform(test_data)
    
    # Create windows (use stride=10 for faster training)
    stride = 10
    train_windows, train_targets = create_windows(train_data_scaled, context_length, horizon, stride)
    val_windows, val_targets = create_windows(val_data_scaled, context_length, horizon, stride)
    test_windows, test_targets = create_windows(test_data_scaled, context_length, horizon, stride=1)
    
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
    model = OSCModel(
        n_features=n_features,
        context_length=context_length,
        horizon=horizon,
        adapter_type=adapter_type
    ).to(device)
    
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
        print(f"Epoch {epoch+1}/{epochs}: loss={train_loss:.4f}, val_mse={val_mse:.4f}, val_mae={val_mae:.4f}, lr={current_lr:.6f}")
        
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
    
    return {
        'dataset': dataset,
        'ctx': context_length,
        'hz': horizon,
        'adapter': f'osc_{adapter_type}',
        'nf': n_features,
        'val_mse': best_val_mse,
        'val_mae': val_mae,
        'test_mse': test_mse,
        'test_mae': test_mae,
        'trainable': model.count_trainable(),
        'epochs': epoch + 1
    }


def main():
    """Run OSC experiments on ETTh1."""
    results = []
    
    # Test all three adapter types on ETTh1 with context=96, horizon=96
    configs = [
        ('etth1', 96, 96, 'none'),
        ('etth1', 96, 96, 'linear_ae'),
        ('etth1', 96, 96, 'hyc'),
    ]
    
    for dataset, ctx, hz, adapter in configs:
        result = run_experiment(dataset, ctx, hz, adapter, seed=42, epochs=20)
        results.append(result)
    
    # Save results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / 'osc_experiments.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*70}")
    
    # Print comparison table
    print("\n" + "="*70)
    print("OSC Results Comparison (ETTh1, ctx=96, hz=96)")
    print("="*70)
    print(f"{'Adapter':<20} {'Test MSE':<12} {'Test MAE':<12} {'Trainable':<12}")
    print("-"*70)
    for r in results:
        adapter = r['adapter'].replace('osc_', '')
        print(f"{adapter:<20} {r['test_mse']:<12.4f} {r['test_mae']:<12.4f} {r['trainable']:<12,}")


if __name__ == '__main__':
    main()
