"""Multi-seed experiment for Hyperbolic Head."""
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
    windows, targets = [], []
    for i in range(0, len(data) - context_length - horizon + 1, stride):
        windows.append(data[i:i+context_length])
        targets.append(data[i+context_length:i+context_length+horizon])
    return np.array(windows), np.array(targets)


def train_and_evaluate(model, train_loader, val_loader, test_loader, device, epochs=30, lr=1e-3):
    """Train model and return test metrics."""
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    best_val_mse = float('inf')
    best_state = None
    
    for epoch in range(epochs):
        # Train
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = nn.MSELoss()(pred, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
            optimizer.step()
        
        # Validate
        model.eval()
        val_mse = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                pred = model(batch_x)
                val_mse += nn.MSELoss()(pred, batch_y).item()
        val_mse /= len(val_loader)
        
        scheduler.step(val_mse)
        
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    
    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)
    
    # Test
    model.eval()
    test_mse = 0
    test_mae = 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            pred = model(batch_x)
            test_mse += nn.MSELoss()(pred, batch_y).item()
            test_mae += nn.L1Loss()(pred, batch_y).item()
    test_mse /= len(test_loader)
    test_mae /= len(test_loader)
    
    return test_mse, test_mae


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seeds = [42, 123, 456]
    
    dataset = 'etth1'
    context_length = 96
    horizon = 96
    
    # Load data once
    train_data, _, n_features = load_adapts_dataset(
        dataset, context_length, horizon, split='train', normalize=False
    )
    val_data, _, _ = load_adapts_dataset(
        dataset, context_length, horizon, split='val', normalize=False
    )
    test_data, _, _ = load_adapts_dataset(
        dataset, context_length, horizon, split='test', normalize=False
    )
    
    scaler = FeatureScaler(mode='standard')
    scaler.fit(train_data)
    train_scaled = scaler.transform(train_data)
    val_scaled = scaler.transform(val_data)
    test_scaled = scaler.transform(test_data)
    
    stride = 10
    train_windows, train_targets = create_windows(train_scaled, context_length, horizon, stride)
    val_windows, val_targets = create_windows(val_scaled, context_length, horizon, stride)
    test_windows, test_targets = create_windows(test_scaled, context_length, horizon, stride=1)
    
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
    
    results = {'baseline': [], 'hyp_head': []}
    
    for seed in seeds:
        print(f"\n{'='*70}")
        print(f"Seed: {seed}")
        print(f"{'='*70}")
        
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Baseline
        print("\nTraining baseline...")
        torch.manual_seed(seed)
        baseline = MomentAdapterModel(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
            adapter_name='no_adapter'
        ).to(device)
        
        mse, mae = train_and_evaluate(
            baseline, train_loader, val_loader, test_loader, device, epochs=30
        )
        results['baseline'].append({'mse': mse, 'mae': mae})
        print(f"Baseline: MSE={mse:.4f}, MAE={mae:.4f}")
        
        # HypHead
        print("\nTraining hyp_head...")
        torch.manual_seed(seed)
        hyp_model = HypHeadModel(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
            d_model=512,
            n_layers=2,
            curvature=1.0,
        ).to(device)
        
        mse, mae = train_and_evaluate(
            hyp_model, train_loader, val_loader, test_loader, device, epochs=30
        )
        results['hyp_head'].append({'mse': mse, 'mae': mae})
        print(f"HypHead: MSE={mse:.4f}, MAE={mae:.4f}")
    
    # Compute statistics
    baseline_mse = [r['mse'] for r in results['baseline']]
    baseline_mae = [r['mae'] for r in results['baseline']]
    hyp_mse = [r['mse'] for r in results['hyp_head']]
    hyp_mae = [r['mae'] for r in results['hyp_head']]
    
    print("\n" + "="*70)
    print("Multi-Seed Results")
    print("="*70)
    print(f"Baseline MSE: {np.mean(baseline_mse):.4f} ± {np.std(baseline_mse):.4f}")
    print(f"Baseline MAE: {np.mean(baseline_mae):.4f} ± {np.std(baseline_mae):.4f}")
    print(f"HypHead MSE:  {np.mean(hyp_mse):.4f} ± {np.std(hyp_mse):.4f}")
    print(f"HypHead MAE:  {np.mean(hyp_mae):.4f} ± {np.std(hyp_mae):.4f}")
    
    mse_improvement = (np.mean(baseline_mse) - np.mean(hyp_mse)) / np.mean(baseline_mse) * 100
    mae_improvement = (np.mean(baseline_mae) - np.mean(hyp_mae)) / np.mean(baseline_mae) * 100
    
    print(f"\nMSE Improvement: {mse_improvement:+.2f}%")
    print(f"MAE Improvement: {mae_improvement:+.2f}%")
    
    # Save results
    output_file = Path('results') / 'hyp_head_multiseed.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()
