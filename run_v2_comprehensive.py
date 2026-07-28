"""Comprehensive validation of V2-B (No Aggregation) Hyperbolic Head.

Tests:
- Multi-horizon: 96, 192, 336, 720
- Multi-seed: 42, 123, 456
- Multi-dataset: ETTh1, Weather, ExchangeRate
- Comparison: V2-B vs Baseline (no adapter)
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
        
        scheduler.step(val_mse)
        
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            break
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, best_val_mse, val_mae


def run_single_experiment(dataset, context_length, horizon, seed, model_type='baseline'):
    """Run a single experiment."""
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
        model = MomentAdapterModel(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
            adapter_name='no_adapter'
        ).to(device)
    elif model_type == 'v2_no_aggregation':
        model = HypHeadV2Model(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
            head_version='no_aggregation',
            d_model=512,
            n_layers=2,
            curvature=1.0,
            fixed_curvature=True
        ).to(device)
    
    # Train
    model, best_val_mse, val_mae = train_model(
        model, train_loader, val_loader, device, epochs=30
    )
    
    # Test
    test_mse, test_mae = evaluate(model, test_loader, device)
    
    return {
        'test_mse': test_mse,
        'test_mae': test_mae,
        'val_mse': best_val_mse,
        'val_mae': val_mae,
        'trainable': model.count_trainable()
    }


def main():
    """Run comprehensive validation experiments."""
    print("="*70)
    print("COMPREHENSIVE V2-B VALIDATION")
    print("="*70)
    
    # Configuration
    datasets = ['etth1', 'weather', 'exchangerate']
    horizons = [96, 192, 336, 720]
    seeds = [42, 123, 456]
    context_length = 96
    
    results = {}
    
    for dataset in datasets:
        results[dataset] = {}
        
        for horizon in horizons:
            print(f"\n{'='*70}")
            print(f"Dataset: {dataset.upper()}, Horizon: {horizon}")
            print(f"{'='*70}")
            
            results[dataset][horizon] = {
                'baseline': {'test_mse': [], 'test_mae': []},
                'v2_no_aggregation': {'test_mse': [], 'test_mae': []}
            }
            
            # Run 3 seeds for each model
            for seed in seeds:
                print(f"\nSeed {seed}:")
                
                # Baseline
                print(f"  Training baseline...")
                try:
                    baseline_result = run_single_experiment(
                        dataset, context_length, horizon, seed, 'baseline'
                    )
                    results[dataset][horizon]['baseline']['test_mse'].append(baseline_result['test_mse'])
                    results[dataset][horizon]['baseline']['test_mae'].append(baseline_result['test_mae'])
                    print(f"    MSE={baseline_result['test_mse']:.4f}, MAE={baseline_result['test_mae']:.4f}")
                except Exception as e:
                    print(f"    Error: {e}")
                    results[dataset][horizon]['baseline']['test_mse'].append(None)
                    results[dataset][horizon]['baseline']['test_mae'].append(None)
                
                # V2-B
                print(f"  Training V2-B...")
                try:
                    v2_result = run_single_experiment(
                        dataset, context_length, horizon, seed, 'v2_no_aggregation'
                    )
                    results[dataset][horizon]['v2_no_aggregation']['test_mse'].append(v2_result['test_mse'])
                    results[dataset][horizon]['v2_no_aggregation']['test_mae'].append(v2_result['test_mae'])
                    print(f"    MSE={v2_result['test_mse']:.4f}, MAE={v2_result['test_mae']:.4f}")
                except Exception as e:
                    print(f"    Error: {e}")
                    results[dataset][horizon]['v2_no_aggregation']['test_mse'].append(None)
                    results[dataset][horizon]['v2_no_aggregation']['test_mae'].append(None)
            
            # Compute statistics
            for model_type in ['baseline', 'v2_no_aggregation']:
                mse_list = [x for x in results[dataset][horizon][model_type]['test_mse'] if x is not None]
                mae_list = [x for x in results[dataset][horizon][model_type]['test_mae'] if x is not None]
                
                if mse_list:
                    results[dataset][horizon][model_type]['mean_mse'] = np.mean(mse_list)
                    results[dataset][horizon][model_type]['std_mse'] = np.std(mse_list)
                    results[dataset][horizon][model_type]['mean_mae'] = np.mean(mae_list)
                    results[dataset][horizon][model_type]['std_mae'] = np.std(mae_list)
                else:
                    results[dataset][horizon][model_type]['mean_mse'] = None
                    results[dataset][horizon][model_type]['std_mse'] = None
                    results[dataset][horizon][model_type]['mean_mae'] = None
                    results[dataset][horizon][model_type]['std_mae'] = None
            
            # Print summary
            baseline_mse = results[dataset][horizon]['baseline']['mean_mse']
            v2_mse = results[dataset][horizon]['v2_no_aggregation']['mean_mse']
            
            if baseline_mse and v2_mse:
                improvement = (baseline_mse - v2_mse) / baseline_mse * 100
                print(f"\nSummary:")
                print(f"  Baseline: {baseline_mse:.4f} ± {results[dataset][horizon]['baseline']['std_mse']:.4f}")
                print(f"  V2-B:     {v2_mse:.4f} ± {results[dataset][horizon]['v2_no_aggregation']['std_mse']:.4f}")
                print(f"  Improvement: {improvement:+.2f}%")
    
    # Save results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / 'v2_comprehensive_validation.json'
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*70}")
    
    # Print final summary table
    print("\n" + "="*70)
    print("FINAL VALIDATION SUMMARY")
    print("="*70)
    print(f"{'Dataset':<15} {'Horizon':<10} {'Baseline MSE':<20} {'V2-B MSE':<20} {'Improvement':<12}")
    print("-"*70)
    
    for dataset in datasets:
        for horizon in horizons:
            baseline_mse = results[dataset][horizon]['baseline']['mean_mse']
            baseline_std = results[dataset][horizon]['baseline']['std_mse']
            v2_mse = results[dataset][horizon]['v2_no_aggregation']['mean_mse']
            v2_std = results[dataset][horizon]['v2_no_aggregation']['std_mse']
            
            if baseline_mse and v2_mse:
                improvement = (baseline_mse - v2_mse) / baseline_mse * 100
                baseline_str = f"{baseline_mse:.4f}±{baseline_std:.4f}"
                v2_str = f"{v2_mse:.4f}±{v2_std:.4f}"
                imp_str = f"{improvement:+.2f}%"
            else:
                baseline_str = "N/A"
                v2_str = "N/A"
                imp_str = "N/A"
            
            print(f"{dataset:<15} {horizon:<10} {baseline_str:<20} {v2_str:<20} {imp_str:<12}")
    
    # Count successes
    successes = 0
    total = 0
    
    for dataset in datasets:
        for horizon in horizons:
            baseline_mse = results[dataset][horizon]['baseline']['mean_mse']
            v2_mse = results[dataset][horizon]['v2_no_aggregation']['mean_mse']
            
            if baseline_mse and v2_mse:
                total += 1
                if v2_mse < baseline_mse:
                    successes += 1
    
    print(f"\nOverall: {successes}/{total} configurations improved ({successes/total*100:.1f}%)")


if __name__ == '__main__':
    main()
