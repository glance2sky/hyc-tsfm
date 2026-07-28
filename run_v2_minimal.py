"""Minimal validation: ETTh1 horizon 96 with 3 seeds for statistical significance."""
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
    windows, targets = [], []
    for i in range(0, len(data) - context_length - horizon + 1, stride):
        windows.append(data[i:i+context_length])
        targets.append(data[i+context_length:i+context_length+horizon])
    return np.array(windows), np.array(targets)


def train_epoch(model, train_loader, optimizer, device):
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


def main():
    print("="*70)
    print("MINIMAL VALIDATION: ETTh1, Horizon 96, 3 Seeds")
    print("="*70)
    
    dataset = 'etth1'
    context_length = 96
    horizon = 96
    seeds = [42, 123, 456]
    
    results = {
        'baseline': {'test_mse': [], 'test_mae': []},
        'v2_no_aggregation': {'test_mse': [], 'test_mae': []}
    }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data once
    print("\nLoading data...")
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
    
    print(f"Train: {len(train_windows)}, Val: {len(val_windows)}, Test: {len(test_windows)}")
    
    # Run experiments
    for seed in seeds:
        print(f"\n{'='*70}")
        print(f"Seed {seed}")
        print(f"{'='*70}")
        
        # Baseline
        print("\nBaseline:")
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        model_baseline = MomentAdapterModel(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
            adapter_name='no_adapter'
        ).to(device)
        
        print(f"  Trainable params: {model_baseline.count_trainable():,}")
        model_baseline, val_mse, val_mae = train_model(
            model_baseline, train_loader, val_loader, device, epochs=30
        )
        test_mse, test_mae = evaluate(model_baseline, test_loader, device)
        
        results['baseline']['test_mse'].append(test_mse)
        results['baseline']['test_mae'].append(test_mae)
        print(f"  Test MSE: {test_mse:.4f}, MAE: {test_mae:.4f}")
        
        # V2-B
        print("\nV2-B (No Aggregation):")
        torch.manual_seed(seed)
        np.random.seed(seed)
        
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
        
        print(f"  Trainable params: {model_v2.count_trainable():,}")
        model_v2, val_mse, val_mae = train_model(
            model_v2, train_loader, val_loader, device, epochs=30
        )
        test_mse, test_mae = evaluate(model_v2, test_loader, device)
        
        results['v2_no_aggregation']['test_mse'].append(test_mse)
        results['v2_no_aggregation']['test_mae'].append(test_mae)
        print(f"  Test MSE: {test_mse:.4f}, MAE: {test_mae:.4f}")
    
    # Compute statistics
    for model_type in ['baseline', 'v2_no_aggregation']:
        results[model_type]['mean_mse'] = np.mean(results[model_type]['test_mse'])
        results[model_type]['std_mse'] = np.std(results[model_type]['test_mse'])
        results[model_type]['mean_mae'] = np.mean(results[model_type]['test_mae'])
        results[model_type]['std_mae'] = np.std(results[model_type]['test_mae'])
    
    # Save results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / 'v2_minimal_validation.json'
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*70}")
    
    # Print summary
    baseline_mse = results['baseline']['mean_mse']
    baseline_std = results['baseline']['std_mse']
    v2_mse = results['v2_no_aggregation']['mean_mse']
    v2_std = results['v2_no_aggregation']['std_mse']
    
    improvement = (baseline_mse - v2_mse) / baseline_mse * 100
    
    print("\n" + "="*70)
    print("STATISTICAL VALIDATION SUMMARY")
    print("="*70)
    print(f"Dataset: ETTh1, Context: {context_length}, Horizon: {horizon}")
    print(f"Seeds: {seeds}")
    print()
    print(f"Baseline MSE: {baseline_mse:.4f} ± {baseline_std:.4f}")
    print(f"V2-B MSE:     {v2_mse:.4f} ± {v2_std:.4f}")
    print(f"Improvement:  {improvement:+.2f}%")
    print()
    print(f"Baseline MAE: {results['baseline']['mean_mae']:.4f} ± {results['baseline']['std_mae']:.4f}")
    print(f"V2-B MAE:     {results['v2_no_aggregation']['mean_mae']:.4f} ± {results['v2_no_aggregation']['std_mae']:.4f}")
    print()
    
    # Individual seed results
    print("Individual seed results:")
    for i, seed in enumerate(seeds):
        b_mse = results['baseline']['test_mse'][i]
        v_mse = results['v2_no_aggregation']['test_mse'][i]
        imp = (b_mse - v_mse) / b_mse * 100
        print(f"  Seed {seed}: Baseline {b_mse:.4f}, V2-B {v_mse:.4f}, Improvement {imp:+.2f}%")


if __name__ == '__main__':
    main()
