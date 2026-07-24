"""Comprehensive experiment: Hyperbolic Head across datasets and horizons."""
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
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    best_val_mse = float('inf')
    best_state = None
    
    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = nn.MSELoss()(pred, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
            optimizer.step()
        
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


def run_config(dataset, ctx, hz, seeds=[42, 123]):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_data, _, n_features = load_adapts_dataset(
        dataset, ctx, hz, split='train', normalize=False
    )
    val_data, _, _ = load_adapts_dataset(
        dataset, ctx, hz, split='val', normalize=False
    )
    test_data, _, _ = load_adapts_dataset(
        dataset, ctx, hz, split='test', normalize=False
    )
    
    scaler = FeatureScaler(mode='standard')
    scaler.fit(train_data)
    train_scaled = scaler.transform(train_data)
    val_scaled = scaler.transform(val_data)
    test_scaled = scaler.transform(test_data)
    
    stride = 10
    train_windows, train_targets = create_windows(train_scaled, ctx, hz, stride)
    val_windows, val_targets = create_windows(val_scaled, ctx, hz, stride)
    test_windows, test_targets = create_windows(test_scaled, ctx, hz, stride=1)
    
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
    
    baseline_results = []
    hyp_results = []
    
    for seed in seeds:
        print(f"  Seed {seed}: ", end='', flush=True)
        
        torch.manual_seed(seed)
        np.random.seed(seed)
        baseline = MomentAdapterModel(
            n_features=n_features, context_length=ctx, horizon=hz, adapter_name='no_adapter'
        ).to(device)
        baseline_mse = train_and_evaluate(baseline, train_loader, val_loader, test_loader, device, epochs=30)
        baseline_results.append(baseline_mse)
        print(f"baseline={baseline_mse:.4f}, ", end='', flush=True)
        
        torch.manual_seed(seed)
        hyp = HypHeadModel(
            n_features=n_features, context_length=ctx, horizon=hz, d_model=512, n_layers=2, curvature=1.0
        ).to(device)
        hyp_mse = train_and_evaluate(hyp, train_loader, val_loader, test_loader, device, epochs=30)
        hyp_results.append(hyp_mse)
        print(f"hyp={hyp_mse:.4f}")
    
    return {
        'dataset': dataset,
        'ctx': ctx,
        'hz': hz,
        'n_features': n_features,
        'baseline_mean': np.mean(baseline_results),
        'baseline_std': np.std(baseline_results),
        'baseline_results': baseline_results,
        'hyp_mean': np.mean(hyp_results),
        'hyp_std': np.std(hyp_results),
        'hyp_results': hyp_results,
        'improvement': (np.mean(baseline_results) - np.mean(hyp_results)) / np.mean(baseline_results) * 100,
        'baseline_params': 589920,
        'hyp_params': 165325
    }


def main():
    configs = [
        ('etth1', 96, 96),
        ('etth1', 96, 192),
        ('etth1', 96, 336),
        ('weather', 96, 96),
    ]
    
    results = []
    
    for dataset, ctx, hz in configs:
        print(f"\n{'='*70}")
        print(f"Config: {dataset}, ctx={ctx}, hz={hz}")
        print(f"{'='*70}")
        
        result = run_config(dataset, ctx, hz, seeds=[42, 123])
        results.append(result)
        
        print(f"Baseline: {result['baseline_mean']:.4f} ± {result['baseline_std']:.4f}")
        print(f"HypHead:  {result['hyp_mean']:.4f} ± {result['hyp_std']:.4f}")
        print(f"Improvement: {result['improvement']:+.2f}%")
    
    # Summary table
    print("\n" + "="*70)
    print("COMPREHENSIVE RESULTS")
    print("="*70)
    print(f"{'Dataset':<12} {'Hz':<6} {'Baseline':<12} {'HypHead':<12} {'Improve':<10} {'Params':<10}")
    print("-"*70)
    for r in results:
        print(f"{r['dataset']:<12} {r['hz']:<6} {r['baseline_mean']:.4f}±{r['baseline_std']:.3f}  {r['hyp_mean']:.4f}±{r['hyp_std']:.3f}  {r['improvement']:+.2f}%    {r['hyp_params']:,}")
    
    # Overall statistics
    improvements = [r['improvement'] for r in results]
    print(f"\nAverage improvement: {np.mean(improvements):+.2f}%")
    print(f"Best improvement: {max(improvements):+.2f}%")
    print(f"Worst improvement: {min(improvements):+.2f}%")
    print(f"Wins: {sum(1 for i in improvements if i > 0)}/{len(improvements)}")
    
    output_file = Path('results') / 'hyp_head_comprehensive.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()
