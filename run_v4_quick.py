"""Quick validation: V4 Hyperbolic Residual vs V2-B vs Baseline.

ETTh1, ctx=96, horizons=[96,192], seed=42.
Tests: baseline, V2-B, V4-per-horizon, V4-shared, V4-hybrid.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset
from src.preprocessing import FeatureScaler
from src.moment_adapter import MomentAdapterModel
from src.hyp_head_v2 import HypHeadV2Model
from src.v4_hyp_residual_head import V4Model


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
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        pred = model(batch_x)
        loss = nn.MSELoss()(pred, batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def evaluate(model, loader, device):
    model.eval()
    total_mse, total_mae, n = 0, 0, 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            pred = model(batch_x)
            total_mse += nn.MSELoss()(pred, batch_y).item()
            total_mae += nn.L1Loss()(pred, batch_y).item()
            n += 1
    return total_mse / max(n, 1), total_mae / max(n, 1)


def train_model(model, train_dl, val_dl, device, epochs=30, lr=1e-3, patience=5):
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    best_mse = float('inf')
    best_state = None
    wait = 0
    
    for ep in range(epochs):
        t0 = time.time()
        train_loss = train_epoch(model, train_dl, optimizer, device)
        val_mse, val_mae = evaluate(model, val_dl, device)
        scheduler.step(val_mse)
        
        if val_mse < best_mse:
            best_mse = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        
        if ep % 5 == 0 or ep == epochs-1 or wait >= patience-1:
            print(f"    Ep {ep:2d}: loss={train_loss:.4f}, val_mse={val_mse:.4f}, t={time.time()-t0:.1f}s")
        if wait >= patience:
            print(f"    Early stop ep {ep}")
            break
    
    if best_state:
        model.load_state_dict(best_state)
    return model, best_mse


def run_exp(model_type, dataset, ctx, horizon, seed, **kwargs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_data, _, n_feat = load_adapts_dataset(dataset, ctx, horizon, 'train', normalize=False)
    val_data, _, _ = load_adapts_dataset(dataset, ctx, horizon, 'val', normalize=False)
    test_data, _, _ = load_adapts_dataset(dataset, ctx, horizon, 'test', normalize=False)
    
    scaler = FeatureScaler(mode='standard')
    scaler.fit(train_data)
    
    stride = 10
    tw, tt = create_windows(scaler.transform(train_data), ctx, horizon, stride)
    vw, vt = create_windows(scaler.transform(val_data), ctx, horizon, stride)
    tsw, tst = create_windows(scaler.transform(test_data), ctx, horizon, 1)
    
    bs = 32
    train_dl = DataLoader(TensorDataset(torch.tensor(tw, dtype=torch.float32),
                                         torch.tensor(tt, dtype=torch.float32)), bs, shuffle=True)
    val_dl = DataLoader(TensorDataset(torch.tensor(vw, dtype=torch.float32),
                                       torch.tensor(vt, dtype=torch.float32)), bs)
    test_dl = DataLoader(TensorDataset(torch.tensor(tsw, dtype=torch.float32),
                                        torch.tensor(tst, dtype=torch.float32)), bs)
    
    rd = kwargs.get('reduced_dim', 64)
    nl = kwargs.get('n_layers', 2)
    
    if model_type == 'baseline':
        model = MomentAdapterModel(n_features=n_feat, context_length=ctx, horizon=horizon).to(device)
    elif model_type == 'v2_no_aggregation':
        model = HypHeadV2Model(n_features=n_feat, context_length=ctx, horizon=horizon,
                               head_version='no_aggregation', d_model=512, fixed_curvature=True).to(device)
    elif model_type.startswith('v4_'):
        variant = model_type.replace('v4_', '')
        model = V4Model(n_features=n_feat, context_length=ctx, horizon=horizon,
                        d_model=512, reduced_dim=rd, n_layers=nl,
                        head_variant=variant).to(device)
    else:
        raise ValueError(f"Unknown: {model_type}")
    
    print(f"  [{model_type}] params={model.count_trainable():,}")
    
    t0 = time.time()
    model, best_val = train_model(model, train_dl, val_dl, device)
    test_mse, test_mae = evaluate(model, test_dl, device)
    
    return {
        'test_mse': test_mse, 'test_mae': test_mae,
        'params': model.count_trainable(), 'time': time.time() - t0,
    }


def main():
    print("=" * 70)
    print("V4 Hyperbolic Residual - Quick Validation")
    print("=" * 70)
    
    dataset = 'ETTh1'
    ctx = 96
    seed = 42
    reduced_dim = 64
    n_layers = 2
    
    configs = [
        ('baseline', {}),
        ('v2_no_aggregation', {}),
        ('v4_per_horizon', {'reduced_dim': reduced_dim, 'n_layers': n_layers}),
        ('v4_shared', {'reduced_dim': reduced_dim, 'n_layers': n_layers}),
        ('v4_hybrid', {'reduced_dim': reduced_dim, 'n_layers': n_layers}),
    ]
    
    results = {}
    
    for horizon in [96, 192]:
        print(f"\n{'='*50}")
        print(f"HORIZON = {horizon}")
        print(f"{'='*50}")
        results[str(horizon)] = {}
        
        for label, extra in configs:
            print(f"\n--- {label} ---")
            try:
                r = run_exp(label, dataset, ctx, horizon, seed, **extra)
                results[str(horizon)][label] = r
                print(f"  Test MSE={r['test_mse']:.4f}, MAE={r['test_mae']:.4f}, t={r['time']:.1f}s")
            except Exception as e:
                import traceback
                print(f"  Error: {e}")
                traceback.print_exc()
                results[str(horizon)][label] = {'test_mse': None}
    
    # Save
    out = Path('results/v4_quick_validation.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    
    for horizon in [96, 192]:
        h = str(horizon)
        bl = results[h].get('baseline', {}).get('test_mse')
        print(f"\nHorizon {horizon} (baseline MSE={bl:.4f}):")
        print(f"  {'Model':<25} {'MSE':<10} {'vs BL':<10} {'vs V2B':<10}")
        print(f"  {'-'*55}")
        
        v2_mse = results[h].get('v2_no_aggregation', {}).get('test_mse')
        
        for label, _ in configs:
            r = results[h].get(label, {})
            mse = r.get('test_mse')
            if mse is None:
                print(f"  {label:<25} {'N/A'}")
                continue
            
            vs_bl = (bl - mse) / bl * 100 if bl else 0
            vs_v2 = (v2_mse - mse) / v2_mse * 100 if v2_mse else 0
            
            print(f"  {label:<25} {mse:<10.4f} {vs_bl:>+8.2f}% {vs_v2:>+8.2f}%")
    
    print(f"\nSaved to: {out}")


if __name__ == '__main__':
    main()
