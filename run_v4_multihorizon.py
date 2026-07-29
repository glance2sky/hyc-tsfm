"""Multi-horizon V4-hybrid vs V2-B comparison on ETTh1.
Quick single-seed test across all 4 horizons.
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
from src.hyp_head_v2 import HypHeadV2Model
from src.v4_hyp_residual_head import V4Model


def create_windows(data, context_length, horizon, stride=1):
    windows, targets = [], []
    for i in range(0, len(data) - context_length - horizon + 1, stride):
        windows.append(data[i:i+context_length])
        targets.append(data[i+context_length:i+context_length+horizon])
    return np.array(windows), np.array(targets)


def train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0; n = 0
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        loss = nn.MSELoss()(model(bx), by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        optimizer.step()
        total += loss.item(); n += 1
    return total / max(n, 1)


def evaluate(model, loader, device):
    model.eval()
    mse_t, mae_t, n = 0, 0, 0
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            p = model(bx)
            mse_t += nn.MSELoss()(p, by).item()
            mae_t += nn.L1Loss()(p, by).item()
            n += 1
    return mse_t / max(n, 1), mae_t / max(n, 1)


def train_and_eval(model, train_dl, val_dl, test_dl, device, epochs=30, lr=1e-3, patience=5):
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', 0.5, 3)
    best_mse = float('inf'); best_st = None; wait = 0
    
    for ep in range(epochs):
        tl = train_epoch(model, train_dl, opt, device)
        vm, _ = evaluate(model, val_dl, device)
        sched.step(vm)
        if vm < best_mse:
            best_mse = vm
            best_st = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            break
    if best_st: model.load_state_dict(best_st)
    return evaluate(model, test_dl, device)


def run(model_type, dataset, ctx, horizon, seed, **kw):
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    tr, _, nf = load_adapts_dataset(dataset, ctx, horizon, 'train', normalize=False)
    vl, _, _ = load_adapts_dataset(dataset, ctx, horizon, 'val', normalize=False)
    te, _, _ = load_adapts_dataset(dataset, ctx, horizon, 'test', normalize=False)
    
    sc = FeatureScaler('standard'); sc.fit(tr)
    s = 10
    tw, tt = create_windows(sc.transform(tr), ctx, horizon, s)
    vw, vt = create_windows(sc.transform(vl), ctx, horizon, s)
    tsw, tst = create_windows(sc.transform(te), ctx, horizon, 1)
    
    bs = 32
    tr_dl = DataLoader(TensorDataset(torch.tensor(tw, dtype=torch.float32), torch.tensor(tt, dtype=torch.float32)), bs, shuffle=True)
    vl_dl = DataLoader(TensorDataset(torch.tensor(vw, dtype=torch.float32), torch.tensor(vt, dtype=torch.float32)), bs)
    te_dl = DataLoader(TensorDataset(torch.tensor(tsw, dtype=torch.float32), torch.tensor(tst, dtype=torch.float32)), bs)
    
    rd = kw.get('reduced_dim', 128)
    nl = kw.get('n_layers', 2)
    
    if model_type == 'v2_no_aggregation':
        m = HypHeadV2Model(n_features=nf, context_length=ctx, horizon=horizon,
                           head_version='no_aggregation', d_model=512, fixed_curvature=True).to(device)
    elif model_type == 'v4_hybrid':
        m = V4Model(n_features=nf, context_length=ctx, horizon=horizon,
                    d_model=512, reduced_dim=rd, n_layers=nl,
                    head_variant='hybrid').to(device)
    else:
        raise ValueError(f"Unknown: {model_type}")
    
    mse, mae = train_and_eval(m, tr_dl, vl_dl, te_dl, device)
    return {'test_mse': mse, 'test_mae': mae, 'params': m.count_trainable()}


def main():
    print("=" * 70)
    print("V4-hybrid vs V2-B: Multi-horizon ETTh1")
    print("=" * 70)
    
    dataset = 'ETTh1'
    ctx = 96
    seed = 42
    horizons = [96, 192, 336, 720]
    
    # Also try different reduced_dims for V4-hybrid
    v4_configs = [
        ('v4_hybrid_rd64', {'reduced_dim': 64, 'n_layers': 2}),
        ('v4_hybrid_rd128', {'reduced_dim': 128, 'n_layers': 2}),
        ('v4_hybrid_rd128_L3', {'reduced_dim': 128, 'n_layers': 3}),
    ]
    
    results = {}
    
    for hz in horizons:
        print(f"\n{'='*50}")
        print(f"Horizon: {hz}")
        print(f"{'='*50}")
        results[str(hz)] = {}
        
        # V2-B
        print(f"\n--- V2-B ---")
        r = run('v2_no_aggregation', dataset, ctx, hz, seed)
        results[str(hz)]['v2b'] = r
        print(f"  MSE={r['test_mse']:.4f}, MAE={r['test_mae']:.4f}, params={r['params']:,}")
        
        # V4 variants
        for label, kw in v4_configs:
            print(f"\n--- {label} ---")
            try:
                r = run('v4_hybrid', dataset, ctx, hz, seed, **kw)
                results[str(hz)][label] = r
                v2_mse = results[str(hz)]['v2b']['test_mse']
                imp = (v2_mse - r['test_mse']) / v2_mse * 100
                print(f"  MSE={r['test_mse']:.4f}, MAE={r['test_mae']:.4f}, params={r['params']:,}, vs V2-B: {imp:+.2f}%")
            except Exception as e:
                import traceback
                print(f"  Error: {e}")
                traceback.print_exc()
                results[str(hz)][label] = {'test_mse': None}
    
    # Save
    out = Path('results/v4_multihorizon.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Summary table
    print(f"\n{'='*70}")
    print("SUMMARY TABLE")
    print(f"{'='*70}")
    
    header = f"{'Horizon':<8} {'V2-B MSE':<12}"
    for label, _ in v4_configs:
        header += f" {label:<16}"
    print(header)
    print("-" * 70)
    
    for hz in horizons:
        h = str(hz)
        v2_mse = results[h]['v2b']['test_mse']
        row = f"{hz:<8} {v2_mse:<12.4f}"
        for label, _ in v4_configs:
            r = results[h].get(label, {})
            mse = r.get('test_mse')
            if mse:
                imp = (v2_mse - mse) / v2_mse * 100
                row += f" {mse:.4f}({imp:+.1f}%){' ':<6}"
            else:
                row += f" {'N/A':<16}"
        print(row)
    
    print(f"\nSaved to: {out}")


if __name__ == '__main__':
    main()
