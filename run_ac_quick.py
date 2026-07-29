"""Quick single-config validation of Adaptive Curvature V3.

ETTh1, context=96, horizon=96, seed=42.
Compares: Baseline vs V2-B vs V3(no aux) vs V3(geo+smooth).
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
from src.adaptive_curvature_head import (
    AdaptiveCurvatureModel, adaptive_curvature_loss
)


def create_windows(data, context_length, horizon, stride=1):
    windows, targets = [], []
    for i in range(0, len(data) - context_length - horizon + 1, stride):
        windows.append(data[i:i+context_length])
        targets.append(data[i+context_length:i+context_length+horizon])
    return np.array(windows), np.array(targets)


def train_epoch_v3(model, train_loader, optimizer, device, alpha_geo=0.1, alpha_smooth=0.01):
    model.train()
    total_loss = 0
    total_mse = 0
    n_batches = 0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        forecast, hyp_reps, curvatures = model(batch_x, return_hyp=True)
        total, mse_val, geo, smooth = adaptive_curvature_loss(
            forecast, batch_y, hyp_reps, curvatures,
            alpha_geodesic=alpha_geo, alpha_smooth=alpha_smooth
        )
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += total.item()
        total_mse += mse_val
        n_batches += 1
    return total_loss / max(n_batches, 1), total_mse / max(n_batches, 1)


def train_epoch_std(model, train_loader, optimizer, device):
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
    total_mse = 0
    total_mae = 0
    n_batches = 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            pred = model(batch_x)
            total_mse += nn.MSELoss()(pred, batch_y).item()
            total_mae += nn.L1Loss()(pred, batch_y).item()
            n_batches += 1
    return total_mse / max(n_batches, 1), total_mae / max(n_batches, 1)


def train_model(model, train_loader, val_loader, device, epochs=30, lr=1e-3,
                patience=5, is_v3=False, alpha_geo=0.1, alpha_smooth=0.01):
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    best_val_mse = float('inf')
    best_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        t0 = time.time()
        if is_v3:
            train_loss, train_mse = train_epoch_v3(
                model, train_loader, optimizer, device, alpha_geo, alpha_smooth
            )
        else:
            train_loss = train_epoch_std(model, train_loader, optimizer, device)
            train_mse = train_loss
        
        val_mse, val_mae = evaluate(model, val_loader, device)
        scheduler.step(val_mse)
        
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        elapsed = time.time() - t0
        if epoch % 5 == 0 or epoch == epochs - 1 or patience_counter >= patience - 1:
            print(f"    Epoch {epoch:2d}: train_mse={train_mse:.4f}, val_mse={val_mse:.4f}, "
                  f"time={elapsed:.1f}s")
        
        if patience_counter >= patience:
            print(f"    Early stop at epoch {epoch}")
            break
    
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_mse


def run_experiment(model_type, dataset, context_length, horizon, seed,
                   reduced_dim=64, alpha_geo=0.1, alpha_smooth=0.01):
    """Run one experiment, return test metrics."""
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
    
    scaler = FeatureScaler(mode='standard')
    scaler.fit(train_data)
    train_s = scaler.transform(train_data)
    val_s = scaler.transform(val_data)
    test_s = scaler.transform(test_data)
    
    stride = 10
    tw, tt = create_windows(train_s, context_length, horizon, stride)
    vw, vt = create_windows(val_s, context_length, horizon, stride)
    tsw, tst = create_windows(test_s, context_length, horizon, stride=1)
    
    bs = 32
    train_dl = DataLoader(TensorDataset(torch.tensor(tw, dtype=torch.float32),
                                         torch.tensor(tt, dtype=torch.float32)),
                           batch_size=bs, shuffle=True)
    val_dl = DataLoader(TensorDataset(torch.tensor(vw, dtype=torch.float32),
                                       torch.tensor(vt, dtype=torch.float32)),
                         batch_size=bs)
    test_dl = DataLoader(TensorDataset(torch.tensor(tsw, dtype=torch.float32),
                                        torch.tensor(tst, dtype=torch.float32)),
                          batch_size=bs)
    
    # Build model
    is_v3 = False
    if model_type == 'baseline':
        model = MomentAdapterModel(
            n_features=n_features, context_length=context_length, horizon=horizon,
        ).to(device)
    elif model_type == 'v2_no_aggregation':
        model = HypHeadV2Model(
            n_features=n_features, context_length=context_length,
            horizon=horizon, head_version='no_aggregation',
            d_model=512, fixed_curvature=True,
        ).to(device)
    elif model_type == 'v3_adaptive':
        model = AdaptiveCurvatureModel(
            n_features=n_features, context_length=context_length, horizon=horizon, reduced_dim=reduced_dim,
        ).to(device)
        is_v3 = True
    else:
        raise ValueError(f"Unknown: {model_type}")
    
    print(f"  [{model_type}] params={model.count_trainable():,}")
    
    # Train
    t0 = time.time()
    model, best_val_mse = train_model(
        model, train_dl, val_dl, device,
        epochs=30, lr=1e-3, patience=5,
        is_v3=is_v3, alpha_geo=alpha_geo, alpha_smooth=alpha_smooth,
    )
    train_time = time.time() - t0
    
    # Test
    test_mse, test_mae = evaluate(model, test_dl, device)
    
    # Curvature info for V3
    curv_info = None
    if is_v3:
        curvs = model.head.get_curvatures().detach().cpu().numpy()
        curv_info = {
            'min': float(curvs.min()), 'max': float(curvs.max()),
            'mean': float(curvs.mean()),
            'first5': curvs[:5].tolist(), 'last5': curvs[-5:].tolist(),
        }
    
    return {
        'test_mse': test_mse, 'test_mae': test_mae,
        'val_mse': best_val_mse,
        'params': model.count_trainable(),
        'train_time': train_time,
        'curvature': curv_info,
    }


def main():
    print("=" * 70)
    print("Adaptive Curvature V3 - Quick Validation (ETTh1, hz=96)")
    print("=" * 70)
    
    dataset = 'ETTh1'
    ctx = 96
    horizon = 96
    seed = 42
    reduced_dim = 64
    
    results = {}
    
    configs = [
        ('baseline', {}),
        ('v2_no_aggregation', {}),
        ('v3_no_aux', {'alpha_geo': 0.0, 'alpha_smooth': 0.0}),
        ('v3_geo+smooth', {'alpha_geo': 0.1, 'alpha_smooth': 0.01}),
        ('v3_geo_only', {'alpha_geo': 0.5, 'alpha_smooth': 0.0}),
    ]
    
    for label, extra in configs:
        mt = 'v3_adaptive' if label.startswith('v3') else label
        print(f"\n--- {label} ---")
        try:
            r = run_experiment(
                mt, dataset, ctx, horizon, seed,
                reduced_dim=reduced_dim, **extra
            )
            results[label] = r
            print(f"  Test MSE={r['test_mse']:.4f}, MAE={r['test_mae']:.4f}")
            print(f"  Train time: {r['train_time']:.1f}s")
            if r['curvature']:
                c = r['curvature']
                print(f"  Curvature: [{c['min']:.4f}, {c['max']:.4f}], mean={c['mean']:.4f}")
        except Exception as e:
            import traceback
            print(f"  Error: {e}")
            traceback.print_exc()
            results[label] = {'test_mse': None, 'test_mae': None}
    
    # Save
    output = Path('results/adaptive_curvature_quick.json')
    with open(output, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY (ETTh1, ctx=96, hz=96)")
    print(f"{'='*70}")
    print(f"{'Model':<20} {'MSE':<12} {'MAE':<12} {'Params':<12} {'Time':<10}")
    print("-" * 66)
    
    bl_mse = results.get('baseline', {}).get('test_mse')
    for label in [l for l, _ in configs]:
        r = results.get(label, {})
        mse = r.get('test_mse')
        mae = r.get('test_mae')
        params = r.get('params', 0)
        time_s = r.get('train_time', 0)
        
        mse_str = f"{mse:.4f}" if mse else "N/A"
        mae_str = f"{mae:.4f}" if mae else "N/A"
        
        # Improvement over baseline
        imp = ""
        if mse and bl_mse:
            imp_pct = (bl_mse - mse) / bl_mse * 100
            imp = f" ({imp_pct:+.2f}%)"
        
        print(f"{label:<20} {mse_str:<12} {mae_str:<12} {params:<12,} {time_s:<10.1f}{imp}")
    
    print(f"\nSaved to: {output}")


if __name__ == '__main__':
    main()

