"""Quick validation of Adaptive Curvature Hyperbolic Head V3.

Tests on ETTh1 with horizons 96, 192, 336, 720.
Compares V3 vs V2-B vs Baseline (no adapter).
Single seed first for speed, then multi-seed if promising.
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
    """Train V3 for one epoch with combined loss."""
    model.train()
    total_loss = 0
    total_mse = 0
    total_geo = 0
    n_batches = 0
    
    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        
        optimizer.zero_grad()
        forecast, hyp_reps, curvatures = model(batch_x, return_hyp=True)
        
        total, mse, geo, smooth = adaptive_curvature_loss(
            forecast, batch_y, hyp_reps, curvatures,
            alpha_geodesic=alpha_geo, alpha_smooth=alpha_smooth
        )
        
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += total
        total_mse += mse
        total_geo += geo
        n_batches += 1
    
    return total_loss / n_batches, total_mse / n_batches, total_geo / n_batches


def train_epoch_baseline(model, train_loader, optimizer, device):
    """Train baseline for one epoch."""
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


def evaluate(model, loader, device, is_v3=False):
    """Evaluate model."""
    model.eval()
    total_mse = 0
    total_mae = 0
    n_batches = 0
    
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            if is_v3:
                pred = model(batch_x, return_hyp=False)
            else:
                pred = model(batch_x)
            
            total_mse += nn.MSELoss()(pred, batch_y).item()
            total_mae += nn.L1Loss()(pred, batch_y).item()
            n_batches += 1
    
    return total_mse / n_batches, total_mae / n_batches


def train_model(model, train_loader, val_loader, device, epochs=30, lr=1e-3, 
                patience=5, is_v3=False, alpha_geo=0.1, alpha_smooth=0.01):
    """Train with early stopping."""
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
            train_loss, train_mse, train_geo = train_epoch_v3(
                model, train_loader, optimizer, device, alpha_geo, alpha_smooth
            )
        else:
            train_loss = train_epoch_baseline(model, train_loader, optimizer, device)
            train_mse = train_loss
        
        val_mse, val_mae = evaluate(model, val_loader, device, is_v3=is_v3)
        scheduler.step(val_mse)
        
        epoch_time = time.time() - t0
        
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        if epoch % 5 == 0 or patience_counter >= patience - 1:
            print(f"    Epoch {epoch}: loss={train_loss:.4f}, val_mse={val_mse:.4f}, "
                  f"val_mae={val_mae:.4f}, time={epoch_time:.1f}s")
        
        if patience_counter >= patience:
            print(f"    Early stopping at epoch {epoch}")
            break
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, best_val_mse, val_mae


def run_single_experiment(dataset, context_length, horizon, seed, 
                          model_type='baseline', reduced_dim=64,
                          alpha_geo=0.1, alpha_smooth=0.01):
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
    batch_size = 32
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
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    # Build model
    if model_type == 'baseline':
        model = HypHeadV2Model(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
            head_version='no_aggregation',
            d_model=512,
            fixed_curvature=True,
        ).to(device)
        # Remove head and use just backbone
        model.head = nn.Identity()
        model.forward = lambda ctx: model.backbone(
            ctx.permute(0, 2, 1)
        ).squeeze(2).permute(0, 2, 1) if hasattr(model.backbone, 'forecast_horizon') else None
        # Actually, let's use the MomentAdapterModel without adapter
        from src.moment_adapter import MomentAdapterModel
        model = MomentAdapterModel(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
            d_model=512,
        ).to(device)
        is_v3 = False
    elif model_type == 'v2_no_aggregation':
        model = HypHeadV2Model(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
            head_version='no_aggregation',
            d_model=512,
            fixed_curvature=True,
        ).to(device)
        is_v3 = False
    elif model_type == 'v3_adaptive_curvature':
        model = AdaptiveCurvatureModel(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
            d_model=512,
            reduced_dim=reduced_dim,
        ).to(device)
        is_v3 = True
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    # Train
    model, best_val_mse, val_mae = train_model(
        model, train_loader, val_loader, device,
        epochs=30, lr=1e-3, patience=5,
        is_v3=is_v3, alpha_geo=alpha_geo, alpha_smooth=alpha_smooth
    )
    
    # Test
    test_mse, test_mae = evaluate(model, test_loader, device, is_v3=is_v3)
    
    # Collect curvature info for V3
    curvature_info = None
    if is_v3:
        curvatures = model.head.get_curvatures().detach().cpu().numpy()
        curvature_info = {
            'min': float(curvatures.min()),
            'max': float(curvatures.max()),
            'mean': float(curvatures.mean()),
            'first_5': curvatures[:5].tolist(),
            'last_5': curvatures[-5:].tolist(),
        }
    
    return {
        'test_mse': test_mse,
        'test_mae': test_mae,
        'val_mse': best_val_mse,
        'trainable_params': model.count_trainable() if hasattr(model, 'count_trainable') else 0,
        'curvature_info': curvature_info,
    }


def main():
    print("=" * 70)
    print("Adaptive Curvature V3 - Quick Validation")
    print("=" * 70)
    
    dataset = 'ETTh1'
    context_length = 96
    horizons = [96, 192, 336, 720]
    seeds = [42]  # Single seed for quick validation
    reduced_dim = 64
    
    # Also try alpha_geo sweep
    alpha_configs = [
        (0.0, 0.0, 'no_aux'),     # No auxiliary loss (V3 without geodesic)
        (0.1, 0.01, 'geo+smooth'), # With geodesic + smoothness
    ]
    
    results = {}
    
    for horizon in horizons:
        results[str(horizon)] = {}
        
        for seed in seeds:
            print(f"\n{'='*50}")
            print(f"Horizon: {horizon}, Seed: {seed}")
            print(f"{'='*50}")
            
            # Baseline
            print(f"\n--- Baseline (no adapter) ---")
            try:
                bl_result = run_single_experiment(
                    dataset, context_length, horizon, seed, 'baseline'
                )
                results[str(horizon)]['baseline'] = bl_result
                print(f"  MSE={bl_result['test_mse']:.4f}, MAE={bl_result['test_mae']:.4f}")
            except Exception as e:
                print(f"  Error: {e}")
                results[str(horizon)]['baseline'] = {'test_mse': None, 'test_mae': None}
            
            # V2-B
            print(f"\n--- V2-B (no aggregation) ---")
            try:
                v2_result = run_single_experiment(
                    dataset, context_length, horizon, seed, 'v2_no_aggregation'
                )
                results[str(horizon)]['v2_no_aggregation'] = v2_result
                print(f"  MSE={v2_result['test_mse']:.4f}, MAE={v2_result['test_mae']:.4f}")
            except Exception as e:
                print(f"  Error: {e}")
                results[str(horizon)]['v2_no_aggregation'] = {'test_mse': None, 'test_mae': None}
            
            # V3 with different alpha configs
            for alpha_geo, alpha_smooth, label in alpha_configs:
                print(f"\n--- V3 ({label}, alpha_geo={alpha_geo}) ---")
                try:
                    v3_result = run_single_experiment(
                        dataset, context_length, horizon, seed,
                        'v3_adaptive_curvature',
                        reduced_dim=reduced_dim,
                        alpha_geo=alpha_geo,
                        alpha_smooth=alpha_smooth,
                    )
                    results[str(horizon)][f'v3_{label}'] = v3_result
                    print(f"  MSE={v3_result['test_mse']:.4f}, MAE={v3_result['test_mae']:.4f}")
                    print(f"  Params: {v3_result['trainable_params']:,}")
                    if v3_result['curvature_info']:
                        ci = v3_result['curvature_info']
                        print(f"  Curvature: [{ci['min']:.4f}, {ci['max']:.4f}], mean={ci['mean']:.4f}")
                except Exception as e:
                    print(f"  Error: {e}")
                    results[str(horizon)][f'v3_{label}'] = {'test_mse': None, 'test_mae': None}
    
    # Save results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / 'adaptive_curvature_quick.json'
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Print summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"{'Horizon':<10} {'Baseline':<15} {'V2-B':<15} {'V3(no_aux)':<15} {'V3(geo)':<15}")
    print("-" * 70)
    
    for horizon in horizons:
        h = str(horizon)
        bl = results[h].get('baseline', {}).get('test_mse')
        v2 = results[h].get('v2_no_aggregation', {}).get('test_mse')
        v3_na = results[h].get('v3_no_aux', {}).get('test_mse')
        v3_geo = results[h].get('v3_geo+smooth', {}).get('test_mse')
        
        bl_str = f"{bl:.4f}" if bl else "N/A"
        v2_str = f"{v2:.4f}" if v2 else "N/A"
        v3_na_str = f"{v3_na:.4f}" if v3_na else "N/A"
        v3_geo_str = f"{v3_geo:.4f}" if v3_geo else "N/A"
        
        print(f"{horizon:<10} {bl_str:<15} {v2_str:<15} {v3_na_str:<15} {v3_geo_str:<15}")
    
    # Compute improvements over V2-B
    print(f"\n{'='*70}")
    print("IMPROVEMENT OVER V2-B")
    print(f"{'='*70}")
    
    for horizon in horizons:
        h = str(horizon)
        v2 = results[h].get('v2_no_aggregation', {}).get('test_mse')
        v3_na = results[h].get('v3_no_aux', {}).get('test_mse')
        v3_geo = results[h].get('v3_geo+smooth', {}).get('test_mse')
        
        if v2 and v3_na:
            imp_na = (v2 - v3_na) / v2 * 100
            print(f"  hz={horizon}: V3(no_aux) vs V2-B: {imp_na:+.2f}%")
        if v2 and v3_geo:
            imp_geo = (v2 - v3_geo) / v2 * 100
            print(f"  hz={horizon}: V3(geo) vs V2-B: {imp_geo:+.2f}%")
    
    print(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()
