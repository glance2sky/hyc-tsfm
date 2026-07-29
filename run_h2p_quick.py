"""Quick H2P validation: ETTh1 hz=96, 3 seeds.

Tests:
1. Baseline (Moment-small standard head)
2. V2-B (No Aggregation) - reference
3. H2P-A (pool+skip, h64, ~177K params)
4. H2P-B (flatten+skip, h64, ~517K params)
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
from src.h2p_multiscale import H2PModel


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
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}: train_loss={train_loss:.6f}, val_mse={val_mse:.6f}")
        if patience_counter >= patience:
            print(f"    Early stop at epoch {epoch+1}")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_mse, val_mae


def main():
    print("="*70)
    print("H2P QUICK VALIDATION: ETTh1, Horizon 96, 3 Seeds")
    print("="*70)

    dataset = 'etth1'
    context_length = 96
    horizon = 96
    seeds = [42, 123, 456]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load data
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

    # Configs to test
    configs = {
        'baseline': {'type': 'baseline'},
        'v2b_no_agg': {'type': 'v2b'},
        'h2p_pool_skip': {
            'type': 'h2p', 'hidden_dim': 64, 'use_skip': True, 'pool_each_level': True
        },
        'h2p_pool_noskip': {
            'type': 'h2p', 'hidden_dim': 64, 'use_skip': False, 'pool_each_level': True
        },
        'h2p_flatten_skip': {
            'type': 'h2p', 'hidden_dim': 64, 'use_skip': True, 'pool_each_level': False
        },
    }

    results = {}
    for name, cfg in configs.items():
        results[name] = {'test_mse': [], 'test_mae': [], 'trainable_params': 0}

    for seed in seeds:
        print(f"\n{'='*70}")
        print(f"Seed {seed}")
        print(f"{'='*70}")

        for name, cfg in configs.items():
            print(f"\n  [{name}]")
            torch.manual_seed(seed)
            np.random.seed(seed)

            t0 = time.time()

            if cfg['type'] == 'baseline':
                model = MomentAdapterModel(
                    n_features=n_features, context_length=context_length,
                    horizon=horizon, adapter_name='no_adapter'
                ).to(device)
            elif cfg['type'] == 'v2b':
                model = HypHeadV2Model(
                    n_features=n_features, context_length=context_length,
                    horizon=horizon, head_version='no_aggregation',
                    d_model=512, curvature=1.0, fixed_curvature=True
                ).to(device)
            elif cfg['type'] == 'h2p':
                model = H2PModel(
                    n_features=n_features, context_length=context_length,
                    horizon=horizon, d_model=512,
                    hidden_dim=cfg['hidden_dim'],
                    curvature=1.0, fixed_curvature=True,
                    use_skip=cfg['use_skip'],
                    pool_each_level=cfg['pool_each_level'],
                ).to(device)

            n_params = model.count_trainable()
            results[name]['trainable_params'] = n_params
            print(f"    Trainable: {n_params:,}")

            model, val_mse, val_mae = train_model(
                model, train_loader, val_loader, device, epochs=30
            )
            test_mse, test_mae = evaluate(model, test_loader, device)

            elapsed = time.time() - t0
            results[name]['test_mse'].append(test_mse)
            results[name]['test_mae'].append(test_mae)
            print(f"    Test MSE: {test_mse:.6f}, MAE: {test_mae:.4f}, Time: {elapsed:.1f}s")

    # Compute statistics
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")

    baseline_mean = np.mean(results['baseline']['test_mse'])

    for name in configs:
        mses = results[name]['test_mse']
        mean_mse = np.mean(mses)
        std_mse = np.std(mses)
        maes = results[name]['test_mae']
        mean_mae = np.mean(maes)
        imp = (baseline_mean - mean_mse) / baseline_mean * 100
        results[name]['mean_mse'] = mean_mse
        results[name]['std_mse'] = std_mse
        results[name]['mean_mae'] = mean_mae
        results[name]['improvement_pct'] = imp

        print(f"\n{name}:")
        print(f"  Params: {results[name]['trainable_params']:,}")
        print(f"  MSE: {mean_mse:.6f} +/- {std_mse:.6f}")
        print(f"  MAE: {mean_mae:.4f}")
        print(f"  vs Baseline: {imp:+.2f}%")
        print(f"  Seeds: {[f'{m:.6f}' for m in mses]}")

    # Save
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / 'h2p_quick_validation.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()
