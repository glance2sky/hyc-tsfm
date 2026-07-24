"""OSC 多 seed 实验：统计显著性验证。"""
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
    windows = []
    targets = []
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
        if hasattr(model, 'hyperbolic_loss') and model.adapter_type == 'hyc':
            loss = loss + model.hyperbolic_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / n_batches


def evaluate(model, loader, device):
    model.eval()
    total_mse = 0
    n_batches = 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            pred = model(batch_x)
            total_mse += nn.MSELoss()(pred, batch_y).item()
            n_batches += 1
    return total_mse / n_batches


def run_one(dataset, ctx, hz, adapter_type, seed, epochs=15):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_data, _, nf = load_adapts_dataset(dataset, ctx, hz, split='train', normalize=False)
    val_data, _, _ = load_adapts_dataset(dataset, ctx, hz, split='val', normalize=False)
    test_data, _, _ = load_adapts_dataset(dataset, ctx, hz, split='test', normalize=False)

    scaler = FeatureScaler(mode='standard')
    scaler.fit(train_data)
    train_s = scaler.transform(train_data)
    val_s = scaler.transform(val_data)
    test_s = scaler.transform(test_data)

    stride = 10
    tw, tt = create_windows(train_s, ctx, hz, stride)
    vw, vt = create_windows(val_s, ctx, hz, stride)
    xw, xt = create_windows(test_s, ctx, hz, stride=1)

    train_loader = DataLoader(TensorDataset(torch.tensor(tw, dtype=torch.float32), torch.tensor(tt, dtype=torch.float32)), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(vw, dtype=torch.float32), torch.tensor(vt, dtype=torch.float32)), batch_size=32, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.tensor(xw, dtype=torch.float32), torch.tensor(xt, dtype=torch.float32)), batch_size=32, shuffle=False)

    model = OSCModel(n_features=nf, context_length=ctx, horizon=hz, adapter_type=adapter_type).to(device)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    best_val = float('inf')
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
        train_epoch(model, train_loader, optimizer, device)
        val_mse = evaluate(model, val_loader, device)
        scheduler.step(val_mse)
        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= 5:
            break

    if best_state:
        model.load_state_dict(best_state)

    test_mse = evaluate(model, test_loader, device)
    return test_mse


def main():
    seeds = [42, 123, 456]
    configs = [
        ('etth1', 96, 96, 'none'),
        ('etth1', 96, 96, 'hyc'),
        ('etth1', 96, 192, 'none'),
        ('etth1', 96, 192, 'hyc'),
    ]

    results = {}

    for dataset, ctx, hz, adapter in configs:
        key = f"{dataset}_hz{hz}_{adapter}"
        mses = []
        for seed in seeds:
            print(f"Running {key} seed={seed}...", flush=True)
            mse = run_one(dataset, ctx, hz, adapter, seed)
            mses.append(mse)
            print(f"  Test MSE: {mse:.4f}")
        
        mean = np.mean(mses)
        std = np.std(mses)
        results[key] = {
            'dataset': dataset, 'ctx': ctx, 'hz': hz, 'adapter': adapter,
            'mses': mses, 'mean': mean, 'std': std
        }
        print(f"  => Mean: {mean:.4f} +/- {std:.4f}\n")

    # Save
    output_file = Path('results/osc_multiseed.json')
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    # Print comparison
    print("="*70)
    print("OSC Multi-Seed Results (3 seeds)")
    print("="*70)
    for hz in [96, 192]:
        none_key = f"etth1_hz{hz}_none"
        hyc_key = f"etth1_hz{hz}_hyc"
        none_r = results[none_key]
        hyc_r = results[hyc_key]
        diff = (hyc_r['mean'] - none_r['mean']) / none_r['mean'] * 100
        winner = "HyC" if diff < 0 else "None"
        print(f"\nHz={hz}:")
        print(f"  None:  {none_r['mean']:.4f} +/- {none_r['std']:.4f}")
        print(f"  HyC:   {hyc_r['mean']:.4f} +/- {hyc_r['std']:.4f}")
        print(f"  Diff:  {diff:+.2f}% ({winner} wins)")


if __name__ == '__main__':
    main()
