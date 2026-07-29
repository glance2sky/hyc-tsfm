"""Comprehensive comparison: V2-B vs Enhanced V2-B.

Tests:
1. Standard V2-B (original training)
2. Enhanced V2-B (tangent features + augmented training)

Datasets: ETTh1, Weather, ExchangeRate
Horizons: 96, 192, 336, 720
Seeds: 42, 123, 456
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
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
from src.enhanced_head import EnhancedHypHeadV2Model


class JitterAugmentation:
    def __init__(self, sigma=0.03):
        self.sigma = sigma
    
    def __call__(self, x):
        return x + torch.randn_like(x) * self.sigma


def create_windows(data, context_length, horizon, stride=1):
    windows, targets = [], []
    for i in range(0, len(data) - context_length - horizon + 1, stride):
        windows.append(data[i:i+context_length])
        targets.append(data[i+context_length:i+context_length+horizon])
    return np.array(windows), np.array(targets)


def train_epoch(model, loader, optimizer, device, augmentor=None, mixup_prob=0.0):
    model.train()
    total_loss = 0
    n_batches = 0
    
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        
        if augmentor is not None:
            batch_x = augmentor(batch_x)
        
        optimizer.zero_grad()
        pred = model(batch_x)
        
        # Mixup augmentation
        if mixup_prob > 0 and np.random.random() < mixup_prob:
            lam = np.random.beta(0.2, 0.2)
            index = torch.randperm(pred.size(0)).to(device)
            pred = lam * pred + (1 - lam) * pred[index]
            batch_y = lam * batch_y + (1 - lam) * batch_y[index]
        
        loss = F.mse_loss(pred, batch_y)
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


def train_model(model, train_loader, val_loader, device, epochs=30, lr=1e-3, 
                patience=5, augmented=False):
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    best_val_mse = float('inf')
    best_state = None
    patience_counter = 0
    
    # Augmentation setup
    augmentor = JitterAugmentation(sigma=0.03) if augmented else None
    mixup_prob = 0.3 if augmented else 0.0
    
    if augmented:
        epochs = 50  # More epochs for augmented training
        patience = 8
    
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device,
                                 augmentor, mixup_prob)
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


def run_single_experiment(dataset, context_length, horizon, seed, 
                          model_type='v2b_standard'):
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
        model = MomentAdapterModel(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
        ).to(device)
        augmented = False
    elif model_type == 'v2b_standard':
        model = HypHeadV2Model(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
            head_version='no_aggregation',
            d_model=512,
            fixed_curvature=True,
        ).to(device)
        augmented = False
    elif model_type == 'v2b_enhanced':
        model = EnhancedHypHeadV2Model(
            n_features=n_features,
            context_length=context_length,
            horizon=horizon,
            d_model=512,
        ).to(device)
        augmented = True  # Use augmented training
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    # Train
    model, best_val_mse, val_mae = train_model(
        model, train_loader, val_loader, device,
        epochs=30, lr=1e-3, patience=5,
        augmented=augmented
    )
    
    # Test
    test_mse, test_mae = evaluate(model, test_loader, device)
    
    return {
        'test_mse': test_mse,
        'test_mae': test_mae,
        'val_mse': best_val_mse,
        'trainable_params': model.count_trainable(),
    }


def main():
    print("=" * 70)
    print("Enhanced V2-B vs Standard V2-B - Full Comparison")
    print("=" * 70)
    
    datasets = ['ETTh1', 'Weather', 'ExchangeRate']
    context_length = 96
    horizons = [96, 192, 336, 720]
    seeds = [42, 123, 456]
    
    results = {}
    
    for dataset in datasets:
        results[dataset.lower()] = {}
        
        for horizon in horizons:
            hz_str = str(horizon)
            results[dataset.lower()][hz_str] = {
                'baseline': {'test_mse': [], 'test_mae': []},
                'v2b_standard': {'test_mse': [], 'test_mae': []},
                'v2b_enhanced': {'test_mse': [], 'test_mae': []},
            }
            
            for seed in seeds:
                print(f"\n[{dataset}] horizon={horizon}, seed={seed}")
                
                # Baseline
                try:
                    print("  Baseline...", end=" ")
                    result = run_single_experiment(
                        dataset, context_length, horizon, seed, 'baseline'
                    )
                    results[dataset.lower()][hz_str]['baseline']['test_mse'].append(result['test_mse'])
                    results[dataset.lower()][hz_str]['baseline']['test_mae'].append(result['test_mae'])
                    print(f"MSE={result['test_mse']:.4f}")
                except Exception as e:
                    print(f"Error: {e}")
                
                # V2-B Standard
                try:
                    print("  V2-B standard...", end=" ")
                    result = run_single_experiment(
                        dataset, context_length, horizon, seed, 'v2b_standard'
                    )
                    results[dataset.lower()][hz_str]['v2b_standard']['test_mse'].append(result['test_mse'])
                    results[dataset.lower()][hz_str]['v2b_standard']['test_mae'].append(result['test_mae'])
                    print(f"MSE={result['test_mse']:.4f}")
                except Exception as e:
                    print(f"Error: {e}")
                
                # V2-B Enhanced
                try:
                    print("  V2-B enhanced...", end=" ")
                    result = run_single_experiment(
                        dataset, context_length, horizon, seed, 'v2b_enhanced'
                    )
                    results[dataset.lower()][hz_str]['v2b_enhanced']['test_mse'].append(result['test_mse'])
                    results[dataset.lower()][hz_str]['v2b_enhanced']['test_mae'].append(result['test_mae'])
                    print(f"MSE={result['test_mse']:.4f}")
                except Exception as e:
                    print(f"Error: {e}")
            
            # Compute statistics
            for model_type in ['baseline', 'v2b_standard', 'v2b_enhanced']:
                mse_list = results[dataset.lower()][hz_str][model_type]['test_mse']
                mae_list = results[dataset.lower()][hz_str][model_type]['test_mae']
                
                if mse_list:
                    results[dataset.lower()][hz_str][model_type]['mean_mse'] = np.mean(mse_list)
                    results[dataset.lower()][hz_str][model_type]['std_mse'] = np.std(mse_list)
                    results[dataset.lower()][hz_str][model_type]['mean_mae'] = np.mean(mae_list)
                    results[dataset.lower()][hz_str][model_type]['std_mae'] = np.std(mae_list)
    
    # Save results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / 'v2b_enhanced_comparison.json'
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    for dataset in datasets:
        print(f"\n{dataset}")
        print(f"{'Hz':<6} {'Baseline':<16} {'V2-B std':<16} {'V2-B enh':<16} {'Enh vs BL':<12} {'Enh vs Std':<12}")
        
        for horizon in horizons:
            hz_str = str(horizon)
            
            bl_mse = results[dataset.lower()][hz_str]['baseline'].get('mean_mse')
            std_mse = results[dataset.lower()][hz_str]['v2b_standard'].get('mean_mse')
            enh_mse = results[dataset.lower()][hz_str]['v2b_enhanced'].get('mean_mse')
            
            bl_str = f"{bl_mse:.4f}" if bl_mse else "N/A"
            std_str = f"{std_mse:.4f}" if std_mse else "N/A"
            enh_str = f"{enh_mse:.4f}" if enh_mse else "N/A"
            
            if bl_mse and enh_mse:
                enh_vs_bl = (bl_mse - enh_mse) / bl_mse * 100
                enh_vs_bl_str = f"{enh_vs_bl:+.2f}%"
            else:
                enh_vs_bl_str = "N/A"
            
            if std_mse and enh_mse:
                enh_vs_std = (std_mse - enh_mse) / std_mse * 100
                enh_vs_std_str = f"{enh_vs_std:+.2f}%"
            else:
                enh_vs_std_str = "N/A"
            
            print(f"{horizon:<6} {bl_str:<16} {std_str:<16} {enh_str:<16} {enh_vs_bl_str:<12} {enh_vs_std_str:<12}")
    
    print(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()
