"""深度诊断实验：理解为什么适配器没有帮助。"""
import torch
import numpy as np
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset
from src.preprocessing import FeatureScaler
from src.adapters import build_adapter
from src.moment_adapter import load_moment_small

def test_gradient_flow_fixed():
    """实验 3（修复）：检查 adapter 的梯度流动（不使用 no_grad）。"""
    print("\n" + "="*70)
    print("Experiment 3: Gradient Flow Analysis (Fixed)")
    print("="*70)
    
    dataset = 'etth1'
    context_length = 96
    horizon = 96
    
    train_data, _, n_features = load_adapts_dataset(
        dataset, context_length, horizon, split='train', normalize=False
    )
    
    scaler = FeatureScaler(mode="standard")
    scaler.fit(train_data)
    train_data_scaled = scaler.transform(train_data)
    
    n_windows = 8
    sample = torch.tensor(
        train_data_scaled[:n_windows * context_length].reshape(n_windows, context_length, n_features),
        dtype=torch.float32
    )
    
    print(f"Sample shape: {sample.shape}")
    
    backbone = load_moment_small(context_length, horizon)
    # Freeze backbone params (keep only head trainable as load_moment_small does)
    for p in backbone.parameters():
        if p.requires_grad:
            print(f"  Backbone trainable param: {p.shape}")
    
    adapters = {
        'linear_ae': build_adapter('linear_ae', n_features, n_features),
        'hyc': build_adapter('hyc', n_features, n_features)
    }
    
    results = {}
    
    for name, adapter in adapters.items():
        print(f"\n{name}:")
        
        adapter.zero_grad()
        
        # Forward through adapter (gradients tracked)
        encoded = adapter.encode(sample)
        encoded_ch = encoded.permute(0, 2, 1)  # (batch, features, seq_len)
        
        # Forward through backbone WITHOUT no_grad (gradients must flow)
        backbone_out = backbone(x_enc=encoded_ch)
        predictions = backbone_out.forecast
        
        print(f"  Predictions shape: {predictions.shape}")
        
        # Loss against a fixed target
        target = torch.zeros_like(predictions)
        loss = ((predictions - target) ** 2).mean()
        loss.backward()
        
        # Check adapter gradients
        total_grad_norm = 0
        n_params = 0
        max_grad = 0
        for param in adapter.parameters():
            if param.grad is not None:
                gnorm = param.grad.norm().item()
                total_grad_norm += gnorm ** 2
                n_params += param.numel()
                max_grad = max(max_grad, param.grad.abs().max().item())
        
        total_grad_norm = np.sqrt(total_grad_norm)
        
        print(f"  Loss: {loss.item():.4f}")
        print(f"  Total parameters: {n_params:,}")
        print(f"  Total gradient norm: {total_grad_norm:.6f}")
        print(f"  Max abs gradient: {max_grad:.8f}")
        print(f"  Avg gradient per param: {total_grad_norm / max(n_params, 1):.8f}")
        print(f"  Gradient flow: {'OK' if total_grad_norm > 1e-6 else 'BLOCKED'}")
        
        results[name] = {
            'loss': loss.item(),
            'n_params': n_params,
            'grad_norm': total_grad_norm,
            'max_abs_grad': max_grad,
            'avg_grad_per_param': total_grad_norm / max(n_params, 1),
            'gradient_flow': total_grad_norm > 1e-6
        }
    
    return results

def test_adapter_reconstruction_quality():
    """实验 5：深入分析 adapter 的重构质量。"""
    print("\n" + "="*70)
    print("Experiment 5: Adapter Reconstruction Quality")
    print("="*70)
    
    dataset = 'etth1'
    context_length = 96
    horizon = 96
    
    train_data, _, n_features = load_adapts_dataset(
        dataset, context_length, horizon, split='train', normalize=False
    )
    
    scaler = FeatureScaler(mode="standard")
    scaler.fit(train_data)
    train_data_scaled = scaler.transform(train_data)
    
    n_windows = min(50, len(train_data_scaled) // context_length)
    print(f"Using {n_windows} windows (data rows: {len(train_data_scaled)})")
    sample = torch.tensor(
        train_data_scaled[:n_windows * context_length].reshape(n_windows, context_length, n_features),
        dtype=torch.float32
    )
    
    adapters = {
        'linear_ae': build_adapter('linear_ae', n_features, n_features),
        'hyc': build_adapter('hyc', n_features, n_features)
    }
    
    results = {}
    
    for name, adapter in adapters.items():
        print(f"\n{name}:")
        
        with torch.no_grad():
            encoded = adapter.encode(sample)
            decoded = adapter.decode(encoded)
        
        recon_loss = ((decoded - sample) ** 2).mean().item()
        per_feature_loss = ((decoded - sample) ** 2).mean(dim=(0, 1)).numpy()
        
        encoded_mean = encoded.mean().item()
        encoded_std = encoded.std().item()
        
        original_var = sample.var().item()
        encoded_var = encoded.var().item()
        var_ratio = encoded_var / max(original_var, 1e-8)
        
        print(f"  Reconstruction loss: {recon_loss:.4f}")
        print(f"  Per-feature loss: {per_feature_loss}")
        print(f"  Encoded mean: {encoded_mean:.4f}, std: {encoded_std:.4f}")
        print(f"  Original variance: {original_var:.4f}")
        print(f"  Encoded variance: {encoded_var:.4f}")
        print(f"  Variance ratio: {var_ratio:.4f}")
        
        results[name] = {
            'recon_loss': recon_loss,
            'per_feature_loss': per_feature_loss.tolist(),
            'original_var': original_var,
            'encoded_var': encoded_var,
            'var_ratio': var_ratio
        }
    
    return results

def test_adapter_linearity():
    """实验 6：检查 adapter 是否引入了非线性。"""
    print("\n" + "="*70)
    print("Experiment 6: Adapter Linearity Analysis")
    print("="*70)
    
    dataset = 'etth1'
    context_length = 96
    horizon = 96
    
    train_data, _, n_features = load_adapts_dataset(
        dataset, context_length, horizon, split='train', normalize=False
    )
    
    scaler = FeatureScaler(mode="standard")
    scaler.fit(train_data)
    train_data_scaled = scaler.transform(train_data)
    
    n_windows = min(50, len(train_data_scaled) // context_length)
    sample = torch.tensor(
        train_data_scaled[:n_windows * context_length].reshape(n_windows, context_length, n_features),
        dtype=torch.float32
    )
    
    adapters = {
        'linear_ae': build_adapter('linear_ae', n_features, n_features),
        'hyc': build_adapter('hyc', n_features, n_features)
    }
    
    results = {}
    
    for name, adapter in adapters.items():
        print(f"\n{name}:")
        
        with torch.no_grad():
            encoded = adapter.encode(sample)
        
        from scipy import stats
        
        encoded_flat = encoded.reshape(-1).numpy()
        original_flat = sample.reshape(-1).numpy()
        
        original_skew = stats.skew(original_flat)
        original_kurt = stats.kurtosis(original_flat)
        
        encoded_skew = stats.skew(encoded_flat)
        encoded_kurt = stats.kurtosis(encoded_flat)
        
        print(f"  Original: skew={original_skew:.4f}, kurtosis={original_kurt:.4f}")
        print(f"  Encoded: skew={encoded_skew:.4f}, kurtosis={encoded_kurt:.4f}")
        print(f"  Skew change: {encoded_skew - original_skew:+.4f}")
        print(f"  Kurtosis change: {encoded_kurt - original_kurt:+.4f}")
        
        results[name] = {
            'original_skew': original_skew,
            'original_kurtosis': original_kurt,
            'encoded_skew': encoded_skew,
            'encoded_kurtosis': encoded_kurt,
            'skew_change': encoded_skew - original_skew,
            'kurtosis_change': encoded_kurt - original_kurt
        }
    
    return results

def main():
    print("="*70)
    print("DEEP DIAGNOSTIC EXPERIMENTS")
    print("="*70)
    
    all_results = {}
    
    try:
        all_results['gradient_flow'] = test_gradient_flow_fixed()
    except Exception as e:
        print(f"\nExperiment 3 failed: {e}")
        import traceback
        traceback.print_exc()
        all_results['gradient_flow'] = {'error': str(e)}
    
    try:
        all_results['reconstruction_quality'] = test_adapter_reconstruction_quality()
    except Exception as e:
        print(f"\nExperiment 5 failed: {e}")
        import traceback
        traceback.print_exc()
        all_results['reconstruction_quality'] = {'error': str(e)}
    
    try:
        all_results['linearity'] = test_adapter_linearity()
    except Exception as e:
        print(f"\nExperiment 6 failed: {e}")
        import traceback
        traceback.print_exc()
        all_results['linearity'] = {'error': str(e)}
    
    output_dir = Path('results/diagnostics')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / 'deep_diagnostic_results.json'
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print("\n" + "="*70)
    print(f"Results saved to: {output_file}")
    print("="*70)
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    for exp_name, exp_results in all_results.items():
        print(f"\n{exp_name}:")
        if 'error' in exp_results:
            print(f"  ERROR: {exp_results['error']}")
        else:
            for adapter, metrics in exp_results.items():
                print(f"  {adapter}:")
                for key, value in metrics.items():
                    if isinstance(value, (list, np.ndarray)):
                        print(f"    {key}: {value[:5]}...")
                    else:
                        print(f"    {key}: {value}")

if __name__ == '__main__':
    main()

