"""诊断实验：理解为什么适配器没有帮助。"""
import torch
import numpy as np
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset
from src.preprocessing import FeatureScaler
from src.adapters import LinearAEAdapter, HyCLorentzAdapter, build_adapter
from src.moment_adapter import load_moment_small, MomentAdapterModel

def test_adapter_only():
    """实验 1：只用 adapter 网络（去掉 backbone）。
    
    如果 adapter 能直接预测，说明它学到了有用的结构。
    如果不行，说明 adapter 本身没有预测能力。
    """
    print("\n" + "="*70)
    print("Experiment 1: Adapter-Only Network (No Backbone)")
    print("="*70)
    
    # 加载数据
    dataset = 'etth1'
    context_length = 96
    horizon = 96
    
    train_data, _, n_features = load_adapts_dataset(
        dataset, context_length, horizon, split='train', normalize=False
    )
    
    # 预处理
    scaler = FeatureScaler(mode="standard")
    scaler.fit(train_data)
    train_data_scaled = scaler.transform(train_data)
    
    print(f"Dataset: {dataset}, Features: {n_features}")
    print(f"Train data shape: {train_data_scaled.shape}")
    
    # 测试两种 adapter
    adapters = {
        'linear_ae': build_adapter('linear_ae', n_features, n_features),
        'hyc': build_adapter('hyc', n_features, n_features)
    }
    
    results = {}
    
    for name, adapter in adapters.items():
        print(f"\n{name}:")
        print(f"  Parameters: {adapter.count_parameters():,}")
        
        # 简单测试：adapter 能否重构输入？
        sample = torch.tensor(train_data_scaled[:32], dtype=torch.float32)
        
        # Forward pass
        with torch.no_grad():
            encoded = adapter.encode(sample)
            decoded = adapter.decode(encoded)
        
        # 重构误差
        recon_loss = ((decoded - sample) ** 2).mean().item()
        print(f"  Reconstruction loss: {recon_loss:.4f}")
        
        # 编码后的特征分布
        print(f"  Encoded mean: {encoded.mean():.4f}, std: {encoded.std():.4f}")
        print(f"  Original mean: {sample.mean():.4f}, std: {sample.std():.4f}")
        
        results[name] = {
            'recon_loss': recon_loss,
            'encoded_mean': encoded.mean().item(),
            'encoded_std': encoded.std().item(),
            'original_mean': sample.mean().item(),
            'original_std': sample.std().item()
        }
    
    return results

def test_cross_variable_correlation():
    """实验 2：adapter 是否学到了跨变量相关性。
    
    检查 adapter 编码后的特征之间的相关性。
    如果相关性高，说明 adapter 捕捉到了跨变量结构。
    """
    print("\n" + "="*70)
    print("Experiment 2: Cross-Variable Correlation Analysis")
    print("="*70)
    
    # 加载数据
    dataset = 'etth1'
    context_length = 96
    horizon = 96
    
    train_data, _, n_features = load_adapts_dataset(
        dataset, context_length, horizon, split='train', normalize=False
    )
    
    scaler = FeatureScaler(mode="standard")
    scaler.fit(train_data)
    train_data_scaled = scaler.transform(train_data)
    
    # 计算原始数据的跨变量相关性
    sample = torch.tensor(train_data_scaled[:100], dtype=torch.float32)
    
    # 原始特征的相关性矩阵
    # 形状：(batch, seq, features) -> 计算 features 之间的相关性
    original_flat = sample.reshape(-1, n_features)  # (batch*seq, features)
    original_corr = torch.corrcoef(original_flat.T)  # (features, features)
    
    # 提取非对角线元素
    mask = ~torch.eye(n_features, dtype=torch.bool)
    original_corr_off_diag = original_corr[mask].abs()
    
    print(f"\nOriginal data correlation matrix (diagonal=1.0):")
    print(f"  Mean off-diagonal: {original_corr_off_diag.mean().item():.4f}")
    print(f"  Max off-diagonal: {original_corr_off_diag.max().item():.4f}")
    
    # 测试 adapter 编码后的相关性
    adapters = {
        'linear_ae': build_adapter('linear_ae', n_features, n_features),
        'hyc': build_adapter('hyc', n_features, n_features)
    }
    
    results = {}
    
    for name, adapter in adapters.items():
        print(f"\n{name}:")
        
        with torch.no_grad():
            encoded = adapter.encode(sample)
        
        encoded_flat = encoded.reshape(-1, adapter.n_components)
        encoded_corr = torch.corrcoef(encoded_flat.T)
        
        encoded_corr_off_diag = encoded_corr[mask].abs()
        
        print(f"  Encoded correlation matrix:")
        print(f"    Mean off-diagonal: {encoded_corr_off_diag.mean().item():.4f}")
        print(f"    Max off-diagonal: {encoded_corr_off_diag.max().item():.4f}")
        
        # 检查 adapter 是否改变了相关性结构
        corr_diff = (encoded_corr_off_diag.mean() - original_corr_off_diag.mean()).item()
        print(f"  Correlation change: {corr_diff:+.4f}")
        
        results[name] = {
            'original_corr_mean': original_corr_off_diag.mean().item(),
            'original_corr_max': original_corr_off_diag.max().item(),
            'encoded_corr_mean': encoded_corr_off_diag.mean().item(),
            'encoded_corr_max': encoded_corr_off_diag.max().item(),
            'corr_change': corr_diff
        }
    
    return results

def test_gradient_flow():
    """实验 3：检查 adapter 的梯度流动。
    
    如果 adapter 的梯度很小或为零，说明它没有在学习。
    """
    print("\n" + "="*70)
    print("Experiment 3: Gradient Flow Analysis")
    print("="*70)
    
    # 加载数据
    dataset = 'etth1'
    context_length = 96
    horizon = 96
    
    train_data, _, n_features = load_adapts_dataset(
        dataset, context_length, horizon, split='train', normalize=False
    )
    
    scaler = FeatureScaler(mode="standard")
    scaler.fit(train_data)
    train_data_scaled = scaler.transform(train_data)
    
    # 创建完整的 pipeline
    sample = torch.tensor(train_data_scaled[:32], dtype=torch.float32)
    
    # 加载 backbone
    backbone = load_moment_small(context_length, horizon)
    
    adapters = {
        'linear_ae': build_adapter('linear_ae', n_features, n_features),
        'hyc': build_adapter('hyc', n_features, n_features)
    }
    
    results = {}
    
    for name, adapter in adapters.items():
        print(f"\n{name}:")
        
        # Forward pass with gradient tracking
        adapter.zero_grad()
        
        # Adapter encode -> backbone
        encoded = adapter.encode(sample)
        
        # Backbone expects (batch, channels, seq_len)
        # encoded is (batch, seq_len, features)
        encoded_ch = encoded.permute(0, 2, 1)  # (batch, features, seq_len)
        
        with torch.no_grad():
            predictions = backbone(encoded_ch)
        
        # Loss (dummy target)
        target = torch.randn_like(predictions)
        loss = ((predictions - target) ** 2).mean()
        loss.backward()
        
        # 检查梯度
        total_grad_norm = 0
        for param in adapter.parameters():
            if param.grad is not None:
                total_grad_norm += param.grad.norm().item() ** 2
        
        total_grad_norm = np.sqrt(total_grad_norm)
        
        print(f"  Loss: {loss.item():.4f}")
        print(f"  Total gradient norm: {total_grad_norm:.6f}")
        print(f"  Gradient flow: {'OK' if total_grad_norm > 1e-6 else 'BLOCKED'}")
        
        results[name] = {
            'loss': loss.item(),
            'grad_norm': total_grad_norm,
            'gradient_flow': total_grad_norm > 1e-6
        }
    
    return results

def test_backbone_vs_adapter():
    """实验 4：对比 backbone 单独 vs backbone+adapter 的性能。
    
    如果 adapter 没有帮助，可能是因为 backbone 已经足够好。
    """
    print("\n" + "="*70)
    print("Experiment 4: Backbone vs Backbone+Adapter")
    print("="*70)
    
    # 加载数据
    dataset = 'etth1'
    context_length = 96
    horizon = 96
    
    train_data, _, n_features = load_adapts_dataset(
        dataset, context_length, horizon, split='train', normalize=False
    )
    val_data, _, _ = load_adapts_dataset(
        dataset, context_length, horizon, split='val', normalize=False
    )
    
    scaler = FeatureScaler(mode="standard")
    scaler.fit(train_data)
    train_data_scaled = scaler.transform(train_data)
    val_data_scaled = scaler.transform(val_data)
    
    # 加载 backbone
    backbone = load_moment_small(context_length, horizon)
    
    # 测试 backbone 单独
    print("\nBackbone only (no adapter):")
    sample = torch.tensor(val_data_scaled[:32], dtype=torch.float32)
    
    # Backbone expects (batch, channels, seq_len)
    sample_ch = sample.permute(0, 2, 1)  # (batch, features, seq_len)
    
    with torch.no_grad():
        predictions = backbone(sample_ch)
    
    # Dummy target
    target = torch.randn_like(predictions)
    loss = ((predictions - target) ** 2).mean()
    
    print(f"  Predictions shape: {predictions.shape}")
    print(f"  Loss: {loss.item():.4f}")
    
    results = {
        'backbone_only': {
            'predictions_shape': list(predictions.shape),
            'loss': loss.item()
        }
    }
    
    return results

def main():
    print("="*70)
    print("DIAGNOSTIC EXPERIMENTS: Why Don't Adapters Help?")
    print("="*70)
    
    all_results = {}
    
    # 实验 1：Adapter-only
    try:
        all_results['adapter_only'] = test_adapter_only()
    except Exception as e:
        print(f"\nExperiment 1 failed: {e}")
        import traceback
        traceback.print_exc()
        all_results['adapter_only'] = {'error': str(e)}
    
    # 实验 2：跨变量相关性
    try:
        all_results['cross_variable'] = test_cross_variable_correlation()
    except Exception as e:
        print(f"\nExperiment 2 failed: {e}")
        import traceback
        traceback.print_exc()
        all_results['cross_variable'] = {'error': str(e)}
    
    # 实验 3：梯度流动
    try:
        all_results['gradient_flow'] = test_gradient_flow()
    except Exception as e:
        print(f"\nExperiment 3 failed: {e}")
        import traceback
        traceback.print_exc()
        all_results['gradient_flow'] = {'error': str(e)}
    
    # 实验 4：Backbone vs Adapter
    try:
        all_results['backbone_vs_adapter'] = test_backbone_vs_adapter()
    except Exception as e:
        print(f"\nExperiment 4 failed: {e}")
        import traceback
        traceback.print_exc()
        all_results['backbone_vs_adapter'] = {'error': str(e)}
    
    # 保存结果
    output_dir = Path('results/diagnostics')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / 'diagnostic_results.json'
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\n" + "="*70)
    print(f"Results saved to: {output_file}")
    print("="*70)
    
    # 总结
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    for exp_name, exp_results in all_results.items():
        print(f"\n{exp_name}:")
        if 'error' in exp_results:
            print(f"  ERROR: {exp_results['error']}")
        else:
            for adapter, metrics in exp_results.items():
                print(f"  {adapter}: {metrics}")

if __name__ == '__main__':
    main()
