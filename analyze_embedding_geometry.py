"""Embedding 空间几何结构分析。

调查问题：
1. Backbone 的 embedding 是否具有层次/树结构（双曲几何适用条件）？
2. HyC 学习到的曲率参数是否有意义？
3. 不同 adapter 如何改变 embedding 空间？
"""
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset
from src.preprocessing import FeatureScaler
from src.output_side_conditioning import OSCModel


def compute_gromov_delta(points):
    """计算 Gromov 双曲性常数（近似）。
    
    Gromov δ 衡量四点条件：
    d(x,y) + d(z,w) <= max(d(x,z)+d(y,w), d(x,w)+d(y,z)) + 2δ
    
    如果 δ 接近 0，空间是树状的（适合双曲嵌入）。
    """
    n = min(len(points), 100)  # 限制样本数
    if n < 4:
        return float('inf')
    
    # 随机采样点
    indices = np.random.choice(len(points), n, replace=False)
    pts = points[indices]
    
    # 计算距离矩阵
    dist_matrix = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=-1))
    
    # 计算 Gromov 乘积
    deltas = []
    n_samples = min(1000, n * (n-1) * (n-2) * (n-3) // 24)
    
    for _ in range(n_samples):
        i, j, k, l = np.random.choice(n, 4, replace=False)
        
        d_ij = dist_matrix[i, j]
        d_kl = dist_matrix[k, l]
        d_ik = dist_matrix[i, k]
        d_jl = dist_matrix[j, l]
        d_il = dist_matrix[i, l]
        d_jk = dist_matrix[j, k]
        
        # Gromov product at i
        sum1 = d_ij + d_kl
        sum2 = d_ik + d_jl
        sum3 = d_il + d_jk
        
        max_sum = max(sum2, sum3)
        delta = max(0, (sum1 - max_sum) / 2)
        deltas.append(delta)
    
    return np.mean(deltas) if deltas else 0


def analyze_embedding_geometry(model, data_loader, device, n_samples=100):
    """分析 embedding 空间的几何结构。"""
    model.eval()
    
    all_embeddings = []
    
    with torch.no_grad():
        for batch_x, _ in data_loader:
            batch_x = batch_x.to(device)
            x_ch = batch_x.permute(0, 2, 1)
            
            embeddings, _ = model._get_embeddings(x_ch)
            all_embeddings.append(embeddings.cpu().numpy())
            
            if len(all_embeddings) * batch_x.shape[0] >= n_samples:
                break
    
    embeddings = np.concatenate(all_embeddings, axis=0)[:n_samples]
    
    # 重塑为 (n_windows * n_features, n_patches, d_model)
    n_windows, n_patches, d_model = embeddings.shape
    
    # 分析 1: Patch 级 embedding 的双曲性
    # 将每个 patch 视为一个点
    patch_embeddings = embeddings.reshape(-1, d_model)
    
    # 分析 2: Window 级 embedding（平均 patch）
    window_embeddings = embeddings.mean(axis=1)
    
    # 计算 Gromov δ
    gromov_patch = compute_gromov_delta(patch_embeddings)
    gromov_window = compute_gromov_delta(window_embeddings)
    
    # 分析 3: Embedding 统计
    mean_norm = np.linalg.norm(patch_embeddings, axis=1).mean()
    std_norm = np.linalg.norm(patch_embeddings, axis=1).std()
    
    # 分析 4: Pairwise 距离分布
    n_pairs = min(10000, len(patch_embeddings) * (len(patch_embeddings) - 1) // 2)
    idx = np.random.choice(len(patch_embeddings), (n_pairs, 2), replace=True)
    idx[:, 0] = np.minimum(idx[:, 0], idx[:, 1] - 1)
    idx[:, 1] = np.maximum(idx[:, 0] + 1, idx[:, 1])
    
    distances = np.sqrt(((patch_embeddings[idx[:, 0]] - patch_embeddings[idx[:, 1]]) ** 2).sum(axis=1))
    
    return {
        'gromov_delta_patch': float(gromov_patch),
        'gromov_delta_window': float(gromov_window),
        'mean_norm': float(mean_norm),
        'std_norm': float(std_norm),
        'distance_mean': float(distances.mean()),
        'distance_std': float(distances.std()),
        'distance_min': float(distances.min()),
        'distance_max': float(distances.max()),
        'n_embeddings': n_windows * n_patches,
        'n_patches': n_patches,
        'd_model': d_model
    }


def analyze_learned_curvature(model_path, device):
    """分析 HyC adapter 学习到的曲率参数。"""
    model = torch.load(model_path, map_location=device)
    
    if not hasattr(model, 'emb_adapter') or model.adapter_type != 'hyc':
        return None
    
    curvature = model.emb_adapter.transform._get_curvature().item()
    log_curvature = model.emb_adapter.transform.log_curvature.item()
    
    return {
        'curvature': curvature,
        'log_curvature': log_curvature,
        'curvature_initial': 1.0
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device:", device)
    
    # 配置
    dataset = 'etth1'
    context_length = 96
    horizon = 96
    
    # 加载数据
    print("\nLoading data...")
    train_data, _, n_features = load_adapts_dataset(
        dataset, context_length, horizon, split='train', normalize=False
    )
    
    scaler = FeatureScaler(mode='standard')
    scaler.fit(train_data)
    train_scaled = scaler.transform(train_data)
    
    # 创建窗口
    stride = 10
    windows = []
    targets = []
    for i in range(0, len(train_scaled) - context_length - horizon + 1, stride):
        windows.append(train_scaled[i:i+context_length])
        targets.append(train_scaled[i+context_length:i+context_length+horizon])
    
    windows = np.array(windows[:200])  # 限制样本数
    targets = np.array(targets[:200])
    
    from torch.utils.data import DataLoader, TensorDataset
    data_loader = DataLoader(
        TensorDataset(
            torch.tensor(windows, dtype=torch.float32),
            torch.tensor(targets, dtype=torch.float32)
        ),
        batch_size=32,
        shuffle=False
    )
    
    results = {}
    
    # 分析 1: 无 adapter 的 embedding 几何
    print("\n" + "="*70)
    print("Analyzing baseline (no adapter) embedding geometry...")
    print("="*70)
    
    model_none = OSCModel(
        n_features=n_features,
        context_length=context_length,
        horizon=horizon,
        adapter_type='none'
    ).to(device)
    
    geom_none = analyze_embedding_geometry(model_none, data_loader, device, n_samples=100)
    results['baseline'] = geom_none
    
    print(f"Gromov δ (patch-level): {geom_none['gromov_delta_patch']:.4f}")
    print(f"Gromov δ (window-level): {geom_none['gromov_delta_window']:.4f}")
    print(f"Mean norm: {geom_none['mean_norm']:.4f} ± {geom_none['std_norm']:.4f}")
    print(f"Pairwise distance: {geom_none['distance_mean']:.4f} ± {geom_none['distance_std']:.4f}")
    print(f"  Range: [{geom_none['distance_min']:.4f}, {geom_none['distance_max']:.4f}]")
    
    # 分析 2: HyC adapter 的 embedding 几何
    print("\n" + "="*70)
    print("Analyzing HyC adapter embedding geometry...")
    print("="*70)
    
    model_hyc = OSCModel(
        n_features=n_features,
        context_length=context_length,
        horizon=horizon,
        adapter_type='hyc'
    ).to(device)
    
    geom_hyc = analyze_embedding_geometry(model_hyc, data_loader, device, n_samples=100)
    results['hyc'] = geom_hyc
    
    print(f"Gromov δ (patch-level): {geom_hyc['gromov_delta_patch']:.4f}")
    print(f"Gromov δ (window-level): {geom_hyc['gromov_delta_window']:.4f}")
    print(f"Mean norm: {geom_hyc['mean_norm']:.4f} ± {geom_hyc['std_norm']:.4f}")
    print(f"Pairwise distance: {geom_hyc['distance_mean']:.4f} ± {geom_hyc['distance_std']:.4f}")
    print(f"  Range: [{geom_hyc['distance_min']:.4f}, {geom_hyc['distance_max']:.4f}]")
    
    # 分析 3: HyC 学习到的曲率
    print("\n" + "="*70)
    print("Analyzing learned curvature parameter...")
    print("="*70)
    
    curvature_info = {
        'curvature_initial': model_hyc.emb_adapter.transform._get_curvature().item(),
        'log_curvature': model_hyc.emb_adapter.transform.log_curvature.item()
    }
    results['curvature'] = curvature_info
    
    print(f"Initial curvature: {curvature_info['curvature_initial']:.4f}")
    print(f"Log curvature: {curvature_info['log_curvature']:.4f}")
    
    # 分析 4: 比较
    print("\n" + "="*70)
    print("Comparison: Baseline vs HyC")
    print("="*70)
    
    delta_change_patch = geom_hyc['gromov_delta_patch'] - geom_none['gromov_delta_patch']
    delta_change_window = geom_hyc['gromov_delta_window'] - geom_none['gromov_delta_window']
    
    print(f"Gromov δ change (patch): {delta_change_patch:+.4f}")
    print(f"Gromov δ change (window): {delta_change_window:+.4f}")
    
    norm_change = geom_hyc['mean_norm'] - geom_none['mean_norm']
    print(f"Mean norm change: {norm_change:+.4f}")
    
    dist_change = geom_hyc['distance_mean'] - geom_none['distance_mean']
    print(f"Mean distance change: {dist_change:+.4f}")
    
    # 判断是否适合双曲嵌入
    print("\n" + "="*70)
    print("Interpretation")
    print("="*70)
    
    if geom_none['gromov_delta_patch'] < 1.0:
        print("✓ Embedding space has tree-like structure (low Gromov δ)")
        print("  → Hyperbolic geometry is appropriate")
    else:
        print("✗ Embedding space is NOT tree-like (high Gromov δ)")
        print("  → Hyperbolic geometry may not help")
    
    if abs(delta_change_patch) < 0.1:
        print("✓ HyC preserves geometric structure (small δ change)")
    else:
        print("✗ HyC significantly alters geometry")
    
    if abs(norm_change) < 0.5:
        print("✓ HyC preserves embedding magnitudes")
    else:
        print("✗ HyC changes embedding scale significantly")
    
    # 保存结果
    output_file = Path('results/embedding_geometry_analysis.json')
    output_file.parent.mkdir(exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()
