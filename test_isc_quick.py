"""快速 ISC 测试 - 只在 ETTh1 上测试三种适配器。"""
import sys
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset, SlidingWindowDataset
from src.preprocessing import FeatureScaler
from src.input_side_adapter import InputSideAdapterV2
from src.adapts_train import train_epoch, evaluate

def quick_isc_test(adapter_type, seed=42, max_epochs=5):
    """快速测试单个适配器。"""
    print(f"\n{'='*60}")
    print(f"Quick ISC Test: {adapter_type} (max {max_epochs} epochs)")
    print(f"{'='*60}")
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 加载 ETTh1 数据
    dataset, context, horizon = 'etth1', 96, 96
    
    train_data_raw, _, n_features = load_adapts_dataset(dataset, context, horizon, split='train', normalize=False)
    val_data_raw, _, _ = load_adapts_dataset(dataset, context, horizon, split='val', normalize=False)
    test_data_raw, _, _ = load_adapts_dataset(dataset, context, horizon, split='test', normalize=False)
    
    print(f"Data: {n_features} features, train={train_data_raw.shape[0]} samples")
    
    # StandardScaler
    scaler = FeatureScaler(mode="standard")
    scaler.fit(train_data_raw)
    train_data = scaler.transform(train_data_raw)
    val_data = scaler.transform(val_data_raw)
    test_data = scaler.transform(test_data_raw)
    
    # 使用 stride=10 减少样本数量（快速测试）
    train_dataset = SlidingWindowDataset(train_data, context, horizon, stride=10)
    val_dataset = SlidingWindowDataset(val_data, context, horizon, stride=10)
    test_dataset = SlidingWindowDataset(test_data, context, horizon, stride=10)
    
    print(f"Windows (stride=10): train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)
    test_loader = DataLoader(test_dataset, batch_size=32)
    
    # 创建模型
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = InputSideAdapterV2(
        n_features=n_features,
        context_length=context,
        horizon=horizon,
        adapter_type=adapter_type,
        adapter_dim=128,
        top_k=4,
        residual_scale=0.1
    ).to(device)
    
    model.set_trainable()
    
    trainable = model.count_trainable()
    print(f"Trainable params: {trainable:,}")
    
    # 训练
    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=1e-3)
    
    for epoch in range(1, max_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_mse, val_mae = evaluate(model, val_loader, device)
        print(f"Epoch {epoch}/{max_epochs}: loss={train_loss:.4f}, val_mse={val_mse:.4f}, val_mae={val_mae:.4f}")
    
    # 测试
    test_mse, test_mae = evaluate(model, test_loader, device)
    
    curvature = None
    if adapter_type == 'hyc' and model.adapter is not None:
        curvature = model.adapter.get_curvature()
    
    print(f"\nFinal Test Results:")
    print(f"  Test MSE: {test_mse:.4f}")
    print(f"  Test MAE: {test_mae:.4f}")
    if curvature is not None:
        print(f"  Curvature: {curvature:.4f}")
    
    return {
        'adapter': adapter_type,
        'test_mse': float(test_mse),
        'test_mae': float(test_mae),
        'trainable': trainable,
        'curvature': float(curvature) if curvature else None
    }

def main():
    print("\n" + "="*60)
    print("Quick ISC Test on ETTh1")
    print("="*60)
    
    results = []
    
    for adapter in ['none', 'euclidean', 'hyc']:
        try:
            result = quick_isc_test(adapter, seed=42, max_epochs=5)
            results.append(result)
        except Exception as e:
            print(f"ERROR with {adapter}: {e}")
            import traceback
            traceback.print_exc()
    
    # 汇总
    print("\n\n" + "="*60)
    print("Summary")
    print("="*60)
    print(f"{'Adapter':<12} {'Test MSE':>10} {'Test MAE':>10} {'Trainable':>12}")
    print("-"*60)
    
    for r in results:
        print(f"{r['adapter']:<12} {r['test_mse']:>10.4f} {r['test_mae']:>10.4f} {r['trainable']:>12,}")
    
    # 对比
    if len(results) >= 2:
        best = min(results, key=lambda r: r['test_mse'])
        print(f"\nBest: {best['adapter']} with test_mse={best['test_mse']:.4f}")
        
        for r in results:
            if r != best:
                diff = (r['test_mse'] - best['test_mse']) / best['test_mse'] * 100
                print(f"  {r['adapter']:<12}: {diff:+.1f}% vs best")

if __name__ == '__main__':
    main()
