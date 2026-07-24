"""多数据集 Input-Side Conditioning 实验。

测试 ISC 架构在 ETTh1、Weather、ExchangeRate、Illness 上的表现。
对比：none (no adapter)、euclidean、hyc
"""
import sys
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
import json

sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset, SlidingWindowDataset
from src.preprocessing import FeatureScaler
from src.input_side_adapter import InputSideAdapterV2
from src.adapts_train import train_epoch, evaluate

def run_isc_experiment(dataset, context, horizon, adapter_type, seed=42, max_epochs=15):
    """运行单个 ISC 实验。"""
    print(f"\n{'='*70}")
    print(f"ISC Experiment: {dataset} ctx={context} hz={horizon} adapter={adapter_type}")
    print(f"{'='*70}")
    
    # 设置随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 加载数据
    train_data_raw, _, n_features = load_adapts_dataset(dataset, context, horizon, split='train', normalize=False)
    val_data_raw, _, _ = load_adapts_dataset(dataset, context, horizon, split='val', normalize=False)
    test_data_raw, _, _ = load_adapts_dataset(dataset, context, horizon, split='test', normalize=False)
    
    print(f"Data: train={train_data_raw.shape}, val={val_data_raw.shape}, test={test_data_raw.shape}")
    
    # StandardScaler 归一化
    scaler = FeatureScaler(mode="standard")
    scaler.fit(train_data_raw)
    train_data = scaler.transform(train_data_raw)
    val_data = scaler.transform(val_data_raw)
    test_data = scaler.transform(test_data_raw)
    
    # 创建数据集（stride=1 用于完整数据）
    train_dataset = SlidingWindowDataset(train_data, context, horizon, stride=1)
    val_dataset = SlidingWindowDataset(val_data, context, horizon, stride=1)
    test_dataset = SlidingWindowDataset(test_data, context, horizon, stride=1)
    
    print(f"Windows: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")
    
    # 创建 DataLoader
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # 创建模型
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = InputSideAdapterV2(
        n_features=n_features,
        context_length=context,
        horizon=horizon,
        adapter_type=adapter_type,
        adapter_dim=128,
        top_k=min(4, n_features),
        residual_scale=0.1
    ).to(device)
    
    model.set_trainable()
    
    trainable_params = model.count_trainable()
    total_params = model.count_total()
    print(f"Model: adapter={adapter_type}, trainable={trainable_params:,}, total={total_params:,}")
    
    # 训练
    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)
    
    best_val_mse = float('inf')
    best_state = None
    patience_counter = 0
    
    for epoch in range(1, max_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_mse, val_mae = evaluate(model, val_loader, device)
        scheduler.step(val_mse)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:2d}/{max_epochs}: loss={train_loss:.4f}, val_mse={val_mse:.4f}, val_mae={val_mae:.4f}, lr={current_lr:.6f}")
        
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 4:
                print(f"Early stopping at epoch {epoch}")
                break
        
        if current_lr < 1e-6:
            print(f"Learning rate too small ({current_lr:.2e}), stopping")
            break
    
    # 恢复最佳模型
    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.to(device)
    
    # 最终评估
    test_mse, test_mae = evaluate(model, test_loader, device)
    val_mse, val_mae = evaluate(model, val_loader, device)
    
    print(f"\nFinal Results:")
    print(f"  Val MSE:  {val_mse:.4f}")
    print(f"  Val MAE:  {val_mae:.4f}")
    print(f"  Test MSE: {test_mse:.4f}")
    print(f"  Test MAE: {test_mae:.4f}")
    
    # 获取 curvature（如果是 HyC）
    curvature = None
    if adapter_type == 'hyc' and model.adapter is not None:
        curvature = model.adapter.get_curvature()
        print(f"  Curvature: {curvature:.4f}")
    
    return {
        'dataset': dataset,
        'context': context,
        'horizon': horizon,
        'adapter': adapter_type,
        'n_features': n_features,
        'val_mse': float(val_mse),
        'val_mae': float(val_mae),
        'test_mse': float(test_mse),
        'test_mae': float(test_mae),
        'trainable_params': trainable_params,
        'total_params': total_params,
        'epochs': epoch,
        'curvature': float(curvature) if curvature is not None else None
    }

def main():
    """运行多数据集 ISC 实验。"""
    print("\n" + "="*70)
    print("Multi-Dataset Input-Side Conditioning Experiments")
    print("="*70)
    
    # 实验配置
    configs = [
        ('etth1', 96, 96),
        ('etth1', 96, 336),
        ('weather', 96, 96),
        ('exchangerate', 96, 96),
    ]
    
    adapter_types = ['none', 'euclidean', 'hyc']
    
    results = []
    
    for dataset, context, horizon in configs:
        for adapter_type in adapter_types:
            try:
                result = run_isc_experiment(
                    dataset, context, horizon, adapter_type,
                    seed=42, max_epochs=15
                )
                results.append(result)
            except Exception as e:
                print(f"ERROR: {e}")
                import traceback
                traceback.print_exc()
    
    # 汇总结果
    print("\n\n" + "="*70)
    print("Summary: ISC Results")
    print("="*70)
    print(f"{'Dataset':<14} {'Hor':>4} {'Adapter':<12} {'Val MSE':>9} {'Test MSE':>10} {'Test MAE':>10}")
    print("-"*70)
    
    for r in results:
        print(f"{r['dataset']:<14} {r['horizon']:>4} {r['adapter']:<12} {r['val_mse']:>9.4f} {r['test_mse']:>10.4f} {r['test_mae']:>10.4f}")
    
    # 保存结果
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    output_file = results_dir / 'isc_multi_dataset.json'
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_file}")
    
    # 分析
    print("\n" + "="*70)
    print("Analysis: HyC vs Euclidean vs None")
    print("="*70)
    
    for dataset, context, horizon in configs:
        print(f"\n{dataset} (ctx={context}, hz={horizon}):")
        
        dataset_results = [r for r in results if r['dataset'] == dataset and r['horizon'] == horizon]
        
        if not dataset_results:
            print("  No results")
            continue
        
        # 找到最佳结果
        best = min(dataset_results, key=lambda r: r['test_mse'])
        
        for r in sorted(dataset_results, key=lambda r: r['test_mse']):
            marker = " <-- best" if r == best else ""
            diff = ((r['test_mse'] - best['test_mse']) / best['test_mse'] * 100) if r != best else 0
            print(f"  {r['adapter']:<12}: test_mse={r['test_mse']:.4f} ({diff:+.1f}%){marker}")
            
            if r['curvature'] is not None:
                print(f"                curvature={r['curvature']:.4f}")

if __name__ == '__main__':
    main()
