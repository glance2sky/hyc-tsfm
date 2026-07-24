"""测试 AdaPTS 两阶段训练（正确归一化版本）。

使用 FeatureScaler 显式标准化数据。
"""
import sys
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset, SlidingWindowDataset
from src.preprocessing import FeatureScaler
from src.moment_adapter import MomentAdapterModel
from src.adapts_two_phase import train_adapts_style

def run_two_phase_test(dataset='etth1', context=96, horizon=96, adapter='no_adapter',
                       phase1_epochs=10, phase2_epochs=30, seed=42):
    """运行两阶段训练测试。"""
    print(f"\n{'='*70}")
    print(f"Two-Phase Training Test")
    print(f"Dataset: {dataset}, Context: {context}, Horizon: {horizon}")
    print(f"Adapter: {adapter}, Phase1: {phase1_epochs}, Phase2: {phase2_epochs}")
    print(f"{'='*70}")
    
    # 设置随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 加载原始数据（不应用 normalize，因为 load_adapts_dataset 的 normalize 不执行 StandardScaler）
    train_data_raw, _, n_features = load_adapts_dataset(
        dataset, context, horizon, split='train', normalize=False
    )
    val_data_raw, _, _ = load_adapts_dataset(
        dataset, context, horizon, split='val', normalize=False
    )
    test_data_raw, _, _ = load_adapts_dataset(
        dataset, context, horizon, split='test', normalize=False
    )
    
    print(f"Raw data: train={train_data_raw.shape}, val={val_data_raw.shape}, test={test_data_raw.shape}")
    print(f"Raw range: [{train_data_raw.min():.2f}, {train_data_raw.max():.2f}], mean={train_data_raw.mean():.2f}, std={train_data_raw.std():.2f}")
    
    # 应用 StandardScaler 归一化
    scaler = FeatureScaler(mode="standard")
    scaler.fit(train_data_raw)
    train_data = scaler.transform(train_data_raw)
    val_data = scaler.transform(val_data_raw)
    test_data = scaler.transform(test_data_raw)
    
    print(f"Scaled range: [{train_data.min():.2f}, {train_data.max():.2f}], mean={train_data.mean():.2f}, std={train_data.std():.2f}")
    
    # 创建数据集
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
    print(f"Device: {device}")
    
    model = MomentAdapterModel(
        n_features=n_features,
        context_length=context,
        horizon=horizon,
        adapter_name=adapter
    ).to(device)
    
    print(f"Model created: {adapter}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params:,}")
    
    # 两阶段训练
    results = train_adapts_style(
        model, train_loader, val_loader, test_loader, device,
        phase1_epochs=phase1_epochs,
        phase2_epochs=phase2_epochs,
        lr=1e-3
    )
    
    return results

def main():
    """主测试函数。"""
    print("\n" + "="*70)
    print("AdaPTS Two-Phase Training Validation")
    print("="*70)
    
    # 测试配置
    test_configs = [
        ('no_adapter', 'Baseline (no adapter)'),
        ('linear_ae', 'LinearAE adapter'),
        ('pca', 'PCA adapter'),
    ]
    
    results = {}
    
    for adapter, desc in test_configs:
        print(f"\n\n{'#'*70}")
        print(f"# {desc}")
        print(f"{'#'*70}")
        
        try:
            result = run_two_phase_test(
                dataset='etth1',
                context=96,
                horizon=96,
                adapter=adapter,
                phase1_epochs=10,
                phase2_epochs=30,
                seed=42
            )
            results[adapter] = result
        except Exception as e:
            print(f"ERROR: {e}")
            import traceback
            traceback.print_exc()
            results[adapter] = {'error': str(e)}
    
    # 汇总结果
    print("\n\n" + "="*70)
    print("Summary: Two-Phase Training Results")
    print("="*70)
    print(f"{'Adapter':<20} {'Phase1 Val':<12} {'Phase2 Val':<12} {'Test MSE':<12} {'Test MAE':<12}")
    print("-"*70)
    
    for adapter, result in results.items():
        if 'error' in result:
            print(f"{adapter:<20} ERROR: {result['error']}")
        else:
            print(f"{adapter:<20} {result['phase1_val_mse']:>10.4f}  {result['phase2_val_mse']:>10.4f}  {result['test_mse']:>10.4f}  {result['test_mae']:>10.4f}")
    
    print("\n" + "="*70)
    print("Baseline Comparison")
    print("="*70)
    print("no_adapter (single-phase, with StandardScaler): 0.434")
    print("="*70)
    
    # 分析
    print("\n" + "="*70)
    print("Analysis")
    print("="*70)
    
    if 'no_adapter' in results and 'error' not in results['no_adapter']:
        baseline_mse = results['no_adapter']['test_mse']
        print(f"\nTwo-Phase no_adapter: {baseline_mse:.4f}")
        print(f"Previous baseline:    0.4340")
        print(f"Difference:           {baseline_mse - 0.434:+.4f}")
        
        if baseline_mse < 0.45:
            print("[OK] Two-phase training achieves comparable performance")
        else:
            print("[FAIL] Two-phase training needs improvement")
    
    for adapter in ['linear_ae', 'pca']:
        if adapter in results and 'error' not in results[adapter]:
            adapter_mse = results[adapter]['test_mse']
            if 'no_adapter' in results:
                baseline = results['no_adapter']['test_mse']
                improvement = (baseline - adapter_mse) / baseline * 100
                print(f"\n{adapter}: {adapter_mse:.4f} vs baseline {baseline:.4f} ({improvement:+.1f}%)")
                if adapter_mse < baseline:
                    print(f"  [OK] Adapter improves over baseline!")
                else:
                    print(f"  [FAIL] Adapter still underperforms baseline")

if __name__ == '__main__':
    main()
