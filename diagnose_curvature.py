"""诊断曲率参数为什么不学习。"""
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset
from src.preprocessing import FeatureScaler
from src.output_side_conditioning import OSCModel


def create_windows(data, ctx, hz, stride=10):
    windows, targets = [], []
    for i in range(0, len(data) - ctx - hz + 1, stride):
        windows.append(data[i:i+ctx])
        targets.append(data[i+ctx:i+ctx+hz])
    return np.array(windows), np.array(targets)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    dataset = 'etth1'
    ctx, hz = 96, 96
    
    train_data, _, nf = load_adapts_dataset(dataset, ctx, hz, split='train', normalize=False)
    scaler = FeatureScaler(mode='standard')
    scaler.fit(train_data)
    train_s = scaler.transform(train_data)
    
    tw, tt = create_windows(train_s, ctx, hz, stride=10)
    loader = DataLoader(
        TensorDataset(torch.tensor(tw, dtype=torch.float32), torch.tensor(tt, dtype=torch.float32)),
        batch_size=32, shuffle=True
    )
    
    model = OSCModel(nf, ctx, hz, 'hyc').to(device)
    
    print("="*70)
    print("Diagnosing curvature parameter gradient")
    print("="*70)
    
    # 获取一个 batch
    bx, by = next(iter(loader))
    bx = bx.to(device)
    by = by.to(device)
    
    # Forward
    model.train()
    pred = model(bx)
    loss_pred = nn.MSELoss()(pred, by)
    loss_hyp = model.hyperbolic_loss()
    loss_total = loss_pred + loss_hyp
    
    print(f"\nPrediction loss: {loss_pred.item():.6f}")
    print(f"Hyperbolic loss: {loss_hyp.item():.6f}")
    print(f"Total loss: {loss_total.item():.6f}")
    print(f"Hyperbolic weight: {model.emb_adapter.transform.hyperbolic_weight}")
    
    # Backward
    loss_total.backward()
    
    # 检查曲率参数的梯度
    log_curv_param = model.emb_adapter.transform.log_curvature
    print(f"\nCurvature parameter:")
    print(f"  Value: {log_curv_param.item():.6f}")
    print(f"  Requires grad: {log_curv_param.requires_grad}")
    print(f"  Grad: {log_curv_param.grad}")
    
    if log_curv_param.grad is not None:
        print(f"  Grad abs: {log_curv_param.grad.abs().item():.8f}")
    else:
        print("  WARNING: No gradient! Parameter is disconnected from loss.")
    
    # 检查其他参数的梯度
    print(f"\nOther parameter gradients:")
    for name, param in model.emb_adapter.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            print(f"  {name}: grad_norm={grad_norm:.6f}")
        else:
            print(f"  {name}: NO GRADIENT")
    
    # 手动计算曲率对 hyperbolic loss 的影响
    print(f"\n" + "="*70)
    print("Manual curvature sensitivity analysis")
    print("="*70)
    
    model.eval()
    curv_param = model.emb_adapter.transform
    initial_log_curv = log_curv_param.item()
    
    print(f"\nTesting curvature values around {initial_log_curv:.3f}:")
    for delta in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        test_log_curv = initial_log_curv + delta
        test_curv = np.exp(test_log_curv) + 0.1
        
        # Temporarily set curvature
        with torch.no_grad():
            log_curv_param.fill_(test_log_curv)
        
        # Forward
        with torch.no_grad():
            pred_test = model(bx)
            loss_test = model.hyperbolic_loss()
        
        print(f"  log_curv={test_log_curv:+.2f} -> curv={test_curv:.3f} -> hyp_loss={loss_test.item():.6f}")
    
    # Restore
    with torch.no_grad():
        log_curv_param.fill_(initial_log_curv)
    
    # 分析 hyperbolic loss 的计算
    print(f"\n" + "="*70)
    print("Hyperbolic loss computation analysis")
    print("="*70)
    
    # 检查 internal state
    model.train()
    with torch.no_grad():
        x_ch = bx.permute(0, 2, 1)
        embeddings, _ = model._get_embeddings(x_ch)
        
        # 通过 adapter
        e_adapter = model.emb_adapter(embeddings)
        
        # 检查 _last_hyp_loss
        last_hyp = model.emb_adapter.transform._last_hyp_loss
        print(f"_last_hyp_loss: {last_hyp.item():.6f}")
        
        # 检查 curvature
        curv = model.emb_adapter.transform._get_curvature()
        print(f"Current curvature: {curv.item():.6f}")
        
        # 检查 hyperbolic weight
        weight = model.emb_adapter.transform.hyperbolic_weight
        print(f"Hyperbolic weight: {weight}")
    
    print(f"\n" + "="*70)
    print("Root cause analysis")
    print("="*70)
    
    print("""
Possible issues:
1. Curvature parameter has zero gradient (disconnected from loss)
2. Hyperbolic loss is too small relative to prediction loss
3. Curvature only affects hyperbolic regularization, not main forward pass
4. Gradient is too small to update effectively

Recommendations:
- Check if log_curvature is actually used in forward pass
- Consider making curvature affect the main transformation
- Increase hyperbolic_weight to make curvature more influential
- Or: Remove curvature learning, fix it to a reasonable value
""")


if __name__ == '__main__':
    main()
