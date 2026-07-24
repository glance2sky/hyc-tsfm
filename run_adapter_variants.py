"""OSC Adapter 变体实验。

测试多种改进方案来理解为什么改进小：
- Variant A: 固定曲率 + 更强 hyperbolic weight
- Variant B: 减小 adapter 容量（更轻扰动）
- Variant C: 可学习的 skip 连接缩放
- Variant D: 更强 hyperbolic 正则化 (weight=1.0)
- Variant E: 纯双曲投影（无 MLP，仅几何变换）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import sys
import json
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset
from src.preprocessing import FeatureScaler
from src.output_side_conditioning import OSCModel, EmbeddingAdapter, HyCEmbeddingAdapter


class FixedCurvatureHyCAdapter(HyCEmbeddingAdapter):
    """Variant A: Fixed curvature + stronger hyperbolic weight."""
    def __init__(self, d_model, fixed_curvature=1.0, hyperbolic_weight=1.0, dropout=0.1):
        super().__init__(d_model, init_curvature=fixed_curvature, dropout=dropout)
        # Freeze curvature
        self.log_curvature.requires_grad = False
        self.hyperbolic_weight = hyperbolic_weight


class LightHyCAdapter(nn.Module):
    """Variant B: Reduced capacity HyC adapter (less perturbation)."""
    def __init__(self, d_model, reduced_dim=32, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.reduced_dim = reduced_dim
        
        # Smaller bottleneck
        self.encode = nn.Sequential(
            nn.Linear(d_model, reduced_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.to_hyperboloid = nn.Linear(reduced_dim, reduced_dim + 1)
        self.decode = nn.Sequential(
            nn.Linear(reduced_dim + 1, reduced_dim),
            nn.Tanh(),
            nn.Linear(reduced_dim, d_model),
        )
        
        self.log_curvature = nn.Parameter(torch.tensor(0.0))
        self.hyperbolic_weight = 0.5  # Stronger
        self._last_hyp_loss = torch.tensor(0.0)
    
    def _get_curvature(self):
        return torch.exp(self.log_curvature) + 0.1
    
    def _lorentz_inner(self, x, y):
        time = x[..., 0:1] * y[..., 0:1]
        space = (x[..., 1:] * y[..., 1:]).sum(dim=-1, keepdim=True)
        return -time + space
    
    def _clamp_to_hyperboloid(self, x, c):
        x0 = x[..., 0:1]
        x_space = x[..., 1:]
        space_norm_sq = (x_space ** 2).sum(dim=-1, keepdim=True)
        x0_target = torch.sqrt(1.0 / c + space_norm_sq)
        x0_new = x0_target * torch.tanh(x0 / x0_target)
        return torch.cat([x0_new, x_space], dim=-1)
    
    def forward(self, x):
        residual = x
        h = self.encode(x)
        c = self._get_curvature()
        h_raw = self.to_hyperboloid(h)
        h_hyp = self._clamp_to_hyperboloid(h_raw, c)
        self_inner = self._lorentz_inner(h_hyp, h_hyp)
        target = -1.0 / c
        self._last_hyp_loss = F.mse_loss(self_inner, target.expand_as(self_inner))
        out = self.decode(h_hyp)
        return residual + 0.1 * out  # Scale down residual contribution
    
    def hyperbolic_loss(self):
        return self.hyperbolic_weight * self._last_hyp_loss


class ScaledSkipHyCAdapter(HyCEmbeddingAdapter):
    """Variant C: Learnable skip connection scaling."""
    def __init__(self, d_model, init_scale=0.1, **kwargs):
        super().__init__(d_model, **kwargs)
        self.skip_scale = nn.Parameter(torch.tensor(init_scale))
    
    def forward(self, x):
        residual = x
        h = self.encode(x)
        c = self._get_curvature()
        h_raw = self.to_hyperboloid(h)
        h_hyp = self._clamp_to_hyperboloid(h_raw, c)
        self_inner = self._lorentz_inner(h_hyp, h_hyp)
        target = -1.0 / c
        self._last_hyp_loss = F.mse_loss(self_inner, target.expand_as(self_inner))
        out = self.decode(h_hyp)
        # Scaled residual: small initial contribution, learnable
        return residual + torch.sigmoid(self.skip_scale) * out


class PureHyperbolicAdapter(nn.Module):
    """Variant E: Pure geometric transformation, no MLP."""
    def __init__(self, d_model, reduced_dim=64, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.reduced_dim = reduced_dim
        
        # Just projection and hyperbolic mapping
        self.proj_down = nn.Linear(d_model, reduced_dim)
        self.proj_up = nn.Linear(reduced_dim, d_model)
        
        # Hyperbolic mapping in reduced space
        self.time_dim = nn.Linear(reduced_dim, 1)
        
        self.log_curvature = nn.Parameter(torch.tensor(0.0))
        self.hyperbolic_weight = 1.0
        self._last_hyp_loss = torch.tensor(0.0)
    
    def _get_curvature(self):
        return torch.exp(self.log_curvature) + 0.1
    
    def _lorentz_inner(self, x, y):
        time = x[..., 0:1] * y[..., 0:1]
        space = (x[..., 1:] * y[..., 1:]).sum(dim=-1, keepdim=True)
        return -time + space
    
    def forward(self, x):
        residual = x
        
        # Project to reduced dim
        h = self.proj_down(x)
        
        # Compute time dimension
        time = self.time_dim(h)
        
        # Form hyperboloid point
        h_hyp = torch.cat([time, h], dim=-1)  # (B, n_patches, reduced_dim+1)
        
        # Hyperbolic constraint
        c = self._get_curvature()
        self_inner = self._lorentz_inner(h_hyp, h_hyp)
        target = -1.0 / c
        self._last_hyp_loss = F.mse_loss(self_inner, target.expand_as(self_inner))
        
        # Project back
        out = self.proj_up(h)
        
        return residual + 0.1 * out
    
    def hyperbolic_loss(self):
        return self.hyperbolic_weight * self._last_hyp_loss


# Custom OSC model with variant adapters
class VariantOSCModel(OSCModel):
    """OSC model that accepts custom embedding adapters."""
    def __init__(self, n_features, context_length, horizon, adapter_module=None):
        super().__init__(n_features, context_length, horizon, adapter_type='none')
        if adapter_module is not None:
            self.emb_adapter = EmbeddingAdapter.__new__(EmbeddingAdapter)
            nn.Module.__init__(self.emb_adapter)
            self.emb_adapter.d_model = self.d_model
            self.emb_adapter.transform = adapter_module
            self.emb_adapter.adapter_type = 'hyc'  # Use hyc path for hyperbolic loss
    
    def hyperbolic_loss(self):
        if self.emb_adapter is not None and hasattr(self.emb_adapter.transform, 'hyperbolic_loss'):
            return self.emb_adapter.transform.hyperbolic_loss()
        return torch.tensor(0.0, device=next(self.parameters()).device)


def create_windows(data, ctx, hz, stride=10):
    windows, targets = [], []
    for i in range(0, len(data) - ctx - hz + 1, stride):
        windows.append(data[i:i+ctx])
        targets.append(data[i+ctx:i+ctx+hz])
    return np.array(windows), np.array(targets)


def train_epoch(model, train_loader, optimizer, device):
    model.train()
    total_loss = 0
    n = 0
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        pred = model(bx)
        loss = nn.MSELoss()(pred, by)
        if hasattr(model, 'hyperbolic_loss') and model.adapter_type in ['hyc', 'none']:
            hyp_loss = model.hyperbolic_loss()
            if hyp_loss.item() > 0:
                loss = loss + hyp_loss
        loss.backward()
        params = [p for p in model.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return total_loss / n


def evaluate(model, loader, device):
    model.eval()
    total_mse = 0
    n = 0
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            pred = model(bx)
            total_mse += nn.MSELoss()(pred, by).item()
            n += 1
    return total_mse / n


def run_variant(name, model, train_loader, val_loader, test_loader, device, epochs=15, lr=1e-3):
    print(f"\n{'='*70}")
    print(f"Variant: {name}")
    print(f"Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"{'='*70}")
    
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    best_val = float('inf')
    best_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        loss = train_epoch(model, train_loader, optimizer, device)
        val_mse = evaluate(model, val_loader, device)
        scheduler.step(val_mse)
        
        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        print(f"  Epoch {epoch+1}/{epochs}: loss={loss:.4f}, val_mse={val_mse:.4f}")
        
        if patience_counter >= 5:
            print(f"  Early stopping at epoch {epoch+1}")
            break
    
    if best_state:
        model.load_state_dict(best_state)
    
    test_mse = evaluate(model, test_loader, device)
    print(f"  Test MSE: {test_mse:.4f}")
    
    return {'name': name, 'test_mse': test_mse, 'val_mse': best_val, 'epochs': epoch+1}


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = 'etth1'
    ctx, hz = 96, 96
    
    train_data, _, nf = load_adapts_dataset(dataset, ctx, hz, split='train', normalize=False)
    val_data, _, _ = load_adapts_dataset(dataset, ctx, hz, split='val', normalize=False)
    test_data, _, _ = load_adapts_dataset(dataset, ctx, hz, split='test', normalize=False)
    
    scaler = FeatureScaler(mode='standard')
    scaler.fit(train_data)
    train_s = scaler.transform(train_data)
    val_s = scaler.transform(val_data)
    test_s = scaler.transform(test_data)
    
    tw, tt = create_windows(train_s, ctx, hz, stride=10)
    vw, vt = create_windows(val_s, ctx, hz, stride=10)
    xw, xt = create_windows(test_s, ctx, hz, stride=1)
    
    train_loader = DataLoader(TensorDataset(torch.tensor(tw, dtype=torch.float32), torch.tensor(tt, dtype=torch.float32)), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(vw, dtype=torch.float32), torch.tensor(vt, dtype=torch.float32)), batch_size=32, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.tensor(xw, dtype=torch.float32), torch.tensor(xt, dtype=torch.float32)), batch_size=32, shuffle=False)
    
    results = []
    d_model = 512
    
    # Baseline: no adapter
    print("\n[Running baseline (no adapter)]")
    model_base = OSCModel(nf, ctx, hz, 'none').to(device)
    r_base = run_variant('baseline_none', model_base, train_loader, val_loader, test_loader, device)
    results.append(r_base)
    
    # Original HyC
    print("\n[Running original HyC]")
    torch.manual_seed(42)
    model_orig = OSCModel(nf, ctx, hz, 'hyc').to(device)
    r_orig = run_variant('original_hyc', model_orig, train_loader, val_loader, test_loader, device)
    results.append(r_orig)
    
    # Variant A: Fixed curvature + strong weight
    print("\n[Running Variant A: Fixed curvature + weight=1.0]")
    torch.manual_seed(42)
    model_a = VariantOSCModel(nf, ctx, hz, FixedCurvatureHyCAdapter(d_model, fixed_curvature=1.0, hyperbolic_weight=1.0)).to(device)
    r_a = run_variant('fixed_curv_w1', model_a, train_loader, val_loader, test_loader, device)
    results.append(r_a)
    
    # Variant B: Light adapter (reduced capacity, scaled output)
    print("\n[Running Variant B: Light HyC (reduced_dim=32, scale=0.1)")
    torch.manual_seed(42)
    model_b = VariantOSCModel(nf, ctx, hz, LightHyCAdapter(d_model, reduced_dim=32)).to(device)
    r_b = run_variant('light_hyc', model_b, train_loader, val_loader, test_loader, device)
    results.append(r_b)
    
    # Variant C: Scaled skip connection
    print("\n[Running Variant C: Scaled skip (init_scale=0.1)")
    torch.manual_seed(42)
    model_c = VariantOSCModel(nf, ctx, hz, ScaledSkipHyCAdapter(d_model, init_scale=0.1)).to(device)
    r_c = run_variant('scaled_skip_hyc', model_c, train_loader, val_loader, test_loader, device)
    results.append(r_c)
    
    # Variant E: Pure hyperbolic
    print("\n[Running Variant E: Pure hyperbolic (no MLP)")
    torch.manual_seed(42)
    model_e = VariantOSCModel(nf, ctx, hz, PureHyperbolicAdapter(d_model, reduced_dim=64)).to(device)
    r_e = run_variant('pure_hyp', model_e, train_loader, val_loader, test_loader, device)
    results.append(r_e)
    
    # Summary
    print("\n" + "="*70)
    print("VARIANT COMPARISON SUMMARY")
    print("="*70)
    base_mse = results[0]['test_mse']
    print(f"{'Variant':<25} {'Test MSE':<12} {'vs Base':<12} {'Epochs':<8}")
    print("-"*70)
    for r in results:
        diff = (r['test_mse'] - base_mse) / base_mse * 100
        print(f"{r['name']:<25} {r['test_mse']:<12.4f} {diff:+.2f}%      {r['epochs']:<8}")
    
    output_file = Path('results/adapter_variants.json')
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()
