"""训练后 embedding 几何分析：对比 untrained vs trained HyC。"""
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys
import json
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


def compute_gromov_delta(points, n_samples=2000):
    n = min(len(points), 80)
    if n < 4:
        return float('inf')
    indices = np.random.choice(len(points), n, replace=False)
    pts = points[indices]
    dist = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=-1))
    
    deltas = []
    for _ in range(n_samples):
        i, j, k, l = np.random.choice(n, 4, replace=False)
        s1 = dist[i,j] + dist[k,l]
        s2 = dist[i,k] + dist[j,l]
        s3 = dist[i,l] + dist[j,k]
        delta = max(0, (s1 - max(s2, s3)) / 2)
        deltas.append(delta)
    return np.mean(deltas)


def analyze_embeddings(model, loader, device, n_samples=80):
    model.eval()
    embs = []
    with torch.no_grad():
        for bx, _ in loader:
            bx = bx.to(device)
            x_ch = bx.permute(0, 2, 1)
            e, _ = model._get_embeddings(x_ch)
            
            if model.emb_adapter is not None:
                e = model.emb_adapter(e)
            
            embs.append(e.cpu().numpy())
            if len(embs) * bx.shape[0] >= n_samples:
                break
    
    embs = np.concatenate(embs, axis=0)[:n_samples]
    n_w, n_p, d_m = embs.shape
    
    patch_embs = embs.reshape(-1, d_m)
    window_embs = embs.mean(axis=1)
    
    gromov_p = compute_gromov_delta(patch_embs)
    gromov_w = compute_gromov_delta(window_embs)
    
    norms = np.linalg.norm(patch_embs, axis=1)
    
    return {
        'gromov_patch': float(gromov_p),
        'gromov_window': float(gromov_w),
        'mean_norm': float(norms.mean()),
        'std_norm': float(norms.std()),
        'n_embeddings': int(n_w * n_p),
        'd_model': int(d_m)
    }


def quick_train(model, loader, device, epochs=8):
    """快速训练 adapter（仅训练 adapter 参数）。"""
    params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        n = 0
        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = nn.MSELoss()(pred, by)
            if model.adapter_type == 'hyc':
                loss = loss + model.hyperbolic_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            n += 1
        print(f"  Epoch {epoch+1}/{epochs}: loss={total_loss/n:.4f}")
    
    return model


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    dataset = 'etth1'
    ctx, hz = 96, 96
    
    train_data, _, nf = load_adapts_dataset(dataset, ctx, hz, split='train', normalize=False)
    scaler = FeatureScaler(mode='standard')
    scaler.fit(train_data)
    train_s = scaler.transform(train_data)
    
    tw, tt = create_windows(train_s, ctx, hz, stride=10)
    print(f"Windows: {len(tw)}")
    
    loader = DataLoader(
        TensorDataset(torch.tensor(tw, dtype=torch.float32), torch.tensor(tt, dtype=torch.float32)),
        batch_size=32, shuffle=True
    )
    
    results = {}
    
    # 1. Baseline (no adapter)
    print("\n[1] Baseline embedding geometry...")
    model_none = OSCModel(nf, ctx, hz, 'none').to(device)
    g_none = analyze_embeddings(model_none, loader, device)
    results['baseline'] = g_none
    print(f"  Gromov patch: {g_none['gromov_patch']:.4f}")
    print(f"  Gromov window: {g_none['gromov_window']:.4f}")
    print(f"  Mean norm: {g_none['mean_norm']:.4f}")
    
    # 2. Untrained HyC
    print("\n[2] Untrained HyC embedding geometry...")
    model_hyc_u = OSCModel(nf, ctx, hz, 'hyc').to(device)
    g_hyc_u = analyze_embeddings(model_hyc_u, loader, device)
    results['hyc_untrained'] = g_hyc_u
    curv_u = model_hyc_u.emb_adapter.transform._get_curvature().item()
    results['hyc_untrained_curvature'] = curv_u
    print(f"  Gromov patch: {g_hyc_u['gromov_patch']:.4f}")
    print(f"  Curvature: {curv_u:.4f}")
    
    # 3. Trained HyC
    print("\n[3] Training HyC adapter (8 epochs)...")
    model_hyc_t = OSCModel(nf, ctx, hz, 'hyc').to(device)
    quick_train(model_hyc_t, loader, device, epochs=8)
    
    g_hyc_t = analyze_embeddings(model_hyc_t, loader, device)
    results['hyc_trained'] = g_hyc_t
    curv_t = model_hyc_t.emb_adapter.transform._get_curvature().item()
    results['hyc_trained_curvature'] = curv_t
    print(f"  Gromov patch: {g_hyc_t['gromov_patch']:.4f}")
    print(f"  Curvature: {curv_t:.4f}")
    
    # 4. Untrained Linear
    print("\n[4] Untrained Linear adapter embedding geometry...")
    model_lin_u = OSCModel(nf, ctx, hz, 'linear_ae').to(device)
    g_lin_u = analyze_embeddings(model_lin_u, loader, device)
    results['linear_untrained'] = g_lin_u
    print(f"  Gromov patch: {g_lin_u['gromov_patch']:.4f}")
    
    # 5. Trained Linear
    print("\n[5] Training Linear adapter (8 epochs)...")
    model_lin_t = OSCModel(nf, ctx, hz, 'linear_ae').to(device)
    quick_train(model_lin_t, loader, device, epochs=8)
    
    g_lin_t = analyze_embeddings(model_lin_t, loader, device)
    results['linear_trained'] = g_lin_t
    print(f"  Gromov patch: {g_lin_t['gromov_patch']:.4f}")
    
    # 6. Embedding change analysis
    print("\n[6] Embedding change analysis (trained models)...")
    model_none.eval()
    model_hyc_t.eval()
    model_lin_t.eval()
    
    base_embs = []
    hyc_embs = []
    lin_embs = []
    
    with torch.no_grad():
        for bx, _ in loader:
            bx = bx.to(device)
            x_ch = bx.permute(0, 2, 1)
            
            e_base, _ = model_none._get_embeddings(x_ch)
            base_embs.append(e_base.cpu().numpy())
            
            e_hyc, _ = model_hyc_t._get_embeddings(x_ch)
            e_hyc = model_hyc_t.emb_adapter(e_hyc)
            hyc_embs.append(e_hyc.cpu().numpy())
            
            e_lin, _ = model_lin_t._get_embeddings(x_ch)
            e_lin = model_lin_t.emb_adapter(e_lin)
            lin_embs.append(e_lin.cpu().numpy())
            
            break  # Just one batch
    
    base_e = np.concatenate(base_embs)
    hyc_e = np.concatenate(hyc_embs)
    lin_e = np.concatenate(lin_embs)
    
    # How much did adapters change embeddings?
    hyc_change = np.sqrt(((hyc_e - base_e) ** 2).sum(axis=-1)).mean()
    lin_change = np.sqrt(((lin_e - base_e) ** 2).sum(axis=-1)).mean()
    
    results['embedding_change'] = {
        'hyc_mean_l2_change': float(hyc_change),
        'linear_mean_l2_change': float(lin_change),
        'baseline_mean_norm': float(g_none['mean_norm'])
    }
    
    print(f"  HyC mean L2 change: {hyc_change:.4f} ({hyc_change/g_none['mean_norm']*100:.1f}% of baseline norm)")
    print(f"  Linear mean L2 change: {lin_change:.4f} ({lin_change/g_none['mean_norm']*100:.1f}% of baseline norm)")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Gromov delta (patch-level):")
    print(f"  Baseline:      {g_none['gromov_patch']:.4f}")
    print(f"  HyC (trained): {g_hyc_t['gromov_patch']:.4f}")
    print(f"  Lin (trained): {g_lin_t['gromov_patch']:.4f}")
    print()
    print(f"Curvature learning:")
    print(f"  Initial: {curv_u:.4f}")
    print(f"  Trained: {curv_t:.4f}")
    print(f"  Change:  {curv_t - curv_u:+.4f}")
    print()
    print(f"Embedding perturbation:")
    print(f"  HyC:     {hyc_change:.4f} ({hyc_change/g_none['mean_norm']*100:.1f}%)")
    print(f"  Linear:  {lin_change:.4f} ({lin_change/g_none['mean_norm']*100:.1f}%)")
    
    output_file = Path('results/embedding_geometry_trained.json')
    output_file.parent.mkdir(exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()
