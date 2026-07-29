"""V2-B with enhanced training: longer epochs, cosine schedule, augmentation.

Tests whether better training can significantly improve V2-B performance.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np, json, time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset
from src.preprocessing import FeatureScaler
from src.hyp_head_v2 import HypHeadV2Model


def create_windows(data, ctx, hz, stride=1):
    w, t = [], []
    for i in range(0, len(data)-ctx-hz+1, stride):
        w.append(data[i:i+ctx]); t.append(data[i+ctx:i+ctx+hz])
    return np.array(w), np.array(t)


class JitterAugmentation(nn.Module):
    """Random jittering augmentation for time series."""
    def __init__(self, sigma=0.03):
        super().__init__()
        self.sigma = sigma
    
    def forward(self, x):
        if self.training:
            return x + torch.randn_like(x) * self.sigma
        return x


class MixupLoss(nn.Module):
    """Mixup regularization for time series forecasting."""
    def __init__(self, alpha=0.2):
        super().__init__()
        self.alpha = alpha
    
    def forward(self, pred, target, model, input_x):
        if self.alpha > 0 and model.training:
            lam = np.random.beta(self.alpha, self.alpha)
            idx = torch.randperm(pred.size(0))
            mixed_pred = lam * pred + (1 - lam) * pred[idx]
            mixed_target = lam * target + (1 - lam) * target[idx]
            return F.mse_loss(mixed_pred, mixed_target)
        return F.mse_loss(pred, target)


def train_epoch_enhanced(model, dl, opt, dev, aug=None, mixup=None):
    model.train(); tot=0; n=0
    for bx,by in dl:
        bx,by=bx.to(dev),by.to(dev)
        if aug: bx = aug(bx)
        opt.zero_grad()
        pred = model(bx)
        if mixup:
            loss = mixup(pred, by, model, bx)
        else:
            loss = nn.MSELoss()(pred, by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step()
        tot+=loss.item(); n+=1
    return tot/max(n,1)


def train_epoch_std(model, dl, opt, dev):
    model.train(); tot=0; n=0
    for bx,by in dl:
        bx,by=bx.to(dev),by.to(dev); opt.zero_grad()
        loss=nn.MSELoss()(model(bx),by); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(),1.0)
        opt.step(); tot+=loss.item(); n+=1
    return tot/max(n,1)


def evaluate(model, dl, dev):
    model.eval(); m=0; a=0; n=0
    with torch.no_grad():
        for bx,by in dl:
            bx,by=bx.to(dev),by.to(dev); p=model(bx)
            m+=nn.MSELoss()(p,by).item(); a+=nn.L1Loss()(p,by).item(); n+=1
    return m/max(n,1), a/max(n,1)


def run_v2b(training_mode, ds, ctx, hz, seed):
    """Run V2-B with different training modes."""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    tr,_,nf = load_adapts_dataset(ds,ctx,hz,'train',normalize=False)
    vl,_,_ = load_adapts_dataset(ds,ctx,hz,'val',normalize=False)
    te,_,_ = load_adapts_dataset(ds,ctx,hz,'test',normalize=False)
    
    sc = FeatureScaler('standard'); sc.fit(tr)
    tw,tt = create_windows(sc.transform(tr),ctx,hz,10)
    vw,vt = create_windows(sc.transform(vl),ctx,hz,10)
    tsw,tst = create_windows(sc.transform(te),ctx,hz,1)
    
    bs = 32
    tr_dl = DataLoader(TensorDataset(torch.tensor(tw,dtype=torch.float32),
                                      torch.tensor(tt,dtype=torch.float32)), bs, shuffle=True)
    vl_dl = DataLoader(TensorDataset(torch.tensor(vw,dtype=torch.float32),
                                      torch.tensor(vt,dtype=torch.float32)), bs)
    te_dl = DataLoader(TensorDataset(torch.tensor(tsw,dtype=torch.float32),
                                      torch.tensor(tst,dtype=torch.float32)), bs)
    
    model = HypHeadV2Model(n_features=nf, context_length=ctx, horizon=hz,
                           head_version='no_aggregation', d_model=512,
                           fixed_curvature=True).to(dev)
    
    # Training config based on mode
    if training_mode == 'standard':
        epochs, lr, wd = 30, 1e-3, 1e-4
        scheduler_type = 'plateau'
        patience = 5
        aug = None; mixup = None
    elif training_mode == 'enhanced':
        epochs, lr, wd = 80, 5e-4, 1e-3
        scheduler_type = 'cosine'
        patience = 15
        aug = JitterAugmentation(sigma=0.02)
        mixup = MixupLoss(alpha=0.1)
    elif training_mode == 'long':
        epochs, lr, wd = 100, 3e-4, 5e-4
        scheduler_type = 'cosine'
        patience = 20
        aug = None; mixup = None
    elif training_mode == 'augmented':
        epochs, lr, wd = 50, 1e-3, 1e-4
        scheduler_type = 'plateau'
        patience = 8
        aug = JitterAugmentation(sigma=0.03)
        mixup = MixupLoss(alpha=0.2)
    
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=wd)
    
    if scheduler_type == 'cosine':
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    else:
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', 0.5, 3)
    
    best_mse = float('inf'); best_st = None; wait = 0
    
    for ep in range(epochs):
        if aug or mixup:
            tl = train_epoch_enhanced(model, tr_dl, opt, dev, aug, mixup)
        else:
            tl = train_epoch_std(model, tr_dl, opt, dev)
        
        vm, _ = evaluate(model, vl_dl, dev)
        
        if scheduler_type == 'cosine':
            sch.step()
        else:
            sch.step(vm)
        
        if vm < best_mse:
            best_mse = vm
            best_st = {k:v.clone() for k,v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        
        if ep % 10 == 0 or wait >= patience-1:
            print(f"    [{training_mode}] ep {ep:3d}: loss={tl:.4f}, val_mse={vm:.4f}, best={best_mse:.4f}")
        
        if wait >= patience:
            print(f"    Early stop at ep {ep}")
            break
    
    if best_st: model.load_state_dict(best_st)
    mse, mae = evaluate(model, te_dl, dev)
    return {'test_mse': mse, 'test_mae': mae, 'epochs': ep+1}


def main():
    print("=" * 70)
    print("V2-B Enhanced Training - ETTh1 hz=96,192,720")
    print("=" * 70)
    
    ds = 'ETTh1'; ctx = 96; seed = 42
    
    modes = ['standard', 'enhanced', 'long', 'augmented']
    horizons = [96, 192, 720]
    
    results = {}
    
    for hz in horizons:
        print(f"\n{'='*50}\nHorizon: {hz}\n{'='*50}")
        results[str(hz)] = {}
        
        for mode in modes:
            print(f"\n  --- {mode} ---")
            t0 = time.time()
            r = run_v2b(mode, ds, ctx, hz, seed)
            dt = time.time() - t0
            r['time'] = dt
            results[str(hz)][mode] = r
            print(f"  MSE={r['test_mse']:.4f}, MAE={r['test_mae']:.4f}, "
                  f"epochs={r['epochs']}, time={dt:.1f}s")
    
    out = Path('results/v2b_enhanced_training.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Summary
    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
    for hz in horizons:
        h = str(hz)
        std_mse = results[h]['standard']['test_mse']
        print(f"\nhz={hz} (standard V2-B={std_mse:.4f}):")
        for mode in modes:
            if mode == 'standard': continue
            m = results[h][mode]['test_mse']
            imp = (std_mse - m) / std_mse * 100
            ep = results[h][mode]['epochs']
            print(f"  {mode:<15} {m:.4f} ({imp:+.2f}%) [{ep} epochs]")
    
    print(f"\nSaved to: {out}")


if __name__ == '__main__': main()
