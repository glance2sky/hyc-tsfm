"""Full validation: V2-B with augmented training.
3 datasets (ETTh1, Weather, ExchangeRate), 4 horizons, 3 seeds.
Compares augmented V2-B vs standard V2-B.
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
from src.moment_adapter import MomentAdapterModel


class JitterAug(nn.Module):
    def __init__(self, sigma=0.03): super().__init__(); self.sigma=sigma
    def forward(self, x):
        if self.training: return x + torch.randn_like(x) * self.sigma
        return x


def create_windows(data, ctx, hz, stride=1):
    w, t = [], []
    for i in range(0, len(data)-ctx-hz+1, stride):
        w.append(data[i:i+ctx]); t.append(data[i+ctx:i+ctx+hz])
    return np.array(w), np.array(t)


def train_epoch_aug(model, dl, opt, dev, aug):
    model.train(); tot=0; n=0
    for bx,by in dl:
        bx,by=bx.to(dev),by.to(dev); bx=aug(bx); opt.zero_grad()
        pred=model(bx)
        # Mixup
        if model.training and np.random.random() < 0.5:
            lam = np.random.beta(0.2, 0.2)
            idx = torch.randperm(pred.size(0))
            pred = lam*pred + (1-lam)*pred[idx]
            by = lam*by + (1-lam)*by[idx]
        loss = F.mse_loss(pred, by); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step(); tot+=loss.item(); n+=1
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


def train_and_test(model_type, ds, ctx, hz, seed):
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
    
    if model_type == 'v2b_standard':
        model = HypHeadV2Model(n_features=nf, context_length=ctx, horizon=hz,
                               head_version='no_aggregation', d_model=512,
                               fixed_curvature=True).to(dev)
        epochs, patience = 30, 5
        aug = None
    elif model_type == 'v2b_augmented':
        model = HypHeadV2Model(n_features=nf, context_length=ctx, horizon=hz,
                               head_version='no_aggregation', d_model=512,
                               fixed_curvature=True).to(dev)
        epochs, patience = 50, 8
        aug = JitterAug(sigma=0.03)
    elif model_type == 'baseline':
        model = MomentAdapterModel(n_features=nf, context_length=ctx, horizon=hz).to(dev)
        epochs, patience = 30, 5
        aug = None
    else:
        raise ValueError(model_type)
    
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', 0.5, 3)
    
    bm = float('inf'); bst = None; w = 0
    for ep in range(epochs):
        if aug:
            tl = train_epoch_aug(model, tr_dl, opt, dev, aug)
        else:
            tl = train_epoch_std(model, tr_dl, opt, dev)
        vm, _ = evaluate(model, vl_dl, dev)
        sch.step(vm)
        if vm < bm: bm=vm; bst={k:v.clone() for k,v in model.state_dict().items()}; w=0
        else: w+=1
        if w >= patience: break
    if bst: model.load_state_dict(bst)
    mse, mae = evaluate(model, te_dl, dev)
    return mse, mae


def main():
    print("=" * 70)
    print("V2-B Augmented Training - Full Validation (3 datasets, 4 horizons, 3 seeds)")
    print("=" * 70)
    
    datasets = ['ETTh1', 'Weather', 'ExchangeRate']
    ctx = 96
    horizons = [96, 192, 336, 720]
    seeds = [42, 123, 456]
    
    results = {}
    
    for ds in datasets:
        results[ds.lower()] = {}
        for hz in horizons:
            hz_str = str(hz)
            results[ds.lower()][hz_str] = {
                'baseline': {'test_mse': [], 'test_mae': []},
                'v2b_standard': {'test_mse': [], 'test_mae': []},
                'v2b_augmented': {'test_mse': [], 'test_mae': []},
            }
            
            for seed in seeds:
                print(f"\n[{ds}] hz={hz}, seed={seed}")
                
                # Baseline
                try:
                    mse, mae = train_and_test('baseline', ds, ctx, hz, seed)
                    results[ds.lower()][hz_str]['baseline']['test_mse'].append(mse)
                    results[ds.lower()][hz_str]['baseline']['test_mae'].append(mae)
                    print(f"  Baseline: MSE={mse:.4f}")
                except Exception as e:
                    print(f"  Baseline error: {e}")
                
                # V2-B standard
                try:
                    mse, mae = train_and_test('v2b_standard', ds, ctx, hz, seed)
                    results[ds.lower()][hz_str]['v2b_standard']['test_mse'].append(mse)
                    results[ds.lower()][hz_str]['v2b_standard']['test_mae'].append(mae)
                    print(f"  V2-B std: MSE={mse:.4f}")
                except Exception as e:
                    print(f"  V2-B std error: {e}")
                
                # V2-B augmented
                try:
                    mse, mae = train_and_test('v2b_augmented', ds, ctx, hz, seed)
                    results[ds.lower()][hz_str]['v2b_augmented']['test_mse'].append(mse)
                    results[ds.lower()][hz_str]['v2b_augmented']['test_mae'].append(mae)
                    print(f"  V2-B aug: MSE={mse:.4f}")
                except Exception as e:
                    print(f"  V2-B aug error: {e}")
            
            # Compute statistics
            for mt in ['baseline', 'v2b_standard', 'v2b_augmented']:
                mses = [x for x in results[ds.lower()][hz_str][mt]['test_mse'] if x]
                maes = [x for x in results[ds.lower()][hz_str][mt]['test_mae'] if x]
                if mses:
                    results[ds.lower()][hz_str][mt]['mean_mse'] = np.mean(mses)
                    results[ds.lower()][hz_str][mt]['std_mse'] = np.std(mses)
                    results[ds.lower()][hz_str][mt]['mean_mae'] = np.mean(maes)
                    results[ds.lower()][hz_str][mt]['std_mae'] = np.std(maes)
    
    # Save
    out = Path('results/v2b_augmented_full.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Summary
    print(f"\n{'='*70}\nFULL SUMMARY\n{'='*70}")
    
    total_std_imp = 0; total_aug_imp = 0; total_aug_vs_std = 0; count = 0
    
    for ds in datasets:
        d = ds.lower()
        print(f"\n--- {ds} ---")
        print(f"  {'hz':<6} {'Baseline':<16} {'V2-B std':<16} {'V2-B aug':<16} {'std vs BL':<12} {'aug vs BL':<12} {'aug vs std':<12}")
        
        for hz in horizons:
            h = str(hz)
            bl = results[d][h].get('baseline', {}).get('mean_mse')
            std = results[d][h].get('v2b_standard', {}).get('mean_mse')
            aug = results[d][h].get('v2b_augmented', {}).get('mean_mse')
            
            bl_s = results[d][h].get('baseline', {}).get('std_mse', 0)
            std_s = results[d][h].get('v2b_standard', {}).get('std_mse', 0)
            aug_s = results[d][h].get('v2b_augmented', {}).get('std_mse', 0)
            
            bl_str = f"{bl:.4f}±{bl_s:.4f}" if bl else "N/A"
            std_str = f"{std:.4f}±{std_s:.4f}" if std else "N/A"
            aug_str = f"{aug:.4f}±{aug_s:.4f}" if aug else "N/A"
            
            s_bl = f"{(bl-std)/bl*100:+.2f}%" if bl and std else "N/A"
            a_bl = f"{(bl-aug)/bl*100:+.2f}%" if bl and aug else "N/A"
            a_s = f"{(std-aug)/std*100:+.2f}%" if std and aug else "N/A"
            
            print(f"  {hz:<6} {bl_str:<16} {std_str:<16} {aug_str:<16} {s_bl:<12} {a_bl:<12} {a_s:<12}")
            
            if bl and std: total_std_imp += (bl-std)/bl*100; count += 1
            if bl and aug: total_aug_imp += (bl-aug)/bl*100
            if std and aug: total_aug_vs_std += (std-aug)/std*100
    
    print(f"\n{'='*70}")
    print(f"AVERAGE improvements across all configs:")
    print(f"  V2-B standard vs Baseline: {total_std_imp/max(count,1):+.2f}%")
    print(f"  V2-B augmented vs Baseline: {total_aug_imp/max(count,1):+.2f}%")
    print(f"  V2-B augmented vs V2-B standard: {total_aug_vs_std/max(count,1):+.2f}%")
    print(f"\nSaved to: {out}")


if __name__ == '__main__': main()
