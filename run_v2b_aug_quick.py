"""Quick V2-B augmented training on ETTh1 all horizons, 3 seeds.
Compares with existing V2-B standard results from comprehensive validation."""
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np, json, time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset
from src.preprocessing import FeatureScaler
from src.hyp_head_v2 import HypHeadV2Model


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


def evaluate(model, dl, dev):
    model.eval(); m=0; a=0; n=0
    with torch.no_grad():
        for bx,by in dl:
            bx,by=bx.to(dev),by.to(dev); p=model(bx)
            m+=nn.MSELoss()(p,by).item(); a+=nn.L1Loss()(p,by).item(); n+=1
    return m/max(n,1), a/max(n,1)


def run_aug(ds, ctx, hz, seed):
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
    
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', 0.5, 3)
    aug = JitterAug(0.03)
    
    bm=float('inf'); bst=None; w=0
    for ep in range(50):
        # Augmented training with mixup
        model.train(); tl=0; nb=0
        for bx,by in tr_dl:
            bx,by=bx.to(dev),by.to(dev); bx=aug(bx); opt.zero_grad()
            pred=model(bx)
            # Mixup
            if np.random.random() < 0.3:
                lam=np.random.beta(0.2,0.2)
                idx=torch.randperm(pred.size(0))
                pred=lam*pred+(1-lam)*pred[idx]
                by=lam*by+(1-lam)*by[idx]
            loss=F.mse_loss(pred,by); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(),1.0)
            opt.step(); tl+=loss.item(); nb+=1
        
        vm,_=evaluate(model,vl_dl,dev); sch.step(vm)
        if vm<bm: bm=vm; bst={k:v.clone() for k,v in model.state_dict().items()}; w=0
        else: w+=1
        if w>=8: break
    if bst: model.load_state_dict(bst)
    return evaluate(model,te_dl,dev)


def main():
    print("V2-B Augmented vs Standard - Quick Full Test")
    print("=" * 60)
    
    # Load existing V2-B standard results
    with open('results/v2_comprehensive_validation.json') as f:
        std_results = json.load(f)
    
    datasets = ['ETTh1', 'Weather', 'ExchangeRate']
    ctx = 96
    horizons = [96, 192, 336, 720]
    seeds = [42, 123, 456]
    
    aug_results = {}
    
    for ds in datasets:
        aug_results[ds.lower()] = {}
        for hz in horizons:
            print(f"\n[{ds}] hz={hz}")
            mses = []; maes = []
            for seed in seeds:
                mse, mae = run_aug(ds, ctx, hz, seed)
                mses.append(mse); maes.append(mae)
                print(f"  seed={seed}: MSE={mse:.4f}, MAE={mae:.4f}")
            
            h = str(hz)
            aug_results[ds.lower()][h] = {
                'test_mse': mses, 'test_mae': maes,
                'mean_mse': np.mean(mses), 'std_mse': np.std(mses),
                'mean_mae': np.mean(maes), 'std_mae': np.std(maes),
            }
            
            # Compare with standard V2-B
            std_mse = std_results.get(ds.lower(), {}).get(h, {}).get('v2_no_aggregation', {}).get('mean_mse')
            bl_mse = std_results.get(ds.lower(), {}).get(h, {}).get('baseline', {}).get('mean_mse')
            
            if std_mse and bl_mse:
                std_imp = (bl_mse - std_mse) / bl_mse * 100
                aug_imp = (bl_mse - np.mean(mses)) / bl_mse * 100
                aug_vs_std = (std_mse - np.mean(mses)) / std_mse * 100
                print(f"  BL={bl_mse:.4f}, V2-B std={std_mse:.4f}({std_imp:+.2f}%), "
                      f"V2-B aug={np.mean(mses):.4f}({aug_imp:+.2f}%), "
                      f"aug vs std: {aug_vs_std:+.2f}%")
    
    # Save
    out = Path('results/v2b_augmented_full.json')
    with open(out, 'w') as f:
        json.dump(aug_results, f, indent=2)
    
    print(f"\n{'='*60}\nSaved to: {out}")


if __name__ == '__main__': main()
