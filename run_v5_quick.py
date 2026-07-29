"""Quick V5 vs V2-B comparison on ETTh1."""
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np, json, time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))

from src.adapts_data import load_adapts_dataset
from src.preprocessing import FeatureScaler
from src.hyp_head_v2 import HypHeadV2Model
from src.v5_tangent_head import V5Model


def create_windows(data, ctx, hz, stride=1):
    w, t = [], []
    for i in range(0, len(data)-ctx-hz+1, stride):
        w.append(data[i:i+ctx]); t.append(data[i+ctx:i+ctx+hz])
    return np.array(w), np.array(t)


def train_epoch(model, dl, opt, dev):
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


def train_eval(model, tr_dl, vl_dl, te_dl, dev, epochs=30, lr=1e-3, patience=5):
    opt=torch.optim.AdamW(model.trainable_parameters(),lr=lr,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,'min',0.5,3)
    bm=float('inf'); bs=None; w=0
    for ep in range(epochs):
        tl=train_epoch(model,tr_dl,opt,dev)
        vm,_=evaluate(model,vl_dl,dev); sch.step(vm)
        if vm<bm: bm=vm; bs={k:v.clone() for k,v in model.state_dict().items()}; w=0
        else: w+=1
        if w>=patience: break
    if bs: model.load_state_dict(bs)
    return evaluate(model,te_dl,dev)


def run(mt, ds, ctx, hz, seed, **kw):
    torch.manual_seed(seed); np.random.seed(seed)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr,_,nf=load_adapts_dataset(ds,ctx,hz,'train',normalize=False)
    vl,_,_=load_adapts_dataset(ds,ctx,hz,'val',normalize=False)
    te,_,_=load_adapts_dataset(ds,ctx,hz,'test',normalize=False)
    sc=FeatureScaler('standard'); sc.fit(tr)
    tw,tt=create_windows(sc.transform(tr),ctx,hz,10)
    vw,vt=create_windows(sc.transform(vl),ctx,hz,10)
    tsw,tst=create_windows(sc.transform(te),ctx,hz,1)
    bs=32
    tr_dl=DataLoader(TensorDataset(torch.tensor(tw,dtype=torch.float32),torch.tensor(tt,dtype=torch.float32)),bs,shuffle=True)
    vl_dl=DataLoader(TensorDataset(torch.tensor(vw,dtype=torch.float32),torch.tensor(vt,dtype=torch.float32)),bs)
    te_dl=DataLoader(TensorDataset(torch.tensor(tsw,dtype=torch.float32),torch.tensor(tst,dtype=torch.float32)),bs)
    
    if mt=='v2b':
        m=HypHeadV2Model(n_features=nf,context_length=ctx,horizon=hz,head_version='no_aggregation',d_model=512,fixed_curvature=True).to(dev)
    elif mt.startswith('v5_'):
        variant=mt.replace('v5_','')
        m=V5Model(n_features=nf,context_length=ctx,horizon=hz,d_model=512,variant=variant).to(dev)
    else: raise ValueError(mt)
    
    mse,mae=train_eval(m,tr_dl,vl_dl,te_dl,dev)
    return {'test_mse':mse,'test_mae':mae,'params':m.count_trainable()}


def main():
    print("="*70)
    print("V5 Tangent Features - Quick Validation (ETTh1)")
    print("="*70)
    
    ds='ETTh1'; ctx=96; seed=42
    
    configs=[
        ('v2b', {}),
        ('v5_tangent', {}),
        ('v5_blended', {}),
        ('v5_multiscale', {}),
    ]
    
    results={}
    for hz in [96, 192, 336, 720]:
        print(f"\n{'='*50}\nHorizon: {hz}\n{'='*50}")
        results[str(hz)]={}
        for label,_ in configs:
            print(f"  [{label}]", end=" ")
            t0=time.time()
            r=run(label,ds,ctx,hz,seed)
            results[str(hz)][label]=r
            dt=time.time()-t0
            print(f"MSE={r['test_mse']:.4f}, MAE={r['test_mae']:.4f}, params={r['params']:,}, t={dt:.1f}s")
    
    out=Path('results/v5_quick.json')
    with open(out,'w') as f: json.dump(results,f,indent=2)
    
    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
    for hz in [96,192,336,720]:
        h=str(hz)
        v2=results[h]['v2b']['test_mse']
        print(f"\nhz={hz} (V2-B={v2:.4f}):")
        for label,_ in configs:
            if label=='v2b': continue
            m=results[h][label]['test_mse']
            imp=(v2-m)/v2*100
            print(f"  {label:<20} {m:.4f} ({imp:+.2f}%)")
    
    print(f"\nSaved to: {out}")


if __name__=='__main__': main()
