"""Quick test of InputSideAdapterV2."""
import sys; sys.path.insert(0, ".")
import torch, numpy as np, warnings, time
warnings.filterwarnings("ignore")
from torch.utils.data import DataLoader
from src.adapts_data import load_adapts_dataset, SlidingWindowDataset
from src.preprocessing import FeatureScaler
from src.input_side_adapter import InputSideAdapterV2
from src.adapts_train import train_epoch, evaluate

datasets_to_test = [
    ("etth1", 96, 96),
    ("weather", 96, 96),
    ("exchangerate", 96, 96),
]

results = []
for dataset, ctx, hz in datasets_to_test:
    torch.manual_seed(42); np.random.seed(42)
    
    train_data, _, nf = load_adapts_dataset(dataset, ctx, hz, "train", normalize=False)
    val_data, _, _ = load_adapts_dataset(dataset, ctx, hz, "val", normalize=False)
    test_data, _, _ = load_adapts_dataset(dataset, ctx, hz, "test", normalize=False)
    
    s = FeatureScaler("standard"); s.fit(train_data)
    train_data = s.transform(train_data)
    val_data = s.transform(val_data)
    test_data = s.transform(test_data)
    
    stride = max(1, len(train_data) // 5000)
    train_ds = SlidingWindowDataset(train_data, ctx, hz, stride=stride)
    val_ds = SlidingWindowDataset(val_data, ctx, hz, stride=max(1, len(val_data)//2000))
    test_ds = SlidingWindowDataset(test_data, ctx, hz, stride=max(1, len(test_data)//2000))
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    test_loader = DataLoader(test_ds, batch_size=32)
    
    print(f"\n{'='*60}")
    print(f"{dataset} ctx={ctx} hz={hz} nf={nf}")
    print(f"  train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    
    for adapter_type in ["none", "euclidean", "hyc"]:
        print(f"\n  --- {adapter_type} ---")
        model = InputSideAdapterV2(
            nf, ctx, hz, adapter_type=adapter_type,
            adapter_dim=128, top_k=min(4, nf), residual_scale=0.1,
        )
        model.set_trainable()
        model = model.to("cuda")
        print(f"  Trainable: {model.count_trainable():,}")
        
        opt = torch.optim.Adam(model.trainable_parameters(), lr=0.001)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.5)
        
        best_val = float("inf"); best_state = None; patience = 0
        t0 = time.time()
        for ep in range(1, 16):
            loss = train_epoch(model, train_loader, opt, "cuda")
            vmse, vmae = evaluate(model, val_loader, "cuda")
            sched.step(vmse)
            if vmse < best_val:
                best_val = vmse; patience = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items() if v.requires_grad}
            else:
                patience += 1
                if patience >= 4: break
            if ep % 5 == 0:
                print(f"    ep {ep}: loss={loss:.4f} val={vmse:.4f} best={best_val:.4f}")
        
        if best_state: model.load_state_dict(best_state, strict=False)
        model = model.to("cuda")
        
        tmse, tmae = evaluate(model, test_loader, "cuda")
        elapsed = (time.time() - t0) / 60
        curv = model.adapter.get_curvature() if adapter_type == "hyc" and model.adapter else None
        
        print(f"  TEST: mse={tmse:.4f} mae={tmae:.4f} ({elapsed:.1f}min) curv={curv}")
        results.append({"dataset": dataset, "hz": hz, "adapter": adapter_type,
                       "test_mse": tmse, "test_mae": tmae, "curvature": curv})

# Print comparison table
print("\n" + "=" * 70)
print(f"{'dataset':<14} {'hz':>4} {'adapter':<12} {'test_mse':>9} {'test_mae':>9}")
print("-" * 70)
for r in results:
    print(f"{r['dataset']:<14} {r['hz']:>4} {r['adapter']:<12} {r['test_mse']:>9.4f} {r['test_mae']:>9.4f}")
