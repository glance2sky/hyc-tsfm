"""Run input-side conditioning + preprocessing-level experiments efficiently."""
import sys; sys.path.insert(0, ".")
import torch, numpy as np, warnings, json, time
from pathlib import Path
warnings.filterwarnings("ignore")
from torch.utils.data import DataLoader

from src.adapts_data import load_adapts_dataset, SlidingWindowDataset
from src.preprocessing import FeatureScaler
from src.input_side_adapter import InputSideAdapterModel
from src.moment_adapter import MomentAdapterModel
from src.adapts_train import train_epoch, evaluate, run_training


def run_isc(dataset, ctx, hz, adapter_type, seed=42, max_epochs=15):
    """Run ISC experiment."""
    torch.manual_seed(seed); np.random.seed(seed)
    train_data, _, nf = load_adapts_dataset(dataset, ctx, hz, "train", normalize=False)
    val_data, _, _ = load_adapts_dataset(dataset, ctx, hz, "val", normalize=False)
    test_data, _, _ = load_adapts_dataset(dataset, ctx, hz, "test", normalize=False)
    
    s = FeatureScaler("standard"); s.fit(train_data)
    train_data = s.transform(train_data)
    val_data = s.transform(val_data)
    test_data = s.transform(test_data)
    
    train_ds = SlidingWindowDataset(train_data, ctx, hz, stride=max(1, len(train_data)//5000))
    val_ds = SlidingWindowDataset(val_data, ctx, hz, stride=max(1, len(val_data)//2000))
    test_ds = SlidingWindowDataset(test_data, ctx, hz, stride=max(1, len(test_data)//2000))
    
    if len(train_ds) < 10: return {"status": "skipped"}
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    test_loader = DataLoader(test_ds, batch_size=32)
    
    model = InputSideAdapterModel(nf, ctx, hz, adapter_type, adapter_dim=128, top_k=min(4,nf))
    model.set_trainable()
    model = model.to("cuda")
    
    opt = torch.optim.Adam(model.trainable_parameters(), lr=0.001)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.5)
    
    best_val = float("inf"); best_state = None; patience = 0
    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        loss = train_epoch(model, train_loader, opt, "cuda")
        vmse, vmae = evaluate(model, val_loader, "cuda")
        sched.step(vmse)
        if vmse < best_val:
            best_val = vmse; patience = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items() if v.requires_grad}
        else:
            patience += 1
            if patience >= 4: break
    
    if best_state: model.load_state_dict(best_state, strict=False)
    model = model.to("cuda")
    
    tmse, tmae = evaluate(model, test_loader, "cuda")
    vmse, vmae = evaluate(model, val_loader, "cuda")
    elapsed = (time.time() - t0) / 60
    curv = model.adapter.get_curvature() if adapter_type == "hyc" and model.adapter else None
    
    return {"dataset": dataset, "ctx": ctx, "hz": hz, "adapter": f"isc_{adapter_type}",
            "nf": nf, "val_mse": round(vmse,4), "val_mae": round(vmae,4),
            "test_mse": round(tmse,4), "test_mae": round(tmae,4),
            "trainable": model.count_trainable(), "min": round(elapsed,1),
            "epochs": ep, "curvature": curv}


def run_preproc(dataset, ctx, hz, adapter_name, seed=42, max_epochs=15):
    """Run preprocessing-level experiment."""
    torch.manual_seed(seed); np.random.seed(seed)
    train_data, _, nf = load_adapts_dataset(dataset, ctx, hz, "train", normalize=False)
    val_data, _, _ = load_adapts_dataset(dataset, ctx, hz, "val", normalize=False)
    test_data, _, _ = load_adapts_dataset(dataset, ctx, hz, "test", normalize=False)
    
    s = FeatureScaler("standard"); s.fit(train_data)
    train_data = s.transform(train_data)
    val_data = s.transform(val_data)
    test_data = s.transform(test_data)
    
    stride = max(1, len(train_data)//5000)
    train_ds = SlidingWindowDataset(train_data, ctx, hz, stride=stride)
    val_ds = SlidingWindowDataset(val_data, ctx, hz, stride=max(1, len(val_data)//2000))
    test_ds = SlidingWindowDataset(test_data, ctx, hz, stride=max(1, len(test_data)//2000))
    
    if len(train_ds) < 10: return {"status": "skipped"}
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    test_loader = DataLoader(test_ds, batch_size=32)
    
    model = MomentAdapterModel(nf, ctx, hz, adapter_name)
    t0 = time.time()
    metrics = run_training(model, train_loader, val_loader, test_loader, train_data,
                          max_epochs=max_epochs, lr=0.001, device="cuda", early_stop_patience=4)
    elapsed = (time.time() - t0) / 60
    
    return {"dataset": dataset, "ctx": ctx, "hz": hz, "adapter": adapter_name,
            "nf": nf, "val_mse": round(metrics["val_mse"],4), "val_mae": round(metrics["val_mae"],4),
            "test_mse": round(metrics["test_mse"],4), "test_mae": round(metrics["test_mae"],4),
            "trainable": metrics["trainable_params"], "min": round(elapsed,1),
            "epochs": metrics["epochs"]}


# Run experiments
results = []
configs = [
    ("etth1", 96, 96),
    ("etth1", 96, 336),
    ("weather", 96, 96),
    ("exchangerate", 96, 96),
]

print("=" * 85)
print("PHASE 1: Preprocessing-level baselines (no_adapter, HyC)")
print("=" * 85)
for dataset, ctx, hz in configs:
    for adapter in ["no_adapter", "hyc"]:
        print(f"\n{dataset} ctx={ctx} hz={hz} adapter={adapter}", flush=True)
        try:
            r = run_preproc(dataset, ctx, hz, adapter)
            results.append(r)
            print(f"  DONE: test_mse={r['test_mse']} ({r['min']:.1f}min)", flush=True)
        except Exception as e:
            print(f"  ERROR: {e}", flush=True)
            import traceback; traceback.print_exc()

print("\n" + "=" * 85)
print("PHASE 2: Input-side conditioning (none, euclidean, hyc)")
print("=" * 85)
for dataset, ctx, hz in configs:
    for adapter in ["none", "euclidean", "hyc"]:
        print(f"\n{dataset} ctx={ctx} hz={hz} isc_{adapter}", flush=True)
        try:
            r = run_isc(dataset, ctx, hz, adapter)
            results.append(r)
            print(f"  DONE: test_mse={r['test_mse']} ({r['min']:.1f}min)", flush=True)
        except Exception as e:
            print(f"  ERROR: {e}", flush=True)
            import traceback; traceback.print_exc()

# Summary table
print("\n" + "=" * 90)
print(f"{'dataset':<14} {'hz':>4} {'adapter':<20} {'test_mse':>9} {'test_mae':>9} {'min':>5}")
print("-" * 90)
for r in results:
    if r.get("status") == "skipped": continue
    print(f"{r['dataset']:<14} {r['hz']:>4} {r['adapter']:<20} {r['test_mse']:>9.4f} {r['test_mae']:>9.4f} {r['min']:>5.1f}")

Path("results").mkdir(exist_ok=True)
with open("results/all_experiments.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {len(results)} results")
