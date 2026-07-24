"""Run input-side conditioning experiments on multiple datasets."""
import sys; sys.path.insert(0, ".")
import torch, numpy as np, warnings, json, time
from pathlib import Path
warnings.filterwarnings("ignore")
from torch.utils.data import DataLoader

from src.adapts_data import load_adapts_dataset, SlidingWindowDataset
from src.preprocessing import FeatureScaler
from src.input_side_adapter import InputSideAdapterModel
from src.adapts_train import train_epoch, evaluate


def run_isc_experiment(dataset, context, horizon, adapter_type, seed=42, max_epochs=20):
    """Run input-side conditioning experiment."""
    torch.manual_seed(seed); np.random.seed(seed)
    
    # Load data (no scaler needed — backbone handles normalization)
    train_data, _, nf = load_adapts_dataset(dataset, context, horizon, "train", normalize=False)
    val_data, _, _ = load_adapts_dataset(dataset, context, horizon, "val", normalize=False)
    test_data, _, _ = load_adapts_dataset(dataset, context, horizon, "test", normalize=False)
    
    # StandardScaler (applied to raw data, backbone sees scaled features)
    scaler = FeatureScaler("standard"); scaler.fit(train_data)
    train_data = scaler.transform(train_data)
    val_data = scaler.transform(val_data)
    test_data = scaler.transform(test_data)
    
    train_ds = SlidingWindowDataset(train_data, context, horizon, stride=1)
    val_ds = SlidingWindowDataset(val_data, context, horizon, stride=1)
    test_ds = SlidingWindowDataset(test_data, context, horizon, stride=1)
    
    if len(train_ds) < 10 or len(val_ds) < 5:
        return {"status": "skipped", "reason": "too few samples"}
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    test_loader = DataLoader(test_ds, batch_size=32)
    
    print(f"  {dataset} ctx={context} hz={horizon} adapter={adapter_type} "
          f"vars={nf} train={len(train_ds)} val={len(val_ds)}", flush=True)
    
    model = InputSideAdapterModel(
        n_features=nf, context_length=context, horizon=horizon,
        adapter_type=adapter_type, adapter_dim=128, top_k=min(4, nf), num_layers=2,
    )
    model.set_trainable()
    model = model.to("cuda")
    
    print(f"  Trainable: {model.count_trainable():,} / {model.count_total():,}", flush=True)
    
    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    
    best_val = float("inf"); best_state = None; patience = 0
    t0 = time.time()
    
    for epoch in range(1, max_epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, "cuda")
        val_mse, val_mae = evaluate(model, val_loader, "cuda")
        scheduler.step(val_mse)
        
        if val_mse < best_val:
            best_val = val_mse; patience = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items() if v.requires_grad}
        else:
            patience += 1
            if patience >= 5:
                print(f"  Early stop at epoch {epoch}", flush=True)
                break
        
        if epoch % 5 == 0:
            print(f"  Epoch {epoch}: loss={loss:.4f} val_mse={val_mse:.4f} best={best_val:.4f}", flush=True)
    
    if best_state:
        model.load_state_dict(best_state, strict=False)
    model = model.to("cuda")
    
    val_mse, val_mae = evaluate(model, val_loader, "cuda")
    test_mse, test_mae = evaluate(model, test_loader, "cuda")
    
    elapsed = (time.time() - t0) / 60
    curv = model.adapter.get_curvature() if adapter_type == "hyc" else None
    
    result = {
        "dataset": dataset, "context": context, "horizon": horizon,
        "adapter": f"isc_{adapter_type}", "n_features": nf,
        "val_mse": round(val_mse, 4), "val_mae": round(val_mae, 4),
        "test_mse": round(test_mse, 4), "test_mae": round(test_mae, 4),
        "trainable_params": model.count_trainable(),
        "minutes": round(elapsed, 1), "epochs": epoch,
        "curvature": curv,
    }
    print(f"  DONE: test_mse={test_mse:.4f} test_mae={test_mae:.4f} ({elapsed:.1f}min)", flush=True)
    return result


# Run experiments
results = []
datasets = [
    ("etth1", 96, [96, 192, 336]),
    ("weather", 96, [96, 192, 336]),
    ("exchangerate", 96, [96, 192, 336]),
]

for dataset, ctx, horizons in datasets:
    for hz in horizons:
        for adapter in ["none", "euclidean", "hyc"]:
            try:
                r = run_isc_experiment(dataset, ctx, hz, adapter)
                results.append(r)
            except Exception as e:
                print(f"  ERROR {dataset}/{adapter}: {e}", flush=True)
                import traceback; traceback.print_exc()

# Print summary
print("\n" + "="*85)
print(f"{'dataset':<14} {'hz':>4} {'adapter':<18} {'val_mse':>8} {'test_mse':>9} {'test_mae':>9}")
print("-"*85)
for r in results:
    if r.get("status") == "skipped":
        continue
    print(f"{r['dataset']:<14} {r['horizon']:>4} {r['adapter']:<18} "
          f"{r['val_mse']:>8.4f} {r['test_mse']:>9.4f} {r['test_mae']:>9.4f}")

# Save
Path("results").mkdir(exist_ok=True)
with open("results/isc_experiments.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {len(results)} results to results/isc_experiments.json")
