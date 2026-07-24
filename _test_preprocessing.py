
import sys; sys.path.insert(0, ".")
import torch, numpy as np, warnings, json
warnings.filterwarnings("ignore")
from torch.utils.data import DataLoader
from src.adapts_data import load_adapts_dataset, SlidingWindowDataset
from src.preprocessing import FeatureScaler
from src.moment_adapter import MomentAdapterModel
from src.adapts_train import run_training

def test_config(mode, adapter_name, seed=42):
    """Test a preprocessing mode + adapter combination."""
    torch.manual_seed(seed); np.random.seed(seed)
    
    train_data, _, nf = load_adapts_dataset("etth1", 96, 96, "train", normalize=False)
    val_data, _, _ = load_adapts_dataset("etth1", 96, 96, "val", normalize=False)
    test_data, _, _ = load_adapts_dataset("etth1", 96, 96, "test", normalize=False)
    
    if mode == "none":
        pass
    elif mode == "standard":
        s = FeatureScaler("standard"); s.fit(train_data)
        train_data = s.transform(train_data)
        val_data = s.transform(val_data)
        test_data = s.transform(test_data)
    elif mode == "minmax":
        s = FeatureScaler("minmax"); s.fit(train_data)
        train_data = s.transform(train_data)
        val_data = s.transform(val_data)
        test_data = s.transform(test_data)
    elif mode == "both":
        s1 = FeatureScaler("standard"); s1.fit(train_data)
        s2 = FeatureScaler("minmax"); s2.fit(train_data)
        train_data = s2.transform(s1.transform(train_data))
        val_data = s2.transform(s1.transform(val_data))
        test_data = s2.transform(s1.transform(test_data))
    
    train_ds = SlidingWindowDataset(train_data, 96, 96, stride=1)
    val_ds = SlidingWindowDataset(val_data, 96, 96, stride=1)
    test_ds = SlidingWindowDataset(test_data, 96, 96, stride=1)
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    test_loader = DataLoader(test_ds, batch_size=32)
    
    model = MomentAdapterModel(nf, 96, 96, adapter_name)
    metrics = run_training(model, train_loader, val_loader, test_loader, train_data,
                          max_epochs=25, lr=0.001, device="cuda", early_stop_patience=5)
    return metrics

# Run all combos
results = []
for mode in ["none", "standard", "minmax", "both"]:
    for adapter in ["no_adapter", "pca", "linear_ae"]:
        try:
            m = test_config(mode, adapter)
            r = {"mode": mode, "adapter": adapter, "test_mse": m["test_mse"], "val_mse": m["val_mse"]}
            results.append(r)
            print(f"  {mode:10s} + {adapter:18s} -> test_mse={m['test_mse']:.4f} val_mse={m['val_mse']:.4f}", flush=True)
        except Exception as e:
            print(f"  {mode:10s} + {adapter:18s} -> ERROR: {e}", flush=True)

# Print table
print("\n" + "="*70)
print(f"{'mode':10s} {'adapter':18s} {'val_mse':>8s} {'test_mse':>9s}")
print("-"*70)
for r in results:
    print(f"{r['mode']:10s} {r['adapter']:18s} {r['val_mse']:>8.4f} {r['test_mse']:>9.4f}")
