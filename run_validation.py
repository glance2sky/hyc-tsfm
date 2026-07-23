"""Quick validation run: ETTh1 ctx=96, all horizons, all adapters, seed 42."""
import sys, json, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

results = []
dataset = "etth1"
context = 96
horizons = [96, 192, 336, 720]
adapters = ["no_adapter", "pca", "linear_ae", "dropout_linear_ae", "linear_vae", "vae"]

for hz in horizons:
    for adapter in adapters:
        cmd = [
            sys.executable, "run_adapts.py",
            "--dataset", dataset,
            "--context", str(context),
            "--horizon", str(hz),
            "--adapter", adapter,
            "--phase1-epochs", "10",
            "--phase2-epochs", "25",
            "--batch-size", "32",
            "--early-stop-patience", "5",
            "--stride", "1",
        ]
        print(f"\n>>> {' '.join(cmd[2:])}")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        # Parse the last "DONE:" line
        for line in proc.stdout.split("\n"):
            if "DONE:" in line:
                print("   ", line.strip())
            if line.strip().startswith("Result:"):
                try:
                    r = eval(line.split("Result:", 1)[1])
                    results.append({
                        "dataset": r["dataset"],
                        "context": r["context_length"],
                        "horizon": r["horizon"],
                        "adapter": r["adapter"],
                        "test_mse": r["test_mse"],
                        "test_mae": r["test_mae"],
                        "val_mse": r["val_mse"],
                    })
                except Exception as e:
                    print(f"   Parse error: {e}")

# Print table
print("\n" + "="*80)
print(f"{'horizon':<10} {'adapter':<22} {'val_mse':>10} {'test_mse':>10} {'test_mae':>10}")
print("-"*80)
for r in results:
    print(f"{r['horizon']:<10} {r['adapter']:<22} {r['val_mse']:>10.4f} {r['test_mse']:>10.4f} {r['test_mae']:>10.4f}")

# Save
Path("results").mkdir(exist_ok=True)
with open("results/etth1_validation.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to results/etth1_validation.json")
