import subprocess, json, sys, os, time
from pathlib import Path

env = os.environ.copy()
env["PATH"] = "C:\\app\\miniconda3;C:\\app\\miniconda3\\Scripts;C:\\app\\miniconda3\\Library\\bin;C:\\app\\miniconda3\\envs\\hyc;C:\\app\\miniconda3\\envs\\hyc\\Scripts;C:\\app\\miniconda3\\envs\\hyc\\Library\\bin;" + env.get("PATH", "")

PY = r"C:\app\miniconda3\envs\hyc\python.exe"
results = []

dataset = "etth1"
ctxs = [96, 512]
horizons = [96, 192, 336, 720]
adapters = ["no_adapter", "pca", "linear_ae", "dropout_linear_ae", "linear_vae", "vae"]
seeds = [42]  # Start with 1 seed

total = len(ctxs) * len(horizons) * len(adapters) * len(seeds)
print(f"Running {total} configs for {dataset}")
t0 = time.time()

for ctx in ctxs:
    for hz in horizons:
        for adapter in adapters:
            for seed in seeds:
                cmd = [PY, "run_adapts.py",
                       "--dataset", dataset, "--context", str(ctx),
                       "--horizon", str(hz), "--adapter", adapter,
                       "--seed", str(seed),
                       "--phase1-epochs", "15", "--phase2-epochs", "30",
                       "--batch-size", "32", "--early-stop-patience", "5",
                       "--stride", "1"]
                proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
                # Find DONE line
                test_mse = None
                for line in proc.stdout.split("\n"):
                    if "DONE:" in line:
                        print(f"  ctx={ctx} hz={hz} {adapter}: {line.strip()}")
                        parts = line.split("test_mse=")
                        if len(parts) > 1:
                            try:
                                test_mse = float(parts[1].split()[0])
                            except: pass
                    if line.strip().startswith("Result:"):
                        try:
                            r = eval(line.split("Result:", 1)[1])
                            results.append({
                                "dataset": r["dataset"], "context": r["context_length"],
                                "horizon": r["horizon"], "adapter": r["adapter"],
                                "seed": r["seed"], "test_mse": r["test_mse"],
                                "test_mae": r["test_mae"], "val_mse": r["val_mse"],
                                "phase1": r["phase1_epochs"], "phase2": r["phase2_epochs"],
                            })
                        except Exception as e:
                            print(f"  Parse err: {e}")
                if test_mse is None:
                    print(f"  ctx={ctx} hz={hz} {adapter}: FAILED")
                    if proc.stderr:
                        print(proc.stderr[-300:])

elapsed = time.time() - t0
print(f"\nElapsed: {elapsed/60:.1f} min")
print(f"\n{'ctx':>5} {'hz':>4} {'adapter':<22} {'val_mse':>8} {'test_mse':>9}")
print("-" * 55)
for r in results:
    print(f"{r['context']:>5} {r['horizon']:>4} {r['adapter']:<22} {r['val_mse']:>8.4f} {r['test_mse']:>9.4f}")

Path("results").mkdir(exist_ok=True)
with open("results/etth1_baselines.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {len(results)} results to results/etth1_baselines.json")
