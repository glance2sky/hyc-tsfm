"""AdaPTS-aligned baseline verification entry point.

Usage:
    # Single run
    python run_adapts.py --dataset etth1 --context 96 --horizon 96 --adapter no_adapter --seed 42

    # Sweep all AdaPTS baselines
    python run_adapts.py --sweep baselines

    # Smoke test
    python run_adapts.py --smoke
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts._common import RUNS_DIR, ensure_dirs, now_run_id, write_json


# AdaPTS-aligned grid
DATASETS = ["etth1", "illness", "weather", "exchangerate"]
CONTEXT_LENGTHS = [96, 512]
HORIZONS = [96, 192, 336, 720]
SEEDS = [42, 123, 456]
ADAPTERS = ["no_adapter", "pca", "linear_ae", "dropout_linear_ae", "linear_vae", "vae"]
# Illness uses shorter horizons
ILLNESS_HORIZONS = [24, 36, 48, 60]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="etth1")
    parser.add_argument("--context", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--adapter", default="no_adapter")
    parser.add_argument("--n-components", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phase1-epochs", type=int, default=20)
    parser.add_argument("--phase2-epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sweep", choices=["baselines", "single", "none"], default="none")
    parser.add_argument("--dry-run", action="store_true", help="Print sweep configs, don't run")
    return parser.parse_args()


def run_one(args, run_dir: Path, dataset: str, context: int, horizon: int,
            adapter: str, seed: int, n_components: int = None) -> dict:
    """Run one experiment, return metrics dict."""
    import torch
    import numpy as np

    from src.adapts_data import load_adapts_dataset, SlidingWindowDataset
    from src.preprocessing import FeatureScaler
    from src.moment_adapter import MomentAdapterModel
    from src.adapts_train import run_two_phase_training
    from torch.utils.data import DataLoader

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"\n{'='*60}")
    print(f"Run: {dataset} ctx={context} hz={horizon} adapter={adapter} seed={seed}")
    print(f"{'='*60}")

    run_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    train_data, _, n_features = load_adapts_dataset(
        dataset, context_length=context, horizon=horizon, split="train",
        stride=args.stride, normalize=False,
    )
    val_data, _, _ = load_adapts_dataset(
        dataset, context_length=context, horizon=horizon, split="val",
        stride=args.stride, normalize=False,
    )
    test_data, _, _ = load_adapts_dataset(
        dataset, context_length=context, horizon=horizon, split="test",
        stride=args.stride, normalize=False,
    )

    # Preprocessing: StandardScaler (fit on train)
    scaler = FeatureScaler(mode="standard")
    scaler.fit(train_data)
    train_data = scaler.transform(train_data)
    val_data = scaler.transform(val_data)
    test_data = scaler.transform(test_data)

    # Build datasets
    train_ds = SlidingWindowDataset(train_data, context, horizon, stride=args.stride)
    val_ds = SlidingWindowDataset(val_data, context, horizon, stride=args.stride)
    test_ds = SlidingWindowDataset(test_data, context, horizon, stride=args.stride)

    print(f"  n_features={n_features}, train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    if len(train_ds) == 0 or len(val_ds) == 0:
        print(f"  SKIP: not enough data for ctx={context} hz={horizon}")
        return {"status": "skipped", "reason": "insufficient data"}

    # DataLoader
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    # Build model
    if n_components is None:
        n_components = n_features
    model = MomentAdapterModel(
        n_features=n_features,
        context_length=context,
        horizon=horizon,
        adapter_name=adapter,
        n_components=n_components,
    )

    t0 = time.time()
    metrics = run_two_phase_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_data=train_data,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        lr=args.lr,
        device=device,
        early_stop_patience=args.early_stop_patience,
        run_dir=run_dir,
    )
    elapsed_min = (time.time() - t0) / 60

    # Save
    result = {
        "run_id": run_dir.name,
        "dataset": dataset,
        "context_length": context,
        "horizon": horizon,
        "adapter": adapter,
        "n_components": n_components,
        "n_features": n_features,
        "seed": seed,
        "status": "complete",
        "val_mse": round(metrics["val_mse"], 6),
        "val_mae": round(metrics["val_mae"], 6),
        "test_mse": round(metrics["test_mse"], 6),
        "test_mae": round(metrics["test_mae"], 6),
        "phase1_epochs": metrics["phase1_epochs"],
        "phase2_epochs": metrics["phase2_epochs"],
        "trainable_params": metrics["trainable_params"],
        "total_params": metrics["total_params"],
        "peak_vram_gb": metrics.get("peak_vram_gb", 0),
        "training_minutes": round(elapsed_min, 2),
        "batch_size": args.batch_size,
        "lr": args.lr,
    }
    write_json(run_dir / "metrics.json", result)
    (run_dir / "training.log").write_text(metrics["log"], encoding="utf-8")

    print(f"  DONE: test_mse={result['test_mse']:.6f} test_mae={result['test_mae']:.6f} "
          f"({elapsed_min:.1f}min)")
    return result


def build_sweep_configs():
    """Build the full AdaPTS-aligned baseline sweep."""
    configs = []
    for dataset in DATASETS:
        horizons = ILLNESS_HORIZONS if dataset == "illness" else HORIZONS
        for context in CONTEXT_LENGTHS:
            for horizon in horizons:
                for adapter in ADAPTERS:
                    # For no_adapter, n_components == n_features
                    if adapter == "no_adapter":
                        configs.append({
                            "dataset": dataset, "context": context,
                            "horizon": horizon, "adapter": adapter,
                            "n_components": None,
                        })
                    else:
                        # AdaPTS: n_components sweeps; default to n_features
                        configs.append({
                            "dataset": dataset, "context": context,
                            "horizon": horizon, "adapter": adapter,
                            "n_components": None,
                        })
    return configs


def main():
    args = parse_args()
    ensure_dirs()

    if args.smoke:
        print("=== Smoke test ===")
        # Run one tiny config
        args.dataset = "etth1"
        args.context = 96
        args.horizon = 96
        args.adapter = "no_adapter"
        args.phase1_epochs = 1
        args.phase2_epochs = 1
        args.batch_size = 4
        args.stride = 100
        args.early_stop_patience = 1
        run_dir = RUNS_DIR / now_run_id()
        result = run_one(args, run_dir, args.dataset, args.context, args.horizon,
                        args.adapter, args.seed)
        print(f"Smoke test: {result}")
        return

    if args.sweep == "baselines":
        configs = build_sweep_configs()
        print(f"Sweep: {len(configs)} configs x {len(SEEDS)} seeds = {len(configs)*len(SEEDS)} runs")
        if args.dry_run:
            for c in configs[:10]:
                print(f"  {c}")
            print(f"  ... ({len(configs)} total)")
            return

        all_results = []
        for cfg in configs:
            for seed in SEEDS:
                run_dir = RUNS_DIR / now_run_id()
                try:
                    result = run_one(
                        args, run_dir,
                        cfg["dataset"], cfg["context"], cfg["horizon"],
                        cfg["adapter"], seed,
                        cfg.get("n_components"),
                    )
                    all_results.append(result)
                except Exception as e:
                    print(f"ERROR {cfg} seed={seed}: {e}")
                    all_results.append({
                        "status": "error", "error": str(e), **cfg, "seed": seed,
                    })

        # Save aggregated results
        agg_path = RUNS_DIR / "adapts_baselines.jsonl"
        with agg_path.open("w") as f:
            for r in all_results:
                f.write(json.dumps(r) + "\n")
        print(f"\nSaved {len(all_results)} results to {agg_path}")
        return

    # Single run
    run_dir = RUNS_DIR / now_run_id()
    result = run_one(args, run_dir, args.dataset, args.context, args.horizon,
                    args.adapter, args.seed, args.n_components)
    print(f"\nResult: {result}")


if __name__ == "__main__":
    main()
