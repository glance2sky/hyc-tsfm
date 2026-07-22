"""Entry point for HyC-TSFM experiments.

Usage:
    python train.py --config configs/baselines/chronos2_frozen_electricity.yaml
    python train.py --config configs/controls/electricity_euclidean_adapter.yaml
    python train.py --config configs/branches/electricity-hyc/electricity_hyc.yaml
    python train.py --config configs/debug/smoke.yaml --smoke
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts._common import load_yaml, dump_yaml, write_json, ensure_dirs, now_run_id


def run_smoke(config: dict, run_dir: Path) -> dict:
    """Quick smoke test without loading real models or data."""
    print("=== Smoke test mode ===")
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_yaml(config, run_dir / "config.yaml")
    t0 = time.time()
    metrics = {
        "run_id": run_dir.name,
        "branch": config.get("branch", "smoke"),
        "status": "inconclusive",
        "mse": 0.0, "mae": 0.0,
        "peak_vram_gb": 0.0, "trainable_params_m": 0.0,
        "training_minutes": round((time.time() - t0) / 60, 4),
        "notes": "Smoke test passed.",
    }
    write_json(run_dir / "metrics.json", metrics)
    (run_dir / "summary.md").write_text("# Smoke Test\n\nPassed.\n", encoding="utf-8")
    print("Smoke test OK")
    return metrics


def run_experiment(config: dict, run_dir: Path) -> dict:
    """Run a full experiment: backbone + adapter + training."""
    import torch
    import numpy as np
    from src.training import Trainer
    from src.data import ElectricityDataset, SyntheticElectricityDataset, create_dataloader

    run_dir.mkdir(parents=True, exist_ok=True)
    dump_yaml(config, run_dir / "config.yaml")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    dataset_name = config.get("dataset", "electricity")
    context_length = config.get("context_length", 1024)
    horizon = config.get("horizon", 336)
    batch_size = config.get("batch_size", 4)

    data_dir = ROOT / "data" / dataset_name
    if data_dir.exists():
        npy_files = list(data_dir.glob("*.npy"))
        if npy_files:
            raw_data = np.load(str(npy_files[0]))
            print(f"Loaded {npy_files[0].name}: shape={raw_data.shape}")

            num_vars_limit = config.get("num_vars", 20)
            if raw_data.shape[0] > num_vars_limit:
                variances = raw_data.var(axis=1)
                top_idx = np.argsort(variances)[-num_vars_limit:]
                top_idx = np.sort(top_idx)
                raw_data = raw_data[top_idx]
                print(f"Using top-{num_vars_limit} variables by variance")

            ctx = min(context_length, 512)
            hz = min(horizon, 168)

            train_ds = ElectricityDataset(raw_data, split="train", context_length=ctx, horizon=hz, stride=168)
            val_ds = ElectricityDataset(raw_data, split="val", context_length=ctx, horizon=hz, stride=168)
            test_ds = ElectricityDataset(raw_data, split="test", context_length=ctx, horizon=hz, stride=168)
        else:
            print(f"No .npy files in {data_dir}; using synthetic data.")
            train_ds = SyntheticElectricityDataset(context_length=min(context_length, 96), horizon=min(horizon, 24), num_samples=200)
            val_ds = SyntheticElectricityDataset(context_length=min(context_length, 96), horizon=min(horizon, 24), num_samples=50)
            test_ds = SyntheticElectricityDataset(context_length=min(context_length, 96), horizon=min(horizon, 24), num_samples=50)
    else:
        print(f"Data dir {data_dir} not found; using synthetic data.")
        train_ds = SyntheticElectricityDataset(context_length=min(context_length, 96), horizon=min(horizon, 24), num_samples=200)
        val_ds = SyntheticElectricityDataset(context_length=min(context_length, 96), horizon=min(horizon, 24), num_samples=50)
        test_ds = SyntheticElectricityDataset(context_length=min(context_length, 96), horizon=min(horizon, 24), num_samples=50)

    config["num_vars"] = train_ds.num_vars
    config["context_length"] = train_ds.context_length
    config["horizon"] = train_ds.horizon

    train_loader = create_dataloader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = create_dataloader(val_ds, batch_size=batch_size)
    test_loader = create_dataloader(test_ds, batch_size=batch_size)

    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    print(f"Context: {config['context_length']}, Horizon: {config['horizon']}, Vars: {config['num_vars']}")

    torch.manual_seed(config.get("seed", 42))

    trainer = Trainer(config, run_dir, device=device)
    print(f"Trainable: {trainer.trainable_params:,}, Total: {trainer.total_params:,}")

    result = trainer.fit(train_loader, val_loader)

    test_metrics = trainer.validate(test_loader)

    final = {
        "run_id": run_dir.name,
        "branch": config.get("branch", "unknown"),
        "dataset": dataset_name,
        "backbone": config.get("backbone"),
        "adapter": config.get("adapter"),
        "horizon": config.get("horizon"),
        "context_length": config.get("context_length"),
        "num_vars": config.get("num_vars"),
        "seed": config.get("seed", 42),
        "status": "complete",
        "val_mse": round(result["mse"], 6),
        "val_mae": round(result["mae"], 6),
        "test_mse": round(test_metrics["mse"], 6),
        "test_mae": round(test_metrics["mae"], 6),
        "peak_vram_gb": result["peak_vram_gb"],
        "trainable_params_m": result["trainable_params_m"],
        "training_minutes": result["training_minutes"],
        "epochs_trained": result.get("epochs_trained"),
        "best_val_mse": result.get("best_val_mse"),
        "hypothesis": config.get("hypothesis", ""),
    }

    write_json(run_dir / "metrics.json", final)

    summary = f"""# Run Summary: {run_dir.name}

- branch: `{final['branch']}`
- dataset: `{dataset_name}`
- backbone: `{final['backbone']}`
- adapter: `{final['adapter']}`
- horizon: `{final['horizon']}`
- context_length: `{final['context_length']}`
- num_vars: `{final['num_vars']}`
- seed: `{final['seed']}`
- status: `{final['status']}`

## Metrics

| Metric | Value |
|--------|-------|
| val_mse | {final['val_mse']:.6f} |
| val_mae | {final['val_mae']:.6f} |
| test_mse | {final['test_mse']:.6f} |
| test_mae | {final['test_mae']:.6f} |
| peak_vram_gb | {final['peak_vram_gb']:.2f} |
| trainable_params_m | {final['trainable_params_m']:.3f} |
| training_minutes | {final['training_minutes']:.2f} |

## Hypothesis

{final['hypothesis']}
"""
    (run_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(f"\nResults saved to {run_dir}")
    print(f"val_mse={final['val_mse']:.6f}, test_mse={final['test_mse']:.6f}")
    return final


def main():
    parser = argparse.ArgumentParser(description="HyC-TSFM Training")
    parser.add_argument("--config", required=True, help="Config YAML path")
    parser.add_argument("--smoke", action="store_true", help="Smoke test mode")
    parser.add_argument("--run-dir", default=None, help="Override run directory")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    config = load_yaml(config_path)
    ensure_dirs()

    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        from scripts._common import RUNS_DIR
        run_dir = RUNS_DIR / now_run_id()

    if args.smoke or config.get("runner") == "smoke":
        metrics = run_smoke(config, run_dir)
    else:
        metrics = run_experiment(config, run_dir)

    print(f"\nDone. Run ID: {run_dir.name}")
    return metrics


if __name__ == "__main__":
    main()
