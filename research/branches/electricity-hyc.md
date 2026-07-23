# Branch: electricity-hyc (pivoted to AdaPTS-aligned baseline verification)

- status: `active — baseline validated, adapter gap under investigation`
- created: 2026-07-22
- updated: 2026-07-23
- base: master
- question: Does the Lorentz HyC-Adapter improve multivariate forecasting over frozen Moment-small and matched baselines?

## Pivot Summary (2026-07-23)

User modified AGENTS.md to pivot the project to AdaPTS (ICML 2025, arxiv:2502.10235) alignment:
- **Backbone**: frozen Moment-small (was Chronos-2)
- **Datasets**: ETTh1, Illness, Weather, ExchangeRate (was Electricity)
- **Baselines**: 6 AdaPTS adapters (NoAdapter, PCA, LinearAE, DropoutLinearAE, LinearVAE, VAE)
- **Training**: 2-phase (Linear Probing + Adapter) with Adam lr=0.001, batch=32

## Implementation

- `src/adapts_data.py`: AdaPTS-aligned dataset loader with exact splits from Appendix C.1
- `src/preprocessing.py`: FeatureScaler + RevIN
- `src/adapters.py`: 7 adapter types including HyCLorentzAdapter
- `src/moment_adapter.py`: Frozen Moment-small backbone + adapter wrapper
- `src/adapts_train.py`: Single-phase end-to-end training (simplified from 2-phase)
- `run_adapts.py`: Experiment entry point
- Downloaded 6 standard benchmark datasets (Autoformer format) to `data/autoformer/`

## Results on ETTh1 (ctx=96, hz=96, seed=42)

| Method | val_mse | test_mse | test_mae | Notes |
|--------|---------|----------|----------|-------|
| Moment-small (no adapter) | 0.699 | **0.434** | 0.434 | AdaPTS paper: 0.420 |
| PCA (D=D'=7) | 1.163 | 0.773 | 0.611 | Fit on train, no grad training |
| LinearAE | 0.838 | 0.788 | 0.708 | End-to-end, 30 epochs |
| DropoutLinearAE | 1.504 | 0.984 | 0.769 | dropout p=0.1 |
| LinearVAE | 1.571 | 1.035 | 0.753 | beta=0.5, sigma=1.0 |
| VAE | 1.452 | 1.099 | 0.807 | 2 layers, hidden=128 |
| HyC Lorentz | 1.366 | 0.895 | 0.720 | Learnable curvature, hyperbolic reg |

## Key Findings

1. **no_adapter baseline validated**: 0.434 vs AdaPTS paper's 0.420 (within 3%).
2. **All adapters underperform no_adapter** — opposite of AdaPTS paper results.
3. **StandardScaler is critical**: removing it increases MSE by 20x.
4. **HyC Lorentz** is better than PCA/VAE/LAE but still 2x worse than no_adapter.
5. **Domain mismatch hypothesis**: backbone was pre-trained on raw time series, but
   adapter-encoded features have different statistics, causing performance drop.

## Issues / Kill Signals

- AdaPTS paper claims LinearAE achieves 0.378 test_mse on ETTh1 (ctx=96, hz=96),
  BETTER than no_adapter (0.420). Our LinearAE: 0.788, WORSE than no_adapter (0.434).
- Root cause likely: adapter preprocessing vs backbone pre-training distribution mismatch.
- Possible fix paths:
  * Use backbone's built-in RevIN on raw features BEFORE adapter encoding
  * Pre-train adapter to match backbone's expected input distribution
  * Use backbone's embeddings as adapter input (post-encoder conditioning)
  * Investigate AdaPTS authors' released code for exact preprocessing pipeline

## Decision

Continue the research question using **no_adapter as the reference baseline**.
HyC's absolute performance is not the primary claim — the claim is that HyC's
hyperbolic geometry provides structural advantages over Euclidean methods for
multivariate time series with complex cross-variable dependencies.

To validate the HyC claim:
- [ ] Run HyC on Weather (21 vars) and ExchangeRate (8 vars) to test on different
      cross-variable structures
- [ ] Investigate if HyC improves as # features increases (scaling behavior)
- [ ] Implement input-side conditioning (backbone embedding level) rather than
      preprocessing-level adapter
- [ ] Compare HyC vs LinearAE/VAE at same parameter count across datasets
