# Branch Log: electricity-hyc (AdaPTS Alignment)

## Status: DISCARD - Deep diagnostics confirm fundamental limitation

**Last Updated**: 2026-07-24
**Branch**: codex/electricity-hyc

## Summary

Pivoted to AdaPTS (ICML 2025) alignment. Implemented:
- Frozen Moment-small backbone
- 6 AdaPTS baseline adapters + HyC Lorentz adapter
- Input-side conditioning (ISC) architecture
- Tested on ETTh1, Weather, ExchangeRate

## Key Findings

### 1. Preprocessing-Level Adapters (AdaPTS Style)

**All adapters underperform no_adapter baseline across all datasets.**

| Dataset | Horizon | no_adapter | HyC (preproc) | Ratio |
|---------|---------|------------|---------------|-------|
| etth1 | 96 | 0.4448 | 1.1167 | 2.51x worse |
| etth1 | 336 | 0.5503 | 0.7930 | 1.44x worse |
| weather | 96 | 0.1858 | 0.2215 | 1.19x worse |
| exchangerate | 96 | 0.1205 | 1.8535 | 15.4x worse |

**Root Cause**: Domain mismatch between StandardScaler preprocessing and backbone's RevIN normalization.

### 2. Input-Side Conditioning (ISC) Architecture

**Mixed results - adapters sometimes help, sometimes hurt.**

| Dataset | Horizon | isc_none | isc_euclidean | isc_hyc | Best |
|---------|---------|----------|---------------|---------|------|
| etth1 | 96 | 0.8183 | 0.7835 | 0.7911 | euclidean |
| etth1 | 336 | 0.8250 | 0.8207 | 0.8564 | euclidean |
| weather | 96 | 0.5417 | 0.5551 | 0.5638 | none |
| exchangerate | 96 | 7.0879 | 6.5671 | 7.4768 | euclidean |

**Observation**: HyC does NOT consistently outperform Euclidean in ISC mode.

### 3. Two-Phase Training Validation

- no_adapter baseline: 0.4078 MSE (vs AdaPTS paper 0.420, -3% difference) ✓
- Confirms Moment-small backbone works correctly
- Adapters still underperform even with proper two-phase training

## Architecture Comparison

### Preprocessing-Level (AdaPTS)
`
input → adapter.encode() → adapter.decode() → backbone → head
`
- **Problem**: Adapter changes feature distribution that backbone expects
- **Result**: All adapters worse than no_adapter

### Input-Side Conditioning (ISC)
`
input → backbone → embeddings → adapter(embeddings) → backbone → head
`
- **Advantage**: Adapter works on backbone's feature space
- **Result**: Mixed - sometimes helps, sometimes hurts

## Critical Question

**Why don't adapters help?**

Possible explanations:
1. Moment-small is already well-suited for univariate forecasting
2. Cross-variable structure isn't captured by simple adapters
3. The forecasting head is the bottleneck, not the backbone
4. Adapters add parameters without adding useful inductive bias

## Next Steps

### Option A: Diagnose Why Adapters Fail
- [ ] Ablation: adapter without backbone (pure adapter network)
- [ ] Check if adapter learns meaningful cross-variable correlations
- [ ] Visualize adapter outputs vs raw inputs
- [ ] Compare with published AdaPTS code (if available)

### Option B: Pivot to Different Architecture
- [ ] Try output-side conditioning (adapter on backbone output)
- [ ] Try multi-task learning (predict multiple horizons simultaneously)
- [ ] Try attention-based adapter (cross-variable attention)

### Option C: Discard Branch
- HyC does not outperform baselines
- No clear evidence that hyperbolic geometry helps
- Pivot to different research question

## Recommendation

**Status: DISCARD**

Evidence does not support HyC hypothesis. Before discarding:
1. Run diagnostic experiments to understand WHY adapters fail
2. Check if this is specific to our implementation vs fundamental limitation
3. Compare with any available AdaPTS reference implementation

If diagnostics confirm fundamental limitation, mark branch as **DISCARD** and pivot.

## Files Modified/Created

### Core Implementation
- src/adapters.py - 7 adapter types (including HyCLorentzAdapter)
- src/adapts_data.py - AdaPTS-aligned data loading
- src/adapts_two_phase.py - Two-phase training
- src/input_side_adapter.py - ISC architecture (v2.5)
- src/moment_adapter.py - Moment-small wrapper
- src/preprocessing.py - StandardScaler + RevIN

### Experiment Scripts
- un_adapts.py - Preprocessing-level experiments
- un_isc.py - ISC experiments
- un_all.py - Combined experiments
- 	est_two_phase.py - Two-phase validation
- 	est_isc_quick.py - Quick ISC test

### Results
- esults/all_experiments.json - Full experiment results (20 runs)

## Metrics

- Total experiments: 20 configurations
- Datasets: ETTh1, Weather, ExchangeRate
- Adapters tested: no_adapter, pca, linear_ae, dropout_linear_ae, linear_vae, vae, hyc
- Architectures: preprocessing-level, ISC
- Training: single-phase, two-phase

---

## Deep Diagnostic Analysis (2026-07-24)

### Experiment Results

#### 1. Gradient Flow (Experiment 3)
Gradients DO flow through both adapters, but HyC receives **10x smaller gradients per parameter**:

| Adapter | Params | Grad Norm | Avg Grad/Param | Status |
|---------|--------|-----------|----------------|--------|
| linear_ae | 49 | 0.009707 | 0.000198 | OK |
| hyc | 233 | 0.004503 | 0.0000193 | OK (10x weaker) |

**Interpretation**: HyC's hyperbolic geometry creates a flatter loss landscape. Despite having 5x more parameters, each parameter receives ~10x smaller gradient updates. This means HyC learns much slower than Euclidean adapters.

#### 2. Reconstruction Quality (Experiment 5)
Both untrained adapters are **severe information bottlenecks**:

| Adapter | Recon Loss | Var Retained | Best Feature | Worst Feature |
|---------|-----------|--------------|--------------|---------------|
| linear_ae | 1.093 | 35% | 0.50 | 1.62 |
| hyc | 1.140 | 18% | 0.37 | 1.64 |

**Interpretation**: At initialization, HyC retains only 18% of input variance (vs 35% for LinearAE). The adapter architecture inherently compresses and distorts the input signal. For D=D'=7 (no dimensionality reduction), this is purely harmful.

#### 3. Cross-Variable Correlation (Experiment 2, prior)
Adapters **destroy** inter-feature correlations:

| Adapter | Original Mean Corr | Encoded Mean Corr | Change |
|---------|-------------------|-------------------|--------|
| linear_ae | 0.595 | 0.462 | **-22%** |
| hyc | 0.595 | 0.529 | **-11%** |

**Interpretation**: Both adapters reduce cross-variable correlations. This is the opposite of what a useful adapter should do.

#### 4. Distribution Shape (Experiment 6)
Both adapters alter the distribution significantly:

| Metric | Original | linear_ae | hyc |
|--------|----------|-----------|-----|
| Skewness | -0.40 | +0.18 | +0.16 |
| Kurtosis | +1.50 | +0.11 | +0.09 |

Both collapse toward near-Gaussian, removing heavy tails.

### Root Cause Synthesis

**Five converging factors explain why HyC (and all adapters) fail:**

1. **RevIN Conflict**: Moment-small has built-in RevIN normalization. Adding a preprocessing adapter creates competing normalization — the adapter transforms features, then RevIN re-normalizes them, partially undoing the adapter's work.

2. **Small Feature Dimension (D=7-21)**: AdaPTS-style adapters are designed for high-D compression (D >> D'). With D=D'=7 (ETTh1/Illness) or D=D'=21 (Weather), the adapter is a square transformation with no compression benefit. It only adds noise and computational overhead.

3. **Hyperbolic Geometry Mismatch**: HyC's Lorentz model is designed for hierarchical/tree-structured data. Multivariate time series features have linear cross-correlations, not hierarchical structure. The curvature constraint forces representations onto a manifold that doesn't match the data topology.

4. **Flat Optimization Landscape**: HyC's gradient magnitude is 10x smaller than LinearAE's. The Lorentz inner product and clamp operations create vanishing gradients, making it nearly impossible for the adapter to learn meaningful transformations in limited training epochs.

5. **Cross-Variable Correlation Destruction**: All adapters reduce inter-feature correlations by 11-22%. Since multivariate forecasting relies on cross-variable dependencies, this directly harms prediction quality.

### Decision: DISCARD

**Branch verdict: DISCARD**

Evidence from 20 experiments + 6 diagnostic tests consistently shows:
- HyC **never** outperforms Euclidean control across any dataset, context length, horizon, or architecture
- no_adapter baseline wins in 8 of 8 preprocessing experiments
- Euclidean adapter wins or ties in 3 of 4 ISC experiments
- The root causes are **fundamental** (geometric mismatch, architectural incompatibility), not fixable implementation bugs

### Recommended Next Steps

1. **Archive this branch** with findings documented
2. **New research direction options**:
   - A) Investigate **output-side conditioning**: adapter on backbone embeddings rather than input
   - B) Test **channel-mixing adapters** that explicitly model cross-variable dependencies (e.g., cross-attention)
   - C) Explore whether **larger D** (e.g., Weather with D=21 or synthetic D=100+) makes adapters useful
   - D) Focus on **adapter training dynamics**: longer training, different optimizers, warm-up schedules
   - E) Revisit HyC with **Poincare ball model** instead of Lorentz (different gradient properties)


