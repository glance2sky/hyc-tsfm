# Branch Log: electricity-hyc (AdaPTS Alignment)

## Status: ACTIVE - CRITICAL FINDINGS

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

**Status should be: INCONCLUSIVE**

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
