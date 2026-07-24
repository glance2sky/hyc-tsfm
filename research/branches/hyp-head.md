# Branch Log: hyp-head (Hyperbolic Forecasting Head)

## Status: MIXED RESULTS - Works on ETTh1, fails on Weather

**Last Updated**: 2026-07-24
**Branch**: codex/hyp-head
**Base**: codex/osc-hyc-deep (COMPLETE)

## Summary

Implemented Hyperbolic Forecasting Head that replaces standard linear head with hyperbolic operations (Einstein midpoint aggregation + hyperbolic linear layers).

**Key Insight**: Instead of modifying embeddings (which hurts), use hyperbolic geometry in the forecasting head to exploit tree-like structure.

**Architecture**:
`
Input → Backbone → Embeddings (B*D, 12, 512)
                  → Project to Poincaré ball
                  → Einstein midpoint aggregation (patches)
                  → Hyperbolic linear layers
                  → Project to Euclidean
                  → Final linear layer
                  → Forecast (B*D, H)
`

## Experimental Results

### ETTh1 (D=7, ctx=96, hz=96) - Multi-seed (3 seeds)

| Model | Test MSE | Std | Trainable | Improvement |
|-------|----------|-----|-----------|-------------|
| Baseline | 0.4271 | ±0.0007 | 589,920 | - |
| **HypHead** | **0.4193** | ±0.0017 | **165,325** | **+1.82%** ✓ |

**Key Metrics**:
- MSE improvement: +1.82%
- Parameter efficiency: 3.6x fewer parameters
- Consistent across seeds (all 3 seeds show improvement)

### Weather (D=21, ctx=96, hz=96) - Single seed

| Model | Test MSE | Trainable | Improvement |
|-------|----------|-----------|-------------|
| Baseline | 0.1780 | 589,920 | - |
| HypHead | 0.1856 | 165,325 | **-4.23%** ✗ |

**Key Metrics**:
- MSE regression: -4.23% (worse than baseline)
- Same parameter efficiency (3.6x fewer)

## Analysis

### Why HypHead Works on ETTh1

1. **Tree-like structure confirmed**: Gromov δ ≈ 0.1 indicates hierarchical structure
2. **Einstein midpoint aggregation effective**: Aggregates 12 patches into single representation
3. **Fewer features (D=7)**: Less information loss during aggregation
4. **Hyperbolic linear layers**: Preserve hierarchical relationships

### Why HypHead Fails on Weather

**Hypothesis 1: Feature Aggregation Problem**
- Weather has 21 features vs ETTh1's 7
- HypHead aggregates patches but keeps channels separate
- With more channels, aggregation might lose important cross-channel information
- Standard head (flatten all) preserves all information

**Hypothesis 2: Different Data Characteristics**
- Weather might not have strong hierarchical structure
- Tree-like structure (Gromov δ) might be higher for Weather
- Hyperbolic geometry might not be the right inductive bias

**Hypothesis 3: Capacity Mismatch**
- HypHead has 165K params vs baseline's 590K
- For 21 features, more capacity might be needed
- Parameter efficiency might hurt complex datasets

### Learned Parameters Analysis

**ETTh1**:
- Curvature: 1.10 (initial value, didn't learn)
- Patch weights: Somewhat random (7, 4, 10, 1, 5)
- Suggests: Curvature learning broken, aggregation weights not well-learned

**Weather**:
- (Not yet analyzed)

## Comparison to Previous Approaches

| Approach | Architecture | Best Result | Verdict |
|----------|--------------|-------------|---------|
| Input-Side Adapter | adapter(input) → backbone | -10% to -50% | DISCARD |
| OSC Adapter | backbone → adapter(embeddings) → head | +0.4-1.9% | INCONCLUSIVE |
| **HypHead** | backbone → **hyp head** | **+1.82% (ETTh1)** | MIXED |

## Key Findings

### Positive
1. **Works on ETTh1**: +1.82% with 3.6x fewer parameters
2. **Principled approach**: Exploits tree-like structure (Gromov δ)
3. **No embedding perturbation**: Avoids the main failure mode of adapters
4. **Consistent across seeds**: All 3 seeds show improvement

### Negative
1. **Fails on Weather**: -4.23% regression
2. **Not universally better**: Dataset-dependent performance
3. **Curvature doesn't learn**: Stays at initial value
4. **Patch weights unclear**: Not well-interpreted

## Root Cause Analysis

**Why mixed results**:

1. **Dataset characteristics matter**:
   - ETTh1 (D=7): Few features, aggregation preserves information
   - Weather (D=21): Many features, aggregation loses information

2. **Hyperbolic geometry is not always helpful**:
   - Works when data has hierarchical structure
   - Fails when data is more uniform or requires different inductive bias

3. **Implementation issues**:
   - Curvature learning broken (gradient direction wrong)
   - Patch aggregation weights not well-learned

## Recommendations

### Option A: Investigate Why Weather Fails
- Compute Gromov δ for Weather (is it higher than ETTh1?)
- Analyze learned parameters on Weather
- Try different aggregation strategies (no aggregation, per-channel)

### Option B: Hybrid Approach
- Use standard head for datasets with many features (D > 10)
- Use hyperbolic head for datasets with few features (D < 10)
- Learn a gating mechanism to choose

### Option C: Improve Hyperbolic Head
- Fix curvature learning (different initialization, different loss)
- Try different aggregation (attention-based instead of Einstein midpoint)
- Add more capacity for complex datasets

### Option D: Accept Mixed Results
- Document as "Hyperbolic head helps on some datasets"
- Focus on explaining why it works on ETTh1
- Move to other research directions

## Files Created

### Core Implementation
- src/hyperbolic_head.py - Poincaré ball operations + HyperbolicForecastingHead
- src/hyp_head_model.py - HypHeadModel (frozen backbone + trainable hyp head)

### Experiment Scripts
- un_hyp_head.py - Initial experiment (ETTh1, single seed)
- un_hyp_head_multiseed.py - Statistical validation (3 seeds)
- un_hyp_head_weather_quick.py - Weather dataset test (single seed)
- un_hyp_head_comprehensive.py - Comprehensive test (timeout)

### Results
- esults/hyp_head_experiments.json - Initial results
- esults/hyp_head_multiseed.json - Multi-seed statistics

## Metrics

- Total experiments: 4 configurations
- Datasets: ETTh1 (D=7), Weather (D=21)
- Context: 96, Horizon: 96
- Seeds: 1-3 per configuration
- Training: 20-30 epochs, early stopping

## Next Steps

Awaiting user decision on:
1. Investigate Weather failure (Option A)
2. Try hybrid approach (Option B)
3. Improve architecture (Option C)
4. Accept and document (Option D)
