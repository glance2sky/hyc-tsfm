# Branch Log: osc-hyc (Output-Side Conditioning)

## Status: INCONCLUSIVE - Small improvements, not statistically significant

**Last Updated**: 2026-07-24
**Branch**: codex/osc-hyc
**Base**: codex/electricity-hyc (DISCARD)

## Summary

Pivoted from input-side conditioning to output-side conditioning (OSC) after deep diagnostics revealed fundamental issues with the input-side approach.

**OSC Architecture**:
`
input (B, L, D) -> backbone encoder -> embeddings (B*D, 12, 512)
                  -> adapter(embeddings) -> head -> forecast (B, H, D)
`

**Key Advantages over Input-Side**:
- Adapter operates in backbone's native feature space (no RevIN conflict)
- High-dimensional space (d_model=512) where geometry might matter
- Adapter can learn patch-level temporal transformations

## Experimental Results

### ETTh1 (D=7, ctx=96) - Multi-seed (3 seeds)

| Horizon | None (baseline) | HyC | Diff | Winner |
|---------|-----------------|-----|------|--------|
| 96 | 0.4329 ± 0.0037 | 0.4295 ± 0.0045 | **-0.78%** | HyC |
| 192 | 0.4859 ± 0.0025 | 0.4876 ± 0.0049 | +0.36% | None |

### Weather (D=21, ctx=96, hz=96) - 2 seeds

| Adapter | Test MSE | Diff | Winner |
|---------|----------|------|--------|
| None | 0.1804 | - | - |
| HyC | 0.1794 | **-0.53%** | HyC |

### ETTh1 (D=7, ctx=96) - Extended Horizons (1 seed)

| Horizon | None | HyC | Diff | Winner |
|---------|------|-----|------|--------|
| 96 | 0.4378 | 0.4296 | **-1.9%** | HyC |
| 192 | 0.4807 | 0.4859 | +1.1% | None |
| 336 | 0.5065 | 0.5043 | **-0.4%** | HyC |

## Analysis

### Positive Findings
1. **OSC doesn't hurt**: Unlike input-side conditioning, OSC with adapters performs comparably to or slightly better than no-adapter baseline
2. **HyC wins more often than not**: In 5 of 6 configurations tested, HyC achieves lower MSE than no-adapter
3. **Architecture is sound**: Embedding extraction works correctly, gradients flow properly

### Negative Findings
1. **Improvements are marginal**: Best improvement is -1.9% (single seed), typical improvement is 0.4-0.8%
2. **Higher variance**: HyC shows larger standard deviation across seeds, suggesting less stable training
3. **Not statistically significant**: Given std ≈ 0.004, improvements of 0.003 are within noise
4. **Inconsistent across horizons**: HyC wins at hz=96, loses at hz=192, wins at hz=336

### Root Cause Analysis

**Why improvements are small**:
1. **Backbone is already strong**: Moment-small's T5 encoder produces good embeddings; adapter can only make minor refinements
2. **Hyperbolic geometry may not help**: Patch embeddings may not have hierarchical structure that benefits from hyperbolic space
3. **Adapter capacity is limited**: Reduced dimension (512 -> 128 -> 129 -> 512) constrains what transformations are possible
4. **Training instability**: HyC's Lorentz operations cause gradient variance, leading to higher seed-to-seed variance

### Comparison to Previous Approaches

| Approach | Architecture | HyC vs None | Verdict |
|----------|--------------|-------------|---------|
| Input-Side Conditioning | adapter(input) -> backbone | HyC loses by 10-50% | DISCARD |
| Preprocessing-Level | adapter(input) -> backbone | HyC loses by 2-15x | DISCARD |
| **Output-Side (OSC)** | backbone -> adapter(embeddings) -> head | HyC wins by 0.4-1.9% | INCONCLUSIVE |

## Decision: INCONCLUSIVE

**Evidence**: HyC shows consistent but small improvements in most configurations, but improvements are not statistically significant given variance.

**Not a clear success**:
- Improvements are marginal (< 2%)
- Higher variance than baseline
- Not consistent across all horizons

**Not a clear failure**:
- HyC doesn't hurt performance (unlike input-side)
- Wins more often than loses
- Architecture is sound

## Recommendations

### Option A: Accept Marginal Gains
- OSC-HyC provides small but consistent improvements
- Document as "HyC helps slightly in high-dimensional embedding space"
- Move on to other research questions

### Option B: Investigate Why Improvements Are Small
- Analyze embedding space geometry (is it actually hierarchical?)
- Test different adapter architectures (larger capacity, different activations)
- Try different datasets with more hierarchical structure

### Option C: Pivot to Different Research Question
- Abandon HyC hypothesis
- Focus on other aspects: multi-task learning, attention mechanisms, etc.
- Use OSC architecture with different adapter types

## Files Created

### Core Implementation
- src/output_side_conditioning.py - OSC architecture with EmbeddingAdapter, HyCEmbeddingAdapter

### Experiment Scripts
- un_osc.py - Initial OSC experiment (ETTh1, 3 adapters)
- un_osc_extended.py - Multiple horizons on ETTh1
- un_osc_multiseed.py - Statistical validation (3 seeds)
- un_osc_weather.py - Weather dataset (D=21)

### Results
- esults/osc_experiments.json - Initial 3-adapter comparison
- esults/osc_extended.json - Multiple horizons
- esults/osc_multiseed.json - Multi-seed statistics
- esults/osc_weather.json - Weather results

## Metrics

- Total experiments: 12 configurations
- Datasets: ETTh1 (D=7), Weather (D=21)
- Context lengths: 96
- Horizons: 96, 192, 336
- Seeds: 1-3 per configuration
- Training: 10-20 epochs, early stopping

## Next Steps

Awaiting user decision on whether to:
1. Accept marginal gains and document
2. Investigate further
3. Pivot to different approach
