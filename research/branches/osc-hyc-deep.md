# Branch Log: osc-hyc-deep (Deep Investigation)

## Status: COMPLETE - Root cause identified

**Last Updated**: 2026-07-24
**Branch**: codex/osc-hyc-deep
**Base**: codex/osc-hyc (INCONCLUSIVE)

## Summary

Deep investigation into why OSC-HyC improvements are marginal (0.4-1.9%). Identified three converging root causes through systematic analysis.

## Investigation 1: Embedding Space Geometry

**Question**: Does the backbone embedding space have tree-like structure suitable for hyperbolic geometry?

**Method**: Compute Gromov δ (hyperbolicity constant) on patch-level and window-level embeddings.

**Results** (trained models):

| Model | Gromov δ (patch) | Mean Norm | Embedding Change |
|-------|------------------|-----------|------------------|
| Baseline (no adapter) | 0.1059 | 9.11 | - |
| HyC (untrained) | 0.1066 | 9.11 | 0% (identity) |
| HyC (trained) | 0.0788 | 9.11 | **42.6%** |
| Linear (trained) | 0.0583 | 9.11 | **80.4%** |

**Key Findings**:
1. ✓ Gromov δ is LOW (~0.1), indicating tree-like structure exists
2. ✓ Training makes space MORE tree-like (δ decreases)
3. ✗ Adapters perturb embeddings massively (42-80% of norm)
4. ✗ Hyperbolic adapter makes smaller perturbation than linear, but still huge

**Interpretation**: The embedding space DOES have hierarchical structure, but adapters make such large changes that they disrupt the carefully learned representations.

## Investigation 2: Curvature Learning Dynamics

**Question**: Why doesn't the curvature parameter learn effectively?

**Method**: Analyze gradients, sensitivity, and optimization behavior of log_curvature parameter.

**Results**:

`
Curvature parameter:
  Initial value: 1.1000
  After 8 epochs: 1.1273
  Change: +0.0273 (only 2.5%)
  
Gradient analysis:
  log_curvature grad: -0.5845 (LARGE gradient!)
  
Sensitivity analysis (manual curvature sweep):
  log_curv=-1.0 -> curv=0.47 -> hyp_loss=1.89
  log_curv=+0.0 -> curv=1.10 -> hyp_loss=0.98
  log_curv=+1.0 -> curv=2.82 -> hyp_loss=0.67
`

**Key Findings**:
1. ✓ Curvature HAS large gradient (-0.58)
2. ✗ Gradient points toward INCREASING curvature (flatter space)
3. ✗ Optimizer learns to make space MORE Euclidean, not more hyperbolic
4. ✗ Hyperbolic constraint fights against prediction objective

**Root Cause**: The hyperbolic regularization is a constraint that the optimizer tries to relax by increasing curvature (making space flatter). This defeats the purpose of hyperbolic geometry.

**Additional Issues**:
- Decode layer has vanishing gradients (0.01) vs encode (10.9)
- Hyperbolic weight (0.1) is too small relative to prediction loss
- Curvature only affects regularization, not main forward transformation

## Investigation 3: Adapter Variant Ablation

**Question**: Can we fix the issues by modifying the adapter architecture?

**Method**: Test 5 adapter variants targeting identified problems.

**Variants Tested**:

| Variant | Description | Modifications |
|---------|-------------|---------------|
| A | Fixed curvature | Freeze curvature, increase hyp weight to 1.0 |
| B | Light HyC | Reduce capacity (512→32→512), scale output by 0.1 |
| C | Scaled skip | Learnable skip connection scaling |
| D | Strong regularization | (Not tested separately, included in A) |
| E | Pure hyperbolic | Remove MLP, only geometric transformation |

**Results** (ETTh1, ctx=96, hz=96, 15 epochs):

| Variant | Test MSE | vs Baseline | Trainable | Winner? |
|---------|----------|-------------|-----------|---------|
| baseline_none | 0.4316 | - | 589,920 | ✓ BEST |
| light_hyc (B) | 0.4294 | **-0.51%** | 625,410 | ✓ TIED |
| fixed_curv_w1 (A) | 0.4349 | +0.76% | 754,913 | ✗ |
| pure_hyp (E) | 0.4349 | +0.75% | 656,098 | ✗ |
| original_hyc | 0.4354 | +0.88% | 754,914 | ✗ |
| scaled_skip_hyc (C) | 0.4368 | +1.19% | 754,915 | ✗ |

**Key Findings**:
1. ✗ Only 1 of 5 variants beats baseline (light_hyc)
2. ✗ All other HyC variants perform WORSE than no adapter
3. ✓ Light variant works by reducing perturbation magnitude
4. ✗ Fixed curvature doesn't help (problem is optimization, not learning rate)
5. ✗ Learnable skip scaling hurts (over-constrains)
6. ✗ Pure hyperbolic without MLP doesn't help

**Interpretation**: The only successful variant (light_hyc) works because it:
- Reduces adapter capacity (512→32 instead of 512→128)
- Scales down output by 0.1 (smaller perturbation)
- This minimizes disruption to backbone embeddings

## Root Cause Synthesis

**Three converging factors explain why OSC-HyC improvements are small:**

### 1. Excessive Embedding Perturbation (PRIMARY)
- Adapters change embeddings by 42-80% of the norm
- This disrupts carefully learned backbone representations
- Only variants that minimize perturbation can help

### 2. Curvature Optimization Conflict (SECONDARY)
- Optimizer learns to increase curvature (flatter space)
- Hyperbolic constraint fights prediction objective
- Curvature becomes a nuisance parameter

### 3. Gradient Imbalance (TERTIARY)
- Decode layer has 1000x smaller gradients than encode
- Asymmetric learning destabilizes adapter
- Hyperbolic regularization weight too small

## Conclusions

### What Works
- ✓ OSC architecture avoids RevIN conflict (vs input-side)
- ✓ Embedding space has tree-like structure (low Gromov δ)
- ✓ Light adapter with minimal perturbation can help slightly

### What Doesn't Work
- ✗ Standard HyC adapter perturbs embeddings too much
- ✗ Curvature learning is counterproductive
- ✗ Stronger hyperbolic regularization doesn't help
- ✗ Most architectural variants perform worse than baseline

### Why Improvements Are Small (< 2%)
1. **Backbone is already optimal**: Moment-small's T5 encoder produces good embeddings; adapters can only make minor refinements
2. **Any significant perturbation hurts**: Even small changes to embeddings degrade performance
3. **Hyperbolic geometry doesn't add value**: The tree-like structure exists but adapters don't exploit it effectively
4. **Optimization is unstable**: Curvature learning and gradient imbalance prevent convergence

## Recommendations

### Option 1: Accept Marginal Gains with Light Adapter
- Use light_hyc variant (reduced capacity + scaled output)
- Document as "minimal perturbation adapter helps slightly"
- Move to other research questions

### Option 2: Abandon Adapter Hypothesis
- Conclude that frozen Moment-small is already optimal for these datasets
- Adapters cannot improve on well-trained features
- Focus on other aspects: multi-task learning, attention mechanisms, etc.

### Option 3: Different Adapter Paradigm
- Try **attention-based adapters** that model cross-variable dependencies
- Try **residual adapters** with even smaller initial contribution
- Try **adapter ensembles** that combine multiple weak adapters

## Files Created

### Analysis Scripts
- nalyze_embedding_geometry.py - Gromov δ computation
- nalyze_geometry_trained.py - Compare trained vs untrained embeddings
- diagnose_curvature.py - Gradient and sensitivity analysis
- un_adapter_variants.py - 5-variant ablation study

### Results
- esults/embedding_geometry_analysis.json - Untrained geometry
- esults/embedding_geometry_trained.json - Trained geometry + perturbation
- esults/adapter_variants.json - Variant comparison

## Metrics

- Total experiments: 6 adapter variants
- Analysis types: Gromov δ, gradient analysis, sensitivity analysis
- Dataset: ETTh1 (D=7)
- Context: 96, Horizon: 96
- Training: 8-15 epochs per variant

## Next Steps

Awaiting user decision on research direction. Evidence suggests:
- OSC-HyC provides marginal improvements at best
- Root causes are fundamental (perturbation, optimization conflict)
- Further HyC variants unlikely to yield significant gains

**Recommendation**: Consider Option 2 (abandon adapter hypothesis) or Option 3 (different paradigm).
