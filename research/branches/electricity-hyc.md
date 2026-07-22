# Branch: electricity-hyc

- status: `active`
- created: 2026-07-22
- base: master
- question: Does the Lorentz HyC-Adapter improve Electricity forecasting over frozen Chronos-2 and matched Euclidean Adapter?
- kill signal: HyC does not improve val_mse over Euclidean control by >1% after 3 structure variants

## Evidence

| Run ID | Method | val_mse | val_mae | test_mse | test_mae | best_val | Params(M) |
|--------|--------|---------|---------|----------|----------|----------|-----------|
| 2026-07-22_220843 | Frozen baseline | 0.897 | 0.744 | 1.142 | 0.885 | 0.897 | 0.086 |
| 2026-07-22_221736 | Euclidean ctrl | 0.817 | 0.713 | 1.046 | 0.837 | 0.781 | 0.383 |
| 2026-07-22_224353 | HyC Lorentz | 0.808 | 0.710 | 1.046 | 0.838 | 0.783 | 0.383 |

## Observations

1. Both adapters significantly improve over the frozen baseline (-8.9% val_mse).
2. HyC shows marginal improvement over Euclidean control on val_mse (-1.1%).
3. HyC and Euclidean produce nearly identical test_mse and test_mae.
4. The hyperbolic curvature parameter did not show strong discriminative power in this setting.

## Current Belief

HyC does not yet demonstrate a clear advantage over the Euclidean control on this experiment setup. The adapter architecture itself provides value (graph-based message passing), but the hyperbolic geometry contribution is marginal.

## Next Steps

- Investigate whether the curvature learning is stable and converging
- Test with more multivariate variables (all 370 or top-50)
- Test with longer training (more epochs, different lr)
- Examine whether hyperbolic geometry helps more with cross-variable correlation structure
- Consider if the input-side conditioning is the right injection mode for this backbone
