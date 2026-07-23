# Branch: electricity-hyc

- status: `active — pivoting to AdaPTS-aligned baseline verification`
- created: 2026-07-22
- updated: 2026-07-23
- base: master
- question: Does the Lorentz HyC-Adapter improve multivariate forecasting over frozen TSFM and matched Euclidean Adapter?
- kill signal: HyC does not improve val_mse over Euclidean control by >1% after 3 structure variants

## Prior Evidence (Electricity only, Chronos-2 backbone)

| Run ID | Method | val_mse | val_mae | test_mse | test_mae | best_val | Params(M) |
|--------|--------|---------|---------|----------|----------|----------|-----------|
| 2026-07-22_220843 | Frozen baseline | 0.897 | 0.744 | 1.142 | 0.885 | 0.897 | 0.086 |
| 2026-07-22_221736 | Euclidean ctrl | 0.817 | 0.713 | 1.046 | 0.837 | 0.781 | 0.383 |
| 2026-07-22_224353 | HyC Lorentz | 0.808 | 0.710 | 1.046 | 0.838 | 0.783 | 0.383 |

### Prior Observations

1. Both adapters significantly improve over the frozen baseline (-8.9% val_mse).
2. HyC shows marginal improvement over Euclidean control on val_mse (-1.1%).
3. HyC and Euclidean produce nearly identical test_mse and test_mae.
4. The hyperbolic curvature parameter did not show strong discriminative power in this setting.

### Issues Identified

- `train.py` had a hidden horizon cap `hz = min(horizon, 168)` and context cap `ctx = min(context_length, 512)` — **fixed on 2026-07-23**.
- Only 20 of 321 Electricity variables were used due to `num_vars` config limit.
- Results not comparable to standard benchmarks (Autoformer, AdaPTS) due to custom tokenizer and backbone mismatch.

## Revised Experimental Plan (AdaPTS-Aligned Baseline Verification)

### Phase 1: Baseline Verification (当前优先)

**目标**：复现 AdaPTS (ICML 2025) Table 1 的全部 baseline 结果，验证实验 harness 正确性。

| 维度 | 值 |
|------|-----|
| Backbone | Moment-small (冻结) |
| 数据集 | ETTh1 (7 vars), Illness (7 vars), Weather (21 vars), ExchangeRate (8 vars) |
| Context Length | 96, 512 |
| Horizon | 96, 192, 336, 720 |
| Methods | No adapter, PCA, LinearAE, DropoutLinearAE, LinearVAE, VAE |
| Seeds | 3 (report mean ± std) |
| Training | Adam, lr=0.001, batch=32, Phase1=one-cycle, Phase2=reduce-on-plateau |
| Preprocessing | StandardScaler + MinMaxScaler + RevIN + PCA(optional) |
| Splits | ETTh1(8033/2785/2785), Weather(36280/5175/10444), Exchange(4704/665/1422), Illness(69/2/98) |

**验证标准**：本地 MSE 与 AdaPTS Table 1 差异 < 10%（考虑 seed/硬件差异）。

### Phase 2: HyC Method Evaluation (待 Phase 1 通过)

**前提**：Phase 1 baseline 验证通过。

- 在 Phase 1 的 4 个数据集上运行 HyC Lorentz Adapter
- 对比 Moment-small baseline vs Euclidean control vs HyC Lorentz
- 使用相同的 context/horizon/seed 配置

## Next Steps

- [ ] 下载/准备 ETTh1, Illness, Weather, ExchangeRate 数据集
- [ ] 实现 AdaPTS 的 6 种 adapter 方法 (PCA, LinearAE, DropoutLinearAE, LinearVAE, VAE)
- [ ] 运行 Phase 1 baseline 实验
- [ ] 与 AdaPTS Table 1 对比验证
- [ ] (Phase 2) 运行 HyC 方法实验
