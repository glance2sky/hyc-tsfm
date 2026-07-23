# HyC-TSFM

这是一个以本地 `skills/` 为入口的论文研究 harness。不要先批量阅读 `docs/`；进入仓库后，第一步只读取 `skills/start-here/SKILL.md`，再按触发条件渐进式获取上下文。

## 论文主线

- 题目方向：`Curvature-Aware Hyperbolic Adapters for Covariate-Aware Time-Series Foundation Models`
- frozen backbone：Moment-small（与 AdaPTS 论文对齐）
- HyC 方法：在同样的 frozen Moment-small 上加 Lorentz HyC-Adapter，与 AdaPTS 的 6 种 baseline 方法做对比
- 默认方法：`Lorentz HyC-Adapter`
- 默认注入方式：`input-side conditioning`
- 默认目标：证明 HyC 在结构型多变量时间序列上优于 frozen TSFM 与参数量匹配的 Euclidean Adapter

不要把项目改成 unrelated forecasting model、纯 benchmark 工程、纯大模型微调或无几何分析的刷分项目。

## 绝对约束

- 每一条新的研究线程都应该先从干净工作区创建 git 分支，再开始改代码、调参数或改模型结构。
- 如果一个研究分支没有带来更好的证据，就应该标记为 discard 并回到它的 base branch，而不是把失败版本继续堆在主线上。
- 不要把"多跑几个超参"当成默认改进策略；当性能停滞或行为异常时，优先收集观测指标、查找文献依据，再做结构级探索。
- 正式实验结果必须通过 `scripts/run_experiment.py` 产生，再由 `scripts/collect_results.py` 追加到结果汇总。
- 不允许修改测试集标签、验证集、数据切分或评估指标来制造提升。
- 不允许把 test set 用于 early stopping 或超参搜索。
- 不允许删除失败实验记录，也不允许只挑最好 seed 报告。
- 不允许在没有记录理由的情况下改变 split、horizon、normalization 或 context length。
- `references/papers/` 与 `references/external-code/` 是只读参考区；可以下载和阅读，但不要在其中继续开发。
- 如果借鉴外部论文源码中的模块，应该重写或复制到项目自有区域，如 `src/`、`scripts/` 或新的项目实现目录中。

## 实验基准约束

以下参数为对齐 AdaPTS（ICML 2025, arxiv:2502.10235）论文实验而固定，所有正式实验必须遵守：

- **Context Length**：固定为 `96` 和 `512` 两个值，每个实验组分别在这两个 context length 上运行。
- **Horizon**：固定为 `{96, 192, 336, 720}` 四个值。
- **优先数据集**：`ETTh1`（7 变量）、`Illness`（7 变量）、`Weather`（21 变量）、`ExchangeRate`（8 变量）。
- **Baseline 对齐**：必须复现 AdaPTS 论文中的所有对比方法——`Moment-small`（no adapter）、`PCA` adapter、`LinearAE`、`DropoutLinearAE`、`LinearVAE`、`VAE`，并验证本地结果与论文 Table 1 一致（MSE 差异在合理范围内）。
- **Baseline 验证通过**是后续 HyC 方法实验的前提条件。在 baseline 未与 AdaPTS 对齐之前，不应将 HyC 结果作为正式结论。
- **HyC 方法实验**：在 baseline 验证通过后，使用同样的 frozen Moment-small backbone，添加 Lorentz HyC-Adapter，与 AdaPTS 的 6 种 baseline 方法在相同配置下对比。
- 训练配置对齐 AdaPTS Appendix C.2：Adam optimizer, batch_size=32, lr=0.001；Phase 1 (Linear Probing) 使用 one-cycle scheduler；Phase 2 (Adapter) 使用 reduce-on-plateau scheduler；VAE 超参为 2 层 hidden=128, β=0.5, σ=1.0, dropout=0.1；使用 3 个 seed 报告 mean ± std。
- Preprocessing 对齐：StandardScaler + MinMaxScaler + RevIN + PCA（可选）。
- 数据切分对齐 AdaPTS Appendix C.1：ETTh1 (8033, 2785, 2785)；Weather (36280, 5175, 10444)；ExchangeRate (4704, 665, 1422)；Illness (69, 2, 98)。

## 目录约定

- `skills/`：项目的核心工作流与按需披露入口。
- `research/branches/`：研究分支日志，一条 branch 对应一个连续研究线程。
- `research/activity/`：研究过程活动日志，记录改动、观测、文献与实验结果。
- `references/`：论文 PDF、外部源码镜像与参考笔记。
- `configs/`：debug、baseline、control 与 branch 配置。
- `runs/`：单次运行产物。
- `results/`：汇总表与结果索引。

## 人类入口

- 如果你是 agent：从 `skills/start-here/SKILL.md` 开始。
- 如果你是人类：先看 `README.md` 了解仓库布局，再按需查看 `skills/`。
