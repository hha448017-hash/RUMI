# RUMI 研究计划与执行状态

**版本：** 2026-09-16  
**项目：** Robust Utility Modeling for Memory（RUMI）  
**主服务器：** `/root/autodl-tmp/RUMI`  
**主模型：** `/root/autodl-tmp/Qwen3-14B`

## 0. 先把定位说清楚

RUMI 是一个**记忆效用建模方法**，不是一个新的 benchmark。正式研究必须建立在已有的 memory benchmark 上；合成数据只能用于验证“在已知真值和可控噪声下，方法是否真的恢复了效用”，不能替代真实 benchmark。

此前先实现了一个可运行原型，再补充完整研究规划，这是流程上的错误。本项目当前已有代码和 LongMemEval-S 结果应被称为“第一阶段原型/诊断结果”，不能包装成已经证明 RUMI 优于现有方法。下面这份计划把研究问题、外部依据、实验层次、评价指标、完成状态和下一步全部固定下来。

## 1. 研究问题与可证伪假设

### 核心研究问题

1. 在长期记忆被反复检索、但任务反馈稀疏时，显式的记忆效用估计能否改善下游检索和问答？
2. 在记忆之间存在可利用的组结构时，层次共享（partial pooling）是否比每条记忆独立估计更适合稀疏反馈？
3. 当反馈有误、归因粗糙或多个记忆同时被选中时，噪声建模能否减少错误效用积累和负反馈循环？
4. 在不使用 benchmark 答案标签更新效用的前提下，机制实验中的收益能否迁移到真实长期记忆 benchmark？

### 待检验假设（不是预先结论）

- **H1：** 相同反馈预算下，效用感知重排提高有效证据的召回率和下游任务成功率。
- **H2：** 正确组结构、稀疏观测和组内相关效用同时存在时，层次模型的效用恢复误差低于独立模型。
- **H3：** 组结构不存在或分组被打乱时，层次共享不应稳定地优于独立模型；这是防止“无条件层次化”被误判为贡献的负对照。
- **H4：** 噪声感知模型在反馈翻转、错误归因和非平稳反馈下具有更低的 regret/错误重排率。
- **H5：** 真实 benchmark 上的改进来自在线效用估计，而不是答案标签泄漏、未来信息或额外的检索预算。

## 2. 外部依据与 benchmark 选择

### 主要 benchmark：LongMemEval-S cleaned

[LongMemEval 论文](https://arxiv.org/abs/2410.10813) 和[官方仓库](https://github.com/xiaowu0162/LongMemEval)提供了长期、多会话记忆评估协议。公开版本包含 500 个问题，覆盖信息抽取、多会话推理、时间推理、知识更新和拒答等能力；每个问题配有历史会话和用于评估证据的答案会话 ID。它适合作为 RUMI 的主外部 benchmark，因为它同时测“找对历史证据”和“基于证据回答”，而不只是静态相似度。

协议约束：历史会话按数据提供的在线交互顺序逐步写入记忆，问题出现后才能回答；`answer_session_ids` 只用于评估证据召回，**不能**用于效用更新或检索决策。`question_date` 也不是简单的历史截断点，适配器必须遵循官方数据语义。

### 迁移/泛化 benchmark

- [LoCoMo 官方仓库](https://github.com/snap-research/locomo)及其[ACL 论文](https://aclanthology.org/2024.acl-long.747.pdf)：超长对话中的多跳、时间和知识更新问题，用于检验跨数据分布泛化。
- [MemoryAgentBench](https://arxiv.org/abs/2507.05257)：强调增量多轮记忆、测试时学习、长期理解和选择性遗忘，用于检验 RUMI 的在线更新/遗忘边界。
- LongMemEval-V2 可作为后续扩展；在主实验和机制实验稳定后再决定是否加入，不在当前阶段反复扩大范围。

因此，研究结构不是“从零设计一个 benchmark”，而是：**已有 benchmark 负责外部有效性，受控合成环境负责机制真值，受控 agent 环境负责中间层因果检验。**

## 3. RUMI 的系统边界

```text
历史会话逐步写入
        ↓
记忆库（session/message granularity）
        ↓
相似度召回 candidate
        ↓
效用后验估计（独立 / 层次 / 噪声感知）
        ↓
相似度 + λ·效用的 Top-K 重排
        ↓
阅读器（先用本地 Qwen3-14B）
        ↓
任务反馈（可能稀疏、错误、粗粒度）
        ↺ 更新效用，不读取未来答案标签
```

当前实现的层次模型是概率尺度上的 Beta–Bernoulli partial pooling，是启动说明中 Gaussian 层次草图的可计算替代实现；它不是原 Gaussian 公式的逐字复现。默认 `kappa=12`、`utility_weight=0.25` 都是待消融的超参数，不能直接当成结论。

## 4. 方法与对照矩阵

| 编号 | 方法 | 是否学习效用 | 作用 |
|---|---|---:|---|
| M0 | Similarity Only | 否 | 外部检索基线，不使用反馈 |
| M1 | Independent Utility | 是 | 每条记忆独立 Beta–Bernoulli 后验 |
| M2 | Hierarchical Utility | 是 | 组均值 + 个体后验的 partial pooling |
| M3 | Noise-aware Hierarchical | 是 | 显式区分潜在成功、反馈噪声与粗粒度归因；待实现 |

必做负对照：无组结构、正确组标签、打乱组标签、反馈顺序随机化、无反馈、不同检索深度。合成/受控环境可以使用真值组标签来验证机制；真实 benchmark 不允许使用答案证据标签指导更新。

## 5. 分阶段实验规划

### Phase 0：规格、数据和可复现性（大部分已完成）

目标是冻结研究协议，而不是追求一个好看的单次数字。

- 固定 LongMemEval-S cleaned 的数据路径、500 问题顺序、session granularity、seed 和配置快照。
- 完成数据适配：去空 turn、去重完全重复 session、按时间排序，并输出 manifest/诊断。
- 完成 MemoryBank、独立/层次效用状态、在线 runner、本地 Qwen3-14B Transformers 后端。
- 测试集当前为 36 个单元测试（1 个可选 dense 测试在无 transformers 环境跳过）；每次运行保留 `config.yaml`、`summary.json`、`dataset_manifest.json`、`records.jsonl` 和 `progress.json`。

### Phase 1：合成机制实验（M1/M2 pilot、M3 和 M4 审计已完成）

目的：在已知真实效用 `p_i`、组结构和反馈噪声时，回答 H1–H4 的机制问题。默认配置的 4 条件 × 5 seed × 2 方法（40 个单元）静态 pilot 已完成；`Noise-aware Hierarchical` 已实现为已知噪声率下的在线潜变量计数校正，4 条件 × 20 seed × 3 方法（240 个单元）的扩展矩阵也已完成。随后完成了先验匹配、对称/非对称噪声和在线噪声率估计审计（6 条件 × 20 seed × 4 方法，480 个单元）。

- 因子：记忆数、组数、组内相关性、每条记忆曝光次数、反馈预算、对称翻转噪声、非对称噪声、错误归因比例。
- 每个条件至少 20 个 seed；固定外生随机数并使用配对比较，避免把自适应轨迹中的任务错误地当成独立样本。
- 比较 M0–M3，以及正确组/无组/打乱组负对照。
- 指标：效用 MAE/RMSE、Spearman、稀疏记忆 MAE、Top/Bottom recall、NDCG、校准误差/Brier、在线 task success、累计 regret、错误重排率。
- **门槛：** 如果正确组结构下 M2 不优于 M1，或无组/打乱组下 M2 仍稳定占优，先修正模型、先验匹配或分组假设，不进入大规模 GPU 实验。

静态 pilot 的门槛信号符合预期：`structured_clean` 中 M2 相对 M1 的 MAE 差约为 -0.084；`unstructured_clean` 中差约为 +0.041；`shuffled_groups_clean` 中差约为 +0.005。它支持继续做机制验证，但由于只有 5 个 seed，暂不作论文结论。

20-seed 扩展结果的平均 MAE 为：`structured_clean` M1/M2/M3 = 0.1904/0.1111/0.1111，`unstructured_clean` = 0.2307/0.2696/0.2696，`shuffled_groups_clean` = 0.1900/0.1981/0.1981，`structured_noisy` = 0.2035/0.1342/0.1331。M3 在干净条件下与 M2 一致，在已知 15% 对称噪声下相对 M2 仅小幅下降约 0.0012；这说明当前 M3 已能工作，但还没有显示出足够大的噪声鲁棒性收益。

M4 审计的平均 MAE（M1/M2/M3/M4）为：`structured_noisy_symmetric` = 0.2052/0.1342/0.1331/0.1342，`structured_noisy_fn_heavy` = 0.2108/0.1657/0.1352/0.1533，`structured_noisy_fp_heavy` = 0.2083/0.1614/0.1377/0.1483。M3 在两种非对称噪声下相对 M2 的改善分别约为 0.0305 和 0.0238；M4 介于 M2 和已知率 M3 之间。M4 最终估计的 FP/FN 率（真实值 → 估计均值）为：对称噪声 0.15/0.15 → 0.1125/0.1092，FN-heavy 0.05/0.30 → 0.0708/0.1682，FP-heavy 0.30/0.05 → 0.1808/0.0645。它验证了不可识别性问题：没有校准锚点时，二元反馈不能同时精确识别潜在效用和噪声率。

### Phase 2：受控 Agent 环境（机制到任务的桥接，已完成）

建立一个可复现的长期任务环境：每条记忆对任务成功有已知贡献，任务只返回稀疏/可能错误的结果反馈；控制多记忆同时被选中的归因问题。正式配置为 6 条件 × 20 seed × 5 方法、Top-K=3；每个任务只返回一个整体反馈，比较固定相似度、在线效用重排、已知噪声率重排和估计噪声率重排。

主要指标是任务成功率、累计 regret、记忆饥饿/过度曝光、效用恢复、冷启动与高频记忆的公平性。此阶段仍不把真实 benchmark 的答案标签带入更新。

Phase 2 结果：`structured_clean` 的 task success 为 M0/M1/M2/M3/M4 = 0.6357/0.6339/0.6404/0.6404/0.6435，expected regret = 0.0201/0.0214/0.0160/0.0160/0.0121；`unstructured_clean` 的 expected regret = 0.0310/0.0314/0.0297/0.0297/0.0298；`structured_noisy_fn_heavy` 的 expected regret = 0.0201/0.0202/0.0146/0.0158/0.0153。层次/噪声感知方法通常只带来约 0.004–0.008 的任务成功率差异，说明多记忆粗粒度反馈仍是主要瓶颈。该结果支持继续做 credit-assignment 消融，但不支持宣称 RUMI 已显著提升真实任务能力。

### Phase 3：LongMemEval-S cleaned 外部实验

当前已有的 Hash-TFIDF + Qwen 运行属于 smoke/diagnostic，不是最终论文证据。正式版按以下顺序补齐：

1. 已加入可复现的 BM25；仍需加入至少一种本地 dense encoder。所有方法共享相同 candidate 数、Top-K、历史顺序和 reader。
2. 运行 M0–M3 的 retrieval-only 版本，报告按五类能力/问题类型分层的 R@1/5/10/20、evidence hit rate、session/turn recall、延迟和内存开销。
3. 再运行本地 Qwen3-14B reader；使用官方评估脚本/协议或明确记录的独立 judge，不把 substring match 当作最终 QA 指标。
4. 报告答案准确率、拒答/幻觉、证据召回与 QA 的联合结果，并做 paired bootstrap 置信区间。
5. 做标签泄漏审计：答案会话 ID只出现在评估字段；效用更新只使用运行时可见反馈。

#### Phase 3 当前进度（2026-09-16）

- 已加入在线、确定性的 BM25 session 检索基线（`configs/longmemeval-bm25.yaml`），并让 runner 为每个问题保存完整 candidate/ranking trace；BM25 与 Hash-TFIDF 共用相同 candidate 数、Top-K、历史顺序和效用重排逻辑。
- 已加入流式 `records.jsonl` evaluator：按方法和 question type 汇总 R@1/5/10/20、evidence hit rate、可用时的 answer accuracy、反馈次数，并对旧版只有 selected top-k 的记录标记可评估深度，避免把 R@10/R@20 误报为 0。
- 已在既有 500 问题 retrieval-only 运行上验证 evaluator：`/root/autodl-tmp/RUMI/runs/longmemeval-retrieval-500-v3/evaluation.json`；该旧运行没有完整 ranking trace，因此 R@10/R@20 保留为不可用，而不是补算。
- Hash-TFIDF 与 BM25 的正式 retrieval-only 全量对照已完成：两个运行各为 500/500 问题、1500/1500 条方法记录。Hash-TFIDF 的总体 R@1/5/10/20 为 0.0323/0.0507/0.0657/0.0801，BM25 为 0.2433/0.4702/0.5425/0.6308；配对比较中 BM25−Hash 的 R@5 差为 +0.4194（95% paired bootstrap CI [0.3806, 0.4567]），R@20 差为 +0.5507（CI [0.5142, 0.5887]）。这证明的是 lexical retrieval 差异，不是 RUMI 效用模型或最终 QA 的收益。
- 配对比较产物为 `/root/autodl-tmp/RUMI/runs/phase3-hash-vs-bm25-20260916/comparison.json`。由于 retrieval-only 没有反馈，M0/M1/M2 三种方法的轨迹一致，符合对照设计。
- 已切换到标准 GPU/49GB 显存环境；Qwen3-14B 5 题预检已完成（15/15 条记录，约 91 秒）。正式 Hash-TFIDF + Qwen 与 BM25 + Qwen 全量运行均已完成，各为 500/500 问题、1500/1500 条记录。
- Qwen 运行的评估产物分别为 `/root/autodl-tmp/RUMI/runs/phase3-qwen-hash-full-20260916/evaluation.json` 和 `/root/autodl-tmp/RUMI/runs/phase3-qwen-bm25-full-20260916/evaluation.json`；跨检索器 paired 结果为 `/root/autodl-tmp/RUMI/runs/phase3-qwen-hash-vs-bm25-20260916/comparison.json`。
- 在 substring-match 诊断指标下，BM25 相比 Hash 的 QA accuracy 为：M0 0.202−0.074=+0.128，M1 0.206−0.078=+0.128，M2 0.202−0.066=+0.136；对应 paired 95% CI 分别为 [0.094, 0.164]、[0.094, 0.162]、[0.102, 0.172]。这仍不是官方 judge 结论。
- 同一检索器内的效用方法比较已完成：Hash 下 M1−M0 的 R@5 +0.0127（CI [0.0050, 0.0217]），QA +0.004（CI [-0.006, 0.016]）；M2−M0 的 R@5 -0.0054（CI [-0.0148, 0.0030]），QA -0.008（CI [-0.0201, 0.0040]）。BM25 下 M1−M0 的 R@5 +0.002（CI [0, 0.005]），QA +0.004（CI [-0.004, 0.012]）；M2−M0 的 R@5 +0.001（CI [0, 0.003]），QA 0（CI [0, 0]）。目前不能宣称 RUMI 效用重排在真实 benchmark 上带来稳定提升。
- 已准备本地 BERT-base-uncased mean-pooling dense baseline：模型来自 `/root/autodl-pub/BERT-Pretrain-Model/bert-base-uncased.zip`，解压到 `/root/autodl-tmp/RUMI/models/bert-base-uncased`；CPU smoke 已验证输出为 768 维单位向量。它是通用 BERT dense 对照，不是 instruction-tuned sentence embedding，结果需单独标注。

### Phase 3.5：固定候选池与反馈归因升级（2026-09-17）

Phase 3 的 GPU 结果显示：BM25/Hash 检索器差异远大于旧版效用重排差异，
而旧 runner 把同一个任务成功/失败完整复制给所有 selected memories。因而
先在无卡环境完成结构性修正，再决定是否启动新的 GPU reader 运行：

- BM25 采用单一 append-only index，每个问题只生成一次 candidate pool；
  M0/M1/M2/M3 只在该池内重排，记录 candidate-pool hash 并逐题审计一致性。
- M3 (`RumiUtility`) 将检索分数、已有后验信心和冷启动不确定性转成归因
  权重；权重归一化后调用 `update_weighted`，一组选择总共只增加一个有效
  反馈样本，不再广播完整标签。
- 反馈管道支持 question-step 延迟、独立 FP/FN 错误、队列到期应用和末尾
  flush；效用证据按 forgetting rate 衰减到先验，记忆文本本身不被删除。
- reranking 采用 evidence-confidence gate：冷启动先不覆盖强 lexical match，
  随反馈增加才允许 utility 影响排序，并提供冷启动 bonus 防止永久饥饿。
- `LongMemEvalDataset.load` 改为流式解析顶层 JSON 数组，适配无卡 2 GiB
  容器；所有新路径都有 progress.json 和可复制监控命令。

CPU 门槛产物：36 个测试通过（1 个可选 dense 测试跳过）；5 题固定 BM25
烟雾运行 `/root/autodl-tmp/RUMI/runs/phase4-fixed-bm25-m0m3-smoke-20260917`
逐题确认四种方法的 candidate IDs/hash 相同；合成反馈门槛运行
`/root/autodl-tmp/RUMI/runs/phase4-rumi-cpu-gate-final-v6-20260917`（3 条延迟/噪声
条件 × 16 seed × M0--M3）。结果显示 outcome-conditioned M3 在 clean 条件的
效用 MAE 优于旧 M2，但任务成功在 noisy/delayed 条件下没有稳定超过 M2；这
是机制可运行和部分改善的证据，不能替代真实 benchmark，也不足以宣称普遍
收益。因此在查看 reader 结果前不启动 GPU 全量。

随后在真实 LongMemEval cleaned 数据上完成了无卡 100 题固定 BM25
retrieval-only 对照：`/root/autodl-tmp/RUMI/runs/phase4-fixed-bm25-m0m3-100-v2-20260917`
包含 400 条 M0--M3 记录、100/100 个问题 candidate-pool hash 一致，且
`fixed_candidate_pool=1`。由于没有 reader feedback，四种方法证据召回相同是
预期的；这一步只验证候选池隔离和内存受限运行的正确性。

### Phase 4：跨 benchmark 泛化

在 Phase 1–3 的模型和超参数冻结后，运行 LoCoMo；若资源和协议稳定，再加入 MemoryAgentBench/LongMemEval-V2。此阶段只报告迁移，不用目标测试集调参。

### Phase 5：消融、误差分析和论文材料

消融 `lambda`、`kappa`、组数/错配率、记忆粒度、candidate_count、Top-K、反馈预算、噪声率、在线/离线更新、reader 温度和上下文长度。按问题类型列出失败案例，区分检索失败、证据组合失败、阅读器失败和反馈归因失败。最终导出配置、数据 manifest、源码 commit、逐题记录和统计脚本。

## 6. 统计与报告规范

- 主比较单位是 seed/完整轨迹；使用配对 bootstrap 或按 seed 的置信区间，不能把每一步自适应任务当成独立重复。
- 同时报告均值、区间、效应量和失败率；不只报告最优一次运行。
- 多个消融/问题类型比较时控制多重比较（例如 Holm 校正），并保留原始逐题记录。
- 把“证据召回提高”与“最终答案提高”分开解释；前者不自动推出后者。
- 当前 Hash-TFIDF、substring answer match、任务级反馈扩散到所有 selected memories 都是明确的基线/压力测试假设，不能冒充真实语义理解或精确 credit assignment。

## 7. 当前已经做了什么

### 已完成

- 服务器、项目环境、LongMemEval-S cleaned（500 条）和本地 Qwen3-14B 已准备好。
- LongMemEval 数据适配器和诊断 manifest 已实现。
- M0/M1/M2/M3/M4、在线更新、合成实验框架和本地 Qwen3-14B Transformers runner 已实现。
- retrieval-only 500 条和 Qwen 500 条诊断运行已完成；输出位于：
  - `/root/autodl-tmp/RUMI/runs/longmemeval-retrieval-500-v3`
  - `/root/autodl-tmp/RUMI/runs/longmemeval-qwen-full-500`
- GPU 实验进度机制已写入 runner（远程 commit `6c28347`）：逐条追加 `records.jsonl`，原子更新 `progress.json`，启动时打印可复制的监控指令。
- Phase 1 静态 pilot 已完成：`/root/autodl-tmp/RUMI/runs/phase1-static-20260916`，40/40 单元，约 18 秒，CPU-only。
- M3 及 20-seed 配置已实现（远程 commit `fd911cc`）；扩展运行目录为 `/root/autodl-tmp/RUMI/runs/phase1-static-m3-20260916`，240/240 单元已完成，约 136 秒，CPU-only。
- M4 `EstimatedNoiseHierarchicalUtility`、先验匹配和非对称噪声配置已实现（远程 commit `dfd282b`）；审计运行目录为 `/root/autodl-tmp/RUMI/runs/phase1-noise-audit-20260916`，480/480 单元已完成，约 310 秒，CPU-only。
- 已知率 M3 与未知率 M4 的限制和估计偏差均已写入 summary/计划。
- 当前测试集为 36 个单元测试（1 个可选 dense 测试跳过）；BM25、流式数据读取、反馈归因、遗忘/冷启动、跨运行及运行内 paired comparison 均已通过测试。
- Phase 3 retrieval-only 与 Qwen reader 的 Hash-TFIDF/BM25 全量对照和 paired bootstrap 比较均已完成。
- dense runner/config 已实现并通过代码级测试；由于当前已切换无卡模式，尚未启动全量 dense retrieval/Qwen 运行。
- Phase 2 受控多记忆运行已完成：`/root/autodl-tmp/RUMI/runs/phase2-controlled-20260916`，600/600 单元，约 754 秒，CPU-only。

### 当前诊断结果的正确解读

Hash-TFIDF + Qwen 的 M0/M1/M2 QA accuracy 为 0.074/0.078/0.066，BM25 + Qwen 为 0.202/0.206/0.202；BM25 的提升与检索器本身高度相关。当前结果只能作为 substring-match 诊断，不能替代官方 judge，也不能证明 RUMI 优于 M0。LongMemEval 正式实验仍缺本地 dense 对照、M3 reader 轨迹和官方 QA 评估协议。

## 8. 明确的下一步执行顺序

1. 固化本文件和当前代码/配置，先跑全量测试（当前 29/29 通过）。
2. 已完成当前 M3/M4 审计；M4 的未知噪声率版本必须保留“有信息先验/不可识别”的限制。
3. Phase 2 已完成；结果表明需要单独研究多记忆 credit assignment，不能把效用恢复指标直接等同于任务收益。
4. 已完成 Hash-TFIDF/BM25 retrieval-only 与 Qwen reader 对照，并保存 evaluator/paired comparison 产物。
5. 下一步是切换标准 GPU 后运行 BERT dense retrieval-only，再运行 BERT+dense+Qwen 对照；当前无卡模式只够做统计、代码测试和报告整理，不适合全量加载 Qwen 或 dense encoder。

除非用户改变研究问题，这个顺序不再以“先把更多 GPU 跑完”为目标；每一阶段都有可检查的产物和进入下一阶段的条件。

## 9. GPU 实验监控约定（以后固定执行）

每次 GPU runner 启动时都会先打印：

```text
PROGRESS_FILE: /root/autodl-tmp/RUMI/runs/<run-name>/progress.json
MONITOR_COMMAND: watch -n 10 'cat /root/autodl-tmp/RUMI/runs/<run-name>/progress.json'
```

用户可在自己的 SSH 终端运行：

```bash
cd /root/autodl-tmp/RUMI
watch -n 10 'python3 -m json.tool runs/<run-name>/progress.json'
```

若系统没有 `watch`，使用：

```bash
cd /root/autodl-tmp/RUMI
while true; do clear; date; cat runs/<run-name>/progress.json; echo; nvidia-smi; sleep 10; done
```

`progress.json` 会显示 `status`、`completed_questions/total_questions`、`completed_records/total_records`、当前问题/方法和耗时；`records.jsonl` 每完成一个方法就追加一行并 flush，所以也可以用：

```bash
wc -l runs/<run-name>/records.jsonl
pgrep -af 'run_longmemeval|python.*RUMI'
```

以后我只在启动前确认命令、阶段性需要时诊断、以及结束后汇总；不会持续轮询消耗 token。若进程异常退出，先看 `progress.json` 的最后状态，再用 `pgrep`/终端最后输出判断故障，不会静默重跑或覆盖原 run 目录。

## 10. 参考资料

1. LongMemEval: [论文](https://arxiv.org/abs/2410.10813)；[官方代码与数据格式](https://github.com/xiaowu0162/LongMemEval)。
2. LoCoMo: [ACL 论文](https://aclanthology.org/2024.acl-long.747.pdf)；[官方仓库](https://github.com/snap-research/locomo)。
3. MemoryAgentBench: [论文](https://arxiv.org/abs/2507.05257)。
4. 用户提供的《RUMI 项目启动说明.md》：作为 RUMI 的问题定义、方法草图和阶段性约束；不把其中的草图当作已验证结论。

### Phase 4.1: CPU mechanism optimization completed

The previous gate showed that M3 attribution was too sharp under delayed/noisy
set feedback and that negative OR-outcomes were underweighted. The optimized
candidate adds a uniform responsibility floor, separate effective masses for
positive and negative feedback, a lower M3 ranking weight, and keeps the known
asymmetric-noise correction.

Full CPU gate: /root/autodl-tmp/RUMI/runs/phase4-rumi-cpu-gate-final-v7-20260917
(3 conditions x 16 seeds x M0--M3 = 192 units). Relative to M2, paired results
were: clean expected success +0.00082 and estimate MAE -0.05924; asymmetric
delayed expected success +0.00065 and estimate MAE +0.00097; noisy long-delay
expected success -0.00018 and estimate MAE -0.01162. All success intervals
included zero; MAE improved strongly in clean and long-delay conditions and was
non-inferior in the middle condition. The latest suite is 38 passed, 1 skipped.

This remains a synthetic mechanism gate, not a LongMemEval QA claim. It now
passes the CPU entry criterion for frozen GPU validation: first fixed-pool
BM25 plus Qwen reader, then dense retrieval, then cross-retriever stability.
No GPU parameter search is planned.

The exact committed tree was rerun at
/root/autodl-tmp/RUMI/runs/phase4-rumi-cpu-gate-final-v7-rerun-20260917; all paired
values matched the recorded v7 gate, so this is the reproducibility artifact for
the frozen CPU implementation.
