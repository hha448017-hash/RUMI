# Phase 3 LongMemEval-S 结果报告

**数据与协议：** LongMemEval-S cleaned，500 个问题；session granularity；所有方法共享历史顺序、candidate 数 20、Top-K 5、seed 42。`answer_session_ids` 只用于评估，不进入效用更新。

## 已完成运行

| 运行 | 模式 | 记录 | 结果文件 |
|---|---|---:|---|
| `phase3-hash-retrieval-20260916` | Hash-TFIDF，retrieval-only | 1500/1500 | `evaluation.json` |
| `phase3-bm25-retrieval-20260916` | BM25，retrieval-only | 1500/1500 | `evaluation.json` |
| `phase3-qwen-hash-full-20260916` | Hash-TFIDF + Qwen3-14B | 1500/1500 | `evaluation.json` |
| `phase3-qwen-bm25-full-20260916` | BM25 + Qwen3-14B | 1500/1500 | `evaluation.json` |

## 总体结果

retrieval-only 三个方法在无反馈条件下轨迹一致，因此下表的 R@k 对每个方法相同。

| 检索器 | R@1 | R@5 | R@10 | R@20 | hit@5 |
|---|---:|---:|---:|---:|---:|
| Hash-TFIDF | 0.0323 | 0.0507 | 0.0657 | 0.0801 | 0.064 |
| BM25 | 0.2433 | 0.4702 | 0.5425 | 0.6308 | 0.596 |

Qwen reader 的 substring-match 诊断结果：

| 检索器 | M0 QA | M1 QA | M2 QA |
|---|---:|---:|---:|
| Hash-TFIDF | 0.074 | 0.078 | 0.066 |
| BM25 | 0.202 | 0.206 | 0.202 |

paired comparison（BM25 − Hash）在 Qwen 条件下的 QA 差异为 M0 +0.128（95% CI [0.094, 0.164]）、M1 +0.128（[0.094, 0.162]）、M2 +0.136（[0.102, 0.172]）。同一检索器内，BM25 下 M1−M0 的 QA 差为 +0.004（[-0.004, 0.012]），M2−M0 为 0（[0, 0]）；因此目前不能声称效用重排已带来稳定的真实 benchmark QA 提升。

## 解释与限制

1. 目前最强信号来自 BM25 相对 Hash-TFIDF 的检索质量，而不是 RUMI 的效用模型。
2. QA 数字是 runner 的 substring match，只能作为诊断；正式论文结果仍需要 LongMemEval 官方/独立 judge 协议。
3. 当前 Qwen reader 使用任务级 answer-match 反馈并扩散给 selected memories，是明确的 credit-assignment 压力测试，不是精确归因。
4. 下一步使用本地 BERT-base-uncased mean-pooling dense baseline（`configs/longmemeval-bert.yaml` 和 `configs/longmemeval-bert-qwen-hf.yaml`）。该模型已准备好，但全量 dense 运行需要标准 GPU；无卡 2GB 模式仅适合评估、统计和单元测试。
