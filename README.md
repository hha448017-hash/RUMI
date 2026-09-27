# RUMI：检索效用建模与迭代记忆重排

RUMI（**Retrieval Utility Modeling and Iterative Memory Reranking**）是本项目的主方法名称。它面向长期交互式记忆检索中的稀疏、延迟和噪声反馈，在固定候选池内估计记忆效用，并据此进行可审计的重排。

## 当前主线

- `src/rumi/`：核心记忆、效用、反馈、重排和 LongMemEval 运行逻辑。
- `scripts/run_longmemeval.py`：标准逐题历史的统一运行入口；默认不允许跨问题合并记忆。
- `configs/longmemeval-cpu-per-question-audit.yaml`：无模型的固定 BM25 候选池审计配置。
- `configs/gpu_acceptance.json`：GPU 实验闸门。当前为 `blocked`，不得手动改成通过。
- `CPU_AUDIT_20260922.md`：最新代码审计、协议边界和验收记录。

## 方法定义

RUMI 由六个可独立审计的部分组成：层次效用建模、检索时责任分配、噪声感知反馈、延迟反馈队列、遗忘更新和冷启动/可靠性加权。M0、M1、M2、M3 是对照配置，其中 M3 是 RUMI 的完整配置；它们必须在相同候选池、相同历史范围和相同阅读器设置下比较。

## 运行前的证据边界

当前代码已修正历史作用域、提示词编号、输入长度保护、反馈队列和重排顺序记录等工程风险。CPU 逐题 BM25 审计能够验证候选池公平性和数据管线，但不产生 LLM 答案，也不能证明答案准确率提升。早期 BM25-Qwen 探索结果属于协议审计前的探索记录，不能作为标准 LongMemEval 的最终结论。

只有在 `configs/gpu_acceptance.json` 由独立的、冻结配置和真实数据协议审计更新为通过后，才允许启动付费 GPU 端到端实验。

## 基本命令

```bash
cd /root/autodl-tmp/RUMI
source .venv/bin/activate
pytest -q
python scripts/run_longmemeval.py --config configs/longmemeval-cpu-per-question-audit.yaml
```

所有运行输出都应写入新的目录，不覆盖历史记录。模型、数据集和运行结果不纳入代码提交；提交前请检查 `git status` 和运行配置快照。
