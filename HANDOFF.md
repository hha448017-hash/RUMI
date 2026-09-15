# RUMI 第一阶段交付说明

## 部署位置与状态

- 服务器：`connect.westd.seetacloud.com:39199`
- 项目目录：`/root/autodl-tmp/RUMI`
- 源码版本：`fc54668177eba4ca0a663a0f4df678688c00a3d3`
- 独立项目环境：`/root/autodl-tmp/RUMI/.venv`（复用已有 NumPy/PyYAML）
- 验证：服务器上 **17 项测试通过**。
- 已完成说明书要求的第一阶段软件与 CPU 实验；真实 Qwen 推理尚未验证。

## 使用

```bash
cd /root/autodl-tmp/RUMI
source .venv/bin/activate
pytest -q
rumi synthetic --output runs/new-static
rumi online --output runs/new-online
python scripts/model.py preflight
```

每次实验必须指定新的输出目录，不覆盖已有结果。

项目根目录的 `README.md` 说明算法、配置、部署和限制；`configs/model.yaml` 集中管理本地模型配置。

## 已运行实验

- `runs/phase1-static/`：4 条件 × 5 seeds × 2 方法 × 1,200 步，共 48,000 行任务记录。
- `runs/phase1-online/`：2 条件 × 5 seeds × 3 方法 × 400 步，共 12,000 行任务记录。
- 每个目录均含 `config.yaml`、`model.yaml`、`environment.json`、`records.csv`、`memory_estimates.json`、`summary.json`、`run.log`。
- `artifacts/tests.log`：测试结果。
- `artifacts/environment.freeze.txt`：服务器环境版本快照。
- 两次实验环境快照均记录同一源码 commit，运行时 Git 工作区干净。

## 初步结果

以下是 5 seeds 平均的稀疏记忆 MAE（反馈次数 ≤ 3，包含未曝光记忆）；越低越好。

| 条件 | Independent | Hierarchical |
| --- | ---: | ---: |
| 正确分组，干净反馈 | 0.20935 | 0.11788 |
| 无组结构，干净反馈 | 0.25388 | 0.29285 |
| 打乱分组，干净反馈 | 0.20696 | 0.20973 |
| 正确分组，对称噪声 15% | 0.21771 | 0.14113 |

这些结果显示了当前生成条件下共享信息的收益及负迁移。正确分组干净条件下，层次减独立的稀疏 MAE 差值约 -0.09147，按 seed 配对 bootstrap 的 95% 区间约 [-0.11171, -0.07124]。无结构条件差值约 +0.03897，区间约 [0.03340, 0.04454]。

在线玩具环境中，正确分组条件下层次策略相对独立策略平均 task success 高 0.7 个百分点；只有 5 seeds，且该环境没有真实 LLM、任务难度模型或多记忆归因，因此仅用于流程及机制检查。默认查询直接使用记忆向量，语义第一候选优势较强，重排收益有限。

这不是论文级验证：当前层次生成器与估计器模型族匹配，固定 kappa，使用已知组标签，并且两种模型的边际先验不同。后续应进行先验匹配、kappa 扫描、组误配和非匹配生成机制实验。

## 模型与未完成部分

说明主体指定 Qwen3-14B，第25节孤立写 Qwen-7B；当前以主体为准，默认 Qwen3-14B。

预检查结果：无可用 GPU 设备、内存上限 2 GB、未安装 vLLM、未下载模型权重。已经实现本地 HTTP 客户端、AgentRuntime、checkpoint 下载和服务启动脚本，并通过本地 HTTP mock 测试；尚未运行真实 Qwen3-14B。要完成真实推理，需要启用适合 14B 模型的 GPU 实例，再下载权重并安装匹配的 vLLM 环境。

```bash
# 在项目环境下载权重；下载脚本固定实际 checkpoint commit。
pip install -e '.[download]'
python scripts/model.py download
# 在另行安装了 vLLM 和本项目的 GPU 环境中启动。
python scripts/model.py serve
# 在另一终端验证。
rumi qwen-check
```

vLLM 应依据 GPU/CUDA 选择版本，在独立服务环境安装；详见项目 README 和 [Qwen 官方部署说明](https://qwen.readthedocs.io/en/latest/deployment/vllm.html)。

按启动说明的阶段顺序，noise-aware likelihood、真实语义分组、多记忆 credit assignment 和真实 Agent benchmark 留给后续阶段，当前没有将其标记为已完成。
