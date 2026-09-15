# RUMI — Robust Utility Modeling for Memory

第一阶段研究实现：在稀疏反馈下检验记忆效用的层次共享机制。所有结果必须以实验为准；项目不预设 RUMI 优于基线。

## 快速开始（服务器）

```bash
cd /root/autodl-tmp/RUMI
source .venv/bin/activate
pytest -q
rumi synthetic --output runs/my-static-run
rumi online --output runs/my-online-run
```

新安装：`python -m venv --system-site-packages .venv`，然后 `.venv/bin/python -m pip install -e '.[test]'`。CPU 合成实验仅依赖 NumPy 和 PyYAML，不需要 Qwen、GPU、商业 API 或 scipy。

## 已实现

- MemoryBank：存储、JSON 持久化、余弦 Top-M、效用重排 Top-K、检索计数。
- UtilityState：独立 Beta–Bernoulli 和层次 Beta–Bernoulli；反馈计数、后验均值与方差独立于记忆存储。
- 静态机制实验：相同曝光/反馈轨迹配对比较独立与层次模型；每条记忆真实效用可见于评估器。
- 在线玩具环境：Similarity Only / Independent / Hierarchical，逐任务先预测、后更新；共用外生随机数，不共用策略状态。
- 正确组结构、无组结构、打乱分组的负对照；干净与中等对称噪声条件。
- MAE、RMSE、Spearman、稀疏记忆 MAE、Top/Bottom recall；在线 task success 与 rerank rate。
- 每任务日志、逐记忆估计、每 seed 结果、按 seed 配对 bootstrap，配置、环境、源码哈希和 Git 状态记录。
- 本地 Qwen3-14B HTTP 客户端、简单 AgentRuntime、权重下载和 vLLM 启动脚本。

## 方法与边界

Independent：`p_i ~ Beta(alpha,beta)`，二元反馈共轭更新。

Hierarchical：`mu_g ~ Uniform(0,1)`；`p_i | mu_g ~ Beta(kappa*mu_g, kappa*(1-mu_g))`。将组内每条记忆的二元观测边际化为 Beta-binomial 似然，用均匀中点网格积分组后验。个体后验均值为条件均值的加权积分；方差包括条件方差及组均值不确定性。这是启动说明中 Gaussian 层次草图的**概率尺度替代实现**，不是原高斯模型的精确实现。

默认 `kappa=12` 是固定超参数，未从真实效用学习；配置、报告中明确记录。正确分组条件使用生成器给出的 oracle 组标签，不代表已经实现文本语义聚类。默认生成器与估计器模型族匹配，因此必须一起看无结构和打乱组负对照。独立模型与层次模型边际先验不同，后续需做先验匹配和 kappa 敏感性消融。

重排 `cosine + lambda*(2*posterior_mean-1)`。支持任意 Top-K 检索；在线合成实验固定 K=1，避免将整任务结果不加区分地归因给多条记忆。任务反馈只是一个简化代理变量，**不是因果效用的证明**。缺失反馈不作为失败，在线估计不读取未来反馈。

静态实验中无需查询时的 similarity comparator（其不是效用估计器）；完整三种检索策略在在线环境比较。在线环境仍是无需 LLM 的受控玩具模拟，尚不是启动说明第三层真实 Agent benchmark。

噪声条件目前用于观察 naive estimators 退化；**Noise-aware Hierarchical 尚未实现**，按启动说明顺序留给第二阶段。噪声率不会传给当前估计器。不进行论文结论包装。

## 实验输出

每个 run 目录只允许新建，禁止覆盖历史运行：

```text
config.yaml             实验配置快照
model.yaml              模型配置快照（合成实验不调用模型）
environment.json        环境、Git、源码 SHA256、数据拆分说明
records.csv             每条件 / seed / 方法 / 时间步一行
memory_estimates.json   真值、估计、不确定性、曝光/反馈计数
summary.json            每 seed 指标及配对区间
run.log                 运行日志和错误
```

Bootstrap 单位是独立 seed，不能把自适应轨迹中的任务当成独立样本。默认 5 seeds 的区间仅用于探索。噪声条件仍对真实潜在 p 评估恢复误差，但当前模型估计的是被污染反馈均值，需保留该解释。

## Qwen 本地部署

说明正文指定 Qwen3-14B，第25节孤立写 Qwen-7B；本实现采用正文 Qwen3-14B，统一在 `configs/model.yaml` 修改。

```bash
python scripts/model.py preflight
# 下载可在 CPU 上运行，但运行完整 14B 推理需要合适的 GPU/显存。
pip install -e '.[download]'
python scripts/model.py download
```

下载脚本将 revision 解析为不可变 commit 并存入 `models/Qwen3-14B/model_manifest.json`。模型服务建议在**单独环境**安装 vLLM，避免覆盖科研环境的 PyTorch/CUDA。启用 GPU 后依据官方说明安装匹配版本，再在该环境安装本项目并运行：

```bash
python scripts/model.py serve
# 另一个终端，在 RUMI 项目环境中：
rumi qwen-check
```

配置包含 checkpoint、served name、temperature、top_p、tokens、context、seed、thinking、tools 及超时。HTTP 只连接 loopback，禁用代理和重定向，保持本地推理语义。工具调用配置可传给服务，但 AgentRuntime 不自动执行工具。测试中用本地 HTTP mock 验证协议；mock 不等于真实模型推理通过。

官方依据：https://qwen.readthedocs.io/en/latest/deployment/vllm.html （核对日期 2026-09-15）。固定 seed 不能保证不同 GPU、服务版本下逐 token 完全一致。正式 LLM 实验还需记录实际服务环境和模型 manifest。

## 后续阶段

1. 固定第一阶段实现后扩大 seeds、kappa 与组误配强度扫描；增加先验匹配及非匹配生成器。
2. 设计并单独验证 noise-aware likelihood，区分已知噪声率和估计噪声率，考虑不可识别性。
3. 接入真实 embedding / grouping 和 controlled LLM environment。
4. 最后选定真实 benchmark 与多记忆 credit assignment 方案。
