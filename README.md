# Code-DAPO-Condense: Zero-Docker Multi-Turn Coding RL

<div align="center">

**零 Docker 多轮执行反馈 Coding RL：GRPO vs DAPO × 全量历史 vs 状态折叠（2×2 公平消融）**

<br />

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml)
[![veRL](https://img.shields.io/badge/veRL-0.8.0-0E8A16)](configs/grpo_code_4b.yaml)
[![Zero-Docker](https://img.shields.io/badge/Sandbox-Zero--Docker%20Subprocess-7B61FF)](src/code_dapo/sandbox.py)
[![Benchmark](https://img.shields.io/badge/Benchmark-LiveCodeBench%20v6%20(175)-F59E0B)](results/code_dapo_2x2_ablation.json)

<br />

纯 Python 隔离沙箱 → `CodeBlockToolParser` 原生多轮 `veRL` → `GRPO vs DAPO` × `Raw vs Condensed` 2×2 确定性评测

</div>

---

## 项目简介

本项目面向**多轮执行反馈代码修复（Multi-Turn Self-Debug）**场景，基于 `Qwen3.5-4B` + `veRL 0.8.0` + `vLLM` 构建了一套**零 Docker、100% 确定性隐藏单测验真**的端到端多轮 RL 框架，并在无污染冻结基准 **LiveCodeBench v6（175 题，2025-01 起新题）** 上完成了 **2×2 公平消融**：

1. **零 Docker 进程级隔离沙箱（[sandbox.py](src/code_dapo/sandbox.py)）**：统一支持 `stdin/stdout`、`functional`（LeetCode 风格）与 `unittest` 三类代码题，基于独立进程组（`os.setsid + SIGKILL`）与 `resource.setrlimit` 防止死循环/爆内存卡死 rollout，输出 5 类纯执行异常归因（`passed / syntax_error / runtime_error / wrong_answer / timeout_or_mle`）。
2. **免 XML 格式 SFT 的 `CodeBlockToolParser`（[verl_adapter.py](src/code_dapo/verl_adapter.py)）**：将模型自然生成的 ` ```python ... ``` ` 代码块无缝路由为 `veRL 0.8.0` 原生 `ToolAgentLoop` 多轮交互（自动跑公开单测返回精确 Traceback，过公开自动交卷跑隐藏单测拿 `+1.0 / 0.0` 终局奖励，未输出代码则触发 `Early-Stop Penalty = -1.0`），让 `Qwen3.5-4B` Base 无需冷启动 SFT 即可直接跑通多轮在线 RL。
3. **2×2 公平消融（`GRPO vs DAPO` × `Raw History vs Observation Condensation`）**：在 3,163 题零泄露、高测试数（`≥10` 测试用例）DeepCoder 验证池上，以完全一致的 60 步预算与 `SELECT_BEST_CKPT=true` 开展四路对照实验。

---

## 核心实验结果（冻结 `LiveCodeBench v6` 175 题，Greedy `temp=0.0`，`max_turns=5`）

| 模型（`Qwen3.5-4B`，Zero-SFT 纯在线多轮 RL） | Hidden Pass@1 | Easy (43) | Medium (52) | Hard (80) | `Turn-1→K` 自修恢复率 | Public-Hidden Gap | `no_submit` 早停 | 节省上下文 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base 4B (`raw`)** | 17.14% (30/175) | 62.79% | 3.85% | 1.25% | 1.80% | 23.08% | 57.14% | 0.0% |
| **Base 4B (`condensed`)** | 18.86% (33/175) | 65.12% | 5.77% | 2.50% | 2.00% | 26.67% | 57.14% | 10.68% |
| **Code-GRPO (`condensed`)** | 20.57% (36/175) | 67.44% | 9.62% | 2.50% | 4.46% | 29.41% | 12.57% | 24.91% |
| **Code-DAPO (`condensed`)** | 20.00% (35/175) | 67.44% | 7.69% | 2.50% | 2.52% | 31.37% | 7.43% | **26.85%** |
| **Code-DAPO (`raw`)** | 20.00% (35/175) | 62.79% | **11.54% (3×)** | 2.50% | 3.70% | **25.53%** | 16.57% | 0.0% |
| **Code-GRPO (`raw`)** | 22.29% (39/175, +5.15 pp) | **72.09%** | 9.62% | 3.75% (3×) | **6.03% (3.3×)** | 27.78% | **6.86%** | 0.0% |
| **Base 4B (`raw + Anti-Loop 提示`, 零训练)** | 19.43% (34/175, +2.29 pp) | 65.12% | 5.77% | 3.75% (3×) | 1.90% | 22.73% | 52.57% | 0.0% |
| **Code-GRPO (`raw + Anti-Loop 进度 RL`, Non-Think)** | **23.43% (41/175, +6.29 pp)** | 69.77% | **13.46% (3.5×)** | **5.00% (4×)** | 5.94% | 22.64% | 17.14% | 0.0% |
| **Base 4B (`Think 8k, raw`)** | 17.71% (31/175) | 60.47% | 7.69% | 1.25% | 0.00% | 13.89% | 79.43% | 0.0% |
| **Base 4B (`Think 8k, Anti-Loop + AdapTemp`)** | 21.14% (37/175, +3.43 pp) | 72.09% | 11.54% | 0.00% | 0.00% | **5.13%** | 77.71% | 0.0% |
| **Code-GRPO (`Think 8k + Overlong-Soft + Anti-Loop`)** | 22.29% (39/175, +4.58 pp vs Think Base) | 74.42% | 13.46% (3.5×) | 0.00% | 0.00% | 7.14% | 76.00% | 0.0% |
| **Base 4B (`Dual-Mode 8k→Direct`, 零训练)** | **25.71% (45/175, +8.57 pp)** | **81.40%** | 13.46% (3.5×) | 3.75% (3×) | 3.12% | 15.09% | 55.43% | 0.0% |
| **Code-GRPO (`Think 8k + 2026 Adaptive Budget RL`)** | **25.71% (45/175, +8.57 pp)** | 76.74% | **21.15% (5.5×)** | 1.25% | **11.11% (6.2×)** | **6.25%** | 72.57% | 0.0% |
| **Code-GRPO (`Adaptive Budget RL + Dual-Mode`)** | 25.14% (44/175, +8.00 pp) | 76.74% | 15.38% (4.0×) | 3.75% (3×) | 3.92% | 18.52% | 36.00% | 0.0% |

### 关键实验发现（从轨迹解剖到针对性改进的完整闭环）

1. **解剖纯终局奖励 RL 的隐蔽痛点——89.7% 复读坍缩与 27.8% 过拟合**：
   - 尽管 `Code-GRPO (raw)` 表面将 Pass@1 从 17.14% 提至 22.29%，但逐条解剖 175 条轨迹发现：在 Turn-1 失败的 116 题中，高达 **89.7%（104 题）** 出现“嘴上说修好了、手上原样粘贴同一份错代码”的**复读坍缩（Verbal-Only Edit Collapse）**（相比 Base 的 61.3% 反而恶化）；同时 **27.78%（15 题，11 题为 Hard）** 通过公开用例却挂在隐藏测例（53% 边界 WA + 40% 暴力 TLE，0% 硬编码）。
2. **Anti-Loop Edit-Progress RL 打破瓶颈，创全场最高 23.43%**：
   - 针对上述根因引入**环境侧去注释代码指纹去重拦截（`[NO-OP EDIT REJECTED]`）** + **分层进度奖励（干净过隐藏 `+1.0` > 过公开 WA `+0.05` > 多轮有效进度 `-0.35~-0.05` > 暴力 TLE `-0.10` > 复读惩罚 `-0.15/次` > 未提交 `-1.0`）**；
   - 仅加环境拦截提示（零训练）即让 Base 涨 **+2.29 pp（17.14% → 19.43%）**；叠加 60 步 Anti-Loop 进度 RL 后进一步冲至 **23.43%（41/175，+6.29 pp vs Base，+1.14 pp vs GRPO Raw）**，其中 **Medium 达 13.46%（3.5×）**、**Hard 达 5.00%（4×）**，**Public→Hidden 过拟合缺口降至 22.64%（-5.14 pp）**，均创全场最佳。
3. **上下文折叠（`Observation Condensation`）的“训前 vs 训后”反转效应**：
   - 在**未训练 Base 4B** 上，折叠旧报错减少干扰，直接涨点 **+1.72 pp（`17.14% → 18.86%`）**；
   - 但在**多轮 RL 训练后**，模型学会了直接对比完整历史 Traceback 做反事实排错，保留完整历史的 `Code-GRPO (raw)`（`22.29%`，自修率 `6.03%`）显著高于 `Condensed`（`20.57%`，自修率 `4.46%`）；而 `Condensed` 适合严格受限上下文预算场景（稳定节省 **24.9%–26.9%** 上下文字符）。
4. **2026 Adaptive Thinking Budget RL 与 Dual-Mode 双模式突破至 25.71%（+8.57 pp）**：
   - 在 8k 单轮思考预算下，引入 **2026 Adaptive Budget RL**（对超过 3,500 token 目标长度的正确解平滑衰减奖励 `+1.0→+0.70`，截断罚 `-0.50`）后，纯 Thinking 模式直接从 `17.71%` 暴涨至 **25.71%（45/175，+8.00 pp vs Think Base，+3.42 pp vs Overlong-Soft）**：**Medium 创全场断层最高 21.15%（基座 5.5 倍）**、**Turn-1→K 纠错率达 11.11%**、**复读率从 89.7% 暴降至 22.22%**、**过拟合缺口降至 6.25%**、8k 内完卷 48 题通过 45 题（**93.75% 完卷命中率**）。
   - 同时引入 **Dual-Mode 预算触发兜底**（Thinking 撞满 8k 截断后自动切 Non-Thinking 多轮 Debug）：零训练 Base 即跃升至 **25.71%（Easy 全场最高 81.40%）**；而单模式训出的 Thinking-RL 在切回 Non-Thinking 兜底时因未做双模式联合训练略降至 25.14%（但将 `no_submit` 从 72.6% 砍半至 36.0%），直接指明了下一步“双模式联合 RL”的演进方向。
5. **Zero-SFT 场景下 GRPO vs DAPO 与沙箱工程发现**：DAPO（`Clip-Higher 0.28`）在 `Medium` 难度探索更激进（`11.54%`），但无 SFT、无 KL 约束下后期在 `Easy` 题易漂移；此外实测发现 Linux `RLIMIT_AS=512MB` 会误杀 `numpy/scipy` 的 OpenBLAS 虚拟内存映射（导致 `BigCodeBench-Hard` 58.8% 假性 `timeout_or_mle`），已在 [sandbox.py](src/code_dapo/sandbox.py) 中通过线程限制与放宽 `unittest` 虚拟地址限制彻底修复。

---

## 快速开始

```bash
# 1. 安装与运行 5 项零 Docker 离线自测（含死循环强杀、多轮自修、Overfit 检测与上下文折叠）
pip install -e .
python3 -m unittest discover -s tests -v

# 2. 构建零泄露数据集（需先下载 LiveCodeBench v6 与 DeepCoder 验证池）
python3 scripts/build_dataset.py

# 3. 导出 veRL Parquet 并运行多轮 RL
python3 src/code_dapo/build_verl_parquet.py \
  --train-jsonl ./data/train_pool.jsonl \
  --val-jsonl ./data/val_pool.jsonl \
  --out-dir ./data/verl
```

## 许可

代码采用 [Apache-2.0](LICENSE) 许可开源。
