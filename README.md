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
| **Code-GRPO (`raw`)** | **22.29% (39/175, +5.15 pp)** | **72.09%** | 9.62% | **3.75% (3×)** | **6.03% (3.3×)** | 27.78% | **6.86%** | 0.0% |

### 关键实验发现（诚实、可复现的机制洞察）

1. **60 步纯在线多轮 RL 直接拉升 +5.15 pp**：无需 SFT 冷启动、单台 8×80GB GPU 仅训 1.5 小时，冻结 `LiveCodeBench v6` Hidden Pass@1 由 **17.14% → 22.29%**，`Easy / Medium / Hard` 全面提升，**`Turn-1→K` 自修恢复率提升 3.3 倍（`1.80% → 6.03%`）**，`no_submit` 早停率从 **57.14% 骤降至 6.86%（-50.3 pp）**，`syntax_error` 清零。
2. **上下文折叠（`Observation Condensation`）的“训前 vs 训后”反转效应**：
   - 在**未训练 Base 4B** 上，折叠旧报错减少干扰，直接涨点 **+1.72 pp（`17.14% → 18.86%`）**；
   - 但在**多轮 RL 训练后**，模型学会了直接对比完整历史 Traceback 做反事实排错，保留完整历史的 `Code-GRPO (raw)`（`22.29%`，自修率 `6.03%`）显著高于 `Condensed`（`20.57%`，自修率 `4.46%`）；而 `Condensed` 适合严格受限上下文预算场景（稳定节省 **24.9%–26.9%** 上下文字符，同时保留 +2.9–3.4 pp 收益）。
3. **Zero-SFT 场景下 GRPO vs DAPO 的探索-稳定权衡**：DAPO（`Clip-Higher 0.28 + Overlong Buffer`）在 `Medium` 难度上探索更激进（**`11.54%` 全场最高，3× Base**），但无 SFT、无 KL 约束下后期在 `Easy` 题上容易漂移；对称裁剪 `GRPO (0.20/0.20)` 在短步数纯 RL 阶段收敛更稳、总分更高。
4. **量化定位下一代瓶颈（`Public-Hidden Overfit Gap = 25%–31%`）**：约四分之一到三分之一通过公开样例的提交在隐藏大输入/边界单测上失败，为后续引入边界自测奖励（`run_custom_test`）提供了清晰诊断依据。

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
