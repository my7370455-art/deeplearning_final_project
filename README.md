# 《深度学习中的最优化方法》期末项目 — 选题 1：Adaptive Optimizers in LLM Training

本仓库用于完成选题 1（新一代 Adam 变种与矩阵预处理优化器的调研、公平复现与系统对比，聚焦任务一与任务二）。

> **唯一口径文档（Single Source of Truth）**：所有模型、数据、超参搜索网格、显存/耗时测量及日志 Schema 均以 [`docs/PROTOCOL.md`](docs/PROTOCOL.md)、[`configs/base_19m.yaml`](configs/base_19m.yaml) 与 [`configs/sweeps.yaml`](configs/sweeps.yaml) 为准，**严禁在各自实验中私自修改以下统一基准**。

---

## 1. 全组统一实验口径（严禁私自更改）

| 维度 | 统一标准 | 关键注意事项 |
| :--- | :--- | :--- |
| **正式实验硬件** | 云端单卡 **RTX 4090 (24 GB)** | 最终性能与耗时/显存对比必须在同规格 RTX 4090 上完成 |
| **精度与编译** | `bfloat16` autocast + `fp32` 主权重/优化器状态；`torch.compile=true` | 全组必须保持相同的 `compile` 开关；若某优化器不兼容须全组统一关闭 |
| **随机种子** | `seed = 42` | 确保 6 个优化器从完全相同的初始权重 $\theta_0$ 与数据顺序出发 |
| **模型架构** | LLaMA 风格（Pre-RMSNorm + RoPE + SwiGLU，无 Bias/Dropout） | `vocab=50304, d=512, L=6, H=8, d_ff=1408, seq_len=512, tie_word_embeddings=false`<br>精确参数量：**非嵌入 `19.27M`**（$\ge 10\text{M}$ 达标），**总参 `70.79M`** |
| **数据集** | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) + `tiktoken (gpt2)` | 流式生成 `data/val.bin`（10M tokens, ~20 MB）与 `data/train.bin`（1.5B tokens, ~3 GB） |
| **Batch 与预算** | Global Batch Size = **`65,536 tokens/step`**；正式训练 **`6,000 steps`**（`393.22M tokens` $\approx 1.02\times$ Chinchilla） | 4090 默认 `micro_bsz=64, grad_accum=2`；本地 12 GB 调试可改 `micro_bsz=32, grad_accum=4`，**严禁改变总 tokens/step** |
| **调度与裁剪** | Linear Warmup `300 steps` (5%) + Cosine Decay 至 `0.0`；全局梯度裁剪 `max_grad_norm = 1.0` | 全组 6 个优化器强制使用同一套 `src/utils/schedule.py` 倍率曲线 |
| **解耦权重衰减** | 统一形式 $W_t = (1 - \eta_t \lambda) W_{t-1} - \eta_t \Delta_t$ | **所有 2D 权重（含 Embedding / LM Head）施加 $\lambda$；所有 1D RMSNorm 强制 `wd = 0.0`** |
| **评估与快照** | 每 `300 steps` 在固定前 100 个 val batch 评估 | 锁定 **Step 3000（50% 中期）** 与 **Step 6000（100% 末期）**，检验排名是否反转 |
| **公平搜参红线** | 遵循论文 [7] 独立坐标下降（见 `configs/sweeps.yaml`） | **禁止盲目沿用 AdamW 超参或小 LR（如 `6e-4`）**；最优 `lr*` 须落在 U 型碗底内部（在边界须 $2\times$ 外扩），每次搜参须跑完完整衰减 |
| **日志与入库规范** | 输出至 `results/<run_name>/`（`config.json` + 固定 11 列 `metrics.csv`） | **只提交轻量 `results/` 日志至 Git**；严禁提交 `.bin` 数据集、大模型 `.pt` checkpoint 与参考论文 PDF |

---

## 2. 小组成员分工与当前进度

| 成员 | 负责模块 | 负责优化器 | 代码与底座状态 |
| :--- | :--- | :--- | :--- |
| **成员 A（组员 1）** | 公共训练底座（模型 / 训练主循环 / 调度 / 显存耗时测量 / 日志 / 数据流）+ 对应报告章节 | **`AdamW`**（强基线）、**`Adam-mini`** | 底座与两个优化器均已实现并通过 GPU 自检 |
| **成员 B（组员 2）** | 两种优化器的实现、实验及对应报告章节 | **`MARS`**（工程近似版）、**`SOAP`** | 已接入并通过 CPU 自检，见[本地试跑指南](docs/MARS_SOAP.md) |
| **成员 C（组员 3）** | 自动化结果汇总画图 & LaTeX 制表（`analysis/`）+ 报告模板（`report/`）与公平评测汇总 | **`Muon`**、**`Scion`** | 待接入 `src/optimizers/muon.py`、`scion.py` 与 `analysis/` |

---

## 3. 队友开发与接入注意事项（成员 B / C 必读）

1. **隔离开发，避免冲突**：请仅修改各自对应的 `src/optimizers/<name>.py` 并在 `src/optimizers/__init__.py` 的 `build_optimizer()` 中注册调用，**勿修改 `src/models/transformer.py` 与 `train.py` 的核心训练/评测逻辑**。
2. **多学习率组与调度兼容**：在 `build_optimizer()` 返回前务必调用 `_finalize_param_groups(opt)`，以便 `src/utils/schedule.py` 对多学习率组（如 Scion 的 `lr` 与 `lr_emb_head`）按统一倍率缩放；优化器专属超参（`--gamma`、`--precond-freq`、`--lr-emb-head`、`--momentum` 等）已在 `train.py` 中预留透传，并会自动从 `configs/sweeps.yaml` 补全默认值。
3. **上云前必须通过双自检（含理论显存金标准）**：每实现完一个优化器，先跑 `--smoke-test`（确认无 NaN、Loss 正常更新与 CSV 落盘），再跑 `--verify-19m-mem` 核对 `opt_state_mem_mb` 是否与下表吻合：

| 优化器 | 理论 FP32 状态显存 | 相对 AdamW | 核心核验点 |
| :--- | :---: | :---: | :--- |
| **Scion** | **270.0 MB** | `0.50×` | 全网无 AdamW（仅存 1 份动量）；Embed ColNorm（按 token 向量）、Head Sign、隐藏层 Spectral LMO |
| **Adam-mini** | **270.5 MB** | `0.50×` | `wq/wk` 按 head 分块，其余 2D/Embed/Head 按行分块（已实测 `270.5 MB`） |
| **Muon (+AdamW)** | **466.6 MB** | `0.86×` | `hidden_2d` 走 5 步 NS + $0.2\sqrt{\max(A,B)}$ RMS 对齐；其余走内置 AdamW |
| **AdamW** | **540.1 MB** | `1.00×` | CUDA 自动启用 `fused=True`，1D RMSNorm `wd=0`（已实测 `540.1 MB`） |
| **MARS-AdamW** | **810.1 MB** | `1.50×` | Remark 3.3 近似版（存 `prev_grad`），Algorithm 2 中对 $c_t$ 做范数裁剪 |
| **SOAP** | **944.3 MB** | `1.75×` | 2D 隐藏层在特征基 $(Q_L, Q_R)$ 中做 AdamW，动量 $M_t$ 保存在原空间，默认 `f=10` |

---

## 4. 环境安装与快速命令

推荐使用 Python >= 3.10 与 PyTorch >= 2.4（建议使用独立虚拟环境 `.venv`）：

```bash
# 1. 创建虚拟环境并按显卡架构先安装对应 CUDA 版 PyTorch
python3 -m venv .venv
source .venv/bin/activate

# 本地 RTX 50 系列 (sm_120) 需安装 CUDA 12.8+ 版本：
pip install torch --index-url https://download.pytorch.org/whl/cu128
# 云端 RTX 4090 (sm_89) 安装标准 CUDA 12.x 版本即可（通常云镜像已预装）

# 2. 安装其余依赖
pip install -r requirements.txt
```

常用调试与运行命令：

```bash
# 1. 零数据冒烟测试（10 步，验证训练/评估/日志全链路）
python train.py --config configs/base_19m.yaml --optimizer adamw --smoke-test
python train.py --config configs/base_19m.yaml --optimizer adam_mini --smoke-test

# 2. 19.27M 完整模型参数量与优化器状态显存核验（对照上方理论显存表）
python train.py --config configs/base_19m.yaml --optimizer adamw --verify-19m-mem
python train.py --config configs/base_19m.yaml --optimizer adam_mini --verify-19m-mem

# 3. 准备 FineWeb-Edu 切片数据（本地联调可加 --tiny 仅生成约 4 MB 切片；云端正式全量约 3 GB）
python data/prepare_data.py --config configs/base_19m.yaml --tiny
python data/prepare_data.py --config configs/base_19m.yaml

# 4. 云端 RTX 4090 正式单次训练（示例）
python train.py --config configs/base_19m.yaml --optimizer adamw --lr 4e-3 --wd 0.1
python train.py --config configs/base_19m.yaml --optimizer adam_mini --lr 4e-3 --wd 0.1
```

---

## 5. 目录结构

- `docs/PROTOCOL.md`：全组统一实验口径、公平搜参 SOP、理论显存自检表与日志 Schema
- `configs/base_19m.yaml`：主实验模型、数据与训练全局配置
- `configs/sweeps.yaml`：6 个优化器的坐标下降独立超参搜索网格与默认超参
- `data/prepare_data.py`：FineWeb-Edu 一次性流式下载与分词脚本（输出 `.bin`，不入库）
- `src/models/transformer.py`：LLaMA 风格因果语言模型与精确参数量统计
- `src/optimizers/`：6 个优化器按文件隔离实现 + 统一构造入口 `build_optimizer`
- `src/utils/`：学习率调度器、显存/耗时精准统计、统一 CSV/JSON 日志工具
- `train.py`：全组共享的训练与验证主入口
- `scripts/`：坐标下降批量搜参（`run_sweep.py`）与同卡性能标定（`benchmark.py`）
- `results/`：每次运行的轻量日志（`config.json` 与 `metrics.csv`，提交至 Git）
- `analysis/`：汇总 `results/` 一键生成论文图表与 LaTeX 表格（成员 C）
- `report/`：最终 LaTeX 报告源码与高清矢量图

---

## 6. 开源代码参考声明（提交作业前须保持如实完整）

- **`src/models/transformer.py`**：参考标准 LLaMA 架构（Pre-RMSNorm + RoPE + SwiGLU + PyTorch 原生 SDPA）独立实现，未直接复制第三方仓库。
- **`AdamW`**：直接调用 PyTorch 官方 `torch.optim.AdamW`（CUDA 下启用 `fused=True`）。
- **`src/optimizers/adam_mini.py`**：严格依据原论文 [2]（Zhang et al., *Adam-mini: Use Fewer Learning Rates To Gain More*, ICLR 2025, Algorithm 1 & Section 2.3）独立实现，未复制第三方代码。
- **`src/optimizers/mars.py`、`soap.py`**：分别根据 [MARS](https://arxiv.org/abs/2411.10438) Algorithm 2 和 Remark 3.3、[SOAP](https://arxiv.org/abs/2409.11321) Algorithms 3–4 独立编写，未复制第三方实现。初始化、裁剪与参数分组见[实现约定](docs/MARS_SOAP.md)。
- 后续实现 `Muon`、`Scion` 或分析脚本时，若参考或复用了官方开源仓库代码，请在此处补充仓库链接、对应文件及本组修改说明。
