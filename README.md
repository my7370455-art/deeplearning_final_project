# 《深度学习中的最优化方法》期末项目 — 选题 1：Adaptive Optimizers in LLM Training

本仓库用于完成选题 1（新一代 Adam 变种与矩阵预处理优化器的调研、公平复现与系统对比）。

> **全组实验唯一口径文档**：请先阅读 [`docs/PROTOCOL.md`](docs/PROTOCOL.md)，所有模型、数据、超参搜索网格、显存/耗时测量及日志规范均以该文档和 `configs/` 为准。

## 1. 选定实验规格速览

- **正式硬件**：云端单卡 **RTX 4090 (24 GB)**，混合精度 `bfloat16`
- **模型基座**：LLaMA 风格 Decoder-only Transformer（Pre-RMSNorm + RoPE + SwiGLU，`d=512, 6层, 8头, d_ff=1408`）
  - 非嵌入参数：**`19.27M`**（满足课程 $\ge 10\text{M}$ 硬要求）；总参数：**`70.79M`**（不共享 Embedding / LM Head）
- **数据集与预算**：`FineWeb-Edu (sample-10BT)` 约 1.5B tokens 子集；主对比训练 **`6,000 steps`**（`65,536 tokens/step`，总计 **`393.22M tokens` $\approx 1.02\times$ Chinchilla**）
- **对比优化器（全覆盖 6 个）**：`AdamW`（强基线）、`Adam-mini`、`MARS`、`SOAP`、`Muon`、`Scion`

## 2. 环境安装

推荐使用 Python >= 3.10 与 PyTorch >= 2.4：

```bash
# 根据云端或本地 CUDA 版本安装 PyTorch（RTX 50 系本地调试请选 CUDA 12.8+）
pip install -r requirements.txt
```

## 3. 目录结构

- `docs/PROTOCOL.md`：全组统一实验口径、公平搜参规范、理论显存自检表与日志 Schema
- `configs/base_19m.yaml`：主实验模型、数据与训练全局配置
- `configs/sweeps.yaml`：6 个优化器的坐标下降独立超参搜索网格
- `data/prepare_data.py`：FineWeb-Edu 一次性下载与分词脚本（输出 `.bin`，不进 Git）
- `src/models/transformer.py`：统一现代 Transformer 模型与参数量统计
- `src/optimizers/`：6 个优化器按文件隔离实现 + 统一构造入口 `build_optimizer`
- `src/utils/`：学习率调度器、显存/耗时精准统计、统一 CSV/JSON 日志工具
- `train.py`：全组共享的训练与验证主入口
- `scripts/`：坐标下降搜参与正式实验批量脚本
- `results/`：每次运行的轻量日志（`config.json` 与 `metrics.csv`）
- `analysis/`：汇总 `results/` 一键出图出表脚本
- `report/`：LaTeX 报告源码与高清图表

## 4. 快速复现流程（代码补齐后生效）

```bash
# 1. 准备 FineWeb-Edu 切片数据（约 3GB）
python data/prepare_data.py --config configs/base_19m.yaml

# 2. 运行单次训练（示例）
python train.py --config configs/base_19m.yaml --optimizer adamw --lr 4e-3 --wd 0.1

# 3. 汇总全部 results/ 并自动出图
python analysis/plot_results.py
```

## 5. 开源代码参考声明（提交前务必如实补全）

- 本项目中参考或复用的任何官方开源优化器/模型代码，请在此处明确列出仓库链接、对应文件及本组修改说明：
  - （待补充）

## 6. 小组成员分工（提交前同步至报告末尾）

- **成员 A**：公共训练底座 + `AdamW` & `Adam-mini` 复现、搜参与对应报告章节
- **成员 B**：批量搜参/同卡标定脚本 + `MARS` & `SOAP` 复现、搜参与对应报告章节
- **成员 C**：自动化分析画图/LaTeX 模板 + `Muon` & `Scion` 复现、搜参、公平评测汇总与对应报告章节
