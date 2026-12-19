# 《深度学习中的最优化方法》期末项目 — 选题 1：Adaptive Optimizers in LLM Training

本仓库用于完成选题 1（新一代 Adam 变种与矩阵预处理优化器的调研、公平复现与对比实验）。

## 1. 环境安装

推荐使用 Python >= 3.10 与 PyTorch >= 2.4（**RTX 50 系列 Blackwell 显卡请安装 CUDA 12.8+ 版本的 PyTorch**）：

```bash
# 示例：根据本机 CUDA 版本参考 https://pytorch.org/get-started/locally/ 安装 PyTorch
pip install -r requirements.txt
```

## 2. 目录结构

- `configs/`：模型、数据集与各优化器的实验配置文件（YAML）
- `data/prepare_data.py`：数据集下载与一次性分词脚本（输出 `.bin` 文件，不进 Git）
- `src/models/`：统一模型实现（Pre-RMSNorm + RoPE + SwiGLU，不含 Embedding/Output 至少 10M 参数）
- `src/optimizers/`：各优化器独立实现与统一构造接口 `build_optimizer`
- `src/utils/`：学习率调度器、显存/耗时精准统计、统一 CSV/JSON 日志工具
- `train.py`：全组共享的训练与验证主入口
- `scripts/`：坐标下降超参搜索与正式实验批量运行脚本
- `results/`：每次运行的轻量日志（`config.json` 与 `metrics.csv`）
- `analysis/`：汇总 `results/` 并自动生成报告图表与 LaTeX 表格的脚本
- `report/`：项目报告 LaTeX 源码与图表

## 3. 快速复现流程（待完善）

```bash
# 1. 准备数据
python data/prepare_data.py

# 2. 运行单次训练（示例）
python train.py --config configs/base_15m.yaml --optimizer adamw --lr 4e-3 --wd 0.1

# 3. 绘制汇总对比图
python analysis/plot_results.py
```

## 4. 开源代码参考声明（提交前务必如实补全）

- 本项目中参考或复用的任何官方开源优化器/模型代码，请在此处明确列出仓库链接、对应文件及本组修改说明：
  - （待补充，如 Adam-mini / SOAP / MARS / Muon / Scion 官方仓库）

## 5. 小组成员分工（提交前同步至报告末尾）

- **成员 A**：
- **成员 B**：
- **成员 C**：
