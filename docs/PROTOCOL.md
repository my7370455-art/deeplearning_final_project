# 选题 1 全组统一实验参数与公平评测口径规范（Protocol Spec）

> **本文档是全组实验的唯一口径基准（Single Source of Truth）。** 所有优化器的代码实现、独立调参、正式训练、显存/耗时测量及画图脚本，均须严格遵守本文档与 `configs/base_19m.yaml`、`configs/sweeps.yaml` 中的配置。

---

## 1. 硬件与软件环境口径

| 项目 | 统一标准 | 说明 |
| :--- | :--- | :--- |
| **正式实验显卡** | **云端单卡 RTX 4090 (24 GB)** | 所有正式主实验与最终耗时/显存对比必须在同规格 RTX 4090 上完成 |
| **PyTorch 版本** | `torch >= 2.4.0`（CUDA 12.x） | 启用原生 `F.scaled_dot_product_attention`（FlashAttention 后端） |
| **混合精度** | `bfloat16`（`torch.amp.autocast`） | 前向/反向使用 `bf16`；模型主权重与优化器状态统一保持 `fp32` |
| **`torch.compile`** | 全组统一开关（默认开启 `true`） | **严禁**部分优化器开启、部分关闭导致耗时不可比；若某优化器不兼容则全组统一关闭并说明 |
| **随机种子** | `seed = 42` | 固定 Python / NumPy / PyTorch / CUDA 种子，确保所有优化器从完全相同的初始权重 $\theta_0$ 出发 |

---

## 2. 模型架构与精确参数量口径

采用现代 Decoder-only Transformer（LLaMA 风格：Pre-RMSNorm + RoPE + SwiGLU，无 Bias，无 Dropout）：

| 超参数 | 设定值 | 备注 |
| :--- | :--- | :--- |
| `vocab_size` | `50304` | GPT-2 BPE 词表 `50257` 向上补齐至 64 倍数，利于 Tensor Core 对齐 |
| `d_model` | `512` | 隐藏层维度 |
| `n_layers` | `6` | Transformer Block 层数 |
| `n_heads` | `8` | 注意力头数（`head_dim = 64`） |
| `d_ff` | `1408` | SwiGLU 中间层维度（$\approx \frac{8}{3} d_{\text{model}}$ 且为 128 倍数） |
| `seq_len` | `512` | 上下文长度 |
| `bias` | `false` | 所有线性层与 Norm 均无偏置 |
| `dropout` | `0.0` | 符合现代 LLM 预训练及 MARS 方差缩减前提 |
| `tie_word_embeddings` | `false` | **不共享** Embedding 与 LM Head 权重，避免 Adam-mini / Scion 首尾层规则冲突 |
| `rope_theta` | `10000.0` | 标准 RoPE 基频 |
| `rms_norm_eps` | `1e-6` | RMSNorm 数值稳定项 |

### 精确参数量核验（满足课程 $\ge 10\text{M}$ 非嵌入参数要求）
- **2D 隐藏层权重（$p_{2\text{D}}$）**：$6 \times (4 \times 512^2 + 3 \times 512 \times 1408) = \mathbf{19,267,584}$
- **1D RMSNorm 参数（$p_{1\text{D}}$）**：$(6 \times 2 + 1) \times 512 = \mathbf{6,656}$
- **非嵌入参数总量（`non_embedding_params`）**：$\mathbf{19,274,240 \approx 19.27\text{M}}$（满足 $\ge 10\text{M}$ 硬要求）
- **Embedding + LM Head 参数（$p_{\text{emb}}$）**：$2 \times 50304 \times 512 = \mathbf{51,511,296 \approx 51.51\text{M}}$
- **模型总参数量（`total_params`）**：$\mathbf{70,785,536 \approx 70.79\text{M}}$

---

## 3. 数据集与训练预算口径

| 项目 | 设定值 | 说明 |
| :--- | :--- | :--- |
| **数据源** | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | 真实高质量网页教育语料，贴合论文 [7] 预训练设定 |
| **分词器** | `tiktoken` (`gpt2` BPE) | 每篇文档末尾拼接 `<|endoftext|>` (`50256`) |
| **本地缓存切片** | 训练集约 **1.5B tokens**（`train.bin`，~3 GB）<br>验证集约 **10M tokens**（`val.bin`，~20 MB） | 一次性流式下载编码为 `uint16` 二进制文件；前 10M tokens 切为固定验证集，后续作为训练集 |
| **Global Batch Size** | **`65,536 tokens/step`**（128 条长度为 512 的序列） | RTX 4090 上推荐 `micro_bsz=64, grad_accum=2`；若低显存本地调试可用 `micro_bsz=32, grad_accum=4`，**严禁改动总 Token/步** |
| **正式训练步数** | **`6,000 steps`**（`393,216,000 tokens ≈ 393.2M`） | 约等于非嵌入参数的 **$1.02\times$ Chinchilla**（$20 \times 19.27\text{M} = 385.5\text{M}$）；4090 单次约 15–20 分钟 |
| **LR 调度器** | **Linear Warmup (`300 steps`, 5%) + Cosine Decay 至 `min_lr = 0.0`** | 全组 6 个优化器强制使用完全一致的调度曲线 |
| **梯度裁剪** | 全局 L2 范数裁剪 `max_grad_norm = 1.0` | 在 `optimizer.step()` 前统一执行 |

---

## 4. 六大优化器参数分组与数学口径对齐

### 4.1 统一解耦权重衰减定义
所有优化器的权重衰减统一采用标准解耦形式（随当前步学习率 $\eta_t$ 缩放）：
$$W_t = (1 - \eta_t \lambda) W_{t-1} - \eta_t \Delta_t$$
- **Weight Decay 作用范围（全组一致）**：所有 **2D 矩阵权重**（含隐藏层与 Embedding/LM Head）施加 $\lambda$；所有 **1D 参数（RMSNorm）** 强制 `wd = 0.0`。

### 4.2 各优化器分组与实现规范

| 优化器 | 负责人 | 2D 隐藏层更新规则 | Embedding / LM Head | 1D RMSNorm | 实现关键核验点 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **AdamW** | 成员 A | `torch.optim.AdamW` | AdamW | AdamW (`wd=0`) | 强基线，严禁沿用小 LR（如 `6e-4`） |
| **Adam-mini** | 成员 A | Q/K 按 head 分块，V/Wo/MLP 按输出神经元分块 | 按 token 行分块 | 逐参数/块 | 核验状态显存减半至 ~270.5 MB |
| **MARS** | 成员 B | MARS-AdamW 工程近似版（复用上步梯度） | MARS-AdamW | MARS-AdamW (`wd=0`) | 核验 Algorithm 2 中对 $c_t$ 的范数裁剪与 `prev_grad` 缓存 |
| **SOAP** | 成员 B | 左右特征基 $(Q_L, Q_R)$ 中运行 AdamW，每 $f$ 步幂迭代+QR | AdamW（避免 $50304^2$ 爆炸） | AdamW (`wd=0`) | 核验动量 $M_t$ 保存在原空间、默认 `f=10` |
| **Muon** | 成员 C | Nesterov 动量 + 5 步五次 NS 正交化 + $0.2\sqrt{\max(A,B)}$ RMS 对齐 | AdamW（共享 $\eta, \lambda$） | AdamW (`wd=0`) | 核验 $0.2\sqrt{\max(A,B)}$ 缩放与解耦 WD |
| **Scion** | 成员 C | Spectral LMO ($-\sqrt{d_{\text{out}}/d_{\text{in}}} UV^\top$，5 步 NS) | Embed: ColNorm ($1\to\text{RMS}$)<br>Head: Sign ($1\to\infty$) 或 RowNorm | Sign / Normalized (`wd=0`) | **全网无 AdamW**；核验首尾层独立学习率/半径比 |

---

## 5. 公平独立搜参规范（遵循论文 [7] 坐标下降法）

所有搜参网格统一定义在 `configs/sweeps.yaml` 中，遵循以下 SOP：
1. **逐维坐标下降（Coordinate Descent）**：
   - 第 1 轮：固定默认 `wd = 0.1`（及专属超参默认值），按 $2\times$ 步长对数扫描 `lr`（5–6 个点）；
   - **U 型碗底验收**：最优 `lr*` 必须严格位于网格内部（左右相邻点最终 `val_loss` 均更差，或右侧发散）；若落在边界则向该方向外扩；
   - 第 2 轮：固定 `lr = lr*`，扫描 `wd`（4–5 个点），锁定 `wd*`；
   - 第 3 轮（若有专属超参）：MARS 扫 `gamma`，SOAP 扫频率 `f`（主对比用 `f=10`），Scion 扫首尾层学习率 `lr_emb_head`；
   - 第 4 轮（复核）：在 `lr*` 左右补测 `0.7x` / `1.4x`（或 `0.5x` / `2x`）确认碗底未漂移。
2. **完整衰减原则**：每次搜参必须跑完完整的 Cosine 衰减，以**最终验证集 Loss** 为唯一选优指标（发散/NaN 时触发早停跳过）。
3. **可选省卡两阶段策略**：由于 4090 上单次完整 6000 步仅约 15–20 分钟，**优先直接按完整 6000 步搜参**；若某组实验需快速扩网，可先用 `2000 steps` 完整衰减粗筛，再把 Top-2 放回 `6000 steps` 确认。

---

## 6. 评估指标、显存/耗时与日志输出口径

### 6.1 验证集与排名反转快照
- **固定验证切片**：每次验证固定评估 `val.bin` 的前 **100 个 batch**（`micro_bsz=64, seq_len=512`，共 `3,276,800 tokens`），`model.eval()` + `torch.no_grad()` 计算平均交叉熵 Loss（nat）与 $\text{PPL} = \exp(\text{val\_loss})$。
- **固定评估节点**：每 `300 steps`（每 5%）测一次验证集，共 20 个节点，明确锁定：
  - **训练中期快照**：`step = 3000`（50% 预算，学习率仍处于较高水平）；
  - **衰减末期快照**：`step = 6000`（100% 预算，学习率衰减结束）。

### 6.2 加速比（Speedup）定义
以调优后 AdamW 在 `step = 6000` 达到的最终验证 Loss $L^*_{\text{AdamW}}$ 为基准线，记录各优化器首次达到 $L^*_{\text{AdamW}}$ 所需的步数 $S_{\text{opt}}$ 与墙上时间 $T_{\text{opt}}$（相邻验证点间线性插值）：
$$\text{Token Speedup} = \frac{6000}{S_{\text{opt}}}, \qquad \text{Time Speedup} = \frac{T_{\text{AdamW}}}{T_{\text{opt}}}$$

### 6.3 显存与耗时精准测量口径（含理论显存自检表）
- **优化器状态显存（`opt_state_mem_mb`）**：遍历 `optimizer.state` 中所有 Tensor 精确累加 `numel() * element_size() / 1024**2`。在 `fp32` 状态下，各优化器理论值应高度吻合下表（用于代码实现正确性自检）：

| 优化器 | 理论 FP32 状态显存 | 相对 AdamW | 说明 |
| :--- | :---: | :---: | :--- |
| **Scion** | **270.0 MB** | `0.50×` | 全网仅存 1 份动量（无 AdamW） |
| **Adam-mini** | **270.5 MB** | `0.50×` | 砍掉 >99.9% 的 $v$ |
| **Muon (+AdamW)** | **466.6 MB** | `0.86×` | 2D 层省 50%（73.5 MB vs 147.0 MB），Embedding/Head 仍用 AdamW |
| **AdamW** | **540.1 MB** | `1.00×` | 全参数 $m, v$（基线） |
| **MARS-AdamW** | **810.1 MB** | `1.50×` | 全参数 $m, v$ + 上步梯度缓存 |
| **SOAP** | **944.3 MB** | `1.75×` | 全参数 $m, v$ + 2D 层 $L, R, Q_L, Q_R$（+404.2 MB） |

- **峰值总显存（`peak_mem_mb`）**：统一在 `micro_bsz = 64` 下调用 `torch.cuda.reset_peak_memory_stats()` 并取 `torch.cuda.max_memory_allocated()`。
- **单步与纯优化器耗时（`step_time_ms` / `opt_step_ms`）**：跳过前 50 步热身，前后严格调用 `torch.cuda.synchronize()` 测算稳定均值。

### 6.4 统一日志格式（`results/<run_name>/`）
每次运行输出两个文件并提交至 Git：
1. `config.json`：记录完整合并后的配置、命令行超参、`non_embedding_params`、`total_params`、Git commit hash、GPU 型号及 PyTorch 版本。
2. `metrics.csv`：严格使用以下 11 列固定表头：
   ```text
   step,tokens_seen,wall_time_s,step_time_ms,opt_step_ms,lr,train_loss,val_loss,val_ppl,opt_state_mem_mb,peak_mem_mb
   ```
