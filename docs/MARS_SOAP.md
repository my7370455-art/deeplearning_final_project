# MARS-AdamW 和 SOAP 的本地试跑

在仓库根目录执行。正式训练遵循 [PROTOCOL.md](PROTOCOL.md)、[基础配置](../configs/base_19m.yaml) 和 [搜索网格](../configs/sweeps.yaml)。以下短跑仅作调试，不能写进正式对比表。

## 1. 零数据检查

在已安装合适 PyTorch、NumPy、PyYAML 的环境中运行。CPU 可跑，Windows PowerShell 下可先设置 `$env:OMP_NUM_THREADS="4"` 和 `$env:PYTHONUTF8="1"`。

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -v
python train.py --optimizer mars --smoke-test
python train.py --optimizer soap --smoke-test --precond-freq 2
python train.py --optimizer mars --verify-19m-mem
python train.py --optimizer soap --verify-19m-mem
python scripts/benchmark.py --optimizers adamw mars soap --smoke-test --output data/local_bench.csv
```

冒烟测试仅用迷你模型和随机 token 验证前反传、更新和日志。SOAP 的周期设为 2 是为了用 10 步覆盖多次换基，主实验仍用 10。随机标签没有可学习的语言规律，不能根据这个 loss 选 LR。

完整模型自检只更新一步。MARS 的 FP32 状态约 810.1 MiB，SOAP 约 944.3 MiB。CPU 上也能核对张量字节数，`peak_mem_mb=0` 表示未采集 GPU 峰值。正式同卡测速请在相同的 RTX 4090 环境运行 `python scripts/benchmark.py --device cuda --optimizers adamw mars soap`，核对每行 status 与 mem_check。测速脚本重复同一批合成输入，只用于计时和内存检查。

## 2. 用真实文本筛查学习率范围

建议用 CUDA。下面保留 19.27M 非嵌入参数模型和每步 65,536 token，另建 300 步的本地诊断配置，15 步预热后余弦衰减至零。每次训练需要 19,660,800 token。直接对正式配置指定 `--total-steps 300` 会保留 300 步预热，无法检验衰减，故另建配置。此处的 300 步短跑不等于正式搜索中的 2,000 步粗筛。

首次准备本地数据时，用下列命令生成独立的 `data/pilot_train.bin` 和 `data/pilot_val.bin`。准备过程需要联网访问 FineWeb-Edu 与分词器。已有正式数据时可直接沿用正式文件，生成 YAML 时删掉两项路径覆盖并跳过数据准备命令。

```powershell
python -m pip install datasets tiktoken tqdm
python -c "import yaml,pathlib; p=pathlib.Path; c=yaml.safe_load(p('configs/base_19m.yaml').read_text(encoding='utf8')); c['data'].update(train_bin='data/pilot_train.bin',val_bin='data/pilot_val.bin',prepare_train_tokens=20000000); c['train'].update(total_steps=300,warmup_steps=15); c['eval_and_log'].update(eval_interval=50,eval_batches=8,log_interval=10); c['experiment']['output_dir']='data/pilot_runs'; p('data/pilot_19m.yaml').write_text(yaml.safe_dump(c),encoding='utf8')"
python data/prepare_data.py --config data/pilot_19m.yaml
```

验证切片保持 10M token，但每次只固定评估前 8 个微批。检查训练文件至少 40,000,000 字节，验证文件至少 20,000,000 字节。默认 `--tiny` 的文件名不同，且 2M 训练 token 不够跑完本实验。以下用微批 8、累积 16 次，显存足够时可统一改为 32 和 4，或 64 和 2。

```powershell
$tag = Get-Date -Format yyyyMMdd_HHmmss
foreach ($opt in 'mars','soap') {
    foreach ($lr in '0.001','0.004','0.016') {
        python train.py --config data/pilot_19m.yaml --device cuda --no-compile --micro-batch-size 8 --grad-accum-steps 16 --optimizer $opt --lr $lr --wd 0.1 --run-name "${tag}_${opt}_lr${lr}"
        if ($LASTEXITCODE -ne 0) { throw "请先排查训练报错 $opt $lr" }
    }
}
Get-ChildItem "data/pilot_runs/${tag}_*/metrics.csv" | ForEach-Object {
    $last = Import-Csv $_.FullName | Select-Object -Last 1
    [PSCustomObject]@{Run=$_.Directory.Name; Step=$last.step; ValLoss=$last.val_loss; PPL=$last.val_ppl}
} | Format-Table
```

- 先确认运行完成到 300 步且 loss 有限。NaN、过早停止、进程异常分别记录。OOM 应先调整微批并等比例增加梯度累积。
- 只看这三点无法确定最优值。补测 0.002 和 0.008，若最低损失仍在边界，向该方向减半或翻倍，直到两侧都更差或高侧明确发散。以每次完整衰减后的 val_loss 作比较。
- 若相邻配置差异很小，保留多个候选做长跑。0.005 是项目采纳新参数的改善阈值，不能当成统计显著性的证明。
- 固定候选 LR 再扫 WD，MARS 继续扫 gamma。SOAP 主实验固定 f=10，f=5/20/50 只用于额外消融。改完其他参数后，在相同条件下复测 0.7 和 1.4 倍 LR。有明显改善就回到新中心复查其余坐标。

## 3. 正式搜索

正式数据用 `python data/prepare_data.py --config configs/base_19m.yaml` 准备，或用全组一致的正式文件。不要用试跑切片覆盖正式数据。正式硬件、编译选项、验证集批数和时间点均按协议恢复。

```powershell
python scripts/run_sweep.py --optimizer mars
python scripts/run_sweep.py --optimizer soap
```

当前脚本依次扫描每个坐标一遍。边界告警后要手动扩网，不能单凭日志中的 OK 判断已经得到局部最优。默认运行名不含步数、固定超参或代码版本，建议每个新预算使用独立工作目录或通过 `train.py --run-name` 单独复核。仅修改 `--results-dir` 不会改变训练器的输出目录。不要混用 2,000 和 6,000 步的缓存。完整 6,000 步的最终 val_loss 用于选优，第 3,000 步只做中期对比。

## 4. 实现约定和引用

- [MARS 原文 Algorithm 2、Remark 3.3](https://arxiv.org/abs/2411.10438)。使用工程近似，首步直接取输入梯度，后续以本轮和上一轮梯度差做修正。训练器先做统一的全局梯度裁剪，优化器再对所有参数拼接意义下的修正方向做全局 L2 裁剪。两种矩均由裁剪后的修正方向更新。缓存的是修正前的输入梯度。
- [SOAP 原文 Algorithms 3–4](https://arxiv.org/abs/2409.11321)。首步用当前梯度初始化左右统计矩阵和特征基，同一步也做参数更新。后续先在旧基中完成更新，再滚动统计并定期做幂迭代和 QR。动量始终在原空间，投影二阶矩跟随特征方向排序重排，未存储完整协方差。Embedding、输出头、RMSNorm 及任一维超过上限的矩阵使用 AdamW 规则。
- 两者都使用偏差修正、当前调度学习率和解耦权重衰减。RMSNorm 不衰减。两个优化器均按论文公式独立编写，未复制第三方实现。
