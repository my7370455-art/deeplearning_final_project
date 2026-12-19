"""全组统一的训练、验证与基准测量主入口（严格遵循 docs/PROTOCOL.md）。

核心职责：
1. 固定随机种子、模型初始化、数据读取顺序与 Global Batch Size，确保 6 个优化器绝对公平对比；
2. 统一执行 BF16 混合精度、全局梯度裁剪、Warmup+Cosine 调度、发散早停；
3. 内置精确显存与耗时统计（opt_state_mem_mb, peak_mem_mb, step_time_ms, opt_step_ms）；
4. 自动输出标准化 config.json 与 11 列 metrics.csv 至 results/<run_name>/；
5. 内置 --smoke-test（迷你合成数据 10 步全链路自检）与 --verify-19m-mem（19.27M 模型显存口径自检）。

用法示例：
    # 1. 零数据、纯 CPU/GPU 极速冒烟测试（10 步验证全链路）
    python train.py --config configs/base_19m.yaml --optimizer adamw --smoke-test

    # 2. 校验 19.27M 完整模型参数量与优化器状态显存（1 步对照 PROTOCOL.md 理论表）
    python train.py --config configs/base_19m.yaml --optimizer adamw --verify-19m-mem

    # 3. 正式训练（云端 RTX 4090）
    python train.py --config configs/base_19m.yaml --optimizer adamw --lr 4e-3 --wd 0.1
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import yaml

from src.models.transformer import LlamaForCausalLM, ModelConfig
from src.optimizers import build_optimizer
from src.utils.logger import ExperimentLogger
from src.utils.profiler import (
    StepProfiler,
    get_peak_memory_mb,
    measure_optimizer_state_mem_mb,
    reset_peak_memory,
)
from src.utils.schedule import apply_lr_multiplier, get_lr_multiplier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="选题 1 统一训练与公平评测主程序")
    parser.add_argument("--config", type=str, default="configs/base_19m.yaml", help="基础 YAML 配置文件")
    parser.add_argument(
        "--sweeps-config",
        type=str,
        default="configs/sweeps.yaml",
        help="各优化器默认超参来源（切换 --optimizer 时自动补全专属默认值）",
    )
    parser.add_argument("--optimizer", type=str, default=None, help="优化器名称: adamw/adam_mini/mars/soap/muon/scion")
    parser.add_argument("--lr", type=float, default=None, help="覆盖主学习率")
    parser.add_argument("--wd", type=float, default=None, help="覆盖权重衰减 weight_decay")
    # 优化器专属超参透传（供独立坐标下降搜参与消融实验使用）
    parser.add_argument("--beta1", type=float, default=None, help="覆盖 Adam 类/SOAP/MARS 的 beta1")
    parser.add_argument("--beta2", type=float, default=None, help="覆盖 Adam 类/SOAP/MARS 的 beta2")
    parser.add_argument("--gamma", type=float, default=None, help="覆盖 MARS 方差缩减系数 gamma")
    parser.add_argument("--clip-c-norm", type=float, default=None, help="覆盖 MARS 修正梯度裁剪阈值 clip_c_norm")
    parser.add_argument("--precond-freq", type=int, default=None, help="覆盖 SOAP 特征基更新周期 precondition_frequency")
    parser.add_argument("--shampoo-beta", type=float, default=None, help="覆盖 SOAP 的 shampoo_beta")
    parser.add_argument("--momentum", type=float, default=None, help="覆盖 Muon / Scion 动量系数")
    parser.add_argument("--ns-steps", type=int, default=None, help="覆盖 Muon / Scion Newton-Schulz 迭代步数")
    parser.add_argument("--rms-scale", type=float, default=None, help="覆盖 Muon RMS 对齐缩放系数")
    parser.add_argument("--lr-emb-head", type=float, default=None, help="覆盖 Scion 首尾层学习率 lr_emb_head")
    parser.add_argument("--emb-norm", type=str, default=None, help="覆盖 Scion Embedding 范数 (colnorm/sign)")
    parser.add_argument("--head-norm", type=str, default=None, help="覆盖 Scion LM Head 范数 (sign/rownorm)")

    parser.add_argument("--total-steps", type=int, default=None, help="覆盖总训练步数")
    parser.add_argument("--micro-batch-size", type=int, default=None, help="覆盖 micro_batch_size")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="覆盖 grad_accum_steps")
    parser.add_argument("--device", type=str, default="auto", help="设备: auto / cuda / cpu")
    parser.add_argument("--no-compile", action="store_true", help="关闭 torch.compile")
    parser.add_argument("--run-name", type=str, default=None, help="自定义 results/ 下的输出子目录名")
    parser.add_argument("--smoke-test", action="store_true", help="迷你合成数据 10 步全链路冒烟测试（无需下载数据）")
    parser.add_argument("--verify-19m-mem", action="store_true", help="完整 19.27M 模型跑 1 步校验参数量与状态显存")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


class MemmapTokenStream:
    """确定性顺序读取 uint16 二进制 token 文件的零拷贝流，保证所有优化器看到完全一致的数据序列。"""

    def __init__(self, bin_path: str | Path, seq_len: int) -> None:
        path = Path(bin_path)
        if not path.exists():
            raise FileNotFoundError(
                f"找不到预处理数据文件: {path}。请先运行 `python data/prepare_data.py` 生成 .bin 文件，"
                f"或使用 `--smoke-test` 进行合成数据冒烟测试。"
            )
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        # 每条样本需要 seq_len + 1 个连续 token（x 为前 seq_len，y 右移 1 位）
        self.num_seqs = (len(self.data) - 1) // seq_len
        if self.num_seqs <= 0:
            raise ValueError(f"数据文件 {path} 长度不足以构成一条长度为 {seq_len} 的样本")
        self.cursor = 0

    def next_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((batch_size, self.seq_len), dtype=np.int64)
        for i in range(batch_size):
            idx = self.cursor % self.num_seqs
            start = idx * self.seq_len
            chunk = self.data[start : start + self.seq_len + 1]
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]
            self.cursor += 1
        x_t = torch.from_numpy(xs).to(device, non_blocking=(device.type == "cuda"))
        y_t = torch.from_numpy(ys).to(device, non_blocking=(device.type == "cuda"))
        return x_t, y_t

    def fixed_batch(self, batch_idx: int, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """按固定下标读取验证集 batch，确保每次评估完全基于同一切片。"""
        xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((batch_size, self.seq_len), dtype=np.int64)
        base = batch_idx * batch_size
        for i in range(batch_size):
            idx = (base + i) % self.num_seqs
            start = idx * self.seq_len
            chunk = self.data[start : start + self.seq_len + 1]
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]
        x_t = torch.from_numpy(xs).to(device, non_blocking=(device.type == "cuda"))
        y_t = torch.from_numpy(ys).to(device, non_blocking=(device.type == "cuda"))
        return x_t, y_t


class SyntheticTokenStream:
    """合成随机数据流（仅用于 --smoke-test 与 --verify-19m-mem，确保可复现且零数据依赖）。"""

    def __init__(self, vocab_size: int, seq_len: int, seed: int = 1234) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.gen = torch.Generator().manual_seed(seed)

    def next_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = torch.randint(0, self.vocab_size, (batch_size, self.seq_len + 1), generator=self.gen)
        return tokens[:, :-1].to(device), tokens[:, 1:].to(device)

    def fixed_batch(self, batch_idx: int, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(9999 + batch_idx)
        tokens = torch.randint(0, self.vocab_size, (batch_size, self.seq_len + 1), generator=g)
        return tokens[:, :-1].to(device), tokens[:, 1:].to(device)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_stream: Any,
    eval_batches: int,
    micro_batch_size: int,
    device: torch.device,
    amp_ctx: Any,
) -> Tuple[float, float]:
    """在固定前 eval_batches 个验证集切片上计算平均交叉熵 Loss（nat）与困惑度 PPL。"""
    model.eval()
    total_loss = 0.0
    for b in range(eval_batches):
        x, y = val_stream.fixed_batch(b, micro_batch_size, device)
        with amp_ctx():
            _, loss = model(x, y)
        total_loss += float(loss.item())
    model.train()
    val_loss = total_loss / float(eval_batches)
    val_ppl = math.exp(min(val_loss, 20.0))  # 防止极端发散时 exp 溢出
    return val_loss, val_ppl


def load_and_override_config(args: argparse.Namespace) -> Dict[str, Any]:
    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg = copy.deepcopy(cfg)

    target_opt = (args.optimizer or cfg["optimizer"]["name"]).lower().strip()
    # 若指定优化器在 sweeps.yaml 中存在 defaults，先以该优化器官方默认超参重置 optimizer 块，
    # 避免切换优化器时残留 base_19m.yaml 中 AdamW 的 lr / beta1 等字段。
    sweeps_path = Path(args.sweeps_config) if args.sweeps_config else None
    if sweeps_path is not None and sweeps_path.exists():
        with sweeps_path.open("r", encoding="utf-8") as sfh:
            sweeps_cfg = yaml.safe_load(sfh) or {}
        opt_defaults = sweeps_cfg.get("optimizers", {}).get(target_opt, {}).get("defaults")
        if opt_defaults is not None:
            merged_opt = copy.deepcopy(opt_defaults)
            merged_opt["name"] = target_opt
            cfg["optimizer"] = merged_opt
        else:
            cfg["optimizer"]["name"] = target_opt
    else:
        cfg["optimizer"]["name"] = target_opt

    # 显式命令行覆盖（优先级最高）
    opt_cfg = cfg["optimizer"]
    if args.lr is not None:
        opt_cfg["lr"] = args.lr
    if args.wd is not None:
        opt_cfg["weight_decay"] = args.wd
    if args.beta1 is not None:
        opt_cfg["beta1"] = args.beta1
    if args.beta2 is not None:
        opt_cfg["beta2"] = args.beta2
    if args.gamma is not None:
        opt_cfg["gamma"] = args.gamma
    if args.clip_c_norm is not None:
        opt_cfg["clip_c_norm"] = args.clip_c_norm
    if args.precond_freq is not None:
        opt_cfg["precondition_frequency"] = args.precond_freq
    if args.shampoo_beta is not None:
        opt_cfg["shampoo_beta"] = args.shampoo_beta
    if args.momentum is not None:
        opt_cfg["momentum"] = args.momentum
    if args.ns_steps is not None:
        opt_cfg["ns_steps"] = args.ns_steps
    if args.rms_scale is not None:
        opt_cfg["rms_scale"] = args.rms_scale
    if args.lr_emb_head is not None:
        opt_cfg["lr_emb_head"] = args.lr_emb_head
    if args.emb_norm is not None:
        opt_cfg["emb_norm"] = args.emb_norm
    if args.head_norm is not None:
        opt_cfg["head_norm"] = args.head_norm

    if args.total_steps is not None:
        cfg["train"]["total_steps"] = args.total_steps
    if args.micro_batch_size is not None:
        cfg["train"]["micro_batch_size"] = args.micro_batch_size
    if args.grad_accum_steps is not None:
        cfg["train"]["grad_accum_steps"] = args.grad_accum_steps
    if args.no_compile:
        cfg["hardware"]["compile"] = False

    if args.smoke_test:
        # 迷你配置：零数据下载、几秒跑完 10 步全链路（含 warmup、衰减、两次 eval 和 CSV 落盘）
        cfg["model"].update(
            {
                "vocab_size": 1024,
                "d_model": 64,
                "n_layers": 2,
                "n_heads": 4,
                "d_ff": 128,
                "seq_len": 32,
            }
        )
        cfg["train"].update(
            {
                "micro_batch_size": 2,
                "grad_accum_steps": 2,
                "total_steps": 10,
                "warmup_steps": 2,
            }
        )
        cfg["eval_and_log"].update(
            {
                "eval_interval": 5,
                "eval_batches": 2,
                "log_interval": 2,
                "profile_warmup_steps": 2,
            }
        )
        cfg["hardware"]["compile"] = False

    if args.verify_19m_mem:
        # 保留完整的 19.27M 模型结构，仅跑 1 步合成数据以精确核验参数量、真实更新与状态显存
        cfg["train"].update(
            {
                "micro_batch_size": 2,
                "grad_accum_steps": 1,
                "total_steps": 1,
                "warmup_steps": 0,
                "lr_schedule": "constant",
            }
        )
        cfg["eval_and_log"].update(
            {
                "eval_interval": 1,
                "eval_batches": 1,
                "log_interval": 1,
                "profile_warmup_steps": 0,
            }
        )
        cfg["hardware"]["compile"] = False

    return cfg


def main() -> None:
    args = parse_args()
    cfg = load_and_override_config(args)
    device = resolve_device(args.device)

    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)

    # 1. 构建模型并核验非嵌入参数量
    m_cfg = ModelConfig(**{k: v for k, v in cfg["model"].items() if k != "arch"})
    raw_model = LlamaForCausalLM(m_cfg).to(device)
    param_stats = raw_model.count_parameters()

    print(
        f"[Model] total={param_stats['total_params']:,} ({param_stats['total_params']/1e6:.2f}M) | "
        f"non_emb={param_stats['non_embedding_params']:,} ({param_stats['non_embedding_params']/1e6:.2f}M) | "
        f"hidden_2d={param_stats['hidden_2d_params']:,} | norm_1d={param_stats['norm_1d_params']:,}"
    )
    if not args.smoke_test and param_stats["non_embedding_params"] < 10_000_000:
        raise ValueError("课程硬性要求预训练模型不含 Embedding/Output 至少 10M 参数，请检查 model 配置！")

    # 2. 可选 torch.compile（全组在正式实验中须保持同一开关）
    model: torch.nn.Module = raw_model
    if bool(cfg["hardware"].get("compile", False)) and device.type == "cuda":
        print("[Compile] 正在启用 torch.compile(model)...")
        model = torch.compile(raw_model)

    # 3. 混合精度上下文（仅 CUDA 上启用 BF16/FP16 autocast，CPU 冒烟测试使用 FP32）
    dtype_str = str(cfg["hardware"].get("dtype", "bfloat16")).lower()
    if device.type == "cuda" and dtype_str == "bfloat16":
        amp_ctx = lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    elif device.type == "cuda" and dtype_str == "float16":
        amp_ctx = lambda: torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    else:
        amp_ctx = nullcontext

    # 4. 统一构造优化器（注意传入 raw_model 以保持干净的参数名，与 compiled model 共享底层参数张量）
    optimizer = build_optimizer(raw_model, cfg)

    # 5. 准备数据流
    if args.smoke_test or args.verify_19m_mem:
        train_stream: Any = SyntheticTokenStream(m_cfg.vocab_size, m_cfg.seq_len, seed=seed)
        val_stream: Any = SyntheticTokenStream(m_cfg.vocab_size, m_cfg.seq_len, seed=seed + 1)
    else:
        train_stream = MemmapTokenStream(cfg["data"]["train_bin"], m_cfg.seq_len)
        val_stream = MemmapTokenStream(cfg["data"]["val_bin"], m_cfg.seq_len)

    # 6. 初始化日志器与性能统计器
    opt_cfg = cfg["optimizer"]
    opt_name = opt_cfg["name"]
    lr_val = opt_cfg["lr"]
    wd_val = opt_cfg["weight_decay"]
    default_run_name = f"{opt_name}_lr{lr_val:g}_wd{wd_val:g}"
    if opt_name == "mars" and "gamma" in opt_cfg:
        default_run_name += f"_g{float(opt_cfg['gamma']):g}"
    elif opt_name == "soap" and "precondition_frequency" in opt_cfg:
        default_run_name += f"_f{int(opt_cfg['precondition_frequency'])}"
    elif opt_name == "scion" and "lr_emb_head" in opt_cfg:
        default_run_name += f"_lreh{float(opt_cfg['lr_emb_head']):g}"
    if args.smoke_test:
        default_run_name = f"smoke_{default_run_name}"
    elif args.verify_19m_mem:
        default_run_name = f"verify19m_{default_run_name}"
    run_name = args.run_name or default_run_name

    logger = None
    if not args.verify_19m_mem:
        run_dir = Path(cfg["experiment"]["output_dir"]) / run_name
        logger = ExperimentLogger(run_dir=run_dir, config=cfg, param_stats=param_stats, device=device)
        print(f"[Log] 实验日志输出目录: {run_dir}")

    t_cfg = cfg["train"]
    e_cfg = cfg["eval_and_log"]
    micro_bsz = int(t_cfg["micro_batch_size"])
    grad_accum = int(t_cfg["grad_accum_steps"])
    total_steps = int(t_cfg["total_steps"])
    warmup_steps = int(t_cfg["warmup_steps"])
    lr_schedule = str(t_cfg["lr_schedule"])
    min_lr_ratio = float(t_cfg["min_lr_ratio"])
    max_grad_norm = float(t_cfg["max_grad_norm"])

    eval_interval = int(e_cfg["eval_interval"])
    eval_batches = int(e_cfg["eval_batches"])
    log_interval = int(e_cfg["log_interval"])
    early_stop_loss = float(e_cfg.get("early_stop_loss", 12.0))

    tokens_per_step = micro_bsz * grad_accum * m_cfg.seq_len
    print(
        f"[Train] device={device} | opt={opt_name} | lr={lr_val:g} | wd={wd_val:g} | "
        f"tokens/step={tokens_per_step:,} | total_steps={total_steps:,} "
        f"({total_steps * tokens_per_step / 1e6:.2f}M tokens)"
    )

    profiler = StepProfiler(device=device, warmup_steps=int(e_cfg.get("profile_warmup_steps", 50)))
    reset_peak_memory(device)
    wall_start = time.perf_counter()

    mid_step = total_steps // 2
    mid_summary: Tuple[float, float] | None = None
    final_summary: Tuple[float, float] | None = None

    model.train()
    for step in range(1, total_steps + 1):
        mult = get_lr_multiplier(
            step=step,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            schedule=lr_schedule,
            min_lr_ratio=min_lr_ratio,
        )
        cur_lr = apply_lr_multiplier(optimizer, mult)

        profiler.start_step()
        optimizer.zero_grad(set_to_none=True)

        accum_loss = 0.0
        for _ in range(grad_accum):
            x, y = train_stream.next_batch(micro_bsz, device)
            with amp_ctx():
                _, loss = model(x, y)
                scaled_loss = loss / float(grad_accum)
            scaled_loss.backward()
            accum_loss += float(loss.item()) / float(grad_accum)

        if max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_grad_norm)

        profiler.start_opt_step()
        optimizer.step()
        profiler.end_opt_step()
        profiler.end_step(step)

        # 发散早停检查（节省搜参机时）
        if math.isnan(accum_loss) or math.isinf(accum_loss) or (step > warmup_steps and accum_loss > early_stop_loss):
            print(f"[EarlyStop] step={step} 训练发散 (train_loss={accum_loss:.4f})，提前终止。")
            break

        if step % log_interval == 0 or step == 1 or step == total_steps:
            print(
                f"step {step:5d}/{total_steps} | lr={cur_lr:.2e} | train_loss={accum_loss:.4f} | "
                f"step={profiler.avg_step_time_ms:.1f}ms (opt={profiler.avg_opt_step_ms:.2f}ms)"
            )

        # 定期评估并落盘 CSV（包含精确 50% 中期节点和 100% 末期节点）
        if step % eval_interval == 0 or step == mid_step or step == total_steps:
            opt_state_mem_mb = measure_optimizer_state_mem_mb(optimizer)
            peak_mem_mb = get_peak_memory_mb(device)
            wall_time_s = time.perf_counter() - wall_start

            val_loss, val_ppl = evaluate(
                model=model,
                val_stream=val_stream,
                eval_batches=eval_batches,
                micro_batch_size=micro_bsz,
                device=device,
                amp_ctx=amp_ctx,
            )

            if step == mid_step:
                mid_summary = (val_loss, val_ppl)
            if step == total_steps:
                final_summary = (val_loss, val_ppl)

            print(
                f"  [Eval @ step {step}] val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f} | "
                f"opt_state={opt_state_mem_mb:.1f}MB | peak_mem={peak_mem_mb:.1f}MB | wall={wall_time_s:.1f}s"
            )

            if logger is not None:
                logger.log_metrics(
                    {
                        "step": step,
                        "tokens_seen": step * tokens_per_step,
                        "wall_time_s": wall_time_s,
                        "step_time_ms": profiler.avg_step_time_ms,
                        "opt_step_ms": profiler.avg_opt_step_ms,
                        "lr": cur_lr,
                        "train_loss": accum_loss,
                        "val_loss": val_loss,
                        "val_ppl": val_ppl,
                        "opt_state_mem_mb": opt_state_mem_mb,
                        "peak_mem_mb": peak_mem_mb,
                    }
                )

    # 结束汇总打印
    final_opt_mem = measure_optimizer_state_mem_mb(optimizer)
    print("\n================ 运行汇总 ================")
    print(f"优化器: {opt_name} | 状态显存: {final_opt_mem:.1f} MB | 峰值显存: {get_peak_memory_mb(device):.1f} MB")
    print(f"平均单步耗时: {profiler.avg_step_time_ms:.2f} ms | 纯优化器耗时: {profiler.avg_opt_step_ms:.2f} ms")
    if mid_summary is not None:
        print(f"中期快照 (step={mid_step}): val_loss={mid_summary[0]:.4f}, val_ppl={mid_summary[1]:.2f}")
    if final_summary is not None:
        print(f"末期快照 (step={total_steps}): val_loss={final_summary[0]:.4f}, val_ppl={final_summary[1]:.2f}")
    print("==========================================")


if __name__ == "__main__":
    main()
