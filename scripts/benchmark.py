"""同卡性能标定脚本：在同一张 GPU 上统一测量各优化器的显存与耗时（遵循 docs/PROTOCOL.md）。"""

import argparse
import copy
import csv
import gc
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml

# 把项目根目录加入 Python 模块搜索路径，确保能导入 src/ 下的模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.transformer import LlamaForCausalLM, ModelConfig
from src.optimizers import build_optimizer
from src.utils.profiler import (
    StepProfiler,
    get_peak_memory_mb,
    measure_optimizer_state_mem_mb,
    reset_peak_memory,
)

# 默认要测的全部 6 个优化器
ALL_OPTIMIZERS = ["adamw", "adam_mini", "mars", "soap", "muon", "scion"]

# docs/PROTOCOL.md 中 19.27M 完整模型的 FP32 优化器状态理论显存（MB）
THEORETICAL_OPT_MEM_MB = {
    "scion": 270.0,
    "adam_mini": 270.5,
    "muon": 466.6,
    "adamw": 540.1,
    "mars": 810.1,
    "soap": 944.3,
}


def build_bench_config(
    base_config_path,
    sweeps_config_path,
    optimizer_name,
    micro_batch_size=None,
    grad_accum_steps=None,
    no_compile=False,
    smoke_test=False,
):
    """合并基础配置与该优化器的默认超参，生成供 benchmark 使用的配置字典。"""
    with open(base_config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)

    # 从 sweeps.yaml 读取该优化器的专属默认超参（如 MARS 的 gamma、SOAP 的 f 等）
    with open(sweeps_config_path, "r", encoding="utf-8") as f:
        sweeps_cfg = yaml.safe_load(f) or {}

    opt_defaults = sweeps_cfg.get("optimizers", {}).get(optimizer_name, {}).get("defaults")
    if opt_defaults is not None:
        merged_opt = copy.deepcopy(opt_defaults)
        merged_opt["name"] = optimizer_name
        cfg["optimizer"] = merged_opt
    else:
        cfg["optimizer"]["name"] = optimizer_name

    # 可选覆盖 batch 大小或编译开关
    if micro_batch_size is not None:
        cfg["train"]["micro_batch_size"] = micro_batch_size
    if grad_accum_steps is not None:
        cfg["train"]["grad_accum_steps"] = grad_accum_steps
    if no_compile:
        cfg["hardware"]["compile"] = False

    # 冒烟测试模式：缩小模型，几秒内在 CPU/小显存卡上走通全链路
    if smoke_test:
        cfg["model"].update({
            "vocab_size": 1024,
            "d_model": 64,
            "n_layers": 2,
            "n_heads": 4,
            "d_ff": 128,
            "seq_len": 32,
        })
        cfg["train"]["micro_batch_size"] = 2
        cfg["train"]["grad_accum_steps"] = 1
        cfg["hardware"]["compile"] = False

    return cfg


def benchmark_one_optimizer(cfg, device, warmup_steps=50, measure_steps=50):
    """在指定设备上测试单个优化器的显存与耗时，返回指标字典。"""
    # 1. 固定种子并清空历史显存统计，确保起点绝对干净
    seed = int(cfg["experiment"].get("seed", 42))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
    reset_peak_memory(device)

    raw_model = None
    model = None
    optimizer = None
    x = None
    y = None

    try:
        # 2. 构造模型（与 train.py 完全一致）
        m_cfg = ModelConfig(**{k: v for k, v in cfg["model"].items() if k != "arch"})
        raw_model = LlamaForCausalLM(m_cfg).to(device)
        model = raw_model
        if bool(cfg["hardware"].get("compile", False)) and device.type == "cuda":
            model = torch.compile(raw_model)

        # 3. 构造优化器（注意传 raw_model，保持干净的参数名）
        optimizer = build_optimizer(raw_model, cfg)

        # 4. 配置混合精度上下文（CUDA 用 bf16，CPU 冒烟测试用 fp32）
        dtype_str = str(cfg["hardware"].get("dtype", "bfloat16")).lower()
        if device.type == "cuda" and dtype_str == "bfloat16":
            amp_ctx = lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        elif device.type == "cuda" and dtype_str == "float16":
            amp_ctx = lambda: torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        else:
            amp_ctx = nullcontext

        t_cfg = cfg["train"]
        micro_bsz = int(t_cfg["micro_batch_size"])
        grad_accum = int(t_cfg["grad_accum_steps"])
        max_grad_norm = float(t_cfg.get("max_grad_norm", 1.0))
        tokens_per_step = micro_bsz * grad_accum * m_cfg.seq_len

        # 5. 直接在目标设备上生成合成输入，排除磁盘/CPU 瓶颈
        x = torch.randint(0, m_cfg.vocab_size, (micro_bsz, m_cfg.seq_len), device=device)
        y = torch.randint(0, m_cfg.vocab_size, (micro_bsz, m_cfg.seq_len), device=device)

        # 6. 跑热身步 + 正式测量步
        total_steps = warmup_steps + measure_steps
        profiler = StepProfiler(device=device, warmup_steps=warmup_steps)
        model.train()

        for step in range(1, total_steps + 1):
            profiler.start_step()
            optimizer.zero_grad(set_to_none=True)

            for _ in range(grad_accum):
                with amp_ctx():
                    _, loss = model(x, y)
                    scaled_loss = loss / float(grad_accum)
                scaled_loss.backward()

            if max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_grad_norm)

            profiler.start_opt_step()
            optimizer.step()
            profiler.end_opt_step()
            profiler.end_step(step)

        # 7. 采集 4 个核心指标 + 吞吐量
        opt_state_mem_mb = measure_optimizer_state_mem_mb(optimizer)
        peak_mem_mb = get_peak_memory_mb(device)
        step_time_ms = profiler.avg_step_time_ms
        opt_step_ms = profiler.avg_opt_step_ms
        tokens_per_sec = (tokens_per_step / (step_time_ms / 1000.0)) if step_time_ms > 0 else 0.0

        return {
            "opt_state_mem_mb": opt_state_mem_mb,
            "peak_mem_mb": peak_mem_mb,
            "step_time_ms": step_time_ms,
            "opt_step_ms": opt_step_ms,
            "opt_pct": (opt_step_ms / step_time_ms * 100.0) if step_time_ms > 0 else 0.0,
            "tokens_per_sec": tokens_per_sec,
        }
    finally:
        # 无论成功还是报错，都彻底释放显存，避免污染下一个优化器的测量
        del model, raw_model, optimizer, x, y
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_all_benchmarks(
    base_config_path,
    sweeps_config_path,
    optimizers,
    device,
    warmup_steps=50,
    measure_steps=50,
    micro_batch_size=None,
    grad_accum_steps=None,
    no_compile=False,
    smoke_test=False,
):
    """依次测试列表中的所有优化器，收集指标并自动核验理论状态显存。"""
    rows = []

    for opt_name in optimizers:
        opt_name = opt_name.lower().strip()
        print(f"\n[Bench] 正在测试优化器: {opt_name} ...")

        cfg = build_bench_config(
            base_config_path=base_config_path,
            sweeps_config_path=sweeps_config_path,
            optimizer_name=opt_name,
            micro_batch_size=micro_batch_size,
            grad_accum_steps=grad_accum_steps,
            no_compile=no_compile,
            smoke_test=smoke_test,
        )

        row = {
            "optimizer": opt_name,
            "status": "ok",
            "opt_state_mem_mb": None,
            "expected_mem_mb": None if smoke_test else THEORETICAL_OPT_MEM_MB.get(opt_name),
            "mem_check": "N/A",
            "peak_mem_mb": None,
            "step_time_ms": None,
            "opt_step_ms": None,
            "opt_pct": None,
            "rel_step_time": None,
            "tokens_per_sec": None,
        }

        try:
            metrics = benchmark_one_optimizer(
                cfg=cfg,
                device=device,
                warmup_steps=warmup_steps,
                measure_steps=measure_steps,
            )
            row.update(metrics)

            # 完整 19.27M 模型下自动核验状态显存是否吻合理论值（容差 2%）
            expected_mem = row["expected_mem_mb"]
            if expected_mem is not None and expected_mem > 0:
                err_pct = abs(row["opt_state_mem_mb"] - expected_mem) / expected_mem * 100.0
                row["mem_check"] = "PASS" if err_pct <= 2.0 else f"WARN({err_pct:.1f}%)"

            print(
                f"  -> state_mem={row['opt_state_mem_mb']:.1f}MB ({row['mem_check']}) | "
                f"peak={row['peak_mem_mb']:.1f}MB | step={row['step_time_ms']:.2f}ms "
                f"(opt={row['opt_step_ms']:.2f}ms, {row['opt_pct']:.1f}%)"
            )

        except NotImplementedError:
            row["status"] = "not_implemented"
            print(f"  [Skip] 优化器 '{opt_name}' 尚未实现接入，跳过。")
        except Exception as e:
            row["status"] = f"error: {type(e).__name__}"
            print(f"  [Error] 优化器 '{opt_name}' 测试失败: {e}")

        rows.append(row)

    # 如果 adamw 成功运行，计算各优化器相对 AdamW 的单步耗时倍率
    adamw_time = None
    for r in rows:
        if r["optimizer"] == "adamw" and r["status"] == "ok" and r["step_time_ms"]:
            adamw_time = r["step_time_ms"]
            break

    if adamw_time is not None:
        for r in rows:
            if r["status"] == "ok" and r["step_time_ms"] is not None:
                r["rel_step_time"] = r["step_time_ms"] / adamw_time

    return rows


def _fmt(val, fmt_str, fallback="-"):
    return fallback if val is None else format(val, fmt_str)


def print_summary_table(rows, gpu_name):
    """在终端打印整齐的横向对比表。"""
    print(f"\n================ 同卡性能标定汇总（设备: {gpu_name}）================")
    header = (
        f"{'Optimizer':<11} {'Status':<16} {'StateMB':>8} {'TheoryMB':>9} "
        f"{'Check':>8} {'PeakMB':>8} {'StepMs':>8} {'OptMs':>7} {'Opt%':>6} {'RelTime':>8} {'Tok/s':>9}"
    )
    print(header)
    print("-" * len(header))

    for r in rows:
        rel_str = "-" if r["rel_step_time"] is None else f"{r['rel_step_time']:.2f}x"
        print(
            f"{r['optimizer']:<11} "
            f"{r['status']:<16} "
            f"{_fmt(r['opt_state_mem_mb'], '.1f'):>8} "
            f"{_fmt(r['expected_mem_mb'], '.1f'):>9} "
            f"{str(r['mem_check']):>8} "
            f"{_fmt(r['peak_mem_mb'], '.1f'):>8} "
            f"{_fmt(r['step_time_ms'], '.2f'):>8} "
            f"{_fmt(r['opt_step_ms'], '.2f'):>7} "
            f"{_fmt(r['opt_pct'], '.1f'):>6} "
            f"{rel_str:>8} "
            f"{_fmt(r['tokens_per_sec'], '.0f'):>9}"
        )
    print("=" * len(header))


def save_benchmark_csv(rows, output_path):
    """将标定结果保存为 CSV，方便 analysis/ 直接读取画图与制表。"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "optimizer",
        "status",
        "opt_state_mem_mb",
        "expected_mem_mb",
        "mem_check",
        "peak_mem_mb",
        "step_time_ms",
        "opt_step_ms",
        "opt_pct",
        "rel_step_time",
        "tokens_per_sec",
    ]
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            formatted = {}
            for k in fieldnames:
                v = r.get(k)
                if isinstance(v, float):
                    formatted[k] = f"{v:.4f}"
                elif v is None:
                    formatted[k] = ""
                else:
                    formatted[k] = v
            writer.writerow(formatted)

    print(f"\n[Saved] 同卡性能标定结果已保存至: {out}")


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def parse_args():
    parser = argparse.ArgumentParser(description="同卡性能标定脚本（统一测显存与耗时）")
    parser.add_argument("--config", type=str, default="configs/base_19m.yaml", help="基础 YAML 配置")
    parser.add_argument("--sweeps-config", type=str, default="configs/sweeps.yaml", help="优化器默认超参来源")
    parser.add_argument(
        "--optimizers",
        nargs="+",
        default=ALL_OPTIMIZERS,
        help="要测试的优化器列表（默认全部 6 个，尚未实现的会自动跳过）",
    )
    parser.add_argument("--warmup-steps", type=int, default=50, help="热身步数（默认 50，不计入耗时均值）")
    parser.add_argument("--measure-steps", type=int, default=50, help="正式计时步数（默认 50）")
    parser.add_argument("--micro-batch-size", type=int, default=None, help="可选：覆盖 micro_batch_size")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="可选：覆盖 grad_accum_steps")
    parser.add_argument("--no-compile", action="store_true", help="关闭 torch.compile")
    parser.add_argument("--device", type=str, default="auto", help="设备: auto / cuda / cpu")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="CSV 输出路径（默认 results/benchmark_summary.csv；smoke-test 默认 results/smoke_benchmark_summary.csv）",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="极速冒烟测试模式（迷你模型 + 2 步热身 + 3 步计时，几秒跑完）",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = resolve_device(args.device)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    warmup_steps = 2 if args.smoke_test else args.warmup_steps
    measure_steps = 3 if args.smoke_test else args.measure_steps

    print(
        f"[Info] 设备: {device} ({gpu_name}) | 优化器: {args.optimizers} | "
        f"warmup={warmup_steps}, measure={measure_steps} | smoke_test={args.smoke_test}"
    )

    rows = run_all_benchmarks(
        base_config_path=args.config,
        sweeps_config_path=args.sweeps_config,
        optimizers=args.optimizers,
        device=device,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        no_compile=args.no_compile,
        smoke_test=args.smoke_test,
    )

    print_summary_table(rows, gpu_name=gpu_name)

    default_out = "results/smoke_benchmark_summary.csv" if args.smoke_test else "results/benchmark_summary.csv"
    save_benchmark_csv(rows, args.output or default_out)


if __name__ == "__main__":
    main()

