"""批量坐标下降超参搜索脚本（遵循 docs/PROTOCOL.md 与 configs/sweeps.yaml）。"""

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import yaml

# sweeps.yaml 里的参数名 -> train.py 的命令行参数名
PARAM_TO_CLI = {
    "lr": "--lr",
    "weight_decay": "--wd",
    "beta1": "--beta1",
    "beta2": "--beta2",
    "gamma": "--gamma",
    "clip_c_norm": "--clip-c-norm",
    "precondition_frequency": "--precond-freq",
    "shampoo_beta": "--shampoo-beta",
    "momentum": "--momentum",
    "ns_steps": "--ns-steps",
    "rms_scale": "--rms-scale",
    "lr_emb_head": "--lr-emb-head",
    "emb_norm": "--emb-norm",
    "head_norm": "--head-norm",
}


def load_sweep_config(sweeps_path, optimizer_name):
    """read sweeps.yaml and return the appointed optimizer's sweep config"""
    with open(sweeps_path, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    all_optimizers = full_cfg["optimizers"]
    if optimizer_name not in all_optimizers:
        valid_names = list(all_optimizers.keys())
        raise ValueError(f"Cannot find optimizer {optimizer_name}, available optimizers are: {valid_names}")

    opt_cfg = all_optimizers[optimizer_name]
    protocol = full_cfg.get("search_protocol", {})

    return {
        "base_config": full_cfg["base_config"],
        "sweep_steps": protocol.get("sweep_steps", 6000),
        "improvement_threshold": protocol.get("improvement_threshold", 0.005),
        "defaults": dict(opt_cfg["defaults"]),
        "coordinate_order": list(opt_cfg.get("coordinate_order", [])),
        "grid": opt_cfg["grid"],
    }


def make_run_name(optimizer_name, params, coordinate_order, smoke_test=False):
    """根据当前搜索的超参生成唯一的实验目录名，例如 sweep_adamw_lr0.004_wd0.1。"""
    prefix = "smoke_sweep" if smoke_test else "sweep"
    parts = [prefix, optimizer_name]
    for key in coordinate_order:
        val = params[key]
        val_str = f"{val:g}" if isinstance(val, (int, float)) else str(val)
        parts.append(f"{key}{val_str}")
    return "_".join(parts)


def build_train_command(base_config, optimizer_name, params, run_name, total_steps=None, smoke_test=False):
    """把参数字典拼成 subprocess 可执行的命令列表。"""
    cmd = [
        sys.executable,
        "train.py",
        "--config", str(base_config),
        "--optimizer", str(optimizer_name),
        "--run-name", str(run_name),
    ]

    for key, val in params.items():
        if key in PARAM_TO_CLI:
            cmd.extend([PARAM_TO_CLI[key], str(val)])

    if smoke_test:
        cmd.append("--smoke-test")
    elif total_steps is not None:
        cmd.extend(["--total-steps", str(total_steps)])

    return cmd


def run_training(cmd):
    """真正执行 train.py 命令，返回退出码（0 表示正常结束，非 0 表示出错）。"""
    print("\n[Run] 正在执行命令：")
    print(" ", " ".join(cmd))
    result = subprocess.run(cmd)
    return result.returncode


def read_final_val_loss(results_dir, run_name, expected_steps):
    """读取已完成实验的最终 val_loss；如果文件不存在、未跑满步数或为 NaN，返回 None。"""
    csv_path = Path(results_dir) / run_name / "metrics.csv"
    if not csv_path.exists():
        return None

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return None

    last_row = rows[-1]
    try:
        last_step = int(last_row["step"])
        val_loss = float(last_row["val_loss"])
    except (KeyError, ValueError):
        return None

    # 必须跑满目标步数，且 val_loss 是正常有限数值（不是 NaN/inf）
    if last_step < expected_steps or not math.isfinite(val_loss):
        return None

    return val_loss


def evaluate_candidate(
    base_config,
    optimizer_name,
    params,
    coordinate_order,
    total_steps,
    results_dir="results",
    smoke_test=False,
):
    """评估一组超参：已跑完则直接复用结果，否则调用 train.py 并读取最终 val_loss。"""
    expected_steps = 10 if smoke_test else total_steps
    run_name = make_run_name(optimizer_name, params, coordinate_order, smoke_test=smoke_test)

    # 1. 先检查之前是否已经完整跑过
    cached_loss = read_final_val_loss(results_dir, run_name, expected_steps)
    if cached_loss is not None:
        print(f"[Skip] 已有完整结果 {run_name} -> val_loss = {cached_loss:.4f}")
        return run_name, cached_loss, "cached"

    # 2. 没跑过则拼命令并执行训练
    cmd = build_train_command(
        base_config=base_config,
        optimizer_name=optimizer_name,
        params=params,
        run_name=run_name,
        total_steps=total_steps,
        smoke_test=smoke_test,
    )
    returncode = run_training(cmd)

    # 3. 训练结束后读取成绩；若失败或发散早停，记为无穷大 inf
    if returncode != 0:
        print(f"[Fail] {run_name} 运行异常 (returncode={returncode})，记为 inf")
        return run_name, float("inf"), "failed"

    val_loss = read_final_val_loss(results_dir, run_name, expected_steps)
    if val_loss is None:
        print(f"[Diverged] {run_name} 未跑满 {expected_steps} 步或发散，记为 inf")
        return run_name, float("inf"), "diverged"

    return run_name, val_loss, "ok"


def run_coordinate_descent(
    sweep_cfg,
    optimizer_name,
    total_steps=None,
    results_dir="results",
    smoke_test=False,
):
    """执行逐维坐标下降超参搜索，返回最终最优超参、最优 val_loss 和完整搜索记录。"""
    base_config = sweep_cfg["base_config"]
    steps = total_steps if total_steps is not None else sweep_cfg["sweep_steps"]
    threshold = sweep_cfg["improvement_threshold"]
    coordinate_order = sweep_cfg["coordinate_order"]
    grid = sweep_cfg["grid"]

    # 当前已锁定的最优超参（一开始等于 defaults）
    current_params = dict(sweep_cfg["defaults"])
    best_loss = float("inf")
    history = []

    for round_idx, param_name in enumerate(coordinate_order, start=1):
        candidates = grid[param_name]
        current_val = current_params[param_name]

        print(f"\n================ 第 {round_idx} 轮：搜索 {param_name} ================")
        print(f"候选值: {candidates} | 当前值: {current_val}")

        round_best_val = current_val
        round_best_loss = float("inf")
        baseline_loss = None  # 记录当前值在这一轮的成绩

        for val in candidates:
            trial_params = dict(current_params)
            trial_params[param_name] = val

            run_name, val_loss, status = evaluate_candidate(
                base_config=base_config,
                optimizer_name=optimizer_name,
                params=trial_params,
                coordinate_order=coordinate_order,
                total_steps=steps,
                results_dir=results_dir,
                smoke_test=smoke_test,
            )

            history.append({
                "round": round_idx,
                "param_name": param_name,
                "param_value": val,
                "run_name": run_name,
                "val_loss": val_loss if math.isfinite(val_loss) else None,
                "status": status,
                "params": {k: trial_params[k] for k in coordinate_order},
            })

            if val == current_val:
                baseline_loss = val_loss

            if val_loss < round_best_loss:
                round_best_loss = val_loss
                round_best_val = val

        # 决定本轮是否采纳新超参
        if not math.isfinite(round_best_loss):
            print(f"[Warn] 第 {round_idx} 轮所有候选值均发散或失败，保持 {param_name}={current_val}")
            continue

        # 基准成绩：优先用上一轮已锁定的 best_loss，第 1 轮则用默认值的成绩
        ref_loss = best_loss if math.isfinite(best_loss) else (
            baseline_loss if baseline_loss is not None else float("inf")
        )

        if round_best_val == current_val:
            best_loss = round_best_loss
            print(f"[Keep] {param_name}={current_val} 仍为本轮最优 (val_loss={best_loss:.4f})")
        elif ref_loss - round_best_loss >= threshold:
            print(
                f"[Update] {param_name}: {current_val} -> {round_best_val} "
                f"(val_loss: {ref_loss:.4f} -> {round_best_loss:.4f}，下降 {ref_loss - round_best_loss:.4f})"
            )
            current_params[param_name] = round_best_val
            best_loss = round_best_loss
        else:
            best_loss = ref_loss
            print(
                f"[Keep] {param_name}={round_best_val} ({round_best_loss:.4f}) 相比当前值 "
                f"{current_val} ({ref_loss:.4f}) 提升不足 {threshold}，保留原值"
            )

        # U 型碗底边界检查
        chosen_val = current_params[param_name]
        if chosen_val == candidates[0] and not (param_name == "weight_decay" and chosen_val == 0):
            print(f"[Boundary Warning] {param_name}={chosen_val} 落在网格最左边界！建议往更小方向 2x 外扩。")
        elif chosen_val == candidates[-1]:
            print(f"[Boundary Warning] {param_name}={chosen_val} 落在网格最右边界！建议往更大方向 2x 外扩。")
        else:
            print(f"[OK] {param_name}={chosen_val} 位于网格内部，已形成 U 型碗底。")

    return current_params, best_loss, history


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="批量坐标下降超参搜索脚本")
    parser.add_argument(
        "--optimizer",
        type=str,
        required=True,
        help="要搜参的优化器名称，如 adamw / adam_mini / mars / soap / muon / scion",
    )
    parser.add_argument(
        "--sweeps-config",
        type=str,
        default="configs/sweeps.yaml",
        help="超参搜索网格配置文件路径",
    )
    parser.add_argument(
        "--total-steps",
        type=int,
        default=None,
        help="可选：覆盖 sweeps.yaml 中的 sweep_steps（例如改为 2000 做快速粗筛）",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="实验日志输出目录（默认 results）",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="极速冒烟测试模式（每次仅跑 10 步迷你合成数据，用于验证脚本全链路）",
    )
    return parser.parse_args()


def save_summary(results_dir, optimizer_name, best_params, best_loss, history, smoke_test=False):
    """把搜索汇总保存为 JSON 文件，方便后续 analysis/ 画 U 型曲线。"""
    prefix = "smoke_sweep_summary" if smoke_test else "sweep_summary"
    out_path = Path(results_dir) / f"{prefix}_{optimizer_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "optimizer": optimizer_name,
        "best_val_loss": best_loss if math.isfinite(best_loss) else None,
        "best_params": best_params,
        "history": history,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\n[Saved] 搜参汇总已保存至: {out_path}")


def main():
    args = parse_args()

    # 1. 读取配置
    sweep_cfg = load_sweep_config(args.sweeps_config, args.optimizer)

    # 2. 执行坐标下降搜索
    best_params, best_loss, history = run_coordinate_descent(
        sweep_cfg=sweep_cfg,
        optimizer_name=args.optimizer,
        total_steps=args.total_steps,
        results_dir=args.results_dir,
        smoke_test=args.smoke_test,
    )

    # 3. 终端打印最终成绩单
    print("\n================ 搜参最终汇总 ================")
    print(f"优化器: {args.optimizer}")
    print(f"最优 val_loss: {best_loss:.4f}" if math.isfinite(best_loss) else "最优 val_loss: 全部失败/发散")
    for k in sweep_cfg["coordinate_order"]:
        print(f"  最优 {k} = {best_params[k]}")
    print("==============================================")

    # 4. 保存 JSON 汇总文件
    save_summary(
        results_dir=args.results_dir,
        optimizer_name=args.optimizer,
        best_params=best_params,
        best_loss=best_loss,
        history=history,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()

