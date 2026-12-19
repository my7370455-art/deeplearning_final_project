"""统一实验日志写出工具（严格遵循 docs/PROTOCOL.md Schema）。

每次实验在 results/<run_name>/ 下生成两个轻量级文件（均提交至 Git 供全组汇总画图）：
1. config.json : 合并后的完整配置、参数量统计、Git commit、GPU 型号与 PyTorch 版本；
2. metrics.csv : 固定 11 列表头，每次评估立即刷新落盘，防止断线丢数据。
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

METRICS_COLUMNS: List[str] = [
    "step",
    "tokens_seen",
    "wall_time_s",
    "step_time_ms",
    "opt_step_ms",
    "lr",
    "train_loss",
    "val_loss",
    "val_ppl",
    "opt_state_mem_mb",
    "peak_mem_mb",
]


def get_git_info() -> Dict[str, Any]:
    """自动采集当前 Git commit hash 与工作区是否干净，保证实验可追溯。"""
    info: Dict[str, Any] = {"commit": "unknown", "dirty": None}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        info["commit"] = commit
        info["dirty"] = bool(status)
    except Exception:
        pass
    return info


def get_runtime_env(device: Any = None) -> Dict[str, Any]:
    """采集当前运行环境元数据（PyTorch 版本、GPU 型号等）。"""
    env: Dict[str, Any] = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "git": get_git_info(),
        "torch_version": "unavailable",
        "device": str(device) if device is not None else "unknown",
        "gpu_name": "cpu",
    }
    try:
        import torch

        env["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            env["gpu_name"] = torch.cuda.get_device_name(0)
            env["cuda_version"] = torch.version.cuda
    except ImportError:
        pass
    return env


class ExperimentLogger:
    """负责写出 config.json 与固定表头 metrics.csv 的统一日志器。"""

    def __init__(
        self,
        run_dir: str | Path,
        config: Dict[str, Any],
        param_stats: Dict[str, int],
        device: Any = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.run_dir / "config.json"
        self.csv_path = self.run_dir / "metrics.csv"

        payload = {
            "runtime": get_runtime_env(device=device),
            "param_stats": param_stats,
            "config": config,
        }
        with self.config_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

        with self.csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=METRICS_COLUMNS)
            writer.writeheader()

    def log_metrics(self, row: Dict[str, Any]) -> None:
        """按固定表头追加一行评估指标并立即落盘。"""
        formatted = {}
        for col in METRICS_COLUMNS:
            val = row.get(col, "")
            if isinstance(val, float):
                formatted[col] = f"{val:.6g}" if col == "lr" else f"{val:.4f}"
            else:
                formatted[col] = val

        with self.csv_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=METRICS_COLUMNS)
            writer.writerow(formatted)
            fh.flush()
