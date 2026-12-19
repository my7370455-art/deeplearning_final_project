"""全组统一的学习率调度器（Linear Warmup + Cosine / WSD / Constant）。

所有优化器共用同一套相对缩放倍率曲线 mult(step) ∈ [min_lr_ratio, 1.0]：
每个 param_group 的实际学习率 = group["base_lr"] * mult(step)。
这样可天然兼容拥有多组独立学习率的优化器（如 Scion 的隐藏层 lr 与首尾层 lr_emb_head）。
"""

from __future__ import annotations

import math
from typing import Any


def get_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    schedule: str = "cosine",
    min_lr_ratio: float = 0.0,
    wsd_decay_ratio: float = 0.2,
) -> float:
    """计算第 step 步（1-indexed 或 0-indexed 均可，建议传入 1..total_steps）的学习率倍率。"""
    if total_steps <= 0:
        raise ValueError(f"total_steps 必须为正整数，当前为 {total_steps}")

    # 1. 线性升温阶段（Warmup）
    if warmup_steps > 0 and step < warmup_steps:
        return max(step, 1) / float(warmup_steps)

    # 2. 衰减阶段
    schedule = schedule.lower()
    if schedule == "constant":
        return 1.0

    if step >= total_steps:
        return float(min_lr_ratio)

    progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)

    if schedule == "cosine":
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    if schedule == "wsd":
        # Warmup-Stable-Decay: 前 (1 - wsd_decay_ratio) 保持 1.0，末期线性衰减至 min_lr_ratio
        stable_end = 1.0 - wsd_decay_ratio
        if progress <= stable_end:
            return 1.0
        decay_prog = (progress - stable_end) / float(max(1e-8, wsd_decay_ratio))
        return 1.0 - (1.0 - min_lr_ratio) * min(max(decay_prog, 0.0), 1.0)

    raise ValueError(f"不支持的 lr_schedule: {schedule}，可选: cosine / wsd / constant")


def apply_lr_multiplier(optimizer: Any, mult: float) -> float:
    """将统一倍率应用到优化器的所有 param_group，并返回第 0 组的当前学习率用于日志记录。"""
    primary_lr = 0.0
    for idx, group in enumerate(optimizer.param_groups):
        if "base_lr" not in group:
            group["base_lr"] = float(group["lr"])
        new_lr = group["base_lr"] * mult
        group["lr"] = new_lr
        if idx == 0:
            primary_lr = new_lr
    return primary_lr
