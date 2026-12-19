"""显存与耗时精准测量工具（严格遵循 docs/PROTOCOL.md 口径）。

核心功能：
1. measure_optimizer_state_mem_mb(optimizer):
   精确遍历 optimizer.state 中所有 Tensor 并去重累加字节数，不受 PyTorch 显存缓存池碎片干扰，
   可直接对照 docs/PROTOCOL.md 中的理论显存表核验实现是否正确；
2. StepProfiler:
   跳过前 warmup_steps 步热身，在 CUDA 模式下前后严格调用 torch.cuda.synchronize()，
   拆分统计单步总耗时 (step_time_ms) 与纯优化器更新耗时 (opt_step_ms)；
3. 峰值显存查询与重置封装（自动兼容 CPU 冒烟测试模式）。
"""

from __future__ import annotations

import time
from typing import Any, Set


def _collect_tensor_bytes(obj: Any, seen_ptrs: Set[int]) -> int:
    """递归遍历嵌套容器，去重累加所有 torch.Tensor 的实际字节占用。"""
    import torch

    if isinstance(obj, torch.Tensor):
        ptr = obj.data_ptr()
        if ptr in seen_ptrs:
            return 0
        seen_ptrs.add(ptr)
        return obj.numel() * obj.element_size()

    if isinstance(obj, dict):
        return sum(_collect_tensor_bytes(v, seen_ptrs) for v in obj.values())

    if isinstance(obj, (list, tuple, set)):
        return sum(_collect_tensor_bytes(v, seen_ptrs) for v in obj)

    return 0


def measure_optimizer_state_mem_mb(optimizer: Any) -> float:
    """精确测量优化器内部状态（m, v, L, R, Q, prev_grad 等）的显存/内存占用（单位：MB）。

    注意：对于混合封装优化器（如内部持有多个子优化器的包装类），如果对象实现了
    `sub_optimizers` 属性，也会自动合并统计其全部子优化器的状态。
    """
    seen_ptrs: Set[int] = set()
    total_bytes = 0

    if hasattr(optimizer, "sub_optimizers"):
        for sub_opt in optimizer.sub_optimizers:
            total_bytes += _collect_tensor_bytes(sub_opt.state, seen_ptrs)
    else:
        total_bytes += _collect_tensor_bytes(optimizer.state, seen_ptrs)

    return total_bytes / (1024.0 ** 2)


def sync_device(device: Any) -> None:
    """若当前在 CUDA 设备上运行，则强制同步以保证计时精确。"""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def reset_peak_memory(device: Any) -> None:
    """重置 CUDA 峰值显存统计器（CPU 模式下为空操作）。"""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)


def get_peak_memory_mb(device: Any) -> float:
    """读取 CUDA 训练峰值显存占用（MB）；CPU 模式下返回 0.0。"""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)
    return 0.0


class StepProfiler:
    """精准统计单步总耗时 (step_time_ms) 与纯优化器更新耗时 (opt_step_ms)。"""

    def __init__(self, device: Any, warmup_steps: int = 50) -> None:
        self.device = device
        self.warmup_steps = warmup_steps
        self._step_start: float = 0.0
        self._opt_start: float = 0.0
        self._last_step_ms: float = 0.0
        self._last_opt_ms: float = 0.0

        self._measured_steps: int = 0
        self._sum_step_ms: float = 0.0
        self._sum_opt_ms: float = 0.0

    def start_step(self) -> None:
        sync_device(self.device)
        self._step_start = time.perf_counter()

    def start_opt_step(self) -> None:
        sync_device(self.device)
        self._opt_start = time.perf_counter()

    def end_opt_step(self) -> float:
        sync_device(self.device)
        self._last_opt_ms = (time.perf_counter() - self._opt_start) * 1000.0
        return self._last_opt_ms

    def end_step(self, step: int) -> float:
        sync_device(self.device)
        self._last_step_ms = (time.perf_counter() - self._step_start) * 1000.0
        if step > self.warmup_steps:
            self._measured_steps += 1
            self._sum_step_ms += self._last_step_ms
            self._sum_opt_ms += self._last_opt_ms
        return self._last_step_ms

    @property
    def avg_step_time_ms(self) -> float:
        if self._measured_steps == 0:
            return self._last_step_ms
        return self._sum_step_ms / self._measured_steps

    @property
    def avg_opt_step_ms(self) -> float:
        if self._measured_steps == 0:
            return self._last_opt_ms
        return self._sum_opt_ms / self._measured_steps
