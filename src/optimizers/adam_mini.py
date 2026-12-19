"""Adam-mini 优化器实现（严格对齐论文 [2] Zhang et al., ICLR 2025）。

核心思想（Principle 1: 按 Hessian 稠密子块共享学习率 / 二阶矩 v）：
1. 注意力层的 Wq / Wk（形状 [d_model, d_model]）：按注意力头（n_heads）分块，每头共享 1 个标量 v；
2. 注意力层的 Wv / Wo 及 FFN 线性层（w_gate / w_up / w_down）：按输出神经元（行）分块，每行共享 1 个标量 v；
3. Embedding（tok_emb）与输出层（lm_head）：按 token 行（vocab_size）分块，每个 token 共享 1 个标量 v；
4. 1D RMSNorm 参数：逐参数维护 v（且遵循协议强制 wd=0.0），仅占 ~26 KB，确保归一化层数值稳定；
5. 一阶矩 m 仍保持全参数维度，解耦权重衰减统一采用 W_t = (1 - lr * wd) * W_{t-1} - lr * update。

在 19.27M（总参 70.79M）LLaMA 模型上，FP32 优化器状态理论显存约 270.5 MB（约为 AdamW 的 0.50x）。
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch.optim import Optimizer


class AdamMini(Optimizer):
    """按 Transformer Hessian 分块结构共享二阶矩 v 的 Adam-mini 优化器。

    每个 param_group 须包含以下元字段（由 build_optimizer 统一构造）：
    - `block_rule`: 分块规则，支持:
        - `"head"`        : 用于 Wq / Wk，按 `n_heads` 将第 0 维划分为 n_heads 个块，v 形状为 (n_heads, 1)
        - `"row"`         : 用于 Wv / Wo / FFN / tok_emb / lm_head，按行（第 0 维）分块，v 形状为 (out_dim, 1)
        - `"elementwise"` : 用于 1D RMSNorm 等极小参数，逐元素维护 v
    - `n_heads`: 当 `block_rule == "head"` 时必填，表示注意力头数。
    """

    def __init__(
        self,
        params: Iterable[Dict[str, Any]],
        lr: float = 4.0e-3,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1.0e-8,
        weight_decay: float = 0.1,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"非法学习率 lr={lr}")
        if eps < 0.0:
            raise ValueError(f"非法数值稳定项 eps={eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"非法 betas={betas}")
        if weight_decay < 0.0:
            raise ValueError(f"非法 weight_decay={weight_decay}")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            block_rule="row",
            n_heads=1,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps: float = float(group["eps"])
            wd: float = float(group["weight_decay"])
            block_rule: str = str(group.get("block_rule", "row"))
            n_heads: int = int(group.get("n_heads", 1))

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamMini 不支持稀疏梯度")

                # 统一在 FP32 中计算优化器状态更新，保证与 BF16 混合精度训练一致
                g = grad.float() if grad.dtype != torch.float32 else grad
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    if block_rule == "head" and p.ndim == 2:
                        if p.shape[0] % n_heads != 0:
                            raise ValueError(
                                f"参数形状 {tuple(p.shape)} 第 0 维无法被 n_heads={n_heads} 整除"
                            )
                        v_shape = (n_heads, 1)
                    elif block_rule == "row" and p.ndim >= 2:
                        v_shape = (p.shape[0], 1)
                    else:
                        v_shape = p.shape
                    state["exp_avg_sq"] = torch.zeros(v_shape, device=p.device, dtype=torch.float32)

                state["step"] += 1
                step: int = state["step"]
                exp_avg: torch.Tensor = state["exp_avg"]
                exp_avg_sq: torch.Tensor = state["exp_avg_sq"]

                # 1. 统一解耦权重衰减: W_t = (1 - lr * wd) * W_{t-1} - lr * Delta_t
                if wd != 0.0 and lr != 0.0:
                    p.mul_(1.0 - lr * wd)

                # 2. 更新一阶动量 m_t
                exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)

                # 3. 按 Hessian 子块均值更新压缩后的二阶矩 v_t
                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step
                step_size = lr / bias_correction1

                if block_rule == "head" and p.ndim == 2:
                    # 将 [d_model, d_model] 视图重排为 [n_heads, head_dim * d_model] 实现零拷贝广播
                    g_view = g.view(n_heads, -1)
                    v_curr = (g_view * g_view).mean(dim=-1, keepdim=True)
                    exp_avg_sq.mul_(beta2).add_(v_curr, alpha=1.0 - beta2)

                    denom = (exp_avg_sq / bias_correction2).sqrt().add_(eps)
                    m_view = exp_avg.view(n_heads, -1)
                    p_view = p.view(n_heads, -1)
                    p_view.addcdiv_(m_view, denom, value=-step_size)

                elif block_rule == "row" and p.ndim >= 2:
                    g_view = g.view(p.shape[0], -1)
                    v_curr = (g_view * g_view).mean(dim=-1, keepdim=True)
                    exp_avg_sq.mul_(beta2).add_(v_curr, alpha=1.0 - beta2)

                    denom = (exp_avg_sq / bias_correction2).sqrt().add_(eps)
                    m_view = exp_avg.view(p.shape[0], -1)
                    p_view = p.view(p.shape[0], -1)
                    p_view.addcdiv_(m_view, denom, value=-step_size)

                else:
                    # 1D RMSNorm 等逐元素更新
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    denom = (exp_avg_sq / bias_correction2).sqrt().add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss
