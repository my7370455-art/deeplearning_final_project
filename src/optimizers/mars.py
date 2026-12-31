"""MARS-AdamW，采用 Yuan et al. (arXiv:2411.10438) Algorithm 2、Remark 3.3。"""

import math

import torch
from torch.optim import Optimizer


class MARSAdamW(Optimizer):
    """单卡 MARS-approx。所有参数组共用一个修正梯度 L2 范数上限。"""

    def __init__(
        self, params, lr=4e-3, betas=(0.9, 0.95), eps=1e-8,
        weight_decay=0.1, gamma=0.025, clip_c_norm=1.0, is_approx=True,
    ):
        if not is_approx:
            raise ValueError("MARS 仅支持 is_approx=true，精确版需要额外的同批梯度")
        if not (lr >= 0 and weight_decay >= 0 and gamma >= 0 and eps > 0 and clip_c_norm > 0):
            raise ValueError("要求 lr, weight_decay, gamma >= 0，eps, clip_c_norm > 0")
        if not (0 <= betas[0] < 1 and 0 <= betas[1] < 1):
            raise ValueError("betas 必须在 [0, 1) 内")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                      gamma=gamma, clip_c_norm=clip_c_norm))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # train.py 已裁剪全局梯度 g。此处另对拼接后的 c 做一次全局裁剪。
        # 原地复用 prev_grad 作工作区，避免额外驻留一份全模型大小的修正梯度。
        active = []
        norms = []
        for group in self.param_groups:
            beta1, _ = group["betas"]
            scale = group["gamma"] * beta1 / (1.0 - beta1)
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("MARS-AdamW 仅支持稠密梯度")
                g = p.grad.float()
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(g)
                    state["exp_avg_sq"] = torch.zeros_like(g)
                    # 无历史梯度时令 c_1 = g_1。
                    state["prev_grad"] = g.clone()
                else:
                    # lerp(prev, g, 1+a) = g + a * (g - prev)
                    state["prev_grad"].lerp_(g, 1.0 + scale)
                norms.append(torch.linalg.vector_norm(state["prev_grad"]))
                active.append((group, p, state))

        if not active:
            return loss
        norm = torch.linalg.vector_norm(torch.stack(norms))
        limit = self.param_groups[0]["clip_c_norm"]
        factor = limit / norm.clamp_min(limit)
        for group, p, state in active:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            state["step"] += 1
            t = state["step"]
            c = state["prev_grad"].mul_(factor)
            m, v = state["exp_avg"], state["exp_avg_sq"]
            m.lerp_(c, 1.0 - beta1)
            v.mul_(beta2).addcmul_(c, c, value=1.0 - beta2)
            # 只缓存本步原始输入梯度，不能保留 c 或引用 p.grad。
            state["prev_grad"].copy_(p.grad)
            denom = v.sqrt().div_(math.sqrt(1.0 - beta2**t)).add_(group["eps"])
            p.mul_(1.0 - lr * group["weight_decay"])
            p.addcdiv_(m, denom, value=-lr / (1.0 - beta1**t))
        return loss
