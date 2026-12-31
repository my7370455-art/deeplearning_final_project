"""SOAP，按 Vyas et al. (arXiv:2409.11321) Algorithms 3–4 实现。"""

import math

import torch
from torch.optim import Optimizer


def _initial_basis(gram):
    """第一次使用对称特征分解，按特征值降序排列。"""
    try:
        _, q = torch.linalg.eigh(gram)
    except torch.linalg.LinAlgError:
        # 低秩梯度可能导致单精度特征分解不收敛。
        _, q = torch.linalg.eigh(gram.double())
    return q.flip(1).float()


def _refresh_basis(gram, q):
    """按 Rayleigh 商排序，做一步正交迭代。返回列置换以便同步重排二阶矩。"""
    projected = gram @ q
    order = (q * projected).sum(dim=0).argsort(descending=True)
    # 微小的相对对角平移让零空间也保留原方向，不改变理论特征向量。
    shift = gram.diagonal().amax().clamp_min(1e-20) * 1e-7
    updated, _ = torch.linalg.qr((projected + shift * q).index_select(1, order))
    return updated, order


def _update_grams(state, grad, beta):
    state["L"].mul_(beta).addmm_(grad, grad.T, alpha=1.0 - beta)
    state["R"].mul_(beta).addmm_(grad.T, grad, alpha=1.0 - beta)


class SOAP(Optimizer):
    """隐藏层矩阵在 Shampoo 特征基内自适应缩放，其他参数走 AdamW。"""

    def __init__(
        self, params, lr=4e-3, betas=(0.95, 0.95), eps=1e-8, weight_decay=0.1,
        shampoo_beta=0.95, precondition_frequency=10, max_precond_dim=4096,
    ):
        if not (lr >= 0 and weight_decay >= 0 and eps > 0):
            raise ValueError("要求 lr, weight_decay >= 0，eps > 0")
        if not (0 <= betas[0] < 1 and 0 <= betas[1] < 1 and 0 <= shampoo_beta < 1):
            raise ValueError("betas 和 shampoo_beta 必须在 [0, 1) 内")
        if precondition_frequency < 1 or max_precond_dim < 1:
            raise ValueError("precondition_frequency 和 max_precond_dim 必须为正整数")
        super().__init__(params, dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            shampoo_beta=shampoo_beta, precondition_frequency=precondition_frequency,
            max_precond_dim=max_precond_dim, precondition=True,
        ))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            beta = group["shampoo_beta"]
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("SOAP 仅支持稠密梯度")
                g = p.grad.float()
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(g)
                    state["exp_avg_sq"] = torch.zeros_like(g)
                    if (group["precondition"] and g.ndim == 2
                            and max(g.shape) <= group["max_precond_dim"]):
                        rows, cols = g.shape
                        state["L"] = g.new_zeros(rows, rows)
                        state["R"] = g.new_zeros(cols, cols)
                        _update_grams(state, g, beta)
                        state["Q_L"] = _initial_basis(state["L"])
                        state["Q_R"] = _initial_basis(state["R"])

                state["step"] += 1
                t = state["step"]
                m, v = state["exp_avg"], state["exp_avg_sq"]
                m.lerp_(g, 1.0 - beta1)  # 一阶矩始终保留在原坐标系。
                if "Q_L" in state:
                    ql, qr = state["Q_L"], state["Q_R"]
                    rotated_g = ql.T @ g @ qr
                    rotated_m = ql.T @ m @ qr
                else:
                    rotated_g, rotated_m = g, m

                v.mul_(beta2).addcmul_(rotated_g, rotated_g, value=1.0 - beta2)
                denom = v.sqrt().div_(math.sqrt(1.0 - beta2**t)).add_(group["eps"])
                step_size = lr / (1.0 - beta1**t)
                p.mul_(1.0 - lr * group["weight_decay"])
                if "Q_L" not in state:
                    p.addcdiv_(m, denom, value=-step_size)
                    continue

                p.addmm_(ql @ rotated_m.div_(denom), qr.T, alpha=-step_size)
                # 首步既初始化又更新参数，不重复累计首个梯度。
                if t > 1:
                    _update_grams(state, g, beta)
                if t % group["precondition_frequency"] == 0:
                    state["Q_L"], left = _refresh_basis(state["L"], ql)
                    state["Q_R"], right = _refresh_basis(state["R"], qr)
                    # 只追踪特征方向的置换。对角二阶矩没有完整的交叉协方差。
                    state["exp_avg_sq"] = v.index_select(0, left).index_select(1, right)
        return loss
