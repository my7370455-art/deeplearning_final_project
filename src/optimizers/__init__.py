"""优化器统一注册与构造入口 build_optimizer(model, cfg)。

严格执行 docs/PROTOCOL.md 的参数分组与解耦 Weight Decay 口径：
1. 将模型参数精确划分为 4 个互不相交的集合：
   - hidden_2d : Transformer Block 内所有 2D 权重（Wq/Wk/Wv/Wo/W_gate/W_up/W_down）
   - embedding : tok_emb.weight
   - lm_head   : lm_head.weight（不共享时独立成组）
   - norm_1d   : 所有 1D 参数（RMSNorm 权重、Bias），强制 wd = 0.0
2. 为每个 param_group 写入 `base_lr`，配合 src/utils/schedule.py 实现多学习率组的等比例调度。
3. 已接入 adamw、adam_mini、mars 和 soap。
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from src.optimizers.adam_mini import AdamMini
from src.optimizers.mars import MARSAdamW
from src.optimizers.soap import SOAP


def partition_model_parameters(
    model: nn.Module,
) -> Dict[str, List[Tuple[str, nn.Parameter]]]:
    """按层级语义将所有可训练参数划分为 4 个互斥分组，供各类优化器精准路由。"""
    buckets: Dict[str, List[Tuple[str, nn.Parameter]]] = {
        "hidden_2d": [],
        "embedding": [],
        "lm_head": [],
        "norm_1d": [],
    }
    seen_ids = set()

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))

        # 兼容 torch.compile 包装后的 "_orig_mod." 前缀
        clean_name = name.removeprefix("_orig_mod.")

        if clean_name.startswith("tok_emb."):
            buckets["embedding"].append((clean_name, param))
        elif clean_name.startswith("lm_head."):
            buckets["lm_head"].append((clean_name, param))
        elif param.ndim >= 2:
            buckets["hidden_2d"].append((clean_name, param))
        else:
            buckets["norm_1d"].append((clean_name, param))

    return buckets


def _finalize_param_groups(optimizer: Any) -> Any:
    """为所有 param_group 记录 base_lr，供统一学习率调度器按倍率缩放。"""
    for group in optimizer.param_groups:
        group["base_lr"] = float(group["lr"])
    return optimizer


def _drop_empty_groups(groups: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """过滤掉不含任何参数的空分组，避免 PyTorch Optimizer 报错。"""
    return [g for g in groups if len(g["params"]) > 0]


def build_optimizer(model: nn.Module, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    """根据统一配置构建指定优化器。"""
    opt_cfg = cfg["optimizer"]
    train_cfg = cfg["train"]
    model_cfg = cfg.get("model", {})

    name = str(opt_cfg["name"]).lower().strip()
    lr = float(opt_cfg["lr"])
    wd = float(opt_cfg["weight_decay"])
    wd_on_1d = bool(train_cfg.get("wd_on_1d", False))
    wd_on_emb = bool(train_cfg.get("wd_on_embedding", True))

    emb_wd = wd if wd_on_emb else 0.0
    norm_wd = wd if wd_on_1d else 0.0

    buckets = partition_model_parameters(model)

    # ------------------------------------------------------------------
    # 1. AdamW（强基线，成员 A）
    # ------------------------------------------------------------------
    if name == "adamw":
        decay_params = [p for _, p in buckets["hidden_2d"]]
        no_decay_params: List[nn.Parameter] = []

        emb_and_head = [p for _, p in buckets["embedding"]] + [p for _, p in buckets["lm_head"]]
        if wd_on_emb:
            decay_params.extend(emb_and_head)
        else:
            no_decay_params.extend(emb_and_head)

        norm_params = [p for _, p in buckets["norm_1d"]]
        if wd_on_1d:
            decay_params.extend(norm_params)
        else:
            no_decay_params.extend(norm_params)

        param_groups = _drop_empty_groups(
            [
                {"params": decay_params, "lr": lr, "weight_decay": wd, "group_name": "decay"},
                {"params": no_decay_params, "lr": lr, "weight_decay": 0.0, "group_name": "no_decay"},
            ]
        )
        # 若在 CUDA 上运行，优先启用 PyTorch 原生 fused AdamW 以减少内核启动开销
        use_fused = any(p.is_cuda for p in decay_params + no_decay_params)
        kwargs: Dict[str, Any] = {
            "betas": (float(opt_cfg.get("beta1", 0.9)), float(opt_cfg.get("beta2", 0.95))),
            "eps": float(opt_cfg.get("eps", 1e-8)),
        }
        if use_fused:
            kwargs["fused"] = True

        opt = torch.optim.AdamW(param_groups, **kwargs)
        return _finalize_param_groups(opt)

    # ------------------------------------------------------------------
    # 2. Adam-mini（成员 A）：Wq/Wk 按 head 分块，其余 2D/Embed/Head 按行分块，1D 逐参数
    # ------------------------------------------------------------------
    if name == "adam_mini":
        n_heads = int(model_cfg.get("n_heads", getattr(getattr(model, "cfg", None), "n_heads", 8)))
        qk_params: List[nn.Parameter] = []
        row_hidden_params: List[nn.Parameter] = []
        for pname, p in buckets["hidden_2d"]:
            if pname.endswith(".attn.wq.weight") or pname.endswith(".attn.wk.weight"):
                qk_params.append(p)
            else:
                row_hidden_params.append(p)

        emb_head_params = [p for _, p in buckets["embedding"]] + [p for _, p in buckets["lm_head"]]
        norm_params = [p for _, p in buckets["norm_1d"]]

        param_groups = _drop_empty_groups(
            [
                {
                    "params": qk_params,
                    "lr": lr,
                    "weight_decay": wd,
                    "block_rule": "head",
                    "n_heads": n_heads,
                    "group_name": "hidden_qk_head",
                },
                {
                    "params": row_hidden_params,
                    "lr": lr,
                    "weight_decay": wd,
                    "block_rule": "row",
                    "group_name": "hidden_row",
                },
                {
                    "params": emb_head_params,
                    "lr": lr,
                    "weight_decay": emb_wd,
                    "block_rule": "row",
                    "group_name": "emb_head_row",
                },
                {
                    "params": norm_params,
                    "lr": lr,
                    "weight_decay": norm_wd,
                    "block_rule": "elementwise",
                    "group_name": "norm_1d",
                },
            ]
        )
        opt = AdamMini(
            param_groups,
            lr=lr,
            betas=(float(opt_cfg.get("beta1", 0.9)), float(opt_cfg.get("beta2", 0.95))),
            eps=float(opt_cfg.get("eps", 1e-8)),
            weight_decay=wd,
        )
        return _finalize_param_groups(opt)

    if name in ("mars", "soap"):
        decays = {"hidden_2d": wd, "embedding": emb_wd, "lm_head": emb_wd, "norm_1d": norm_wd}
        groups = _drop_empty_groups([
            {
                "params": [p for _, p in params],
                "group_name": key,
                "weight_decay": decays[key],
                "precondition": key == "hidden_2d",
            }
            for key, params in buckets.items()
        ])
        common = dict(
            lr=lr, weight_decay=wd, eps=float(opt_cfg.get("eps", 1e-8)),
            betas=(float(opt_cfg.get("beta1", 0.9 if name == "mars" else 0.95)),
                   float(opt_cfg.get("beta2", 0.95))),
        )
        if name == "mars":
            opt = MARSAdamW(
                groups, **common,
                gamma=float(opt_cfg.get("gamma", 0.025)),
                clip_c_norm=float(opt_cfg.get("clip_c_norm", 1.0)),
                is_approx=opt_cfg.get("is_approx", True),
            )
        else:
            opt = SOAP(
                groups, **common,
                shampoo_beta=float(opt_cfg.get("shampoo_beta", 0.95)),
                precondition_frequency=int(opt_cfg.get("precondition_frequency", 10)),
                max_precond_dim=int(opt_cfg.get("max_precond_dim", 4096)),
            )
        return _finalize_param_groups(opt)

    supported_stubs = {
        "muon": "src/optimizers/muon.py（成员 C）",
        "scion": "src/optimizers/scion.py（成员 C）",
    }
    if name in supported_stubs:
        raise NotImplementedError(
            f"优化器 '{name}' 尚未接入实现，请在 {supported_stubs[name]} 完成后注册到 build_optimizer()。"
        )

    raise ValueError(
        f"未知优化器名称: '{name}'，支持列表: ['adamw', 'adam_mini', 'mars', 'soap', 'muon', 'scion']"
    )
