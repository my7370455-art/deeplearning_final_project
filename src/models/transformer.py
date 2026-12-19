"""小规模现代 Decoder-only Transformer（LLaMA 风格：Pre-RMSNorm + RoPE + SwiGLU）。

设计要点（严格遵循 docs/PROTOCOL.md）：
1. 注意力层的 Wq / Wk / Wv / Wo 拆分为独立线性层，便于 Adam-mini 按 head/输出神经元分块，
   也便于 Muon / SOAP / Scion 对每个 2D 权重矩阵独立执行预处理或正交化；
2. 采用 PyTorch 原生 F.scaled_dot_product_attention (is_causal=True)，在 CUDA 上自动启用
   FlashAttention / Memory-Efficient Attention，无需编译额外算子；
3. 默认不共享 Embedding 与 LM Head 权重 (tie_word_embeddings=False)，默认配置下：
   non_embedding_params = 19,274,240 (19.27M >= 10M)，total_params = 70,785,536 (70.79M)。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 50304
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1408
    seq_len: int = 512
    bias: bool = False
    dropout: float = 0.0
    tie_word_embeddings: bool = False
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        assert self.d_model % self.n_heads == 0, (
            f"d_model ({self.d_model}) 必须能被 n_heads ({self.n_heads}) 整除"
        )
        assert (self.d_model // self.n_heads) % 2 == 0, (
            "head_dim 必须为偶数以支持 RoPE 旋转位置编码"
        )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    """均方根层归一化（在 FP32 下计算方差以保障 BF16 训练数值稳定）。"""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


def precompute_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """预计算实数形式的 RoPE cos/sin 表，避免复数张量在 torch.compile 中的兼容问题。

    返回张量形状均为 [1, 1, seq_len, head_dim // 2]。
    """
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # [seq_len, head_dim // 2]
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    return cos, sin


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """对形状为 [B, n_heads, T, head_dim] 的 Q、K 应用旋转位置编码。"""
    orig_dtype = q.dtype
    q_f = q.float()
    k_f = k.float()

    q1, q2 = q_f[..., 0::2], q_f[..., 1::2]
    k1, k2 = k_f[..., 0::2], k_f[..., 1::2]

    q_out = torch.stack((q1 * cos - q2 * sin, q1 * sin + q2 * cos), dim=-1).flatten(-2)
    k_out = torch.stack((k1 * cos - k2 * sin, k1 * sin + k2 * cos), dim=-1).flatten(-2)
    return q_out.to(orig_dtype), k_out.to(orig_dtype)


class CausalSelfAttention(nn.Module):
    """多头因果自注意力（独立 Wq / Wk / Wv / Wo 线性层 + RoPE + PyTorch 原生 SDPA）。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout

        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape

        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_emb(q, k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.wo(attn_out)


class SwiGLUFFN(nn.Module):
    """SwiGLU 前馈网络：w_down(silu(w_gate(x)) * w_up(x))。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    """Pre-RMSNorm 残差块。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.ffn = SwiGLUFFN(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class LlamaForCausalLM(nn.Module):
    """小规模现代因果语言模型主类。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        # 预计算 RoPE 缓冲（不计入模型参数、不随权重保存冗余状态）
        cos, sin = precompute_rope_cos_sin(cfg.seq_len, cfg.head_dim, theta=cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # 残差分支输出投影按 GPT-2 / LLaMA 惯例做 1/sqrt(2*n_layers) 缩放以稳定深层初始化
        resid_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, seq_len = input_ids.shape
        if seq_len > self.cfg.seq_len:
            raise ValueError(f"输入序列长度 {seq_len} 超出配置上限 {self.cfg.seq_len}")

        x = self.tok_emb(input_ids)
        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]

        for block in self.blocks:
            x = block(x, cos, sin)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss

    def count_parameters(self) -> Dict[str, int]:
        """精确分类统计模型参数量，核验是否满足课程 >=10M 非嵌入参数要求。"""
        seen_ids = set()
        total = 0
        embedding_and_head = 0
        hidden_2d = 0
        norm_1d = 0

        for name, param in self.named_parameters():
            if not param.requires_grad or id(param) in seen_ids:
                continue
            seen_ids.add(id(param))
            n = param.numel()
            total += n

            if name.startswith("tok_emb.") or name.startswith("lm_head."):
                embedding_and_head += n
            elif param.ndim >= 2:
                hidden_2d += n
            else:
                norm_1d += n

        non_embedding = total - embedding_and_head
        return {
            "total_params": total,
            "non_embedding_params": non_embedding,
            "embedding_and_head_params": embedding_and_head,
            "hidden_2d_params": hidden_2d,
            "norm_1d_params": norm_1d,
        }
