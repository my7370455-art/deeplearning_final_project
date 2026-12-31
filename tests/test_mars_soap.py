"""CPU 数值回归测试。项目根目录执行 python -m unittest discover -s tests。"""

import copy
import unittest

import torch
from torch import nn
from torch.testing import assert_close

from src.models.transformer import LlamaForCausalLM, ModelConfig
from src.optimizers import build_optimizer
from src.optimizers.mars import MARSAdamW
from src.optimizers.soap import SOAP
from src.utils.schedule import apply_lr_multiplier


class OptimizerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_adamw_limits(self):
        # 关闭 MARS 修正且无裁剪，或 SOAP 矩阵超限时，应退化为 AdamW。
        for cls, extra in [(MARSAdamW, dict(gamma=0, clip_c_norm=100)),
                           (SOAP, dict(max_precond_dim=2))]:
            p = nn.Parameter(torch.randn(2, 3))
            q = nn.Parameter(p.detach().clone())
            opts = dict(lr=0.02, betas=(0.85, 0.97), weight_decay=0.2, eps=1e-6)
            actual, ref = cls([p], **opts, **extra), torch.optim.AdamW([q], **opts)
            for _ in range(5):
                p.grad = torch.randn_like(p)
                q.grad = p.grad.clone()
                actual.step()
                ref.step()
                assert_close(p, q)
            self.assertNotIn("L", actual.state[p])

    def test_mars_global_clip_and_cache(self):
        p, q = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
        opt = MARSAdamW([{"params": [p]}, {"params": [q]}], betas=(0.5, 0.5), gamma=1.0)
        m, v = torch.zeros(2), torch.zeros(2)
        prev = None
        for g in (torch.tensor([3., 4.]), torch.tensor([-1., 1.]), torch.tensor([0., 0.])):
            p.grad, q.grad = g[:1].clone(), g[1:].clone()
            c = g if prev is None else 2 * g - prev
            c = c / max(1.0, c.norm().item())
            m, v = (m + c) / 2, (v + c.square()) / 2
            opt.step()
            assert_close(torch.cat([p.grad, q.grad]), g)
            opt.zero_grad(set_to_none=False)
            for key, expected in [("prev_grad", g), ("exp_avg", m), ("exp_avg_sq", v)]:
                assert_close(torch.cat([opt.state[p][key], opt.state[q][key]]), expected)
            prev = g

    def test_soap_projected_moments_and_refresh(self):
        p = nn.Parameter(torch.randn(5, 3))
        opt = SOAP([p], betas=(0.7, 0.8), shampoo_beta=0.6, precondition_frequency=3,
                   lr=0.01, eps=1e-4, weight_decay=0.2)
        m, v = torch.zeros_like(p), torch.zeros_like(p)
        left, right = torch.zeros(5, 5), torch.zeros(3, 3)
        for t in range(1, 11):
            before = p.detach().clone()
            g = p.grad = torch.randn_like(p)
            state = opt.state[p]
            ql, qr = state.get("Q_L"), state.get("Q_R")
            opt.step()
            if t == 1:
                ql, qr = state["Q_L"], state["Q_R"]
            left = 0.6 * left + 0.4 * (g @ g.T)
            right = 0.6 * right + 0.4 * (g.T @ g)
            m = 0.7 * m + 0.3 * g
            v = 0.8 * v + 0.2 * (ql.T @ g @ qr).square()
            d = (ql.T @ m @ qr / (1 - 0.7**t)) / ((v / (1 - 0.8**t)).sqrt() + 1e-4)
            assert_close(p, before * 0.998 - 0.01 * (ql @ d @ qr.T))
            if t % 3 == 0:
                il = (ql.T @ left @ ql).diag().argsort(descending=True)
                ir = (qr.T @ right @ qr).diag().argsort(descending=True)
                v = v[il][:, ir]
                self.assertFalse(torch.equal(qr, state["Q_R"]))
            else:
                assert_close(ql, state["Q_L"])
                assert_close(qr, state["Q_R"])
            for key, expected in [("exp_avg", m), ("exp_avg_sq", v), ("L", left), ("R", right)]:
                assert_close(state[key], expected)
            for q in (state["Q_L"], state["Q_R"]):
                assert_close(q.T @ q, torch.eye(q.size(0)), atol=1e-5, rtol=1e-5)

    def test_checkpoint_continuation(self):
        for cls in (MARSAdamW, SOAP):
            p = nn.Parameter(torch.randn(3, 4))
            opt = cls([p])
            for _ in range(9):
                p.grad = torch.randn_like(p)
                opt.step()
            q = nn.Parameter(p.detach().clone())
            resumed = cls([q])
            resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
            for _ in range(3):
                p.grad = torch.randn_like(p)
                q.grad = p.grad.clone()
                opt.step()
                resumed.step()
                assert_close(p, q)

    def test_model_routing_and_schedule(self):
        for name in ("mars", "soap"):
            model = LlamaForCausalLM(ModelConfig(vocab_size=32, d_model=16, n_heads=2,
                                                  n_layers=1, d_ff=32, seq_len=8))
            cfg = dict(train={}, optimizer=dict(name=name, lr=0.004, weight_decay=0.1))
            opt = build_optimizer(model, cfg)
            apply_lr_multiplier(opt, 0.5)
            tokens = torch.randint(0, 32, (2, 8))
            model(tokens, tokens)[1].backward()
            opt.step()
            seen = []
            for group in opt.param_groups:
                self.assertEqual(group["lr"], 0.002)
                self.assertEqual(group["weight_decay"], 0 if group["group_name"] == "norm_1d" else 0.1)
                for p in group["params"]:
                    seen.append(id(p))
                    self.assertEqual("Q_L" in opt.state[p],
                                     name == "soap" and group["group_name"] == "hidden_2d")
                    self.assertEqual("prev_grad" in opt.state[p], name == "mars")
            self.assertCountEqual(seen, [id(p) for p in model.parameters()])
