"""优化器统一注册与构造入口 build_optimizer(model, cfg)。

负责统一全组的参数分组口径：
- 区分 2D 隐藏层权重、1D Norm/Bias 参数、Embedding/LM Head 参数；
- 统一 Weight Decay 作用范围，避免各优化器混用导致口径漂移。
"""
