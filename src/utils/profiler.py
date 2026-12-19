"""显存与耗时精准测量工具。

包含：
- measure_optimizer_state_mem_mb(optimizer): 精确累加 optimizer.state 字节数；
- GPU 同步计时器：统计单步总耗时 (step_time_ms) 与纯优化器步耗时 (opt_step_ms)。
"""
