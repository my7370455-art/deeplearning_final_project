"""统一实验日志写出工具。

每次运行输出固定格式的：
- config.json: 完整超参、模型规模、种子、Git commit、GPU 型号；
- metrics.csv: step, tokens_seen, wall_time_s, step_time_ms, opt_step_ms, lr,
               train_loss, val_loss, val_ppl, opt_state_mem_mb, peak_mem_mb
"""
