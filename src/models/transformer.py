"""小规模现代 Decoder-only Transformer（Pre-RMSNorm + RoPE + SwiGLU）。

要求：
- 预训练任务需保证不含 embedding 与 output 层的参数量 >= 10M；
- 提供 count_parameters() 分别统计 total_params 与 non_embedding_params。
"""
