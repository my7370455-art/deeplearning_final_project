"""一次性数据下载与分词预处理脚本。

功能：
1. 下载公开语料（如 TinyStories 或 FineWeb-Edu 子集）；
2. 使用统一 Tokenizer 编码为 token ID 序列并保存为 train.bin / val.bin；
3. 训练阶段通过 numpy.memmap 零拷贝读取，避免重复分词和网络依赖。
"""
