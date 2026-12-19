"""FineWeb-Edu 一次性流式下载与分词预处理脚本。

严格遵循 docs/PROTOCOL.md 口径：
1. 使用 streaming=True 流式读取 HuggingFaceFW/fineweb-edu (sample-10BT)，写够目标 token 数即停，
   不会下载整个数十 GB 的原始数据集；
2. 使用 tiktoken (gpt2 BPE) 编码，每篇文档末尾拼接 <|endoftext|> (50256)；
3. 按确定性顺序，前 prepare_val_tokens (10M) 写入 data/val.bin，
   随后 prepare_train_tokens (1.5B) 写入 data/train.bin，均为 uint16 原始二进制流；
4. 支持 --tiny 参数仅生成极小切片（约 2M train + 200K val）用于本地快速联调。

用法示例：
    # 正式全量切片（约 3GB，推荐在云端 4090 数据盘直接运行）
    python data/prepare_data.py --config configs/base_19m.yaml

    # 本地极速测试切片（约 4MB）
    python data/prepare_data.py --config configs/base_19m.yaml --tiny
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="流式准备 FineWeb-Edu uint16 二进制切片")
    parser.add_argument("--config", type=str, default="configs/base_19m.yaml", help="基础 YAML 配置")
    parser.add_argument("--tiny", action="store_true", help="仅生成极小切片（2M train / 200K val）用于本地测试")
    parser.add_argument("--train-tokens", type=int, default=None, help="覆盖训练切片 token 数")
    parser.add_argument("--val-tokens", type=int, default=None, help="覆盖验证切片 token 数")
    return parser.parse_args()


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def write_bin_stream(
    dataset_iter: Any,
    encoder: Any,
    eot_id: int,
    out_path: Path,
    target_tokens: int,
    chunk_size: int = 1_000_000,
    desc: str = "writing",
) -> int:
    """从数据迭代器流式编码并分块写入 uint16 二进制文件，写满 target_tokens 后立即停止。"""
    from tqdm import tqdm

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    buf: List[int] = []

    pbar = tqdm(total=target_tokens, unit="tok", unit_scale=True, desc=desc)
    with out_path.open("wb") as fh:
        for sample in dataset_iter:
            text = sample.get("text", "")
            if not text:
                continue
            ids = encoder.encode_ordinary(text)
            ids.append(eot_id)
            buf.extend(ids)

            if len(buf) >= chunk_size or written + len(buf) >= target_tokens:
                remain = target_tokens - written
                to_write = buf[:remain]
                arr = np.asarray(to_write, dtype=np.uint16)
                arr.tofile(fh)
                written += len(to_write)
                pbar.update(len(to_write))
                buf = []
                if written >= target_tokens:
                    break

        if buf and written < target_tokens:
            remain = target_tokens - written
            to_write = buf[:remain]
            np.asarray(to_write, dtype=np.uint16).tofile(fh)
            written += len(to_write)
            pbar.update(len(to_write))

    pbar.close()
    size_mb = out_path.stat().st_size / (1024.0 ** 2)
    print(f"[OK] {out_path} 写入完成: {written:,} tokens ({size_mb:.1f} MB)")
    return written


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg["data"]

    val_tokens = args.val_tokens or (200_000 if args.tiny else int(data_cfg["prepare_val_tokens"]))
    train_tokens = args.train_tokens or (2_000_000 if args.tiny else int(data_cfg["prepare_train_tokens"]))

    val_path = Path(data_cfg["val_bin"])
    train_path = Path(data_cfg["train_bin"])
    if args.tiny:
        val_path = val_path.with_name("val_tiny.bin")
        train_path = train_path.with_name("train_tiny.bin")

    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding(data_cfg.get("tokenizer", "gpt2"))
    eot_id = enc.eot_token
    assert enc.n_vocab < 65536, "uint16 存储要求词表大小 < 65536"

    print(
        f"正在流式加载 {data_cfg['dataset']} ({data_cfg['subset']}) ...\n"
        f"目标切分: val={val_tokens:,} tokens -> {val_path} | train={train_tokens:,} tokens -> {train_path}"
    )
    ds = load_dataset(
        data_cfg["dataset"],
        name=data_cfg["subset"],
        split="train",
        streaming=True,
    )
    ds_iter = iter(ds)

    # 先切固定前段作为验证集，再切后续作为训练集，确保 train / val 零重叠且全组逐字节一致
    write_bin_stream(ds_iter, enc, eot_id, val_path, val_tokens, desc="val.bin")
    write_bin_stream(ds_iter, enc, eot_id, train_path, train_tokens, desc="train.bin")


if __name__ == "__main__":
    main()
