import argparse
import json
import os
import numpy as np
from tqdm import tqdm

from tokenizer.tokenizer import HindiTokenizer


def encode_split(
    jsonl_path: str,
    bin_path: str,
    tok: HindiTokenizer,
) -> int:
    """Encode all JSONL documents with trailing <|endoftext|> into a uint16 binary file."""
    os.makedirs(os.path.dirname(bin_path) or ".", exist_ok=True)
    all_ids: list[int] = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Encoding {os.path.basename(jsonl_path)}"):
            text = json.loads(line)["text"]
            doc_ids = tok.encode(text, add_eos=True)
            all_ids.extend(doc_ids)

    arr = np.array(all_ids, dtype=np.uint16)
    arr.tofile(bin_path)
    print(f"Saved {len(arr):,} tokens ({arr.nbytes / (1024 ** 2):.2f} MB) -> {bin_path}")
    return len(arr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-tokenize train/val JSONL splits into uint16 .bin files.")
    parser.add_argument("--tokenizer_path", type=str, default="artifacts/tokenizer/hindi_bpe_16384.json")
    parser.add_argument("--train_jsonl", type=str, default="artifacts/cleaned/train.jsonl")
    parser.add_argument("--val_jsonl", type=str, default="artifacts/cleaned/val.jsonl")
    parser.add_argument("--out_dir", type=str, default="artifacts/tokenized")
    args = parser.parse_args()

    tok = HindiTokenizer(args.tokenizer_path)
    if tok.vocab_size > 65535:
        raise ValueError("Vocab size exceeds uint16 max (65535); switch dtype to uint32.")

    val_tokens = encode_split(args.val_jsonl, os.path.join(args.out_dir, "val.bin"), tok)
    train_tokens = encode_split(args.train_jsonl, os.path.join(args.out_dir, "train.bin"), tok)

    print("\n=== Tokenization Summary ===")
    print(f"Train tokens: {train_tokens:,}")
    print(f"Val tokens:   {val_tokens:,}")
    print(f"Total tokens: {train_tokens + val_tokens:,}")


if __name__ == "__main__":
    main()