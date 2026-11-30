import argparse
import json
import tiktoken
from tqdm import tqdm

from tokenizer.tokenizer import HindiTokenizer


def benchmark_tokenizers(
    val_path: str = "artifacts/cleaned/val.jsonl",
    custom_tok_path: str = "artifacts/tokenizer/hindi_bpe_16384.json",
    max_docs: int | None = None,
) -> None:
    hindi_tok = HindiTokenizer(custom_tok_path)
    gpt2_tok = tiktoken.get_encoding("gpt2")

    total_chars = 0
    total_words = 0
    hindi_tokens = 0
    gpt2_tokens = 0

    with open(val_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(tqdm(f, total=max_docs, desc="Benchmarking on val set")):
            if max_docs is not None and idx >= max_docs:
                break
            text = json.loads(line)["text"]
            total_chars += len(text)
            total_words += len(text.split())
            hindi_tokens += len(hindi_tok.encode(text))
            gpt2_tokens += len(gpt2_tok.encode(text))

    hindi_fertility = hindi_tokens / max(1, total_words)
    gpt2_fertility = gpt2_tokens / max(1, total_words)

    hindi_cpt = total_chars / max(1, hindi_tokens)
    gpt2_cpt = total_chars / max(1, gpt2_tokens)

    reduction_pct = (1.0 - (hindi_tokens / max(1, gpt2_tokens))) * 100.0

    print("\n=== Tokenizer Benchmark Report (Validation Corpus) ===")
    print(f"Total Characters:          {total_chars:,}")
    print(f"Total Whitespace Words:    {total_words:,}")
    print("-" * 56)
    print(f"{'Metric':<28} | {'GPT-2 (50k)':<12} | {'HindiBPE (16k)':<14}")
    print("-" * 56)
    print(f"{'Total Tokens':<28} | {gpt2_tokens:<12,} | {hindi_tokens:<14,}")
    print(f"{'Fertility (Tokens / Word)':<28} | {gpt2_fertility:<12.2f} | {hindi_fertility:<14.2f}")
    print(f"{'Chars / Token':<28} | {gpt2_cpt:<12.2f} | {hindi_cpt:<14.2f}")
    print("-" * 56)
    print(f"Sequence Length Reduction: {reduction_pct:.1f}% fewer tokens than GPT-2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark custom Hindi BPE tokenizer vs GPT-2.")
    parser.add_argument("--val_path", type=str, default="artifacts/cleaned/val.jsonl")
    parser.add_argument("--tokenizer_path", type=str, default="artifacts/tokenizer/hindi_bpe_16384.json")
    parser.add_argument("--max_docs", type=int, default=None)
    args = parser.parse_args()

    benchmark_tokenizers(
        val_path=args.val_path,
        custom_tok_path=args.tokenizer_path,
        max_docs=args.max_docs,
    )