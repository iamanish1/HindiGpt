import argparse
from collections import Counter
import json
import os
import regex as re
from tqdm import tqdm

from tokenizer.base import train_bpe_fast


# Devanagari-safe GPT-4 style pre-tokenization regex:
# [\p{L}\p{M}]+ keeps Devanagari consonants together with vowel matras (\p{M}),
# halant (्), and anusvara (ं) so words never split mid-syllable.
HINDI_SPLIT_PATTERN = r""" ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"""

SPECIAL_TOKENS = {
    "<|endoftext|>": 0,
    "<|pad|>": 1,
    "<|unk|>": 2,
}
BYTE_OFFSET = len(SPECIAL_TOKENS)  # 3 (raw bytes 0..255 map to IDs 3..258)


def build_word_freqs(
    train_path: str,
    pattern: str = HINDI_SPLIT_PATTERN,
    min_freq: int = 2,
    max_docs: int | None = None,
) -> dict[tuple[int, ...], int]:
    """Stream cleaned JSONL documents and count pre-tokenized UTF-8 byte-tuple frequencies."""
    compiled = re.compile(pattern)
    counts: Counter[tuple[int, ...]] = Counter()

    with open(train_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(tqdm(f, total=max_docs, desc="Pre-tokenizing corpus")):
            if max_docs is not None and idx >= max_docs:
                break
            text = json.loads(line)["text"]
            for match in compiled.finditer(text):
                chunk = match.group(0)
                token_tuple = tuple(b + BYTE_OFFSET for b in chunk.encode("utf-8"))
                counts[token_tuple] += 1

    filtered = {tokens: freq for tokens, freq in counts.items() if freq >= min_freq}
    print(f"Unique pre-tokens (raw): {len(counts):,} | Kept (freq >= {min_freq}): {len(filtered):,}")
    return filtered


def train_and_save_tokenizer(
    train_path: str,
    output_path: str,
    vocab_size: int = 16384,
    min_freq: int = 2,
    max_docs: int | None = None,
) -> None:
    if vocab_size <= BYTE_OFFSET + 256:
        raise ValueError(f"vocab_size must be greater than {BYTE_OFFSET + 256}")

    word_freqs = build_word_freqs(
        train_path=train_path,
        pattern=HINDI_SPLIT_PATTERN,
        min_freq=min_freq,
        max_docs=max_docs,
    )

    num_merges = vocab_size - (BYTE_OFFSET + 256)
    merges = train_bpe_fast(
        word_freqs=word_freqs,
        num_merges=num_merges,
        start_id=BYTE_OFFSET + 256,
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    serialized_merges = [[p0, p1, new_id] for (p0, p1), new_id in merges.items()]

    artifact = {
        "vocab_size": BYTE_OFFSET + 256 + len(merges),
        "pattern": HINDI_SPLIT_PATTERN,
        "special_tokens": SPECIAL_TOKENS,
        "byte_offset": BYTE_OFFSET,
        "merges": serialized_merges,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)

    print(f"Saved tokenizer with {artifact['vocab_size']} tokens to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom Byte-Level BPE tokenizer on Hindi corpus.")
    parser.add_argument("--train_path", type=str, default="artifacts/cleaned/train.jsonl")
    parser.add_argument("--output_path", type=str, default="artifacts/tokenizer/hindi_bpe_16384.json")
    parser.add_argument("--vocab_size", type=int, default=16384)
    parser.add_argument("--min_freq", type=int, default=2)
    parser.add_argument("--max_docs", type=int, default=None)
    args = parser.parse_args()

    train_and_save_tokenizer(
        train_path=args.train_path,
        output_path=args.output_path,
        vocab_size=args.vocab_size,
        min_freq=args.min_freq,
        max_docs=args.max_docs,
    )