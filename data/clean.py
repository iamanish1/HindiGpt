import argparse
import os 
import json 
import hashlib 
import random 
import re 
import unicodedata 

URL_Pattern = re.compile(r"https?://\S+|www\.\S+")
HTM_Pattern = re.compile(r"<.*?>")


def normalize_text(text: str)-> str: 
    text = unicodedata.normalize("NFKC", text)
    text = URL_Pattern.sub("", text)
    text = HTM_Pattern.sub("", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned

def devanagari_ratio(text: str)-> float: 
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0.0
    deva_count = sum(1 for ch in non_ws if "\u0900" <= ch <= "\u097F")
    return deva_count / len(non_ws)

def clean_corpus(
    input_path: str,
    train_path: str,
    val_path: str,
    min_chars: int = 50,
    min_deva_ratio: float = 0.60,
    val_ratio: float = 0.02,
    seed: int = 42,
) -> None:
    os.makedirs(os.path.dirname(train_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(val_path) or ".", exist_ok=True)

    seen_hashes: set[str] = set()
    cleaned_docs: list[dict] = []

    raw_count = 0
    filtered_count = 0
    duplicate_count = 0

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            raw_count += 1
            record = json.loads(line)
            text = normalize_text(record.get("text", ""))

            # Filter short or low-Devanagari documents
            if len(text) < min_chars or devanagari_ratio(text) < min_deva_ratio:
                filtered_count += 1
                continue

            # Exact SHA-256 deduplication on normalized text
            doc_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if doc_hash in seen_hashes:
                duplicate_count += 1
                continue
            seen_hashes.add(doc_hash)

            cleaned_docs.append({
                "id": record.get("id", ""),
                "title": normalize_text(record.get("title", "")),
                "text": text,
            })

    # Deterministic document-level train/val split
    rng = random.Random(seed)
    rng.shuffle(cleaned_docs)

    val_size = max(1, int(len(cleaned_docs) * val_ratio)) if cleaned_docs else 0
    val_docs = cleaned_docs[:val_size]
    train_docs = cleaned_docs[val_size:]

    with open(train_path, "w", encoding="utf-8") as f:
        for doc in train_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for doc in val_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    train_chars = sum(len(d["text"]) for d in train_docs)
    val_chars = sum(len(d["text"]) for d in val_docs)

    print("=== Data Cleaning Report ===")
    print(f"Raw documents:        {raw_count}")
    print(f"Filtered (short/non-HI): {filtered_count}")
    print(f"Duplicates removed:   {duplicate_count}")
    print(f"Train documents:      {len(train_docs)} ({train_chars:,} chars)")
    print(f"Val documents:        {len(val_docs)} ({val_chars:,} chars)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean Hindi JSONL corpus and split train/val.")
    parser.add_argument("--input_path", type=str, default="artifacts/raw/hindi_wiki.jsonl")
    parser.add_argument("--train_path", type=str, default="artifacts/cleaned/train.jsonl")
    parser.add_argument("--val_path", type=str, default="artifacts/cleaned/val.jsonl")
    parser.add_argument("--min_chars", type=int, default=50)
    parser.add_argument("--min_deva_ratio", type=float, default=0.60)
    parser.add_argument("--val_ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    clean_corpus(
        input_path=args.input_path,
        train_path=args.train_path,
        val_path=args.val_path,
        min_chars=args.min_chars,
        min_deva_ratio=args.min_deva_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )