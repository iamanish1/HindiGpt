import argparse
import json
import os
from datasets import load_dataset
from tqdm import tqdm


def download_hindi_wiki(output_path: str, max_doc: int | None = None) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.hi",
        split="train",
        streaming=True,
    )

    count = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for item in tqdm(dataset, total=max_doc, desc="Downloading Hindi Wikipedia"):
            if max_doc is not None and count >= max_doc:
                break
            record = {
                "id": item["id"],
                "title": item["title"],
                "text": item["text"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"Downloaded {count} documents to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Hindi Wikipedia dataset")
    parser.add_argument(
        "--output_path",
        type=str,
        default="artifacts/raw/hindi_wiki.jsonl",
        help="Path to save the downloaded dataset",
    )
    parser.add_argument(
        "--max_doc",
        type=int,
        default=None,
        help="Maximum number of documents to download (default: all)",
    )
    args = parser.parse_args()
    download_hindi_wiki(args.output_path, args.max_doc)