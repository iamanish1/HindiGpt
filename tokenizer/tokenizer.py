import json
import regex as re


class HindiTokenizer:
    """Byte-Level BPE tokenizer for Hindi text."""

    def __init__(self, artifact_path: str = "artifacts/tokenizer/hindi_bpe_16384.json") -> None:
        with open(artifact_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.vocab_size: int = data["vocab_size"]
        self.pattern: str = data["pattern"]
        self.compiled_pattern = re.compile(self.pattern)
        self.byte_offset: int = data["byte_offset"]

        # Special tokens: {"<|endoftext|>": 0, "<|pad|>": 1, "<|unk|>": 2}
        self.special_tokens: dict[str, int] = data["special_tokens"]
        self.inverse_special_tokens: dict[int, str] = {
            idx: tok for tok, idx in self.special_tokens.items()
        }

        self.eos_id: int = self.special_tokens["<|endoftext|>"]
        self.pad_id: int = self.special_tokens["<|pad|>"]
        self.unk_id: int = self.special_tokens["<|unk|>"]

        # Merges: {(p0, p1): new_id} in exact merge priority order (lower new_id = higher priority)
        self.merges: dict[tuple[int, int], int] = {
            (p0, p1): new_id for p0, p1, new_id in data["merges"]
        }

        # Build id -> raw UTF-8 bytes lookup table for fast decoding
        self.id_to_bytes: dict[int, bytes] = {
            b + self.byte_offset: bytes([b]) for b in range(256)
        }
        for (p0, p1), new_id in self.merges.items():
            self.id_to_bytes[new_id] = self.id_to_bytes[p0] + self.id_to_bytes[p1]

        # Regex to split out special tokens before normal BPE pre-tokenization
        escaped_specials = [re.escape(tok) for tok in self.special_tokens]
        self._special_split_re = re.compile("(" + "|".join(escaped_specials) + ")")

        # Cache frequent pre-tokenized word chunks -> encoded token tuple
        self._chunk_cache: dict[str, tuple[int, ...]] = {}

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        """Encode a single regex pre-token chunk using learned BPE merge priority."""
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached

        ids = [b + self.byte_offset for b in chunk.encode("utf-8")]

        while len(ids) >= 2:
            # Find the adjacent pair with the lowest merge ID (earliest learned merge)
            best_pair: tuple[int, int] | None = None
            best_rank = float("inf")

            for pair in zip(ids, ids[1:]):
                rank = self.merges.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            # Merge all non-overlapping occurrences of best_pair
            new_id = int(best_rank)
            p0, p1 = best_pair
            merged: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == p0 and ids[i + 1] == p1:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged

        result = tuple(ids)
        if len(self._chunk_cache) < 200_000:
            self._chunk_cache[chunk] = result
        return result

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        """Encode a string (including any special tokens) into a list of token IDs."""
        if not text:
            return [self.eos_id] if add_eos else []

        output_ids: list[int] = []
        segments = self._special_split_re.split(text)

        for segment in segments:
            if not segment:
                continue
            if segment in self.special_tokens:
                output_ids.append(self.special_tokens[segment])
            else:
                for match in self.compiled_pattern.finditer(segment):
                    output_ids.extend(self._encode_chunk(match.group(0)))

        if add_eos:
            output_ids.append(self.eos_id)
        return output_ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        """Decode a list of token IDs back into a UTF-8 string."""
        out_parts: list[str] = []
        byte_buffer = bytearray()

        for token_id in ids:
            if token_id in self.inverse_special_tokens:
                if byte_buffer:
                    out_parts.append(byte_buffer.decode("utf-8", errors="replace"))
                    byte_buffer.clear()
                if not skip_special_tokens:
                    out_parts.append(self.inverse_special_tokens[token_id])
            elif token_id in self.id_to_bytes:
                byte_buffer.extend(self.id_to_bytes[token_id])
            else:
                if byte_buffer:
                    out_parts.append(byte_buffer.decode("utf-8", errors="replace"))
                    byte_buffer.clear()
                if not skip_special_tokens:
                    out_parts.append("<|unk|>")

        if byte_buffer:
            out_parts.append(byte_buffer.decode("utf-8", errors="replace"))

        return "".join(out_parts)

    def inspect_tokens(self, text: str) -> list[tuple[int, str]]:
        """Debug helper: show each token ID alongside its decoded UTF-8 piece."""
        ids = self.encode(text)
        return [(tid, self.decode([tid])) for tid in ids]


if __name__ == "__main__":
    tok = HindiTokenizer("artifacts/tokenizer/hindi_bpe_16384.json")

    sample_texts = [
        "कृष्ण जन्माष्टमी एक वार्षिक हिंदू त्योहार है।",
        "अंतर्राष्ट्रीय विज्ञान और कृत्रिम बुद्धिमत्ता (AI) का भविष्य उज्ज्वल है।",
        "पहला लेख समाप्त।<|endoftext|>दूसरा लेख शुरू।",
    ]

    for text in sample_texts:
        ids = tok.encode(text)
        reconstructed = tok.decode(ids)
        assert reconstructed == text, f"Round-trip mismatch!\nOrig: {text}\nDec:  {reconstructed}"
        print(f"Text:   {text}")
        print(f"Tokens ({len(ids)}): {tok.inspect_tokens(text)}")
        print("-" * 60)

    print("All round-trip encode/decode checks PASSED!")