import os
import numpy as np
import torch
from torch.utils.data import Dataset


class TokenMemmapDataset(Dataset):
    """Memory-mapped next-token prediction dataset over a uint16 .bin token file."""

    def __init__(self, bin_path: str, block_size: int) -> None:
        if not os.path.exists(bin_path):
            raise FileNotFoundError(f"Token binary file not found: {bin_path}")

        self.bin_path = bin_path
        self.block_size = block_size

        # Determine total number of uint16 tokens from file size (2 bytes per token)
        file_bytes = os.path.getsize(bin_path)
        self.num_tokens = file_bytes // np.dtype(np.uint16).itemsize

        if self.num_tokens <= block_size:
            raise ValueError(
                f"Dataset has {self.num_tokens} tokens, must be > block_size ({block_size})."
            )

        self._memmap: np.memmap | None = None

    def _get_data(self) -> np.memmap:
        if self._memmap is None:
            self._memmap = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        return self._memmap

    def __len__(self) -> int:
        # Number of valid non-overlapping or strided windows
        return (self.num_tokens - 1) // self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        data = self._get_data()
        # Sample a random start offset for diverse context windows every epoch
        max_start = self.num_tokens - self.block_size - 1
        start = int(torch.randint(0, max_start + 1, (1,)).item())

        chunk = data[start : start + self.block_size + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


if __name__ == "__main__":
    from tokenizer.tokenizer import HindiTokenizer

    tok = HindiTokenizer("artifacts/tokenizer/hindi_bpe_16384.json")
    ds = TokenMemmapDataset("artifacts/tokenized/val.bin", block_size=64)

    print(f"Total val tokens: {ds.num_tokens:,} | Dataset length (blocks): {len(ds):,}")
    x, y = ds[0]
    print(f"x shape: {x.shape}, dtype: {x.dtype}")
    print(f"y shape: {y.shape}, dtype: {y.dtype}")
    assert torch.equal(x[1:], y[:-1]), "Target y must be x shifted right by 1 token!"
    print("Decoded sample x:", tok.decode(x.tolist()[:30]))
    print("Dataset verification PASSED!")