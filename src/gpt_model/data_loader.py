import pathlib

import torch

DEFAULT_CORPUS_PATH = pathlib.Path(__file__).resolve().parents[2] / "data" / "Classroom of the Elite novels 1st year.txt"


class TextDataset:
    """Character-level corpus loader and contiguous train/validation batch sampler."""

    def __init__(self, config):
        self.config = config
        self.chars = None
        self.vocab_size = None
        self.stoi = None
        self.itos = None
        self.train_data = None
        self.val_data = None
        self.raw_length = 0

    def load_data(self, filepath=None, train_ratio=0.9):
        path = pathlib.Path(filepath) if filepath else pathlib.Path(getattr(self.config, "data_path", DEFAULT_CORPUS_PATH))
        with path.open("r", encoding="utf-8") as f:
            text = f.read()
        return self.load_text(text, train_ratio=train_ratio)

    def load_text(self, text, train_ratio=0.9):
        """Initialize vocabulary and train/val tensors directly from an in-memory string."""
        if not text:
            raise ValueError("Cannot build TextDataset from empty text")
        self.raw_length = len(text)
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

        data = torch.tensor(self.encode(text), dtype=torch.long)
        n = int(train_ratio * len(data))
        self.train_data = data[:n]
        self.val_data = data[n:]
        return self

    @classmethod
    def from_tokenizer(cls, config, tokenizer, text, train_ratio=0.9):
        """Construct a TextDataset from an external CharTokenizer or BPETokenizer."""
        if not text:
            raise ValueError("Cannot build TextDataset from empty text")
        ds = cls(config)
        ds.raw_length = len(text)
        ds.vocab_size = tokenizer.vocab_size
        ds.stoi = getattr(tokenizer, "stoi", None)
        ds.itos = getattr(tokenizer, "itos", None)
        encoded = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        n = int(train_ratio * len(encoded))
        ds.train_data = encoded[:n]
        ds.val_data = encoded[n:]
        return ds

    def encode(self, s):
        if self.stoi is None:
            raise ValueError("Vocabulary has not been initialized; call load_data() first")
        unknown = [c for c in s if c not in self.stoi]
        if unknown:
            raise KeyError(f"Character(s) missing from vocabulary: {unknown!r}")
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        if self.itos is None:
            raise ValueError("Vocabulary has not been initialized; call load_data() first")
        return "".join(self.itos[int(i)] for i in ids)

    def get_batch(self, split, generator=None):
        data = self.train_data if split == "train" else self.val_data
        if data is None or len(data) <= self.config.block_size:
            raise ValueError(f"Split {split!r} is shorter than block_size + 1 ({self.config.block_size + 1})")
        ix = torch.randint(len(data) - self.config.block_size, (self.config.batch_size,), generator=generator)
        x = torch.stack([data[i : i + self.config.block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + self.config.block_size + 1] for i in ix])
        return x.to(self.config.device), y.to(self.config.device)

    def stats(self):
        return {
            "raw_chars": self.raw_length,
            "vocab_size": self.vocab_size,
            "train_tokens": len(self.train_data) if self.train_data is not None else 0,
            "val_tokens": len(self.val_data) if self.val_data is not None else 0,
        }
