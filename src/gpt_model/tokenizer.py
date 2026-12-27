"""Character and Byte-Pair Encoding (BPE) tokenizers for GPTLanguageModel."""
from __future__ import annotations

import collections
import json
import pathlib
from typing import Any


class CharTokenizer:
    """Deterministic character-level tokenizer with JSON serialization."""

    kind = "char"

    def __init__(self, chars: list[str] | tuple[str, ...]) -> None:
        self.chars = sorted(set(chars))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        if not text:
            raise ValueError("Cannot build CharTokenizer from empty text")
        return cls(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        unknown = [ch for ch in text if ch not in self.stoi]
        if unknown:
            raise KeyError(f"Unknown character(s): {unknown!r}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int] | tuple[int, ...]) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "chars": self.chars}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CharTokenizer":
        return cls(payload["chars"])

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        target = pathlib.Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "CharTokenizer | BPETokenizer":
        return tokenizer_from_dict(json.loads(pathlib.Path(path).read_text(encoding="utf-8")))


class BPETokenizer:
    """Compact UTF-8 byte-level Byte-Pair Encoding (BPE) tokenizer."""

    kind = "bpe"

    def __init__(self, merges: dict[tuple[int, int], int]) -> None:
        self.merges = {tuple(pair): int(idx) for pair, idx in merges.items()}
        self.vocab: dict[int, bytes] = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in sorted(self.merges.items(), key=lambda item: item[1]):
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    @staticmethod
    def _pair_stats(ids: list[int]) -> collections.Counter[tuple[int, int]]:
        return collections.Counter(zip(ids, ids[1:]))

    @staticmethod
    def _merge_ids(ids: list[int], pair: tuple[int, int], replacement: int) -> list[int]:
        merged: list[int] = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                merged.append(replacement)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    @classmethod
    def train(cls, text: str, target_vocab_size: int = 320) -> "BPETokenizer":
        if target_vocab_size < 256:
            raise ValueError("target_vocab_size must be at least 256 for byte-level BPE")
        ids = list(text.encode("utf-8"))
        merges: dict[tuple[int, int], int] = {}
        num_merges = target_vocab_size - 256
        for step in range(num_merges):
            stats = cls._pair_stats(ids)
            if not stats:
                break
            pair = max(stats, key=lambda k: (stats[k], -k[0], -k[1]))
            if stats[pair] < 2:
                break
            new_id = 256 + step
            ids = cls._merge_ids(ids, pair, new_id)
            merges[pair] = new_id
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = self._pair_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge_ids(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int] | tuple[int, ...]) -> str:
        raw = b"".join(self.vocab[int(i)] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, Any]:
        serialized_merges = [[p[0], p[1], idx] for p, idx in sorted(self.merges.items(), key=lambda x: x[1])]
        return {"kind": self.kind, "vocab_size": self.vocab_size, "merges": serialized_merges}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BPETokenizer":
        merges = {(int(p0), int(p1)): int(idx) for p0, p1, idx in payload["merges"]}
        return cls(merges)

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        target = pathlib.Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    def vocab_table(self) -> list[dict[str, Any]]:
        """Return token id and byte/text representation entries."""
        return [
            {"id": idx, "bytes": list(raw), "text": raw.decode("utf-8", errors="replace")}
            for idx, raw in sorted(self.vocab.items())
        ]


def tokenizer_from_dict(payload: dict[str, Any]) -> CharTokenizer | BPETokenizer:
    """Reconstruct either a CharTokenizer or BPETokenizer from serialized dict."""
    kind = payload.get("kind", "char")
    if kind == "bpe":
        return BPETokenizer.from_dict(payload)
    return CharTokenizer.from_dict(payload)


def compression_report(tokenizer: CharTokenizer | BPETokenizer, text: str) -> dict[str, Any]:
    """Measure token compression efficiency relative to raw characters and UTF-8 bytes."""
    encoded = tokenizer.encode(text)
    raw_bytes = len(text.encode("utf-8"))
    tok_count = max(1, len(encoded))
    return {
        "kind": tokenizer.kind,
        "vocab_size": tokenizer.vocab_size,
        "chars": len(text),
        "utf8_bytes": raw_bytes,
        "tokens": len(encoded),
        "chars_per_token": round(len(text) / tok_count, 3),
        "bytes_per_token": round(raw_bytes / tok_count, 3),
    }


def build_tokenizer(kind: str, text: str, *, vocab_size: int = 320) -> CharTokenizer | BPETokenizer:
    """Train/build a tokenizer of `kind` ('char' or 'bpe') from `text`."""
    mode = kind.strip().lower()
    if mode == "char":
        return CharTokenizer.from_text(text)
    if mode == "bpe":
        return BPETokenizer.train(text, target_vocab_size=vocab_size)
    raise ValueError(f"Unknown tokenizer kind {kind!r}; expected 'char' or 'bpe'")

