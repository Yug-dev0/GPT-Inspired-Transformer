"""Character and Byte-Pair Encoding (BPE) tokenizers for GPTLanguageModel."""
from __future__ import annotations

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
    def load(cls, path: str | pathlib.Path) -> "CharTokenizer":
        payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
