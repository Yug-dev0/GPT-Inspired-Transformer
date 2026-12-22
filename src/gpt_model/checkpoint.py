"""Checkpoint serialization supporting both raw state_dicts (.pth) and structured bundles."""
from __future__ import annotations

import pathlib
from typing import Any

import torch


def save_checkpoint(
    path: str | pathlib.Path,
    *,
    state_dict: dict[str, torch.Tensor],
    config_dict: dict[str, Any],
    tokenizer_dict: dict[str, Any],
    metrics: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Save a structured checkpoint containing weights, config, tokenizer, and metrics."""
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "gpt-bundle-v1",
            "config": dict(config_dict),
            "tokenizer": dict(tokenizer_dict),
            "state_dict": state_dict,
            "metrics": metrics or {},
        },
        target,
    )
    return target


def load_checkpoint(path: str | pathlib.Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load either a raw `state_dict` `.pth` file or a structured `gpt-bundle-v1` checkpoint."""
    raw = torch.load(pathlib.Path(path), map_location=map_location, weights_only=True)
    if isinstance(raw, dict) and "state_dict" in raw and "config" in raw:
        return raw
    return {"format": "raw-state-dict", "state_dict": raw, "config": None, "tokenizer": None, "metrics": {}}


def inspect_checkpoint(path: str | pathlib.Path) -> dict[str, Any]:
    """Summarize checkpoint format, tensor count, parameter elements, and bundled metadata."""
    ckpt = load_checkpoint(path, map_location="cpu")
    sd = ckpt["state_dict"]
    floating = sum(int(t.numel()) for t in sd.values() if t.is_floating_point())
    file_path = pathlib.Path(path)
    return {
        "path": str(file_path),
        "size_mb": round(file_path.stat().st_size / (1024 * 1024), 2),
        "format": ckpt.get("format", "unknown"),
        "tensors": len(sd),
        "floating_elements": floating,
        "has_config": ckpt.get("config") is not None,
        "has_tokenizer": ckpt.get("tokenizer") is not None,
        "metrics": ckpt.get("metrics", {}),
    }

