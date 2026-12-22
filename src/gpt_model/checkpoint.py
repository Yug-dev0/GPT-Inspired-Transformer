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
