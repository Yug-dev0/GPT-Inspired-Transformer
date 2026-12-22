"""Architectural summary and causal-mask verification diagnostics for GPTLanguageModel."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def model_parameter_summary(model: nn.Module) -> dict[str, Any]:
    """Break down trainable parameter counts by top-level sub-module."""
    breakdown: dict[str, int] = {}
    for name, module in model.named_children():
        breakdown[name] = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    buffers = sum(b.numel() for b in model.buffers())
    return {
        "trainable_params": total,
        "trainable_millions": round(total / 1e6, 4),
        "buffer_elements": buffers,
        "by_submodule": breakdown,
    }


@torch.no_grad()
def verify_causal_invariance(model: nn.Module, seq_len: int = 12, prefix_len: int = 5) -> float:
    """Confirm perturbing tokens after `prefix_len` never changes logits for `0..prefix_len-1`."""
    if prefix_len >= seq_len:
        raise ValueError("prefix_len must be strictly less than seq_len")
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    vocab = getattr(model, "vocab_size", 64)
    try:
        x1 = torch.randint(0, vocab, (1, seq_len), device=device)
        x2 = x1.clone()
        x2[:, prefix_len:] = (x2[:, prefix_len:] + 1) % vocab
        logits1, _ = model(x1)
        logits2, _ = model(x2)
        return float((logits1[:, :prefix_len, :] - logits2[:, :prefix_len, :]).abs().max().item())
    finally:
        model.train(was_training)
