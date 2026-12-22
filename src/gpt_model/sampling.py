"""Standalone logit processors and autoregressive text decoding helpers."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale logits by `1 / temperature`."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return logits / temperature


def apply_top_k(logits: torch.Tensor, top_k: int | None) -> torch.Tensor:
    """Keep only the highest `top_k` logits along the vocabulary dimension."""
    if top_k is None or top_k <= 0 or top_k >= logits.shape[-1]:
        return logits
    values, _ = torch.topk(logits, top_k, dim=-1)
    cutoff = values[:, -1].unsqueeze(-1)
    return torch.where(logits < cutoff, torch.full_like(logits, float("-inf")), logits)


def apply_top_p(logits: torch.Tensor, top_p: float | None) -> torch.Tensor:
    """Apply nucleus (top-p) filtering keeping minimal smallest set with cumulative prob >= top_p."""
    if top_p is None or top_p >= 1.0:
        return logits
    if top_p <= 0.0:
        raise ValueError("top_p must lie in (0, 1]")
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    remove = cum_probs > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    filtered = sorted_logits.masked_fill(remove, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, sorted_indices, filtered)


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample a single token index `(B, 1)` from `(B, V)` logits."""
    warped = apply_temperature(logits, temperature)
    warped = apply_top_k(warped, top_k)
    warped = apply_top_p(warped, top_p)
    probs = F.softmax(warped, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)
