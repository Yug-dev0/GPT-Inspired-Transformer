"""Standalone logit processors and autoregressive text decoding helpers."""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
from torch.nn import functional as F


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale logits by `1 / temperature`."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return logits / temperature


def apply_repetition_penalty(logits: torch.Tensor, context: torch.Tensor, penalty: float = 1.0) -> torch.Tensor:
    """Penalize repeated tokens already present in `context` following CTRL/HF convention."""
    if penalty == 1.0:
        return logits
    if penalty <= 0.0:
        raise ValueError("repetition penalty must be positive")
    warped = logits.clone()
    for batch_idx in range(context.shape[0]):
        seen = torch.unique(context[batch_idx])
        scores = warped[batch_idx, seen]
        warped[batch_idx, seen] = torch.where(scores < 0, scores * penalty, scores / penalty)
    return warped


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
    context: torch.Tensor | None = None,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample a single token index `(B, 1)` from `(B, V)` logits."""
    warped = apply_temperature(logits, temperature)
    if context is not None and repetition_penalty != 1.0:
        warped = apply_repetition_penalty(warped, context, repetition_penalty)
    warped = apply_top_k(warped, top_k)
    warped = apply_top_p(warped, top_p)
    probs = F.softmax(warped, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate_text(
    model: nn.Module,
    tokenizer,
    *,
    prompt: str = "",
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    seed: int = 1337,
    on_token: Callable[[str], None] | None = None,
) -> str:
    """Decode text autoregressively from `prompt` with optional streaming token callback."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    block_size = model.config.block_size
    ids = tokenizer.encode(prompt) if prompt else [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    g = torch.Generator(device=device).manual_seed(seed)

    try:
        for _ in range(max_new_tokens):
            cond = idx[:, -block_size:]
            logits, _ = model(cond)
            next_tok = sample_next_token(
                logits[:, -1, :],
                context=cond,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                generator=g,
            )
            idx = torch.cat((idx, next_tok), dim=1)
            if on_token is not None:
                on_token(tokenizer.decode([int(next_tok.item())]))
    finally:
        model.train(was_training)

    return tokenizer.decode(idx[0].tolist())


@torch.no_grad()
def greedy_decode(model: nn.Module, tokenizer, *, prompt: str = "", max_new_tokens: int = 100) -> str:
    """Deterministically decode tokens by selecting argmax logits at each step."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    block_size = model.config.block_size
    ids = tokenizer.encode(prompt) if prompt else [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    try:
        for _ in range(max_new_tokens):
            cond = idx[:, -block_size:]
            logits, _ = model(cond)
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            idx = torch.cat((idx, next_tok), dim=1)
    finally:
        model.train(was_training)
    return tokenizer.decode(idx[0].tolist())


def batch_generate_texts(
    model: nn.Module,
    tokenizer,
    prompts: list[str],
    *,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    seed: int = 1337,
) -> list[str]:
    """Generate completions for multiple string prompts cleanly."""
    return [
        generate_text(
            model,
            tokenizer,
            prompt=p,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed + offset,
        )
        for offset, p in enumerate(prompts)
    ]


