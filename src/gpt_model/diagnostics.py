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


@torch.no_grad()
def attention_entropy(model: nn.Module, idx: torch.Tensor) -> list[dict[str, float]]:
    """Compute mean Shannon entropy (in nats) across each block's causal attention heads."""
    was_training = model.training
    model.eval()
    try:
        model(idx)
        block_maps = model.attention_maps()
    finally:
        model.train(was_training)

    summary = []
    for block_idx, heads in enumerate(block_maps):
        entropies = []
        for attn in heads:
            clamped = torch.clamp(attn, min=1e-9)
            ent = -(clamped * torch.log(clamped)).sum(dim=-1).mean().item()
            entropies.append(ent)
        summary.append({
            "block": block_idx,
            "num_heads": len(entropies),
            "mean_entropy_nats": round(sum(entropies) / len(entropies), 4) if entropies else 0.0,
        })
    return summary


def gradient_norms(model: nn.Module) -> list[dict[str, Any]]:
    """Summarize L2 gradient and parameter norms after backward()."""
    out: list[dict[str, Any]] = []
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        out.append({
            "name": name,
            "param_norm": round(float(param.detach().norm().item()), 5),
            "grad_norm": round(float(param.grad.detach().norm().item()), 5),
        })
    return out


@torch.no_grad()
def top_attended_positions(model: nn.Module, idx: torch.Tensor, *, block_idx: int = 0, top_k: int = 3) -> list[list[int]]:
    """Return top-k attended key indices for the final query token across each head in `block_idx`."""
    was_training = model.training
    model.eval()
    try:
        model(idx)
        maps = model.attention_maps()[block_idx]
    finally:
        model.train(was_training)

    results: list[list[int]] = []
    for attn in maps:
        last_row = attn[0, -1]
        k = min(top_k, last_row.shape[0])
        _, indices = torch.topk(last_row, k)
        results.append([int(i.item()) for i in indices])
    return results


@torch.no_grad()
def weight_health_report(model: nn.Module) -> dict[str, Any]:
    """Check all parameters for NaN/Inf and summarize global mean/std/max magnitudes."""
    nan_params = []
    inf_params = []
    total = 0
    sum_sq = 0.0
    max_abs = 0.0
    for name, param in model.named_parameters():
        data = param.detach().float()
        if torch.isnan(data).any():
            nan_params.append(name)
        if torch.isinf(data).any():
            inf_params.append(name)
        total += data.numel()
        sum_sq += float((data ** 2).sum().item())
        max_abs = max(max_abs, float(data.abs().max().item()))
    rms = (sum_sq / max(1, total)) ** 0.5
    return {
        "healthy": not nan_params and not inf_params,
        "nan_params": nan_params,
        "inf_params": inf_params,
        "rms_weight": round(rms, 5),
        "max_abs_weight": round(max_abs, 5),
    }



