"""Language modeling metrics: NLL, perplexity, BPC, accuracy, and chunked split evaluation."""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_perplexity(nll: float) -> float:
    """Convert natural-log NLL into perplexity `exp(nll)` with overflow guard."""
    return math.exp(min(float(nll), 50.0))


def bits_per_character(nll: float) -> float:
    """Convert natural-log NLL into base-2 entropy (bits per character)."""
    return float(nll) / math.log(2.0)


@torch.no_grad()
def top1_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute next-token top-1 prediction accuracy for logits `(B, T, V)` or `(N, V)`."""
    if logits.ndim == 3:
        preds = logits.argmax(dim=-1).reshape(-1)
        gold = targets.reshape(-1)
    else:
        preds = logits.argmax(dim=-1)
        gold = targets.reshape(-1)
    return float((preds == gold).float().mean().item())


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    data: torch.Tensor,
    block_size: int,
    *,
    batch_size: int = 32,
    max_chunks: int | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Deterministically evaluate non-overlapping sequences from a contiguous 1D token tensor."""
    if len(data) <= block_size:
        raise ValueError(f"Token stream length {len(data)} must exceed block_size {block_size}")
    was_training = model.training
    model.eval()
    starts = list(range(0, len(data) - block_size, block_size))
    if max_chunks is not None:
        starts = starts[:max_chunks]

    total_nll = 0.0
    total_correct = 0
    total_tokens = 0
    try:
        for i in range(0, len(starts), batch_size):
            batch_starts = starts[i : i + batch_size]
            xb = torch.stack([data[s : s + block_size] for s in batch_starts]).to(device)
            yb = torch.stack([data[s + 1 : s + block_size + 1] for s in batch_starts]).to(device)
            logits, _ = model(xb)
            flat_logits = logits.reshape(-1, logits.shape[-1])
            flat_y = yb.reshape(-1)
            total_nll += float(F.cross_entropy(flat_logits, flat_y, reduction="sum").item())
            total_correct += int((flat_logits.argmax(dim=-1) == flat_y).sum().item())
            total_tokens += int(flat_y.numel())
    finally:
        model.train(was_training)

    mean_nll = total_nll / total_tokens
    return {
        "nll": round(mean_nll, 4),
        "perplexity": round(compute_perplexity(mean_nll), 3),
        "bpc": round(bits_per_character(mean_nll), 4),
        "accuracy": round(total_correct / total_tokens, 4),
        "tokens_evaluated": total_tokens,
    }


@torch.no_grad()
def measure_generation_throughput(model: nn.Module, *, prompt_len: int = 16, new_tokens: int = 64) -> dict[str, float]:
    """Measure autoregressive generation latency and tokens/sec on the model's device."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    idx = torch.zeros((1, prompt_len), dtype=torch.long, device=device)
    t0 = time.perf_counter()
    try:
        model.generate(idx, max_new_tokens=new_tokens)
    finally:
        model.train(was_training)
    elapsed = max(1e-6, time.perf_counter() - t0)
    return {
        "new_tokens": new_tokens,
        "elapsed_sec": round(elapsed, 4),
        "tokens_per_sec": round(new_tokens / elapsed, 2),
    }


def loss_summary(history: dict[str, list[float]]) -> dict[str, float | int | None]:
    """Summarize initial, minimum, and final validation/training losses from a Trainer history dict."""
    vals = history.get("val_loss", [])
    trains = history.get("train_loss", [])
    steps = history.get("steps", [])
    if not vals:
        return {"evaluations": 0, "best_val_loss": None, "best_step": None, "reduction_pct": None}
    best_idx = min(range(len(vals)), key=lambda i: vals[i])
    initial = vals[0]
    reduction = ((initial - vals[best_idx]) / initial * 100.0) if initial > 0 else 0.0
    return {
        "evaluations": len(vals),
        "initial_val_loss": round(initial, 4),
        "best_val_loss": round(vals[best_idx], 4),
        "final_train_loss": round(trains[-1], 4) if trains else None,
        "best_step": int(steps[best_idx]) if steps else best_idx,
        "reduction_pct": round(reduction, 2),
    }


