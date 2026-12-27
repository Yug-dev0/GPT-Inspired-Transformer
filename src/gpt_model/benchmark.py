"""Throughput and latency benchmark for GPTLanguageModel configurations."""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any

import torch

from .config import ModelConfig
from .diagnostics import model_parameter_summary
from .metrics import measure_generation_throughput
from .model.gpt import GPTLanguageModel

PRESETS: dict[str, dict[str, Any]] = {
    "tiny": {"block_size": 32, "n_embd": 64, "n_head": 4, "n_layer": 2, "batch_size": 8},
    "small": {"block_size": 64, "n_embd": 128, "n_head": 4, "n_layer": 4, "batch_size": 8},
    "gpt-10m": {"block_size": 256, "n_embd": 384, "n_head": 6, "n_layer": 6, "batch_size": 4},
}


def benchmark_preset(
    name: str,
    *,
    vocab_size: int = 106,
    steps: int = 10,
    batch_size: int | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Benchmark forward/backward training throughput and generation speed for a model preset."""
    if name not in PRESETS:
        raise KeyError(f"Unknown preset {name!r}; expected one of {tuple(PRESETS)}")
    p = PRESETS[name]
    cfg = ModelConfig(
        block_size=p["block_size"],
        n_embd=p["n_embd"],
        n_head=p["n_head"],
        n_layer=p["n_layer"],
        batch_size=batch_size or p["batch_size"],
        dropout=0.0,
        device=device,
    )
    model = GPTLanguageModel(cfg, vocab_size=vocab_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    xb = torch.randint(0, vocab_size, (cfg.batch_size, cfg.block_size), device=device)
    yb = torch.randint(0, vocab_size, (cfg.batch_size, cfg.block_size), device=device)

    model.train()
    t0 = time.perf_counter()
    for _ in range(steps):
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    train_elapsed = max(1e-6, time.perf_counter() - t0)
    tokens_processed = steps * cfg.batch_size * cfg.block_size

    gen_stats = measure_generation_throughput(model, prompt_len=min(16, cfg.block_size), new_tokens=32)
    summary = model_parameter_summary(model)
    return {
        "preset": name,
        "device": device,
        "params": summary["trainable_params"],
        "params_m": summary["trainable_millions"],
        "train_tokens_per_sec": round(tokens_processed / train_elapsed, 1),
        "gen_tokens_per_sec": gen_stats["tokens_per_sec"],
    }


def format_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Preset | Device | Parameters | Train tok/s | Gen tok/s |",
        "| :--- | :---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['preset']}` | {r['device']} | {r['params']:,} ({r['params_m']:.2f}M) | "
            f"{r['train_tokens_per_sec']:,.1f} | {r['gen_tokens_per_sec']:,.1f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark GPTLanguageModel training and inference throughput.")
    parser.add_argument("--presets", nargs="+", choices=tuple(PRESETS), default=["tiny", "small"])
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", default=None, help="Optional file path to save Markdown or JSON report")
    args = parser.parse_args(argv)

    rows = [
        benchmark_preset(preset, steps=args.steps, batch_size=args.batch_size, device=args.device)
        for preset in args.presets
    ]

    output = json.dumps(rows, indent=2) if args.json else format_markdown(rows)
    if args.out:
        target = pathlib.Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
