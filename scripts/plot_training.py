#!/usr/bin/env python3
"""Parse training logs (src/gpt_model/logs.txt) and render a headless loss curve PNG."""
from __future__ import annotations

import argparse
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_LOG = pathlib.Path(__file__).resolve().parent.parent / "src" / "gpt_model" / "logs.txt"
STEP_RE = re.compile(r"step\s+(\d+):\s+train loss\s+([0-9.]+),\s+val loss\s+([0-9.]+)")


def parse_training_log(path: pathlib.Path) -> tuple[list[int], list[float], list[float]]:
    """Extract `(steps, train_losses, val_losses)` from formatted training log output."""
    steps, train_losses, val_losses = [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = STEP_RE.search(line)
        if m:
            steps.append(int(m.group(1)))
            train_losses.append(float(m.group(2)))
            val_losses.append(float(m.group(3)))
    return steps, train_losses, val_losses


def plot_losses(
    steps: list[int],
    train_losses: list[float],
    val_losses: list[float],
    out_path: pathlib.Path,
) -> pathlib.Path:
    if not steps:
        raise ValueError("No training steps found in log")
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(steps, train_losses, label="Train NLL", marker="o", markersize=3)
    ax.plot(steps, val_losses, label="Val NLL", marker="s", markersize=3)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Cross-Entropy Loss (NLL)")
    ax.set_title("GPT-Inspired Transformer Training Progression")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render loss curve from training log.")
    parser.add_argument("--log", default=str(DEFAULT_LOG))
    parser.add_argument("--out", default="/tmp/gpt_loss_curve.png")
    args = parser.parse_args(argv)

    steps, tr, va = parse_training_log(pathlib.Path(args.log))
    saved = plot_losses(steps, tr, va, pathlib.Path(args.out))
    print(f"Plotted {len(steps)} logged checkpoints -> {saved}")


if __name__ == "__main__":
    main()
