"""Unified CLI for inspecting, generating from, evaluating, and training GPTLanguageModel."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

from .checkpoint import inspect_checkpoint, load_checkpoint
from .config import ModelConfig
from .data_loader import TextDataset
from .diagnostics import model_parameter_summary, verify_causal_invariance
from .model.gpt import GPTLanguageModel
from .sampling import generate_text
from .tokenizer import CharTokenizer, tokenizer_from_dict


def _load_model_and_tokenizer(args: argparse.Namespace):
    device = args.device or ModelConfig().device
    if args.weights:
        ckpt = load_checkpoint(args.weights, map_location=device)
        if ckpt["config"] is not None and ckpt["tokenizer"] is not None:
            cfg = ModelConfig.from_dict({**ckpt["config"], "device": device})
            tok = tokenizer_from_dict(ckpt["tokenizer"])
        else:
            cfg = ModelConfig(device=device)
            text = pathlib.Path(args.data or cfg.data_path).read_text(encoding="utf-8")
            tok = CharTokenizer.from_text(text)
        model = GPTLanguageModel(cfg, tok.vocab_size).to(device)
        model.load_state_dict(ckpt["state_dict"])
        return model, tok, cfg

    cfg = ModelConfig(device=device)
    text = pathlib.Path(args.data or cfg.data_path).read_text(encoding="utf-8")
    tok = CharTokenizer.from_text(text)
    model = GPTLanguageModel(cfg, tok.vocab_size).to(device)
    return model, tok, cfg


def _cmd_info(args: argparse.Namespace) -> None:
    cfg = ModelConfig(device=args.device or "cpu")
    text = pathlib.Path(args.data or cfg.data_path).read_text(encoding="utf-8")
    ds = TextDataset(cfg).load_text(text)
    model = GPTLanguageModel(cfg, ds.vocab_size)
    payload = {
        "corpus": ds.stats(),
        "model": model_parameter_summary(model),
        "causal_max_diff": verify_causal_invariance(model),
        "checkpoint": inspect_checkpoint(args.weights or cfg.weights_path)
        if pathlib.Path(args.weights or cfg.weights_path).exists()
        else None,
    }
    print(json.dumps(payload, indent=2))


def _cmd_generate(args: argparse.Namespace) -> None:
    model, tok, _ = _load_model_and_tokenizer(args)

    def _printer(piece: str) -> None:
        sys.stdout.write(piece)
        sys.stdout.flush()

    out = generate_text(
        model,
        tok,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        on_token=_printer if args.stream else None,
    )
    if args.stream:
        print()
    else:
        print(out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CLI for GPT-Inspired-Transformer.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show corpus stats, parameter breakdown, and checkpoint metadata.")
    p_info.add_argument("--data", default=None)
    p_info.add_argument("--weights", default=None)
    p_info.add_argument("--device", default="cpu")
    p_info.set_defaults(func=_cmd_info)

    p_gen = sub.add_parser("generate", help="Generate text from weights or fresh model.")
    p_gen.add_argument("--weights", default=None)
    p_gen.add_argument("--data", default=None)
    p_gen.add_argument("--prompt", default="")
    p_gen.add_argument("--max-new-tokens", type=int, default=200)
    p_gen.add_argument("--temperature", type=float, default=1.0)
    p_gen.add_argument("--top-k", type=int, default=None)
    p_gen.add_argument("--top-p", type=float, default=None)
    p_gen.add_argument("--repetition-penalty", type=float, default=1.0)
    p_gen.add_argument("--seed", type=int, default=1337)
    p_gen.add_argument("--device", default="cpu")
    p_gen.add_argument("--stream", action="store_true")
    p_gen.set_defaults(func=_cmd_generate)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
