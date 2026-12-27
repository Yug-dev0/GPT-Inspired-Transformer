"""Unified CLI for inspecting, generating from, evaluating, and training GPTLanguageModel."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

from .checkpoint import inspect_checkpoint, load_checkpoint, save_checkpoint
from .config import ModelConfig
from .data_loader import TextDataset
from .diagnostics import (
    attention_entropy,
    model_parameter_summary,
    top_attended_positions,
    verify_causal_invariance,
    weight_health_report,
)
from .metrics import evaluate_split, loss_summary
from .model.gpt import GPTLanguageModel
from .sampling import generate_text, greedy_decode
from .tokenizer import CharTokenizer, build_tokenizer, compression_report, tokenizer_from_dict
from .trainer import Trainer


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

    if args.greedy:
        print(greedy_decode(model, tok, prompt=args.prompt, max_new_tokens=args.max_new_tokens))
        return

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


def _cmd_eval(args: argparse.Namespace) -> None:
    model, tok, cfg = _load_model_and_tokenizer(args)
    text = pathlib.Path(args.data or cfg.data_path).read_text(encoding="utf-8")
    tokens = torch.tensor(tok.encode(text), dtype=torch.long)
    split_idx = int(0.9 * len(tokens))
    data_map = {"train": tokens[:split_idx], "val": tokens[split_idx:]}

    target_splits = ["train", "val"] if args.split == "both" else [args.split]
    report = {}
    for split in target_splits:
        report[split] = evaluate_split(
            model,
            data_map[split],
            cfg.block_size,
            batch_size=args.batch_size,
            max_chunks=args.max_chunks,
            device=cfg.device,
        )
    print(json.dumps(report, indent=2))


def _cmd_train(args: argparse.Namespace) -> None:
    device = args.device or ModelConfig().device
    cfg = ModelConfig(
        block_size=args.block_size,
        batch_size=args.batch_size,
        max_iters=args.max_iters,
        eval_interval=max(1, args.eval_interval),
        eval_iters=max(1, args.eval_iters),
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
        activation=args.activation,
        learning_rate=args.lr,
        device=device,
    )
    text = pathlib.Path(args.data or cfg.data_path).read_text(encoding="utf-8")
    if args.max_chars is not None:
        text = text[: args.max_chars]

    tok = build_tokenizer(args.tokenizer, text, vocab_size=args.bpe_vocab_size)
    ds = TextDataset.from_tokenizer(cfg, tok, text)

    torch.manual_seed(cfg.seed)
    model = GPTLanguageModel(cfg, tok.vocab_size).to(device)
    trainer = Trainer(model, ds, cfg)
    summary = trainer.train(verbose=not args.quiet)
    history_stats = loss_summary(trainer.history)

    if args.save:
        save_checkpoint(
            args.save,
            state_dict=model.state_dict(),
            config_dict=cfg.to_dict(),
            tokenizer_dict=tok.to_dict(),
            metrics=summary,
        )

    print(json.dumps({
        "tokenizer": tok.kind,
        "vocab_size": tok.vocab_size,
        "params": model.num_parameters(),
        "training": {**summary, **history_stats},
    }, indent=2))


def _cmd_tokenize(args: argparse.Namespace) -> None:
    text = pathlib.Path(args.data or ModelConfig().data_path).read_text(encoding="utf-8")
    if args.max_chars is not None:
        text = text[: args.max_chars]
    tok = build_tokenizer(args.kind, text, vocab_size=args.vocab_size)
    if args.out:
        tok.save(args.out)
    sample_text = args.sample or text[:80]
    ids = tok.encode(sample_text)
    report = compression_report(tok, sample_text)
    print(json.dumps({**report, "roundtrip_ok": tok.decode(ids) == sample_text}, indent=2))


def _cmd_diagnostics(args: argparse.Namespace) -> None:
    model, tok, cfg = _load_model_and_tokenizer(args)
    ids = tok.encode(args.prompt)[: cfg.block_size]
    idx = torch.tensor([ids], dtype=torch.long, device=cfg.device)
    print(json.dumps({
        "weight_health": weight_health_report(model),
        "causal_max_diff": verify_causal_invariance(model),
        "attention_entropy": attention_entropy(model, idx),
        "block0_top_attended": top_attended_positions(model, idx, block_idx=0, top_k=3),
    }, indent=2))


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
    p_gen.add_argument("--greedy", action="store_true", help="Use deterministic argmax decoding")
    p_gen.add_argument("--stream", action="store_true")
    p_gen.set_defaults(func=_cmd_generate)

    p_eval = sub.add_parser("eval", help="Evaluate chunked NLL, perplexity, BPC, and accuracy.")
    p_eval.add_argument("--weights", default=None)
    p_eval.add_argument("--data", default=None)
    p_eval.add_argument("--split", choices=("train", "val", "both"), default="val")
    p_eval.add_argument("--batch-size", type=int, default=32)
    p_eval.add_argument("--max-chunks", type=int, default=32)
    p_eval.add_argument("--device", default="cpu")
    p_eval.set_defaults(func=_cmd_eval)

    p_train = sub.add_parser("train", help="Train a configured GPT model with Char or BPE tokenizer.")
    p_train.add_argument("--data", default=None)
    p_train.add_argument("--max-chars", type=int, default=None)
    p_train.add_argument("--tokenizer", choices=("char", "bpe"), default="char")
    p_train.add_argument("--bpe-vocab-size", type=int, default=320)
    p_train.add_argument("--block-size", type=int, default=64)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--max-iters", type=int, default=200)
    p_train.add_argument("--eval-interval", type=int, default=50)
    p_train.add_argument("--eval-iters", type=int, default=10)
    p_train.add_argument("--n-embd", type=int, default=128)
    p_train.add_argument("--n-head", type=int, default=4)
    p_train.add_argument("--n-layer", type=int, default=4)
    p_train.add_argument("--dropout", type=float, default=0.1)
    p_train.add_argument("--activation", choices=("relu", "gelu"), default="relu")
    p_train.add_argument("--lr", type=float, default=3e-4)
    p_train.add_argument("--device", default="cpu")
    p_train.add_argument("--save", default=None)
    p_train.add_argument("--quiet", action="store_true")
    p_train.set_defaults(func=_cmd_train)

    p_tok = sub.add_parser("tokenize", help="Build and inspect a Char or BPE tokenizer on the corpus.")
    p_tok.add_argument("--kind", choices=("char", "bpe"), default="bpe")
    p_tok.add_argument("--data", default=None)
    p_tok.add_argument("--max-chars", type=int, default=20000)
    p_tok.add_argument("--vocab-size", type=int, default=320)
    p_tok.add_argument("--sample", default=None)
    p_tok.add_argument("--out", default=None)
    p_tok.set_defaults(func=_cmd_tokenize)

    p_diag = sub.add_parser("diagnostics", help="Inspect causal invariance and attention entropy on a prompt.")
    p_diag.add_argument("--weights", default=None)
    p_diag.add_argument("--data", default=None)
    p_diag.add_argument("--prompt", default="Ayanokoji ")
    p_diag.add_argument("--device", default="cpu")
    p_diag.set_defaults(func=_cmd_diagnostics)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
