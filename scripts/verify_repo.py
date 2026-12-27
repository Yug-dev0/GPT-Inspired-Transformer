#!/usr/bin/env python3
"""Pre-push integrity verifier checking 10.82M weights, causal invariance, assets, and UTF-8 deps."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gpt_model.checkpoint import inspect_checkpoint
from gpt_model.config import DEFAULT_WEIGHTS_PATH, ModelConfig
from gpt_model.diagnostics import verify_causal_invariance, weight_health_report
from gpt_model.model.gpt import GPTLanguageModel
from gpt_model.tokenizer import CharTokenizer


def run_verification(*, quick: bool = False) -> dict[str, object]:
    cfg = ModelConfig(device="cpu")
    text = pathlib.Path(cfg.data_path).read_text(encoding="utf-8")
    tok = CharTokenizer.from_text(text)

    errors: list[str] = []
    if tok.vocab_size != 106:
        errors.append(f"Expected vocab_size 106, found {tok.vocab_size}")

    for req in ROOT.glob("src/*/requirements.txt"):
        raw = req.read_bytes()
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw:
            errors.append(f"Non-UTF8 / BOM bytes in {req}")

    ckpt_info = None
    if DEFAULT_WEIGHTS_PATH.exists():
        ckpt_info = inspect_checkpoint(DEFAULT_WEIGHTS_PATH)
        if ckpt_info["tensors"] != 210:
            errors.append(f"Expected 210 tensors in pre-trained checkpoint, got {ckpt_info['tensors']}")
        if not quick:
            model = GPTLanguageModel.from_pretrained(DEFAULT_WEIGHTS_PATH, cfg, tok.vocab_size)
            if model.num_parameters() != 10820458:
                errors.append(f"Unexpected param count {model.num_parameters()}")
            if verify_causal_invariance(model) >= 1e-6:
                errors.append("Causal invariance failed on pre-trained model")
            if not weight_health_report(model)["healthy"]:
                errors.append("Weight health check reported NaN/Inf")
    else:
        errors.append("Pre-trained checkpoint missing")

    return {
        "vocab_size": tok.vocab_size,
        "corpus_chars": len(text),
        "checkpoint": ckpt_info,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Verify repository integrity.")
    parser.add_argument("--quick", action="store_true", help="Skip loading full 10.82M model weights")
    args = parser.parse_args(argv)
    report = run_verification(quick=args.quick)
    print(json.dumps(report, indent=2))
    if report["errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
