"""Tests for structured checkpoint bundling and inspection in src/gpt_model/checkpoint.py."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

import torch

from gpt_model.checkpoint import inspect_checkpoint, load_checkpoint, save_checkpoint
from gpt_model.config import ModelConfig
from gpt_model.model.gpt import GPTLanguageModel
from gpt_model.tokenizer import CharTokenizer, tokenizer_from_dict


class TestCheckpointBundle(unittest.TestCase):
    def test_bundle_roundtrip_and_inspect(self) -> None:
        tok = CharTokenizer.from_text("abc defg")
        cfg = ModelConfig(block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.0, device="cpu")
        model = GPTLanguageModel(cfg, tok.vocab_size)
        model.eval()
        x = torch.zeros((1, 4), dtype=torch.long)
        with torch.no_grad():
            expected, _ = model(x)

        with tempfile.TemporaryDirectory() as d:
            ckpt_path = pathlib.Path(d) / "bundle.pt"
            save_checkpoint(
                ckpt_path,
                state_dict=model.state_dict(),
                config_dict=cfg.to_dict(),
                tokenizer_dict=tok.to_dict(),
                metrics={"val_loss": 2.34},
            )
            info = inspect_checkpoint(ckpt_path)
            self.assertEqual(info["format"], "gpt-bundle-v1")
            self.assertTrue(info["has_config"])
            self.assertTrue(info["has_tokenizer"])

            loaded = load_checkpoint(ckpt_path)
            reloaded_tok = tokenizer_from_dict(loaded["tokenizer"])
            reloaded_cfg = ModelConfig.from_dict({**loaded["config"], "device": "cpu"})
            reloaded_model = GPTLanguageModel(reloaded_cfg, reloaded_tok.vocab_size)
            reloaded_model.load_state_dict(loaded["state_dict"])
            reloaded_model.eval()
            with torch.no_grad():
                actual, _ = reloaded_model(x)
            self.assertTrue(torch.allclose(expected, actual))
