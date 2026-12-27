"""Regression test ensuring the 10.82M pre-trained checkpoint remains 100% compatible."""
from __future__ import annotations

import pathlib
import unittest

import torch

from gpt_model.checkpoint import inspect_checkpoint
from gpt_model.config import DEFAULT_WEIGHTS_PATH, ModelConfig
from gpt_model.model.gpt import GPTLanguageModel
from gpt_model.tokenizer import CharTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestPretrainedWeights(unittest.TestCase):
    def test_pretrained_checkpoint_loads_strictly_and_generates(self) -> None:
        self.assertTrue(DEFAULT_WEIGHTS_PATH.exists(), "Pre-trained weights file missing")
        info = inspect_checkpoint(DEFAULT_WEIGHTS_PATH)
        self.assertEqual(info["tensors"], 210)

        cfg = ModelConfig(device="cpu")
        text = pathlib.Path(cfg.data_path).read_text(encoding="utf-8")
        tok = CharTokenizer.from_text(text)
        self.assertEqual(tok.vocab_size, 106)

        model = GPTLanguageModel.from_pretrained(DEFAULT_WEIGHTS_PATH, cfg, tok.vocab_size)
        self.assertEqual(model.num_parameters(), 10820458)

        prompt_ids = torch.tensor([tok.encode("Ayanokoji")], dtype=torch.long)
        g = torch.Generator().manual_seed(42)
        out = model.generate(prompt_ids, max_new_tokens=16, top_k=20, temperature=0.8, generator=g)
        decoded = tok.decode(out[0].tolist())
        self.assertTrue(decoded.startswith("Ayanokoji"))
        self.assertGreater(len(decoded), len("Ayanokoji"))
