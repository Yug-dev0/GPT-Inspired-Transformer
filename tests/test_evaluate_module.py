"""Tests for src/gpt_model/evaluate.py."""
from __future__ import annotations

import unittest

import torch

from gpt_model.config import ModelConfig
from gpt_model.evaluate import evaluate_model, get_batch
from gpt_model.model.gpt import GPTLanguageModel


class TestEvaluateModule(unittest.TestCase):
    def test_get_batch_and_evaluate_model(self) -> None:
        cfg = ModelConfig(block_size=8, batch_size=4, eval_iters=3, n_embd=16, n_head=2, n_layer=1, device="cpu")
        data = torch.randint(0, 20, (40,))
        xb, yb = get_batch(data, block_size=8, batch_size=4, device="cpu")
        self.assertEqual(xb.shape, (4, 8))
        self.assertEqual(yb.shape, (4, 8))

        model = GPTLanguageModel(cfg, vocab_size=20)
        res = evaluate_model(model, data, data, cfg)
        self.assertEqual(set(res), {"train_loss", "val_loss", "train_perplexity", "val_perplexity"})
        self.assertGreater(res["val_perplexity"], 1.0)
