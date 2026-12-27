"""Tests for forward pass, loss calculation, and invariants in src/gpt_model/model/gpt.py."""
from __future__ import annotations

import unittest

import torch

from gpt_model.config import ModelConfig
from gpt_model.model.gpt import GPTLanguageModel


class TestGPTForward(unittest.TestCase):
    def test_forward_shapes_loss_and_block_size_guard(self) -> None:
        cfg = ModelConfig(block_size=12, n_embd=32, n_head=4, n_layer=2, dropout=0.0, device="cpu")
        model = GPTLanguageModel(cfg, vocab_size=40)
        idx = torch.randint(0, 40, (3, 8))
        targets = torch.randint(0, 40, (3, 8))
        logits, loss = model(idx, targets)

        self.assertEqual(logits.shape, (3, 8, 40))
        self.assertIsNotNone(loss)
        self.assertGreater(loss.item(), 0.0)
        self.assertEqual(len(model.attention_maps()), 2)

        with self.assertRaises(ValueError):
            model(torch.zeros((1, 13), dtype=torch.long))
