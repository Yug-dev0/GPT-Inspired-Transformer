"""Tests for autoregressive generation options on GPTLanguageModel."""
from __future__ import annotations

import unittest

import torch

from gpt_model.config import ModelConfig
from gpt_model.model.gpt import GPTLanguageModel


class TestGPTGenerate(unittest.TestCase):
    def test_generate_reproducible_and_restores_training_mode(self) -> None:
        cfg = ModelConfig(block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.1, device="cpu")
        model = GPTLanguageModel(cfg, vocab_size=20)
        model.train(True)

        prompt = torch.zeros((1, 3), dtype=torch.long)
        g1 = torch.Generator().manual_seed(77)
        g2 = torch.Generator().manual_seed(77)
        out1 = model.generate(prompt, max_new_tokens=6, temperature=0.8, top_k=5, top_p=0.9, generator=g1)
        out2 = model.generate(prompt, max_new_tokens=6, temperature=0.8, top_k=5, top_p=0.9, generator=g2)

        self.assertEqual(out1.shape, (1, 9))
        self.assertTrue(out1.equal(out2))
        self.assertTrue(model.training)

        with self.assertRaises(ValueError):
            model.generate(prompt, max_new_tokens=2, temperature=0.0)
