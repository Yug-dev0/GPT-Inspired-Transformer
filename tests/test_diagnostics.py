"""Tests for src/gpt_model/diagnostics.py."""
from __future__ import annotations

import unittest

import torch

from gpt_model.config import ModelConfig
from gpt_model.diagnostics import (
    attention_entropy,
    gradient_norms,
    model_parameter_summary,
    top_attended_positions,
    verify_causal_invariance,
)
from gpt_model.model.gpt import GPTLanguageModel


class TestDiagnostics(unittest.TestCase):
    def test_parameter_summary_causal_check_entropy_and_grads(self) -> None:
        cfg = ModelConfig(block_size=12, n_embd=24, n_head=3, n_layer=2, dropout=0.0, device="cpu")
        model = GPTLanguageModel(cfg, vocab_size=15)
        summary = model_parameter_summary(model)
        self.assertEqual(summary["trainable_params"], model.num_parameters())
        self.assertLess(verify_causal_invariance(model, seq_len=10, prefix_len=4), 1e-6)

        idx = torch.zeros((2, 6), dtype=torch.long)
        ent = attention_entropy(model, idx)
        self.assertEqual(len(ent), 2)
        self.assertTrue(all(item["num_heads"] == 3 and item["mean_entropy_nats"] >= 0.0 for item in ent))

        top_pos = top_attended_positions(model, idx[:1], block_idx=1, top_k=2)
        self.assertEqual(len(top_pos), 3)
        self.assertTrue(all(len(head_top) == 2 for head_top in top_pos))

        _, loss = model(idx, idx)
        model.zero_grad()
        loss.backward()
        gnorms = gradient_norms(model)
        self.assertGreater(len(gnorms), 0)
