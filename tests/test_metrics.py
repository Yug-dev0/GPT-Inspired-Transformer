"""Tests for src/gpt_model/metrics.py."""
from __future__ import annotations

import math
import unittest

import torch

from gpt_model.config import ModelConfig
from gpt_model.metrics import (
    bits_per_character,
    compute_perplexity,
    evaluate_split,
    measure_generation_throughput,
    top1_accuracy,
)
from gpt_model.model.gpt import GPTLanguageModel


class TestMetrics(unittest.TestCase):
    def test_metric_math_and_accuracy(self) -> None:
        self.assertAlmostEqual(compute_perplexity(0.0), 1.0)
        self.assertAlmostEqual(bits_per_character(math.log(2.0)), 1.0)
        logits = torch.tensor([[[0.1, 0.9], [0.8, 0.2]]])
        targets = torch.tensor([[1, 1]])
        self.assertAlmostEqual(top1_accuracy(logits, targets), 0.5)

    def test_evaluate_split_and_throughput(self) -> None:
        cfg = ModelConfig(block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.0, device="cpu")
        model = GPTLanguageModel(cfg, vocab_size=16)
        data = torch.randint(0, 16, (64,))
        metrics = evaluate_split(model, data, block_size=8, batch_size=4)
        self.assertEqual(metrics["tokens_evaluated"], 56)
        self.assertGreater(metrics["perplexity"], 1.0)

        tp = measure_generation_throughput(model, prompt_len=4, new_tokens=10)
        self.assertEqual(tp["new_tokens"], 10)
        self.assertGreater(tp["tokens_per_sec"], 0.0)
