"""Tests for weight_health_report and loss_summary utilities."""
from __future__ import annotations

import unittest

import torch

from gpt_model.config import ModelConfig
from gpt_model.diagnostics import weight_health_report
from gpt_model.metrics import loss_summary
from gpt_model.model.gpt import GPTLanguageModel


class TestDiagnosticsHealth(unittest.TestCase):
    def test_weight_health_report_detects_nan_and_healthy_state(self) -> None:
        cfg = ModelConfig(block_size=8, n_embd=16, n_head=2, n_layer=1, device="cpu")
        model = GPTLanguageModel(cfg, vocab_size=12)
        report = weight_health_report(model)
        self.assertTrue(report["healthy"])
        self.assertGreater(report["rms_weight"], 0.0)

        with torch.no_grad():
            model.lm_head.bias[0] = float("nan")
        bad = weight_health_report(model)
        self.assertFalse(bad["healthy"])
        self.assertIn("lm_head.bias", bad["nan_params"])

    def test_loss_summary_handles_empty_and_decreasing_history(self) -> None:
        self.assertEqual(loss_summary({})["evaluations"], 0)
        summary = loss_summary({
            "steps": [0, 50, 100],
            "train_loss": [4.0, 2.5, 2.1],
            "val_loss": [4.0, 2.4, 2.6],
        })
        self.assertEqual(summary["best_val_loss"], 2.4)
        self.assertEqual(summary["best_step"], 50)
        self.assertAlmostEqual(summary["reduction_pct"], 40.0)
