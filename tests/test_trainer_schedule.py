"""Tests for optimizer grouping, LR schedule, and loss convergence in src/gpt_model/trainer.py."""
from __future__ import annotations

import unittest

from gpt_model.config import ModelConfig
from gpt_model.data_loader import TextDataset
from gpt_model.model.gpt import GPTLanguageModel
from gpt_model.trainer import Trainer, compute_lr, configure_optimizer


class TestTrainerSchedule(unittest.TestCase):
    def test_optimizer_decay_groups_and_cosine_warmup(self) -> None:
        cfg = ModelConfig(
            block_size=16,
            n_embd=32,
            n_head=4,
            n_layer=1,
            max_iters=100,
            warmup_iters=10,
            learning_rate=1e-3,
            min_lr=1e-4,
            device="cpu",
        )
        model = GPTLanguageModel(cfg, vocab_size=20)
        opt = configure_optimizer(model, cfg.learning_rate, weight_decay=0.05)
        self.assertEqual(len(opt.param_groups), 2)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.05)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)

        self.assertAlmostEqual(compute_lr(0, cfg), 1e-4)
        self.assertAlmostEqual(compute_lr(9, cfg), 1e-3)
        self.assertGreater(compute_lr(10, cfg), compute_lr(99, cfg))

    def test_training_decreases_loss_and_logs_throughput(self) -> None:
        cfg = ModelConfig(
            block_size=12,
            batch_size=8,
            n_embd=32,
            n_head=4,
            n_layer=1,
            max_iters=30,
            eval_interval=15,
            eval_iters=2,
            warmup_iters=5,
            learning_rate=3e-3,
            device="cpu",
        )
        ds = TextDataset(cfg).load_text("Hello world! Hello transformer! " * 15)
        model = GPTLanguageModel(cfg, ds.vocab_size)
        trainer = Trainer(model, ds, cfg)
        summary = trainer.train(verbose=False)
        self.assertLess(summary["best_val_loss"], trainer.history["val_loss"][0])
        self.assertGreater(summary["tokens_per_sec"], 0.0)
