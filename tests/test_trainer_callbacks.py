"""Tests for Trainer early stopping and best-checkpoint saving."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

import torch

from gpt_model.config import ModelConfig
from gpt_model.data_loader import TextDataset
from gpt_model.model.gpt import GPTLanguageModel
from gpt_model.trainer import Trainer


class TestTrainerCallbacks(unittest.TestCase):
    def test_save_best_path_and_patience(self) -> None:
        cfg = ModelConfig(
            block_size=8,
            batch_size=4,
            n_embd=16,
            n_head=2,
            n_layer=1,
            max_iters=25,
            eval_interval=5,
            eval_iters=2,
            learning_rate=1e-3,
            device="cpu",
        )
        ds = TextDataset(cfg).load_text("abcd efgh ijkl mnop " * 12)
        model = GPTLanguageModel(cfg, ds.vocab_size)

        with tempfile.TemporaryDirectory() as d:
            best_path = pathlib.Path(d) / "best.pth"
            trainer = Trainer(model, ds, cfg, patience=3, save_best_path=str(best_path))
            summary = trainer.train(verbose=False)
            self.assertTrue(best_path.exists())
            loaded_sd = torch.load(best_path, map_location="cpu", weights_only=True)
            self.assertEqual(set(loaded_sd), set(model.state_dict()))
            self.assertLessEqual(summary["best_val_loss"], trainer.history["val_loss"][0])
