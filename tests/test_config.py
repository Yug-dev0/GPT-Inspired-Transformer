"""Tests for src/gpt_model/config.py."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

from gpt_model.config import ModelConfig, get_default_device


class TestModelConfig(unittest.TestCase):
    def test_defaults_validation_and_device_resolution(self) -> None:
        cfg = ModelConfig()
        self.assertEqual(cfg.n_embd, 384)
        self.assertEqual(cfg.n_head, 6)
        self.assertEqual(cfg.n_layer, 6)
        self.assertIn(get_default_device(), ("cuda", "mps", "cpu"))

        with self.assertRaises(ValueError):
            ModelConfig(n_embd=32, n_head=5)

    def test_dict_and_json_roundtrip(self) -> None:
        cfg = ModelConfig(block_size=64, n_embd=128, n_head=4, n_layer=4, activation="gelu", device="cpu")
        reloaded = ModelConfig.from_dict(cfg.to_dict())
        self.assertEqual(reloaded.activation, "gelu")
        self.assertEqual(reloaded.block_size, 64)

        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "nested" / "config.json"
            cfg.save_json(p)
            from_disk = ModelConfig.load_json(p)
            self.assertEqual(from_disk.n_embd, 128)
            self.assertEqual(from_disk.lr_schedule, "cosine")
