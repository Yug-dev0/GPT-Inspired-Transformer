"""Tests for src/gpt_model/data_loader.py."""
from __future__ import annotations

import unittest

from gpt_model.config import ModelConfig
from gpt_model.data_loader import TextDataset
from gpt_model.tokenizer import CharTokenizer


class TestTextDataset(unittest.TestCase):
    def test_load_text_encode_decode_batches_and_stats(self) -> None:
        cfg = ModelConfig(block_size=8, batch_size=4, device="cpu")
        text = "Classroom of the Elite dialogue sample. " * 10
        ds = TextDataset(cfg).load_text(text)
        self.assertGreater(ds.vocab_size, 10)
        encoded = ds.encode("Elite")
        self.assertEqual(ds.decode(encoded), "Elite")

        xb, yb = ds.get_batch("train")
        self.assertEqual(xb.shape, (4, 8))
        self.assertEqual(yb.shape, (4, 8))
        self.assertEqual(ds.stats()["raw_chars"], len(text))

        with self.assertRaises(KeyError):
            ds.encode("Ω")

    def test_from_tokenizer_and_short_split_guard(self) -> None:
        cfg = ModelConfig(block_size=8, batch_size=2, device="cpu")
        tok = CharTokenizer.from_text("abcdef")
        ds = TextDataset.from_tokenizer(cfg, tok, "abcdef" * 3, train_ratio=0.8)
        with self.assertRaises(ValueError):
            ds.get_batch("val")
