"""Tests for Pre-LN decoder block in src/gpt_model/model/transformer_block.py."""
from __future__ import annotations

import unittest

import torch

from gpt_model.model.transformer_block import Block


class TestTransformerBlock(unittest.TestCase):
    def test_block_forward_shape_and_head_validation(self) -> None:
        blk = Block(n_embd=32, n_head=4, block_size=12, dropout=0.0, activation="gelu")
        x = torch.randn(2, 8, 32)
        out = blk(x)
        self.assertEqual(out.shape, (2, 8, 32))

        with self.assertRaises(ValueError):
            Block(n_embd=32, n_head=5, block_size=12, dropout=0.0)
