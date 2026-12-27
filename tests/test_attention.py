"""Tests for causal self-attention in src/gpt_model/model/attention.py."""
from __future__ import annotations

import unittest

import torch

from gpt_model.model.attention import Head, MultiHeadAttention


class TestAttention(unittest.TestCase):
    def test_head_causal_mask_and_attention_storage(self) -> None:
        head = Head(head_size=8, n_embd=16, block_size=10, dropout=0.0)
        head.eval()
        x1 = torch.randn(1, 6, 16)
        x2 = x1.clone()
        x2[:, 3:, :] += 5.0
        out1 = head(x1)
        attn = head.last_attn.clone()
        out2 = head(x2)

        self.assertEqual(out1.shape, (1, 6, 8))
        self.assertTrue(torch.allclose(out1[:, :3, :], out2[:, :3, :], atol=1e-6))
        # Upper triangle of causal attention probabilities must be strictly zero
        upper = torch.triu(attn[0], diagonal=1)
        self.assertTrue(torch.allclose(upper, torch.zeros_like(upper)))

    def test_multi_head_validates_head_projection_dimension(self) -> None:
        mha = MultiHeadAttention(num_heads=4, head_size=8, n_embd=32, block_size=12, dropout=0.0)
        self.assertEqual(mha(torch.randn(2, 5, 32)).shape, (2, 5, 32))
        self.assertEqual(len(mha.attention_maps()), 4)

        with self.assertRaises(ValueError):
            MultiHeadAttention(num_heads=4, head_size=6, n_embd=32, block_size=12, dropout=0.0)
