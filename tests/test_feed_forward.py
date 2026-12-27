"""Tests for src/gpt_model/model/feed_forward.py."""
from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from gpt_model.model.feed_forward import FeedForward


class TestFeedForward(unittest.TestCase):
    def test_relu_and_gelu_preserve_shape(self) -> None:
        for act, cls in (("relu", nn.ReLU), ("gelu", nn.GELU)):
            ff = FeedForward(n_embd=24, dropout=0.0, activation=act, expansion=4)
            self.assertIsInstance(ff.net[1], cls)
            x = torch.randn(3, 5, 24)
            self.assertEqual(ff(x).shape, (3, 5, 24))
