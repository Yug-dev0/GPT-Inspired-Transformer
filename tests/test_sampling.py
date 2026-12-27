"""Tests for logit processors and streaming generation in src/gpt_model/sampling.py."""
from __future__ import annotations

import unittest

import torch

from gpt_model.config import ModelConfig
from gpt_model.model.gpt import GPTLanguageModel
from gpt_model.sampling import (
    apply_repetition_penalty,
    apply_temperature,
    apply_top_k,
    apply_top_p,
    generate_text,
)
from gpt_model.tokenizer import CharTokenizer


class TestSampling(unittest.TestCase):
    def test_temperature_top_k_top_p_and_repetition_penalty(self) -> None:
        logits = torch.tensor([[1.0, 5.0, 3.0, 2.0]])
        self.assertTrue(torch.allclose(apply_temperature(logits, 2.0), logits / 2.0))

        tk = apply_top_k(logits, top_k=2)
        self.assertEqual(tk[0, 0].item(), float("-inf"))
        self.assertEqual(tk[0, 1].item(), 5.0)

        tp = apply_top_p(torch.tensor([[10.0, 0.0, -5.0]]), top_p=0.8)
        self.assertEqual(tp[0, 0].item(), 10.0)
        self.assertEqual(tp[0, 2].item(), float("-inf"))

        ctx = torch.tensor([[1, 2]])
        penalized = apply_repetition_penalty(logits, ctx, penalty=2.0)
        self.assertEqual(penalized[0, 1].item(), 2.5)
        self.assertEqual(penalized[0, 0].item(), 1.0)

    def test_generate_text_streams_tokens_with_prompt(self) -> None:
        tok = CharTokenizer.from_text("hello world! ")
        cfg = ModelConfig(block_size=16, n_embd=16, n_head=2, n_layer=1, dropout=0.0, device="cpu")
        model = GPTLanguageModel(cfg, tok.vocab_size)
        chunks: list[str] = []
        text = generate_text(
            model,
            tok,
            prompt="hello",
            max_new_tokens=8,
            temperature=0.9,
            top_k=5,
            top_p=0.95,
            repetition_penalty=1.1,
            seed=11,
            on_token=chunks.append,
        )
        self.assertTrue(text.startswith("hello"))
        self.assertEqual(len(chunks), 8)
        self.assertEqual(text, "hello" + "".join(chunks))
