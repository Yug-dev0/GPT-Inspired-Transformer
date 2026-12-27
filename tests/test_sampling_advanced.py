"""Tests for greedy decoding, batched prompts, and tokenizer efficiency reporting."""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import unittest

from gpt_model.config import ModelConfig
from gpt_model.model.gpt import GPTLanguageModel
from gpt_model.sampling import batch_generate_texts, greedy_decode
from gpt_model.tokenizer import build_tokenizer, compression_report

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestSamplingAdvanced(unittest.TestCase):
    def test_greedy_batch_and_compression_report(self) -> None:
        tok = build_tokenizer("bpe", "Classroom of the Elite dialogue! " * 6, vocab_size=280)
        cfg = ModelConfig(block_size=16, n_embd=16, n_head=2, n_layer=1, dropout=0.0, device="cpu")
        model = GPTLanguageModel(cfg, tok.vocab_size)

        g1 = greedy_decode(model, tok, prompt="Class", max_new_tokens=6)
        g2 = greedy_decode(model, tok, prompt="Class", max_new_tokens=6)
        self.assertEqual(g1, g2)
        self.assertTrue(g1.startswith("Class"))

        batch = batch_generate_texts(model, tok, ["Class", "Elite"], max_new_tokens=5, seed=9)
        self.assertEqual(len(batch), 2)
        self.assertTrue(batch[0].startswith("Class"))
        self.assertTrue(batch[1].startswith("Elite"))

        rep = compression_report(tok, "Classroom of the Elite")
        self.assertGreater(rep["chars_per_token"], 1.0)
        self.assertEqual(len(tok.vocab_table()), tok.vocab_size)

    def test_cli_generate_greedy_flag(self) -> None:
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        p1 = subprocess.run(
            [sys.executable, "-m", "gpt_model.cli", "generate", "--prompt", "Hi", "--max-new-tokens", "8", "--greedy"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertTrue(p1.stdout.strip().startswith("Hi"))
