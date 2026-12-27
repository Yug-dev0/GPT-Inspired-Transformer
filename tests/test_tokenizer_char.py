"""Tests for CharTokenizer in src/gpt_model/tokenizer.py."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

from gpt_model.tokenizer import CharTokenizer


class TestCharTokenizer(unittest.TestCase):
    def test_encode_decode_and_file_roundtrip(self) -> None:
        tok = CharTokenizer.from_text("Ayanokoji Kiyotaka\n")
        ids = tok.encode("Kiyotaka")
        self.assertEqual(tok.decode(ids), "Kiyotaka")

        with self.assertRaises(KeyError):
            tok.encode("Z")

        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "char_tok.json"
            tok.save(p)
            reloaded = CharTokenizer.load(p)
            self.assertEqual(reloaded.vocab_size, tok.vocab_size)
            self.assertEqual(reloaded.decode(reloaded.encode("Ayanokoji")), "Ayanokoji")
