"""Tests for BPETokenizer in src/gpt_model/tokenizer.py."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

from gpt_model.tokenizer import BPETokenizer, build_tokenizer


class TestBPETokenizer(unittest.TestCase):
    def test_bpe_merges_compress_and_roundtrip_unicode(self) -> None:
        corpus = "Classroom of the Elite! Classroom of the Elite! " * 8
        tok = build_tokenizer("bpe", corpus, vocab_size=285)
        self.assertIsInstance(tok, BPETokenizer)
        self.assertGreater(tok.vocab_size, 256)

        ids = tok.encode("Classroom of the Elite!")
        self.assertLess(len(ids), len("Classroom of the Elite!".encode("utf-8")))
        self.assertEqual(tok.decode(ids), "Classroom of the Elite!")

        # Ensure arbitrary Unicode characters survive byte-level fallback
        unicode_msg = "Class 1-D — Suzune Horikita ✨"
        self.assertEqual(tok.decode(tok.encode(unicode_msg)), unicode_msg)

        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "bpe.json"
            tok.save(p)
            reloaded = BPETokenizer.from_dict(tok.to_dict())
            self.assertEqual(reloaded.encode("Classroom"), tok.encode("Classroom"))
