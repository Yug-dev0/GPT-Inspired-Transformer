"""Subprocess end-to-end tests for cli.py train -> eval -> generate with bundle checkpoints."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(
        [sys.executable, "-m", "gpt_model.cli", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestCliTrainEvalGenerate(unittest.TestCase):
    def test_train_bundle_then_eval_and_generate(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            bundle = pathlib.Path(d) / "mini_gpt.pt"
            tr = _run(
                "train",
                "--tokenizer",
                "bpe",
                "--bpe-vocab-size",
                "280",
                "--max-chars",
                "4000",
                "--block-size",
                "16",
                "--batch-size",
                "8",
                "--max-iters",
                "10",
                "--eval-interval",
                "5",
                "--eval-iters",
                "2",
                "--n-embd",
                "32",
                "--n-head",
                "4",
                "--n-layer",
                "2",
                "--save",
                str(bundle),
                "--quiet",
            )
            self.assertEqual(tr.returncode, 0, tr.stderr)
            self.assertTrue(bundle.exists())

            ev = _run("eval", "--weights", str(bundle), "--max-chunks", "4")
            self.assertEqual(ev.returncode, 0, ev.stderr)
            ev_json = json.loads(ev.stdout)
            self.assertGreater(ev_json["val"]["perplexity"], 1.0)

            gen = _run("generate", "--weights", str(bundle), "--prompt", "The ", "--max-new-tokens", "12", "--top-k", "10", "--stream")
            self.assertEqual(gen.returncode, 0, gen.stderr)
            self.assertGreater(len(gen.stdout.strip()), 0)
