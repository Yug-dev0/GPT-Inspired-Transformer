"""Subprocess tests for gpt_model.cli (info, tokenize, diagnostics) and gpt_model.benchmark."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _run(module: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestCliCoreAndBenchmark(unittest.TestCase):
    def test_cli_info_tokenize_and_diagnostics(self) -> None:
        info = _run("gpt_model.cli", "info")
        self.assertEqual(info.returncode, 0, info.stderr)
        data = json.loads(info.stdout)
        self.assertEqual(data["model"]["trainable_params"], 10820458)
        self.assertEqual(data["causal_max_diff"], 0.0)

        tok_proc = _run("gpt_model.cli", "tokenize", "--kind", "bpe", "--max-chars", "4000", "--vocab-size", "280")
        self.assertEqual(tok_proc.returncode, 0, tok_proc.stderr)
        tok_out = json.loads(tok_proc.stdout)
        self.assertTrue(tok_out["roundtrip_ok"])

        diag = _run("gpt_model.cli", "diagnostics", "--weights", "model_weights/transformer_model_weights.pth", "--prompt", "Suzune ")
        self.assertEqual(diag.returncode, 0, diag.stderr)
        diag_out = json.loads(diag.stdout)
        self.assertEqual(len(diag_out["attention_entropy"]), 6)

    def test_benchmark_cli_json(self) -> None:
        bench = _run("gpt_model.benchmark", "--presets", "tiny", "--steps", "3", "--json")
        self.assertEqual(bench.returncode, 0, bench.stderr)
        rows = json.loads(bench.stdout)
        self.assertEqual(rows[0]["preset"], "tiny")
        self.assertGreater(rows[0]["train_tokens_per_sec"], 0.0)
