"""Tests for standalone scripts, plotting utility, assets, notebooks, and LICENSE."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestRepoAndScripts(unittest.TestCase):
    def test_plot_training_renders_valid_png_from_logs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d) / "loss.png"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "plot_training.py"), "--out", str(out)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out.exists())
            self.assertEqual(out.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_legacy_entrypoints_support_help(self) -> None:
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        for script in ("main.py", "test.py", "evaluate.py"):
            with self.subTest(script=script):
                proc = subprocess.run(
                    [sys.executable, str(ROOT / "src" / "gpt_model" / script), "--help"],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_assets_notebook_requirements_and_license(self) -> None:
        for rel in ("assets/attention.png", "assets/loss_plot.png"):
            self.assertEqual((ROOT / rel).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        for rel in ("assets/banner.jpg", "assets/gpt_architecture.jpg"):
            self.assertEqual((ROOT / rel).read_bytes()[:2], b"\xff\xd8")

        nb_raw = (ROOT / "notebooks" / "Detailed_Explanation.ipynb").read_text(encoding="utf-8")
        nb = json.loads(nb_raw)
        self.assertIn("cells", nb)
        self.assertIn("Yug-dev0/GPT-Inspired-Transformer", nb_raw)

        req = (ROOT / "src" / "gpt_model" / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("torch", req)
        lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Yug Patel", lic)
