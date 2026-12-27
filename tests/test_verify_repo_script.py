"""Tests for scripts/verify_repo.py integrity verification script."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestVerifyRepoScript(unittest.TestCase):
    def test_verify_repo_quick_passes(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "verify_repo.py"), "--quick"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["vocab_size"], 106)
        self.assertEqual(data["errors"], [])
