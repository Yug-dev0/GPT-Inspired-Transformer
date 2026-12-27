"""Verify every local path linked in README.md resolves to an existing file."""
from __future__ import annotations

import pathlib
import re
import urllib.parse
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestReadmeLinks(unittest.TestCase):
    def test_all_local_markdown_and_image_links_exist(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        md_links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", readme)
        img_srcs = re.findall(r'src="([^"]+)"', readme)
        targets = md_links + img_srcs
        self.assertGreater(len(targets), 15)

        for rel in targets:
            if rel.startswith(("http://", "https://", "mailto:", "#")):
                continue
            decoded = urllib.parse.unquote(rel.split("#", 1)[0])
            self.assertTrue((ROOT / decoded).exists(), f"Broken local link in README.md: {rel}")
