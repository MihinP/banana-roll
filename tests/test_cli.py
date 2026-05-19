"""Basic CLI and helper tests (no structure-specific workflow)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


class CliTest(unittest.TestCase):
    def test_version(self):
        proc = subprocess.run(
            [sys.executable, "-m", "banana_roll", "--version"],
            cwd=str(REPO),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("0.1.0", proc.stdout + proc.stderr)

    def test_missing_cif_exits_cleanly(self):
        proc = subprocess.run(
            [sys.executable, "-m", "banana_roll", "no_such_file.cif", "--no-plot"],
            cwd=str(REPO),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ERROR: File not found", proc.stdout + proc.stderr)

    def test_read_anchor_file(self):
        from banana_roll.analysis import read_anchor_file

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as fh:
            fh.write("10 20 30\n11 21 31\n12 22 32\n")
            path = fh.name
        try:
            a, p3, p5 = read_anchor_file(path)
            self.assertEqual(a, [10, 20, 30])
            self.assertEqual(p3, [11, 21, 31])
            self.assertEqual(p5, [12, 22, 32])
        finally:
            Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
