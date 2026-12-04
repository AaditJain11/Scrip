"""Tests for scrip.store."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scrip.store import StoreError, read_json, write_json_atomic


class TestStore(unittest.TestCase):
    def test_atomic_write_and_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "sub" / "state.json"
            payload = [{"id": "g_1", "status": "open"}]
            write_json_atomic(target, payload)
            self.assertEqual(read_json(target), payload)
            tmp_files = list(target.parent.glob("*.tmp"))
            self.assertEqual(tmp_files, [])

    def test_missing_file_with_default(self) -> None:
        self.assertEqual(read_json("/nonexistent/file.json", default=[]), [])

    def test_corrupt_json_raises_store_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(StoreError):
                read_json(bad)


if __name__ == "__main__":
    unittest.main()
