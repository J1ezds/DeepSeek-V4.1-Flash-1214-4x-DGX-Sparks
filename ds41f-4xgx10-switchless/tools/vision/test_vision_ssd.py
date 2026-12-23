"""Offline SSD image cache tests. Run python3 -B test_vision_ssd.py on macOS or Linux."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vision_ssd import HEADER, ROW_BYTES, VisionSSD


def key(i):
    return hashlib.sha256(bytes([i])).digest()


def entry(i):
    return dict(rows=8, grid=(4, 4, 2, 2), blob=bytes([i]) * (8 * ROW_BYTES),
                hash=int.from_bytes(key(i)[:8], "little"))


class CacheTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "rows"
        self.cache = None
        self.addCleanup(self.close)
        self.open()
        self.cost = self.cache._cost(HEADER.size + 8 * ROW_BYTES + 32)

    def close(self):
        if self.cache is not None:
            os.close(self.cache.lock)
            self.cache = None

    def open(self, size=2**24, namespace=b"revision-a"):
        self.close()
        self.cache = VisionSSD(self.root, size, namespace, log=lambda _: None)

    def test_roundtrip_and_restart(self):
        self.assertIsNone(self.cache.get(key(1)))
        self.cache.put(key(1), entry(1))
        self.assertEqual(self.cache.get(key(1)), entry(1))
        self.assertEqual(self.cache.used, self.cost)
        path, = self.root.glob("*.rows")
        self.assertEqual(path.stat().st_mode & 0o077, 0)
        self.open()
        self.assertEqual(self.cache.get(key(1)), entry(1))
        self.assertEqual(self.cache.used, self.cost)

    def test_eviction_and_reduced_limit(self):
        self.open(2 * self.cost)
        for i in (1, 2):
            self.cache.put(key(i), entry(i))
        self.assertEqual(self.cache.get(key(1)), entry(1))
        self.cache.put(key(3), entry(3))
        self.assertIsNone(self.cache.get(key(2)))
        for i in (1, 3):
            self.assertEqual(self.cache.get(key(i)), entry(i))
        self.assertEqual(self.cache.used, 2 * self.cost)
        self.open(self.cost)
        self.assertEqual(self.cache.used, self.cost)
        self.assertEqual(len(list(self.root.glob("*.rows"))), 1)
        self.open(self.cost - 1)
        self.cache.put(key(4), entry(4))
        self.assertIsNone(self.cache.get(key(4)))
        self.assertEqual(self.cache.used, 0)
        self.assertFalse(list(self.root.glob("*.rows")))

    def test_corrupt_entry_is_a_miss(self):
        for mode in ("header", "truncated", "payload", "checksum"):
            with self.subTest(mode=mode):
                self.cache.put(key(1), entry(1))
                path, = self.root.glob("*.rows")
                data = bytearray(path.read_bytes())
                if mode == "truncated":
                    del data[7:]
                else:
                    data[{"header": 0, "payload": HEADER.size, "checksum": -1}[mode]] ^= 1
                path.write_bytes(data)
                self.open()
                self.assertIsNone(self.cache.get(key(1)))
                self.assertFalse(path.exists())
                self.assertEqual(self.cache.used, 0)

    def test_namespace_isolation(self):
        self.cache.put(key(1), entry(1))
        self.open(namespace=b"revision-b")
        self.assertIsNone(self.cache.get(key(1)))
        replacement = dict(entry(1), blob=entry(2)["blob"])
        self.cache.put(key(1), replacement)
        self.assertEqual(self.cache.get(key(1)), replacement)
        self.open()
        self.assertEqual(self.cache.get(key(1)), entry(1))
        self.assertEqual(self.cache.used, 2 * self.cost)

    def test_startup_cleans_only_cache_temps(self):
        tmp = self.root / ".rowtmp-123_abc"
        unrelated = self.root / "note.txt"
        tmp.write_bytes(b"incomplete")
        unrelated.write_bytes(b"untouched")
        self.open()
        self.assertFalse(tmp.exists())
        self.assertEqual(unrelated.read_bytes(), b"untouched")


if __name__ == "__main__":
    unittest.main(verbosity=2)
