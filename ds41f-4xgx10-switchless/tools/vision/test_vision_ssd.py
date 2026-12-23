"""Offline SSD image cache tests. Run python3 -B test_vision_ssd.py on macOS or Linux."""
import hashlib
import importlib.util
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vision_ssd import HEADER, ROW_BYTES, VisionSSD


def key(i):
    return hashlib.sha256(bytes([i])).digest()


def entry(i):
    return dict(rows=8, grid=(6, 6, 2, 2), blob=bytes([i]) * (8 * ROW_BYTES))


def encoder(base):
    """Exercise the actual v1.8 handle() and RAM paths with synthetic tensors."""
    inf = base / "inference"
    inf.mkdir()
    (inf / "config.json").write_text('{"vision_n_layers":1,"vision_max_n_token":1000}')
    torch = ModuleType("torch")
    torch.nn = ModuleType("torch.nn")
    torch.nn.functional = ModuleType("torch.nn.functional")
    torch.inference_mode = lambda: (lambda fn: fn)
    torch.int16 = "int16"
    torch.cuda = SimpleNamespace(synchronize=lambda: None, is_available=lambda: False)
    modules = {
        "torch": torch, "torch.nn": torch.nn, "torch.nn.functional": torch.nn.functional,
        "PIL": SimpleNamespace(Image=SimpleNamespace(), ImageOps=object),
        "vision": SimpleNamespace(ViT=object, Aligner=object), "image_processor": ModuleType("image_processor"),
        "jpeg_recovery": SimpleNamespace(recover_truncated_jpeg=lambda raw: None),
    }
    src = Path(__file__).resolve().with_name("vision_encoder.py")
    spec = importlib.util.spec_from_file_location("vision_encoder_under_test", src)
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules), patch.object(sys, "argv", [str(src), "--model", str(base)]), \
         patch.object(sys, "path", list(sys.path)), patch.dict(os.environ, {"VISION_SSD_GIB": "0", "VISION_ADAPTIVE_TOKENS": "0"}):
        spec.loader.exec_module(mod)
    mod.log = lambda *args: None
    mod._mem_avail_mib = lambda: 8192
    mod.fetch = lambda rec: rec
    calls = []

    def measure(raw, max_n_token=None):
        side = 1 if max_n_token == 4 else 2
        rows = side * (side + 1) + 2
        return raw, SimpleNamespace(numel=lambda: rows), (side * 3, side * 3, side, side)

    def encode(raw, types, grid):
        calls.append(raw)
        rows = types.numel()
        span = SimpleNamespace(shape=(rows, 5120), tobytes=lambda: bytes([rows]) * rows * ROW_BYTES)
        span.view, span.cpu, span.numpy = lambda dtype: span, lambda: span, lambda: span
        return span, grid

    mod.measure, mod.encode = measure, encode
    return mod, calls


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

    def test_real_handler_adaptive_grid_and_ram_refill(self):
        enc, calls = encoder(self.root.parent)
        enc._ssd = self.cache
        raw = b"fixture"
        digest = hashlib.sha256(raw).digest()
        seen = []
        for adaptive, cap in [(False, 8), (True, 4), (True, 8)]:
            enc.a.adaptive_tokens = adaptive
            req = {"images": [raw], "max_rows": cap}
            (out,), data = enc.handle(req)
            self.assertFalse(out.get("cached", False))
            self.assertEqual(len(data), cap * ROW_BYTES)
            h = hashlib.sha256(digest + struct.pack("<4I", *out["grid"])).digest() if adaptive else digest
            self.assertEqual(out["hash"], int.from_bytes(h[:8], "little"))
            seen.append(out["hash"])
            enc._cache.clear()
            enc._cache_bytes = 0
            self.open()
            enc._ssd = self.cache
            (disk,), got = enc.handle(req)
            self.assertTrue(disk["cached"])
            self.assertEqual((disk["hash"], got), (out["hash"], data))
            self.assertEqual(enc._cache_bytes, len(got))
            with patch.object(self.cache, "get", side_effect=AssertionError("RAM should hit")):
                (ram,), got = enc.handle(req)
                self.assertTrue(ram["cached"])
                self.assertEqual((ram["hash"], got), (out["hash"], data))
        self.assertEqual(len(set(seen)), 3)
        self.assertEqual(len(calls), 3)

        # A new cap needs its own encoder entry. If it yields the same grid,
        # the engine should still be able to reuse the same KV prefix.
        (same_grid,), _ = enc.handle({"images": [raw], "max_rows": 9})
        self.assertFalse(same_grid.get("cached", False))
        self.assertEqual(same_grid["hash"], seen[-1])
        self.assertEqual(len(calls), 4)

    def test_oversize_ssd_hit_rejected_and_low_memory_not_promoted(self):
        enc, calls = encoder(self.root.parent)
        enc._ssd = self.cache
        enc._mem_avail_mib = lambda: 2048
        req = {"images": [b"small"]}
        enc.handle(req)
        self.assertEqual(enc._cache_bytes, 0)
        with self.assertRaises(enc.TooManyRows):
            enc.handle(dict(req, max_rows=7))
        (out,), _ = enc.handle(req)
        self.assertTrue(out["cached"])
        self.assertEqual(enc._cache_bytes, 0)
        self.assertEqual(len(calls), 1)

    def test_io_error_does_not_abort_image_request(self):
        enc, calls = encoder(self.root.parent)
        enc._ssd = self.cache
        with patch("vision_ssd.os.replace", side_effect=OSError("test write failure")):
            (out,), data = enc.handle({"images": [b"one"]})
        self.assertEqual(out["rows"], 8)
        self.assertEqual(len(data), 8 * ROW_BYTES)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.cache.used, 0)
        self.assertFalse(list(self.root.iterdir()))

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
