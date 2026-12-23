"""Exercise the checkpoint view with tiny local fixtures and no model downloads."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "model-view.py"
MODEL = "DeepSeek-V4.1-Flash-1214-Uncensored"
INDEX = "model.safetensors.index.json"
METADATA = {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}


class ModelViewTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name) / "source" / MODEL
        self.view = Path(temp.name) / "view" / MODEL
        self.base.mkdir(parents=True)
        self.weights = {f"tensor_{i}": f"model-{i:05d}-of-00048.safetensors"
                        for i in range(1, 49)}
        self.weights["shared"] = self.weights["tensor_1"]
        for name in set(self.weights.values()) | METADATA | {"edit.safetensors", "README.md"}:
            (self.base / name).write_text(name)
        self.write_index()

    def write_index(self):
        (self.base / INDEX).write_text(json.dumps({"weight_map": self.weights}))

    def invoke(self, success=True):
        proc = subprocess.run([sys.executable, "-B", str(SCRIPT), str(self.base), str(self.view)],
                              text=True, capture_output=True)
        if success:
            self.assertEqual(proc.returncode, 0, proc.stderr)
        else:
            self.assertNotEqual(proc.returncode, 0, "Invalid model view was accepted")

    def test_only_indexed_shards_and_required_metadata_are_linked(self):
        self.invoke()
        self.invoke()  # A second prepare pass must reuse the same view.
        self.assertEqual({p.name for p in self.view.iterdir()},
                         set(self.weights.values()) | METADATA | {INDEX})
        for link in self.view.iterdir():
            self.assertTrue(link.is_symlink())
            self.assertTrue(link.samefile(self.base / link.name))
        self.assertEqual((self.base / "edit.safetensors").read_text(), "edit.safetensors")

    def test_rejects_incomplete_or_substituted_shard_index(self):
        for replacement in (None, "edit.safetensors", "../model-00001-of-00048.safetensors"):
            with self.subTest(replacement=replacement):
                if replacement is None:
                    del self.weights["tensor_48"]
                else:
                    self.weights["tensor_48"] = replacement
                self.write_index()
                self.invoke(success=False)

    def test_missing_indexed_shard_fails(self):
        (self.base / self.weights["tensor_48"]).unlink()
        self.invoke(success=False)

    def test_unexpected_file_in_view_is_rejected_and_preserved(self):
        self.view.mkdir(parents=True)
        extra = self.view / "edit.safetensors"
        extra.write_bytes(b"existing")
        self.invoke(success=False)
        self.assertEqual(extra.read_bytes(), b"existing")

    def test_existing_link_to_wrong_shard_is_rejected(self):
        self.view.mkdir(parents=True)
        wrong = self.base / self.weights["tensor_2"]
        link = self.view / self.weights["tensor_1"]
        link.symlink_to(wrong)
        self.invoke(success=False)
        self.assertTrue(link.samefile(wrong))


if __name__ == "__main__":
    unittest.main(verbosity=2)
