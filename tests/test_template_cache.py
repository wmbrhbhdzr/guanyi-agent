"""Derived sprite data must not replace the current asset or its identity."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from guanyi.vision import sts2_icons as icons, sts2_monsters as monsters, template_cache


class TemplateCacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.index = self.root / "manifest.json"
        self.assets = self.root / "assets"
        self.assets.mkdir()
        for module in (icons, monsters):
            self.enterContext(patch.object(module, "CACHE", self.root))
            self.addCleanup(module._load.cache_clear)

    def source(self, name, file):
        data = (icons.BUNDLED / file).read_bytes()
        (self.assets / file).write_bytes(data)
        return {"id": file, "name": name, "file": file, "sha256": hashlib.sha256(data).hexdigest()}

    def load(self, module, *entries):
        self.index.write_text(json.dumps({"revision": "test", "entries": entries}), encoding="utf-8")
        module._load.cache_clear()  # Simulate a fresh process, not an in-memory hit.
        return module._load(self.index, self.index.stat().st_mtime_ns)[1]

    def assert_arrays(self, first, second):
        self.assertTrue(first)
        self.assertEqual(len(first), len(second))
        for original, restored in zip(first, second, strict=True):
            for a, b in zip(original, restored, strict=True):
                self.assertEqual(a.dtype, b.dtype)
                np.testing.assert_array_equal(a, b)

    def test_sift_geometry_round_trip_uses_current_manifest_identity(self):
        entry = self.source("原名", "exoskeleton.webp")
        original = self.load(monsters, entry)[0]
        with patch.object(monsters, "_features", side_effect=AssertionError("recomputed")):
            restored = self.load(monsters, dict(entry, id="NEW", name="新名字"))[0]
        self.assertEqual([v[:3] for v in restored], [("NEW", "新名字", v[2]) for v in original])
        self.assert_arrays([v[3:] for v in original], [v[3:] for v in restored])
        (self.assets / entry["file"]).unlink()
        self.assertEqual(self.load(monsters, entry), [])

    def test_icon_round_trip_preserves_samples_order_and_duplicate_names(self):
        left = self.source("共同名称", "power_strength.webp")
        right = self.source("共同名称", "power_pyre.webp")
        original = self.load(icons, left, right)
        with patch.object(icons, "_build_variants", side_effect=AssertionError("recomputed")):
            restored = self.load(icons, left, right)
        self.assertEqual(list(restored), ["共同名称", ("共同名称", right["id"])])
        for key in original:
            self.assert_arrays(original[key][1], restored[key][1])
        reversed_rows = self.load(icons, right, left)
        self.assert_arrays(original[("共同名称", right["id"])][1], reversed_rows["共同名称"][1])
        (self.assets / left["file"]).write_bytes((self.assets / right["file"]).read_bytes())
        remaining = self.load(icons, right, left)
        self.assertEqual([row[0] for row in remaining.values()], [right["id"]])

    def test_truncated_corrupt_or_incompatible_cache_is_rebuilt(self):
        entry = self.source("力量", "power_strength.webp")
        variants = self.load(icons, entry)["力量"][1]
        path = self.root / "samples.bin"
        data = path.read_bytes()
        bad_count = b"\xff"
        for broken in (data[:40], data[:-1], data[:-1] + bytes([data[-1] ^ 1]),
                       data[:32] + hashlib.sha256(bad_count).digest() + bad_count):
            path.write_bytes(broken)
            self.assert_arrays(variants, self.load(icons, entry)["力量"][1])
            self.assertEqual(path.read_bytes(), data)
        with patch.object(template_cache.cv2, "__version__", "other"):
            self.assert_arrays(variants, self.load(icons, entry)["力量"][1])
        self.assertNotEqual(path.read_bytes()[:32], data[:32])

    def test_write_failure_and_decode_failure_do_not_poison_next_load(self):
        entry = self.source("力量", "power_strength.webp")
        with patch.object(Path, "replace", side_effect=PermissionError):
            self.assertIn("力量", self.load(icons, entry))
        self.assertEqual(set(self.root.iterdir()), {self.index, self.assets})
        with patch.object(icons, "_icon_samples", side_effect=OSError):
            self.assertEqual(self.load(icons, entry), {})
        self.assertFalse((self.root / "samples.bin").exists())
        self.assertIn("力量", self.load(icons, entry))

    def test_no_derived_files_in_bundled_or_custom_gallery(self):
        entry = self.source("外骨骼虫", "exoskeleton.webp")
        custom = self.root / "custom.json"
        custom.write_text(json.dumps({"revision": "test", "entries": [entry]}), encoding="utf-8")
        with patch.object(template_cache, "_write", side_effect=AssertionError("unexpected write")):
            self.assertTrue(monsters._load(custom, 1)[1])
            self.assertTrue(icons._load(self.index, 0)[1])
            self.assertTrue(monsters._load(self.index, 0)[1])
