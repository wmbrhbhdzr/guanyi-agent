import json
import base64
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from guanyi.vision.images import prepare_image
from guanyi.vision.sts2_monsters import BUNDLED, apply_monster_names, match_monsters, monster_hint, intent_detail
from scripts.sync_sts2_monsters import sync


class MonsterGalleryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = Image.new("RGB", (960, 540), "#302818")
        self.bars = {"rows":[{"owner":"enemy", "index":0, "anchor":[590,320]}]}

    def match(self):
        path = self.root/"frame.png"
        self.image.save(path)
        return match_monsters(prepare_image(path), self.bars, self.root/"missing.json")

    def test_distinguishes_each_bundled_sprite(self):
        entries = json.loads((BUNDLED/"references.json").read_text(encoding="utf-8"))
        for entry in (r for r in entries if r.get("kind") != "power"):
            with self.subTest(id=entry["id"]):
                self.image.paste("#302818", (0,0,960,540))
                with Image.open(BUNDLED/entry["file"]) as src:
                    icon = src.convert("RGBA")
                icon = icon.crop(icon.getbbox())
                icon.thumbnail((120,110))
                self.image.paste(icon, (635-icon.width//2,315-icon.height), icon)
                result = self.match()
                self.assertEqual(result["rows"][0]["candidate"]["id"], entry["id"])
                self.assertIn(entry["name"], monster_hint(result))

    def test_empty_or_occluded_body_produces_no_candidate(self):
        self.assertIsNone(self.match()["rows"][0]["candidate"])
        with Image.open(BUNDLED/"exoskeleton.webp") as src:
            icon = src.convert("RGBA")
        icon.thumbnail((120,110))
        self.image.paste(icon,(580,207),icon)
        ImageDraw.Draw(self.image).rectangle((560,155,710,307), fill="#29251d")
        self.assertIsNone(self.match()["rows"][0]["candidate"])

    def test_conflict_and_ambiguous_slots_preserve_observed_name(self):
        result = {"rows":[{"candidate":{"id":"EXOSKELETON","name":"外骨骼虫"}}]}
        enemy = {"name":"可见敌名","hp":24}
        obs = {"scene":"combat","enemies":[enemy]}
        apply_monster_names(obs, result)
        self.assertTrue(result["rows"][0]["conflict"])
        self.assertEqual(enemy, {"name":"可见敌名","hp":24})
        enemy["name"] = None
        obs["enemies"].append({"name":None})
        apply_monster_names(obs, result)
        self.assertEqual(result["alignment"], "ambiguous")
        self.assertIsNone(enemy["name"])

    def test_intent_strip_uses_native_pixels_and_keeps_unmatched_enemy_index_gap(self):
        path = self.root/"large.png"
        image = self.image.resize((2560,1440))
        ImageDraw.Draw(image).rectangle((1780,430,1830,480), fill="cyan")
        image.save(path)
        frame = prepare_image(path, keep_source=True)
        self.assertEqual(frame.size, (1920,1080))
        rows = [{"index":0,"candidate":None},
                {"index":1,"candidate":{"top_center":[1350,400]}, "roi":[1220,160,1510,730]}]
        parts = intent_detail(frame, {"rows":rows})
        self.assertNotIn("intent_source_box",rows[0])
        l,t,r,b = rows[1]["intent_source_box"]
        self.assertTrue(l < 1780 < 1830 < r and t < 430 < 480 < b)
        with Image.open(io.BytesIO(base64.b64decode(parts[1]["image_url"]["url"].split(",")[1]))) as panel:
            self.assertIn((0,255,255),panel.getdata())
        self.assertEqual(intent_detail(frame, {"rows":rows[:1]}), [])

    def test_sync_excludes_duplicate_bytes_and_placeholder(self):
        folder = self.root/"assets"
        folder.mkdir()
        names = ("first", "second", "monster_placeholder")
        for name in names:
            (folder/(name+".webp")).write_bytes((BUNDLED/"exoskeleton.webp").read_bytes())
        rows = [{"id":n,"name":n,"image_url":"/static/images/monsters/"+n+".webp"} for n in names]
        rows.append({"id":"missing","name":"missing","image_url":None})
        with patch("scripts.sync_sts2_monsters.fetch", side_effect=AssertionError):
            manifest = sync(rows,"test-snapshot",self.root)
        self.assertEqual([r["status"] for r in manifest["entries"]],
                         ["ambiguous_image"]*3 + ["no_image"])
