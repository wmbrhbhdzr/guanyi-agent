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

    def test_read_enemy_intents_resolves_null_buff_and_standardizes_attack(self):
        import time
        from types import SimpleNamespace
        from guanyi.vision.sts2_monsters import read_enemy_intents

        path = self.root / "intents.png"
        self.image.resize((1920, 1080)).save(path)
        frame = prepare_image(path, keep_source=True)
        obs = {
            "scene": "combat",
            "enemies": [
                {"name": "外骨骼虫", "intent": None, "intent_damage": None, "intent_hits": None},
                {"name": "外骨骼虫", "intent": "attack", "intent_damage": 10, "intent_hits": 1},
                {"name": "外骨骼虫", "intent": "攻击", "intent_damage": 3, "intent_hits": 3},
            ],
        }
        matches = {
            "rows": [
                {"index": 0, "intent_source_box": (1080, 430, 1240, 570)},
                {"index": 1, "intent_source_box": (1320, 495, 1480, 640)},
                {"index": 2, "intent_source_box": (1560, 430, 1720, 575)},
            ]
        }

        class FakeClient:
            def chat(self, *args, **kwargs):
                payload = {
                    "E1": {"kind": "buff", "raw_text": None, "damage": None, "hits": None, "label": None},
                    "E2": {"kind": "attack", "raw_text": "10", "damage": 10, "hits": 1, "label": None},
                    "E3": {"kind": "attack", "raw_text": "3×3", "damage": 9, "hits": 3, "label": None},
                }
                return SimpleNamespace(
                    ok=True,
                    finish_reason="stop",
                    text=json.dumps(payload, ensure_ascii=False),
                    usage={"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                    latency_ms=15.0,
                    model="qwen3.5-4b",
                    error=None,
                )

        report = read_enemy_intents(frame, obs, matches, FakeClient(), time.monotonic() + 10, None)
        self.assertEqual(report["checked"], 3)
        self.assertEqual(report["updated"], 2)
        self.assertEqual(
            [(e["intent"], e["intent_damage"], e["intent_hits"]) for e in obs["enemies"]],
            [("增益", None, None), ("攻击", 10, 1), ("攻击", 3, 3)],
        )

    def test_read_enemy_intents_combines_side_by_side_compound_icons(self):
        import time
        from types import SimpleNamespace
        from guanyi.vision.sts2_monsters import read_enemy_intents

        path = self.root / "compound_intents.png"
        self.image.resize((1920, 1080)).save(path)
        frame = prepare_image(path, keep_source=True)
        obs = {
            "scene": "combat",
            "enemies": [
                {"name": "偷窃草蜢", "intent": "攻击", "intent_damage": 17, "intent_hits": 1},
                {"name": "示例敌人", "intent": None, "intent_damage": None, "intent_hits": None},
            ],
        }
        matches = {
            "rows": [
                {"index": 0, "intent_source_box": (1100, 420, 1360, 570)},
                {"index": 1, "intent_source_box": (1420, 420, 1680, 570)},
            ]
        }

        class FakeClient:
            def chat(self, *args, **kwargs):
                payload = {
                    "E1": {"icons": ["attack", "card_debuff"], "raw_text": "17"},
                    "E2": {"icons": ["defend", "buff"], "raw_text": None},
                }
                return SimpleNamespace(
                    ok=True,
                    finish_reason="stop",
                    text=json.dumps(payload, ensure_ascii=False),
                    usage={"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
                    latency_ms=14.0,
                    model="qwen3.5-4b",
                    error=None,
                )

        report = read_enemy_intents(frame, obs, matches, FakeClient(), time.monotonic() + 10, None)
        self.assertEqual(report["checked"], 2)
        self.assertEqual(report["updated"], 2)
        self.assertEqual(
            [(e["intent"], e["intent_damage"], e["intent_hits"]) for e in obs["enemies"]],
            [("攻击+卡牌减益", 17, 1), ("防守+增益", None, None)],
        )

    def test_unknown_compound_intent_keeps_label_and_multihit_text(self):
        import time
        from unittest.mock import Mock
        from guanyi.ai.llm_client import LlmResult
        from guanyi.ai.vision_grammar import vision_output_format
        from guanyi.vision.sts2_monsters import read_enemy_intents

        path = self.root / "unknown.png"
        self.image.save(path)
        frame = prepare_image(path, keep_source=True)
        obs = {"scene": "combat", "enemies": [{}]}
        matches = {"rows": [{"index": 0, "intent_source_box": (500, 100, 680, 220)}]}
        verdict = {"icons": ["attack", "buff", "defend", "other"], "raw_text": "3×3", "label": "沙漏"}
        client = Mock()
        client.chat.return_value = LlmResult(ok=True, text=json.dumps({"E1": verdict}), finish_reason="stop")
        read_enemy_intents(frame, obs, matches, client, time.monotonic() + 10, None)
        enemy = obs["enemies"][0]
        self.assertEqual((enemy["intent"], enemy["intent_damage"], enemy["intent_hits"]),
                         ("攻击+增益+防守+沙漏", 3, 3))
        fmt = client.chat.call_args.kwargs["response_format"]
        known, unknown = fmt["json_schema"]["schema"]["properties"]["E1"]["anyOf"]
        self.assertEqual(known["required"], ["icons", "raw_text"])
        self.assertEqual(unknown["required"], ["icons", "raw_text", "label"])
        self.assertEqual(len(unknown["properties"]["icons"]["anyOf"]), 4)
        self.assertIn("grammar", vision_output_format(fmt))

    def test_unmatched_enemy_fallback_locates_overhead_intent_without_matching_blank_frame(self):
        blank_path = self.root / "blank_unmatched.png"
        self.image.resize((1920, 1080)).save(blank_path)
        blank_frame = prepare_image(blank_path, keep_source=True)
        blank_rows = [{"index": 0, "anchor": [1290, 760], "roi": [1190, 150, 1570, 760], "candidate": None}]
        self.assertEqual(intent_detail(blank_frame, {"rows": blank_rows}), [])
        self.assertNotIn("intent_source_box", blank_rows[0])

        vivid_img = self.image.resize((2560, 1440))
        draw = ImageDraw.Draw(vivid_img)
        # Draw dark-outlined red curly loop (懦弱 animation mid-frame) above unmatched flying enemy
        draw.ellipse((1884, 474, 1946, 528), fill=(25, 20, 18))
        draw.arc((1890, 480, 1940, 522), start=20, end=330, fill=(235, 65, 70), width=9)
        vivid_path = self.root / "vivid_unmatched.png"
        vivid_img.save(vivid_path)
        vivid_frame = prepare_image(vivid_path, keep_source=True)
        rows = [{"index": 0, "anchor": [1297, 740], "roi": [1196, 150, 1577, 740], "candidate": None}]
        parts = intent_detail(vivid_frame, {"rows": rows})
        self.assertEqual(len(parts), 2)
        self.assertEqual(rows[0].get("intent_locator"), "vivid_fallback")
        l, t, r, b = rows[0]["intent_source_box"]
        self.assertTrue(l < 1890 and r > 1940 and t < 480 and b > 522)

    def test_progressive_escape_animation_red_loop_without_white_digits_never_becomes_attack(self):
        import time
        from types import SimpleNamespace
        from guanyi.vision.sts2_monsters import read_enemy_intents
        from guanyi.vision.profiles import apply_intent_tooltips

        canvas = self.image.resize((1920, 1080))
        draw = ImageDraw.Draw(canvas)
        # E1: Mid-animation red '6'-shaped loop WITHOUT white digits (懦弱 partial frame)
        draw.ellipse((1134, 464, 1186, 516), fill=(20, 16, 16))
        draw.ellipse((1140, 470, 1180, 510), outline=(236, 66, 70), width=8)
        # E2: Real red sword WITH dark-outlined crisp white damage digits
        draw.polygon([(1385, 510), (1395, 502), (1430, 538), (1420, 546)], fill=(236, 66, 70))
        draw.rectangle((1364, 534, 1396, 562), fill=(18, 14, 14))
        draw.rectangle((1369, 539, 1376, 557), fill=(245, 242, 232))
        draw.rectangle((1382, 539, 1390, 557), fill=(245, 242, 232))
        # E3: 0% animation reset blank gap where pass 1 hallucinated 攻击 6
        path = self.root / "escape_vs_attack.png"
        canvas.save(path)
        frame = prepare_image(path, keep_source=True)
        obs = {
            "scene": "combat",
            "enemies": [
                {"name": "飞虫", "intent": "攻击", "intent_damage": 6, "intent_hits": 1},
                {"name": "外骨骼虫", "intent": "攻击", "intent_damage": 10, "intent_hits": 1},
                {"name": "飞虫", "intent": "攻击", "intent_damage": 6, "intent_hits": 1},
            ],
            "tooltips": [],
        }
        matches = {
            "rows": [
                {"index": 0, "intent_source_box": (1090, 430, 1240, 560)},
                {"index": 1, "intent_source_box": (1330, 470, 1480, 600)},
                {"index": 2, "intent_source_box": (1560, 430, 1710, 560)},
            ]
        }

        class TrickedClient:
            def chat(self, *args, **kwargs):
                # Even if VLM mistakes E1's red '6'-loop for attack damage 6, pixel guard converts it to 逃跑!
                payload = {
                    "E1": {"icons": ["attack"], "raw_text": "6", "damage": 6, "hits": 1, "label": None},
                    "E2": {"icons": ["attack"], "raw_text": "10", "damage": 10, "hits": 1, "label": None},
                    "E3": {"icons": [], "raw_text": None, "damage": None, "hits": None, "label": None},
                }
                return SimpleNamespace(
                    ok=True,
                    finish_reason="stop",
                    text=json.dumps(payload, ensure_ascii=False),
                    usage={"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
                    latency_ms=12.0,
                    model="qwen3.5-4b",
                    error=None,
                )

        report = read_enemy_intents(frame, obs, matches, TrickedClient(), time.monotonic() + 10, None)
        self.assertEqual(report["items"]["E1"]["pixel_guard"], "red_icon_without_digits->escape")
        self.assertEqual(report["items"]["E3"]["pixel_guard"], "cleared_unbacked_attack")
        self.assertEqual(
            [(e["intent"], e["intent_damage"], e["intent_hits"]) for e in obs["enemies"]],
            [("逃跑", None, None), ("攻击", 10, 1), (None, None, None)],
        )

        # If player hovered E3 during the 0% animation gap, visible 懦弱 tooltip restores 逃跑
        single_obs = {
            "scene": "combat",
            "enemies": [{"name": "偷窃草蜢", "intent": None, "intent_damage": None, "intent_hits": None}],
            "tooltips": [{"owner": "enemy", "owner_index": 0, "title": "懦弱", "text": "这个敌人将会逃跑。"}],
        }
        changes = apply_intent_tooltips(single_obs)
        self.assertEqual(len(changes), 1)
        self.assertEqual(
            (single_obs["enemies"][0]["intent"], single_obs["enemies"][0]["intent_damage"], single_obs["enemies"][0]["intent_hits"]),
            ("逃跑", None, None),
        )

    def test_wide_hp_bar_matches_centered_sprite_and_rejects_digitless_attack_hallucination(self):
        import time
        from types import SimpleNamespace
        from guanyi.vision.sts2_icons import match_status_icons
        from guanyi.vision.sts2_monsters import read_enemy_intents
        from guanyi.vision.profiles import apply_rules

        # Draw a wide enemy HP bar (x=556..832 on 960x540 -> width 276 = 0.51*height) with centered sprite & blue buff arrow
        draw = ImageDraw.Draw(self.image)
        draw.rectangle((176, 371, 270, 373), fill=(241, 55, 62))
        draw.rectangle((215, 368, 228, 376), fill=(144, 0, 0))
        draw.line((217, 374, 225, 370), fill=(255, 246, 226), width=2)

        draw.rectangle((556, 371, 832, 373), fill=(241, 55, 62))
        draw.rectangle((685, 368, 703, 376), fill=(144, 0, 0))
        draw.line((688, 374, 700, 370), fill=(255, 246, 226), width=2)

        with Image.open(BUNDLED / "exoskeleton.webp") as src:
            sprite = src.convert("RGBA")
        sprite = sprite.crop(sprite.getbbox())
        sprite.thumbnail((150, 130))
        # Paste centered at x=705 (705 - 556 = 149 = 0.276*height, beyond old 0.18*height limit!)
        self.image.paste(sprite, (705 - sprite.width // 2, 365 - sprite.height), sprite)
        # Overhead cyan-blue upward buff arrow at x=694, y=155
        draw.polygon([(694, 145), (706, 158), (699, 158), (699, 168), (689, 168), (689, 158), (682, 158)],
                     fill=(88, 178, 224))

        wide_path = self.root / "wide_bar.png"
        self.image.save(wide_path)
        frame = prepare_image(wide_path, keep_source=True)
        gallery = match_status_icons(frame, index_file=self.root / "missing.json")
        enemy_bars = [r for r in gallery["rows"] if r["owner"] == "enemy"]
        self.assertEqual(len(enemy_bars), 1)
        self.assertGreaterEqual(enemy_bars[0]["span"][1] - enemy_bars[0]["span"][0], 260)

        matched = match_monsters(frame, gallery, self.root / "missing.json")
        self.assertEqual(matched["rows"][0]["candidate"]["id"], "EXOSKELETON")

        # Literal string "null" from VLM must normalize to None and accept SIFT candidate
        obs = {
            "scene": "combat",
            "turn": 1,
            "player": {"hp": 68, "max_hp": 80, "energy": 3, "max_energy": 3, "block": 0, "statuses": []},
            "hand": [],
            "enemies": [{"name": "null", "hp": 119, "max_hp": 119, "block": 0,
                         "intent": "攻击", "intent_damage": 1, "intent_hits": 1, "statuses": []}],
            "uncertainties": [],
            "tooltips": [],
        }
        changes = apply_rules(obs, "sts2", check_enemy_names=True)
        self.assertTrue(any(c["field"] == "enemies[0].name" for c in changes))
        apply_monster_names(obs, matched)
        self.assertEqual(obs["enemies"][0]["name"], "外骨骼虫")
        self.assertTrue(matched["rows"][0].get("applied"))

        # Even on an unmatched wide bar, fallback intent box must reach the centered blue arrow (x~694)
        unmatched_rows = [{"index": 0, "anchor": enemy_bars[0]["anchor"], "span": enemy_bars[0]["span"],
                           "roi": matched["rows"][0]["roi"], "candidate": None}]
        intent_detail(frame, {"rows": unmatched_rows})
        l, t, r, b = unmatched_rows[0]["intent_source_box"]
        self.assertTrue(l < 682 and r > 706 and t < 145 and b > 168)

        # Digitless/redless non-blank crop must reject hallucinated attack "17"
        class HallucinatingClient:
            def chat(self, *args, **kwargs):
                payload = {"E1": {"icons": ["attack"], "raw_text": "17", "damage": None, "hits": None, "label": None}}
                return SimpleNamespace(ok=True, finish_reason="stop", text=json.dumps(payload),
                                       usage={}, latency_ms=5.0, model="qwen3.5-4b", error=None)

        rep = read_enemy_intents(frame, obs, {"rows": unmatched_rows}, HallucinatingClient(), time.monotonic() + 10, None)
        self.assertEqual(rep["items"]["E1"]["pixel_guard"], "rejected_digitless_attack")
        self.assertEqual((obs["enemies"][0]["intent"], obs["enemies"][0]["intent_damage"], obs["enemies"][0]["intent_hits"]),
                         (None, None, None))
