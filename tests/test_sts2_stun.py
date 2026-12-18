"""Synthetic overhead icons and simulated replies. No external assets or requests."""

import copy
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from guanyi.ai.llm_client import LlmResult
from guanyi.analysis.sts2 import Sts2AnalysisAdapter
from guanyi.app.vision_service import VisionService
from guanyi.vision.images import prepare_image
from guanyi.vision.sts2_idle import bars_changed, same_combat_view
from guanyi.vision.sts2_monsters import (check_first_pass_intents, clear_resolved_icon_notes,
                                          intent_hint, read_enemy_intents)
from guanyi.vision.sts2_stun import stun_icon
from test_vision import FakeClient, valid_observation


def symbol(angle=0, *, points=5, trails=True, color="#ffef16"):
    image = Image.new("RGB", (200, 142), "#162515")
    draw = ImageDraw.Draw(image)
    for x, y, rotation in [(82, 66, angle), (118, 82, angle+20)]:
        vertices = []
        for n in range(points*2):
            theta = math.radians(rotation+180*n/points)
            radius = 10 if n % 2 == 0 else 5
            vertices.append((round(x+radius*math.cos(theta)), round(y+radius*math.sin(theta))))
        draw.polygon(vertices, fill=color)
    if trails:
        for start in (106, 286):
            draw.arc((80, 62, 120, 86), start, start+59, fill="#ffffaf", width=2)
    return image


class StunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"icons.png"
        self.row = dict(index=0, applied=True, candidate={"name": "敌人"}, intent_source_box=(0, 0, 200, 142))
        self.obs = valid_observation()
        self.enemy = self.obs["enemies"][0]
        self.enemy.update(intent="黄色星形图标，减益", intent_damage=None, intent_hits=None, statuses=[])
        self.obs["uncertainties"] = ["敌人头顶黄色星形意图的具体效果未知", "手牌底部裁切"]

    def frame(self, image):
        image.save(self.path)
        return prepare_image(self.path, keep_source=True)

    def test_five_points_both_trails_and_no_other_reading_required(self):
        for angle in range(0, 180, 10):
            self.assertTrue(stun_icon(symbol(angle)), angle)
        for other in [symbol(points=4), symbol(points=6), symbol(trails=False), symbol(color="orange"),
                      symbol(color="white"), symbol().crop((75, 53, 133, 102))]:
            self.assertFalse(stun_icon(other))
        for box, color in [((67, 53, 99, 80), "black"), ((26, 52, 44, 74), "red"),
                           ((130, 92, 136, 108), "white"), ((126, 56, 148, 81), "cyan")]:
            changed = symbol()
            ImageDraw.Draw(changed).rectangle(box, fill=color)
            self.assertFalse(stun_icon(changed))

    def test_cloud_reply_checked_on_same_pixels_before_automatic_advice(self):
        self.frame(symbol())
        raw = json.dumps(self.obs, ensure_ascii=False)
        client = FakeClient(LlmResult(ok=True, text=raw, finish_reason="stop"))
        service = VisionService(client=client, out_dir=self.path.parent/"vision")
        with patch("guanyi.app.vision_service.match_monsters", return_value={"rows": [self.row], "templates": 1}):
            record = service.recognize(self.path, game="sts2", backend="cloud")
        self.assertTrue(record["ok"], record["error"])
        self.assertEqual(len(client.messages), 1)
        self.assertIn("五角星", client.messages[0][1]["content"][-1]["text"])
        self.assertNotIn("召唤", client.messages[0][1]["content"][-1]["text"])
        self.assertEqual(record["attached_crops"], [])
        self.assertTrue(record["prompt_version"].endswith("-stars1"))
        self.assertEqual(record["raw_response"], raw)
        self.assertEqual(record["normalizations"][0]["previous"], self.enemy["intent"])
        self.assertEqual(record["intent_details"], [[{"kind": "stun"}]])
        enemy = record["observation"]["enemies"][0]
        self.assertEqual(enemy, dict(self.enemy, intent="眩晕"))
        self.assertIn("意图：眩晕", record["summary"])
        self.assertEqual(record["observation"]["uncertainties"], ["手牌底部裁切"])
        self.assertIsNone(Sts2AnalysisAdapter().automatic_hold(record["observation"]))

    def test_mixed_rows_do_not_copy_a_stun_or_erase_a_number(self):
        image = Image.new("RGB", (400, 142), "#162515")
        image.paste(symbol(), (0, 0))
        draw = ImageDraw.Draw(image)
        draw.line((267, 68, 290, 44), fill="red", width=7)
        draw.text((264, 72), "7", fill="white", font_size=22)
        frame = self.frame(image)
        rows = [self.row, dict(self.row, index=1, intent_source_box=(200, 0, 400, 142))]
        matches = {"rows": rows}
        self.enemy.update(intent="黄色星星与弯箭头图标")
        self.obs["enemies"].append(dict(self.enemy, intent="攻击", intent_damage=7, intent_hits=1))
        hint = intent_hint(frame, matches)
        self.assertIn("敌人1：", hint)
        self.assertNotIn("敌人2", hint)
        self.assertEqual(len(check_first_pass_intents(frame, self.obs, matches)), 1)
        self.assertEqual([e["intent"] for e in self.obs["enemies"]], ["眩晕", "攻击"])
        clear_resolved_icon_notes(self.obs, matches)
        self.assertEqual(len(self.obs["uncertainties"]), 2)
        client = FakeClient(LlmResult(ok=True, text=json.dumps({
            "E1": {"icons": ["stun"], "raw_text": None},
            "E2": {"icons": ["attack"], "raw_text": "7"}})))
        self.enemy.update(intent="攻击", intent_damage=1, intent_hits=1)
        rows[0].pop("intent_hint")
        report = read_enemy_intents(frame, self.obs, matches, client, time.monotonic()+3, None,
                                    verify_icon=True, check_escape=True)
        self.assertEqual(len(client.messages), 1)
        self.assertIn("核对E1：若只有两颗黄色五角星", client.messages[0][0]["content"][-1]["text"])
        self.assertEqual(report["items"]["E1"]["first_pass"], ["攻击", 1, 1])
        self.assertEqual(report["items"]["E1"]["resolved"], ["眩晕", None, None])
        self.assertEqual(report["items"]["E2"]["resolved"], ["攻击", 7, 1])
        adapter = Sts2AnalysisAdapter()
        focus = adapter.tactics(self.obs, [], adapter.context(self.obs))
        self.assertEqual(focus["已知攻击意图合计"], 7)
        self.assertEqual(focus["按敌人索引的攻击小计"], [None, 7])

        # Even if the model counts stars and copies their meaning to the
        # neighbouring row, the independent visual checks stay local.
        client.result.text = json.dumps({"E1": {"icons": ["attack"], "raw_text": "2"},
                                         "E2": {"icons": ["stun"], "raw_text": None}})
        self.enemy.update(intent=None, intent_hits=None, intent_damage=None)
        report = read_enemy_intents(frame, self.obs, matches, client, time.monotonic()+3, None,
                                    verify_icon=True, check_escape=True)
        self.assertEqual(report["items"]["E1"]["pixel_guard"], "rejected_digitless_attack")
        self.assertEqual(report["items"]["E1"]["shape_check"], "stun")
        self.assertEqual(report["items"]["E1"]["resolved"], ["眩晕", None, None])
        self.assertEqual(report["items"]["E2"]["pixel_guard"], "stun_conflicts_with_sword")
        self.assertEqual(report["items"]["E2"]["resolved"], ["攻击", 7, 1])

    def test_do_not_normalize_from_words_a_hint_or_an_unreliable_location(self):
        row = dict(self.row, intent_hint="stun")
        bare = self.frame(symbol(trails=False))
        self.assertEqual(check_first_pass_intents(bare, self.obs, {"rows": [row]}), [])
        frame = self.frame(symbol())
        self.assertEqual(check_first_pass_intents(frame, self.obs, {"rows": [self.row]}), [])
        for location in [dict(applied=False), dict(conflict=True), dict(index=1),
                         dict(intent_locator="vivid_fallback"), dict(candidate={"identity_only": True})]:
            self.assertEqual(check_first_pass_intents(frame, self.obs, {"rows": [dict(row, **location)]}), [])
        self.assertEqual(check_first_pass_intents(frame, self.obs, {"rows": [row], "alignment": "ambiguous"}), [])
        for reading in [dict(intent="攻击+黄色星星"), dict(intent="防守"), dict(intent_damage=0),
                        dict(intent_hits=1), dict(intent="星星，攻击")]:
            obs = copy.deepcopy(self.obs)
            obs["enemies"][0].update(reading)
            self.assertEqual(check_first_pass_intents(frame, obs, {"rows": [row]}), [])
        self.enemy["intent"] = None
        self.assertEqual(len(check_first_pass_intents(frame, self.obs, {"rows": [row]})), 1)
        self.assertEqual(self.enemy["intent"], "眩晕")

    def test_rotating_stars_do_not_mask_new_attack_or_status(self):
        before = Image.new("RGB", (1280, 720), "#162515")
        before.paste(symbol(), (700, 220))
        after = before.copy()
        after.paste(symbol(30).transpose(Image.Transpose.FLIP_LEFT_RIGHT), (700, 220))
        self.enemy.update(intent="眩晕")
        row = dict(self.row, intent_hint="stun", intent_source_box=(700, 220, 900, 362))
        reading = dict(game_profile="sts2", observation=self.obs, image=dict(submitted_size=[1280, 720]),
                       monster_gallery=dict(rows=[row]), icon_gallery=dict(rows=[
                           dict(anchor=[200, 461], span=[200, 380]), dict(anchor=[762, 465], span=[762, 902])]))
        self.assertTrue(same_combat_view(before, after, reading))
        for x, y, color in [(740, 290, "red"), (805, 464, "white"), (942, 490, "yellow"),
                            (90, 581, "white"), (116, 72, "white"), (529, 588, "blue")]:
            changed = after.copy()
            ImageDraw.Draw(changed).rectangle((x, y, x+7, y+9), fill=color)
            self.assertFalse(same_combat_view(before, changed, reading), (x, y))

    def test_spawn_requires_same_new_layout_and_stable_new_bars(self):
        before = Image.new("RGB", (1280, 720), "#162515")
        after = before.copy()
        ImageDraw.Draw(after).rectangle((871, 459, 895, 471), fill="white")
        old = dict(image=dict(submitted_size=[1280, 720]),
                   icon_gallery=dict(rows=[dict(anchor=[726, 465], span=[726, 970])]))
        # Geometry from the local bar finder is in 540-pixel-high coordinates.
        layout = [(500, 369, 582), (690, 369, 762)]
        with patch("guanyi.vision.sts2_idle._bar_layout", return_value=layout):
            self.assertFalse(bars_changed(before, after, old))
            ImageDraw.Draw(after).rectangle((701, 488, 707, 495), fill="white")
            self.assertTrue(bars_changed(before, after, old))
        with patch("guanyi.vision.sts2_idle._bar_layout", side_effect=[layout, layout[:1]]):
            self.assertTrue(bars_changed(before, after, old))
