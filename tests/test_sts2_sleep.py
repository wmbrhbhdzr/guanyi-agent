"""Synthetic sleep glyphs, counters, and archived-style replies. No game assets."""

import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

from guanyi.ai.llm_client import LlmResult
from guanyi.analysis.sts2 import Sts2AnalysisAdapter
from guanyi.app.vision_service import VisionService
from guanyi.core.errors import ValidationError
from guanyi.observation.contracts import adapter_for
from guanyi.vision.images import prepare_image
from guanyi.vision.sts2_idle import same_combat_view
from guanyi.vision.sts2_icons import clear_resolved_status_notes
from guanyi.vision.sts2_intents import intent_parts
from guanyi.vision.sts2_monsters import check_first_pass_intents, intent_detail, intent_hint, read_enemy_intents
from guanyi.vision.sts2_piles import energy_orb, exhaust_pile
from guanyi.vision.sts2_sleep import sleep_icon
from test_vision import FakeClient, valid_observation


def pair(size=22, offset=0, color="#ffde70"):
    image = Image.new("RGB", (200, 142), "#1a2a15")
    for n, tilt, x, y in [(size, 0, 111, 45), (round(.72*size), 17, 90, 66)]:
        glyph = Image.new("RGBA", (n+10, n+10))
        draw = ImageDraw.Draw(glyph)
        for line in [(5, 5, n+3, 5), (n+3, 5, 5, n+4), (5, n+4, n+3, n+4)]:
            draw.line(line, fill=color, width=round(.2*n))
        glyph = glyph.rotate(tilt, Image.Resampling.BICUBIC)
        image.paste(glyph, (x-glyph.width//2, y+offset-glyph.height//2), glyph)
    return image


class SleepTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"sleep.png"
        pair().save(self.path)
        self.frame = prepare_image(self.path, keep_source=True)
        self.row = dict(index=0, applied=True, candidate={"name": "敌人"}, intent_source_box=(0, 0, 200, 142))
        self.obs = valid_observation()
        self.enemy = self.obs["enemies"][0]
        self.enemy.update(statuses=[], intent=None, intent_damage=None, intent_hits=None)
        self.obs["uncertainties"] = ["敌人头顶仅见睡眠符号，无明确意图图标，intent留null", "状态数字不清"]

    def test_two_gold_zs_not_one_number_or_compound_icon(self):
        for size in [22, 24]:
            for dy in [-15, 0, 12]:
                self.assertTrue(sleep_icon(pair(size, dy)))
        self.assertFalse(sleep_icon(pair(color="white")))
        self.assertFalse(sleep_icon(pair().transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
        for box, color in [((72, 54, 99, 85), "#1a2a15"), ((61, 50, 67, 60), "#ffffff"),
                           ((140, 47, 157, 52), "red"), ((72, 44, 86, 49), "blue")]:
            im = pair()
            ImageDraw.Draw(im).rectangle(box, fill=color)
            self.assertFalse(sleep_icon(im))

    def test_visible_sleep_is_an_intent_without_damage_or_status(self):
        raw = json.dumps(self.obs, ensure_ascii=False)
        client = FakeClient(LlmResult(ok=True, text=raw, finish_reason="stop"))
        service = VisionService(client=client, out_dir=self.path.parent/"vision")
        with patch("guanyi.app.vision_service.match_monsters", return_value={"rows": [self.row], "templates": 1}):
            result = service.recognize(self.path, game="sts2", backend="cloud")
        self.assertTrue(result["ok"], result["error"])
        self.assertEqual(len(client.messages), 1)
        self.assertIn("金色Z", client.messages[0][1]["content"][-1]["text"])
        self.assertEqual(result["raw_response"], raw)
        self.assertEqual(result["intent_details"], [[{"kind": "sleep"}]])
        self.assertEqual(result["observation"]["enemies"][0], dict(self.enemy, intent="睡眠"))
        self.assertEqual(result["observation"]["uncertainties"], ["状态数字不清"])
        self.assertIsNone(Sts2AnalysisAdapter().automatic_hold(result["observation"]))
        self.assertEqual(intent_parts(dict(intent="沉睡")), [{"kind": "sleep"}])
        self.assertEqual(intent_parts(dict(intent="Zzz"))[0]["kind"], "other")

    def test_conflicts_and_unanchored_positions_do_not_change(self):
        matches = dict(rows=[self.row])
        self.assertIn("睡眠", intent_hint(self.frame, matches))
        for changes in [dict(intent="防御"), dict(intent="睡眠+攻击"), dict(intent_hits=1),
                        dict(intent_damage=0), dict(intent="金色图标")]:
            obs = copy.deepcopy(self.obs)
            obs["enemies"][0].update(changes)
            self.assertEqual(check_first_pass_intents(self.frame, obs, matches), [])
        for change in [dict(conflict=True), dict(applied=False), dict(intent_locator="vivid_fallback"),
                       dict(post_candidate={"name": "候选"}), dict(candidate={"identity_only": True})]:
            rows = [dict(self.row, **change)]
            self.assertEqual(check_first_pass_intents(self.frame, self.obs, dict(rows=rows)), [])
        self.assertEqual(check_first_pass_intents(self.frame, dict(self.obs, tooltips=[{}]), matches), [])
        self.assertEqual(check_first_pass_intents(self.frame, self.obs, dict(matches, alignment="ambiguous")), [])
        self.enemy.update(intent="Zzz")
        self.assertEqual(len(check_first_pass_intents(self.frame, self.obs, matches)), 1)
        self.assertEqual(self.enemy["intent"], "睡眠")

    def test_local_second_pass_can_recover_an_empty_reading(self):
        client = FakeClient(LlmResult(ok=True, text=json.dumps({"E1": {"icons": [], "raw_text": None}})))
        report = read_enemy_intents(self.frame, self.obs, {"rows": [self.row]}, client, time.monotonic()+3, None)
        self.assertEqual(len(client.messages), 1)
        self.assertEqual(report["items"]["E1"]["shape_check"], "sleep")
        self.assertEqual(report["items"]["E1"]["resolved"], ["睡眠", None, None])

    def test_only_agreement_with_visible_glyph_can_skip_local_reread(self):
        matches = {"rows": [self.row]}
        prompt = intent_detail(self.frame, matches)[0]["text"]
        self.assertIn("金色Z", prompt)
        self.assertNotIn("逃跑", prompt)
        self.enemy.update(intent="睡眠")
        client = FakeClient(LlmResult(ok=True, text=json.dumps({"E1": {"icons": ["sleep"], "raw_text": None}})))
        report = read_enemy_intents(self.frame, self.obs, matches, client, time.monotonic()+3, None, verify_icon=True)
        self.assertEqual(report["pixel_verified"], 1)
        self.assertEqual(len(client.messages), 0)
        self.enemy.update(intent="攻击", intent_damage=5, intent_hits=1)
        read_enemy_intents(self.frame, self.obs, matches, client, time.monotonic()+3, None, verify_icon=True)
        self.assertEqual(len(client.messages), 1)
        read_enemy_intents(self.frame, self.obs, matches, client, time.monotonic()+3, None, verify_icon=False)
        self.assertEqual(len(client.messages), 2)

    def test_sleep_animation_keeps_same_hud_but_never_a_new_intent_or_number(self):
        before = Image.new("RGB", (1280, 720), "#152317")
        before.paste(pair(), (700, 190))
        after = before.copy()
        after.paste(pair(offset=11), (700, 190))
        self.enemy.update(intent="睡眠")
        row = dict(self.row, intent_hint="sleep", intent_source_box=(700, 190, 900, 332))
        reading = dict(game_profile="sts2", observation=self.obs, image=dict(submitted_size=[1280, 720]),
                       monster_gallery=dict(rows=[row]), exhaust_pile={"box": [1215, 488, 1253, 528]},
                       icon_gallery=dict(rows=[dict(anchor=[185, 421]), dict(anchor=[760, 420])]))
        self.assertTrue(same_combat_view(before, after, reading))
        for x, y in [(740, 251), (752, 424), (810, 444), (1224, 499), (88, 590), (23, 667)]:
            changed = after.copy()
            ImageDraw.Draw(changed).rectangle((x, y, x+6, y+7), fill="white")
            self.assertFalse(same_combat_view(before, changed, reading))

    def test_resolved_name_note_keeps_counter_conflicts_and_other_questions(self):
        self.enemy.update(statuses=[dict(name="甲", amount=0), dict(name="乙", amount=3)])
        row = dict(owner="enemy", matches=[dict(slot=i, name=name, applied=True)
                                           for i, name in enumerate(["甲", "乙"])])
        notes = ["敌人第二个状态图标名称未知", "敌人第二个状态图标名称未知，仅记录可见数值3",
                 "敌人第二个状态图标名称未知，仅记录可见数值2", "敌人第三个状态图标名称未知", "状态数值需核对"]
        self.obs["uncertainties"] = notes.copy()
        clear_resolved_status_notes(self.obs, {"rows": [row], "enemy_alignment": "ambiguous"})
        self.assertEqual(self.obs["uncertainties"], notes)
        clear_resolved_status_notes(self.obs, {"rows": [row]})
        self.assertEqual(self.obs["uncertainties"], notes[2:])


def hud():
    p = Image.new("RGB", (1920, 1080), "#162015")
    d = ImageDraw.Draw(p)
    d.rectangle((1860, 981, 1890, 1031), fill="#497ccc")
    d.rectangle((1813, 1031, 1852, 1066), fill="#dd2220")
    d.rectangle((1610, 860, 1810, 922), fill="#224571")
    d.line((1644, 889, 1783, 889), fill="white", width=7)
    d.line((1840, 839, 1898, 829), fill="#25331b", width=6)
    return p


class PileTests(unittest.TestCase):
    @staticmethod
    def orb(value, slash=True):
        rgb = np.full((1080, 1920, 3), (142, 45, 12), np.uint8)
        color = (255, 243, 222) if value else (237, 59, 68)
        if slash:
            for k in (0, 1):
                cv2.line(rgb, (158+k, 908), (170+k, 875), color, 1)
        for n, x in [(value, 146), (3, 182)]:
            layer = np.zeros((60, 60), np.uint8)
            cv2.putText(layer, str(n), (4, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.75, 255, 3)
            u, v, w, h = cv2.boundingRect(layer)
            glyph = cv2.resize(layer[v:v+h, u:u+w], (14, 26))
            rgb[878:904, x-7:x+7][glyph > 100] = color
        return Image.fromarray(rgb)

    def test_energy_fraction_requires_two_digits_and_slash_but_can_exceed_maximum(self):
        for value in range(6):
            result = energy_orb(self.orb(value))
            self.assertEqual((result["energy"], result["max_energy"]), (value, 3))
        self.assertIsNone(energy_orb(self.orb(1, slash=False)))
        image = self.orb(1)
        ImageDraw.Draw(image).rectangle((172, 860, 193, 906), fill="black")
        self.assertIsNone(energy_orb(image))

    def test_energy_reread_preserves_raw_answer_and_requires_compatible_denominator(self):
        obs = valid_observation()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"fraction.png"
            self.orb(1).save(path)
            for maximum, expected in [(3, 1), (4, 3), (None, 1)]:
                obs["player"]["max_energy"] = maximum
                client = FakeClient(LlmResult(True, text=json.dumps(obs, ensure_ascii=False), model="fake"))
                result = VisionService(client=client, out_dir=root).recognize(
                    path, game="sts2", save=False, cloud_gallery=True)
                self.assertTrue(result["ok"], result.get("error"))
                self.assertEqual(result["observation"]["player"]["energy"], expected)
                self.assertEqual(json.loads(result["raw_response"])["player"]["energy"], 3)
                self.assertEqual(len(client.messages), 1)
                self.assertEqual("energy_orb" in result, expected == 1)

    def test_unrelated_tooltip_does_not_suppress_a_matched_digit_or_prove_zero(self):
        obs = valid_observation()
        obs["tooltips"] = [dict(owner="unknown", owner_index=None, title="侧边提示", text="示例")]
        client = FakeClient(LlmResult(True, text=json.dumps(obs, ensure_ascii=False), model="fake"))
        image = hud()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"hud.png"
            service = VisionService(client=client, out_dir=root)
            for expected in (None, 4):
                if expected:
                    ImageDraw.Draw(image).rounded_rectangle((1845, 805, 1895, 855), radius=12, fill="#54265a")
                    rgb = np.asarray(image).copy()
                    cv2.putText(rgb, "4", (1860, 841), cv2.FONT_HERSHEY_SIMPLEX, .96, (255, 191, 220), 2)
                    image = Image.fromarray(rgb)
                image.save(path)
                result = service.recognize(path, save=False, game="sts2", cloud_gallery=True)
                self.assertTrue(result["ok"], result.get("error"))
                self.assertEqual(result["observation"]["player"]["exhaust_count"], expected)
                self.assertEqual("exhaust_pile" in result, expected is not None)
                self.assertNotIn("exhaust_count", result["raw_response"])

    def test_anchored_empty_badge_and_visible_digits(self):
        image = hud()
        self.assertEqual(exhaust_pile(image)["method"], "empty_slot")
        for digit in [0, 2, 3, 8, 9]:
            badge = image.copy()
            ImageDraw.Draw(badge).rounded_rectangle((1845, 805, 1895, 855), radius=12, fill="#54265a")
            rgb = np.asarray(badge).copy()
            cv2.putText(rgb, str(digit), (1859, 842), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 191, 220), 2)
            result = exhaust_pile(Image.fromarray(rgb))
            self.assertEqual(result["method"], "digit")
            self.assertEqual(result["count"], digit)

    def test_no_zero_from_missing_pile_button_mask_or_unreadable_badge(self):
        for box, color in [((1810, 977, 1910, 1070), "black"), ((1590, 825, 1800, 937), "black"),
                           ((1838, 797, 1902, 861), "black"), ((1845, 805, 1895, 855), "#54265a"),
                           ((1845, 830, 1861, 846), "white")]:
            image = hud()
            ImageDraw.Draw(image).rectangle(box, fill=color)
            self.assertIsNone(exhaust_pile(image))

    def test_count_is_a_reviewable_sts2_fact(self):
        obs = valid_observation()
        for value in [None, 0, 12]:
            obs["player"]["exhaust_count"] = value
            self.assertEqual(adapter_for("sts2").validate(obs), obs)
            with self.assertRaises(ValidationError):
                adapter_for("generic").validate(obs)
        for value in [-1, True, "1", 1.5]:
            obs["player"]["exhaust_count"] = value
            with self.assertRaises(ValidationError):
                adapter_for("sts2").validate(obs)
