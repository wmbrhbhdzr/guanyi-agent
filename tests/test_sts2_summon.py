"""Synthetic intent glyphs and model responses. No game screenshots."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from guanyi.ai.llm_client import LlmResult
from guanyi.analysis.sts2 import Sts2AnalysisAdapter
from guanyi.app.vision_service import VisionService
from guanyi.vision.images import prepare_image
from guanyi.vision.sts2_idle import same_combat_view
from guanyi.vision.sts2_intents import intent_parts
from guanyi.vision.sts2_monsters import check_first_pass_intents, intent_detail, intent_hint, read_enemy_intents
from guanyi.vision.sts2_summon import summon_icon
from test_vision import FakeClient, valid_observation


def face(dx=0, dy=0, color="#a481ec", tilt=True):
    image = Image.new("RGB", (200, 142), "#1a2518")
    draw = ImageDraw.Draw(image)
    x, y = 98+dx, 58+dy
    draw.ellipse((x-16, y-16, x+16, y+16), fill=color)
    for sign in (-1, 1):
        draw.line((x+sign*(9 if tilt else 6), y-2, x+sign*(4 if tilt else 6), y+5), width=5, fill="#281e34")
    draw.ellipse((x-7, y-25, x-3, y-21), fill=color)
    draw.ellipse((42, 104, 168, 186), fill="#af3220")
    return image


class SummonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"face.png"
        self.row = dict(index=0, applied=True, candidate={"name": "敌人"}, intent_source_box=(0, 0, 200, 142))
        self.matches = {"rows": [self.row], "templates": 1}
        self.obs = valid_observation()
        self.enemy = self.obs["enemies"][0]
        self.enemy.update(intent="紫色图标，减益", intent_damage=None, intent_hits=None, statuses=[])
        self.obs["uncertainties"] = ["敌人头顶紫色图标的具体效果未显示，仅记录可见图形", "手牌底部裁切"]

    def frame(self, image):
        image.save(self.path)
        return prepare_image(self.path, keep_source=True)

    def test_requires_a_face_and_both_eyes_with_no_competing_readings(self):
        for image in [face(), face(-25, 13), face(10, -12), face(color="#8062b5")]:
            self.assertTrue(summon_icon(image))
        for image in [face(tilt=False), face(color="pink"), face(-52), face().transpose(Image.Transpose.FLIP_TOP_BOTTOM)]:
            self.assertFalse(summon_icon(image))
        for box, color in [((86, 52, 97, 67), "#a481ec"), ((66, 70, 70, 80), "white"),
                           ((136, 41, 156, 67), "red"), ((43, 50, 52, 72), "#4787be")]:
            image = face()
            ImageDraw.Draw(image).rectangle(box, fill=color)
            self.assertFalse(summon_icon(image))

    def test_archived_style_cloud_answer_normalizes_once_and_unblocks_advice(self):
        self.frame(face())
        raw = json.dumps(self.obs, ensure_ascii=False)
        client = FakeClient(LlmResult(ok=True, text=raw, finish_reason="stop"))
        service = VisionService(client=client, out_dir=self.path.parent/"vision")
        with patch("guanyi.app.vision_service.match_monsters", return_value=self.matches):
            record = service.recognize(self.path, game="sts2", backend="cloud")
        self.assertTrue(record["ok"], record["error"])
        self.assertEqual(len(client.messages), 1)
        self.assertIn("召唤", client.messages[0][1]["content"][-1]["text"])
        self.assertEqual(record["attached_crops"], [])
        self.assertTrue(record["prompt_version"].endswith("-summon1"))
        self.assertEqual(record["raw_response"], raw)
        self.assertEqual(record["normalizations"][0]["previous"], self.enemy["intent"])
        self.assertEqual(record["intent_details"], [[{"kind": "summon"}]])
        self.assertEqual(record["observation"]["enemies"][0], dict(self.enemy, intent="召唤"))
        self.assertIn("意图：召唤", record["summary"])
        self.assertEqual(record["observation"]["uncertainties"], ["手牌底部裁切"])
        self.assertIsNone(Sts2AnalysisAdapter().automatic_hold(record["observation"]))

    def test_descriptions_require_same_frame_pixels_and_reliable_alignment(self):
        frame = self.frame(face())
        self.assertIn("紫色小脸", intent_hint(frame, self.matches))
        for change in [dict(conflict=True), dict(applied=False), dict(candidate=None), dict(intent_locator="fallback"),
                       dict(post_candidate={"name": "未知"}), dict(candidate={"identity_only": True})]:
            self.assertEqual(check_first_pass_intents(frame, self.obs, dict(rows=[dict(self.row, **change)])), [])
        self.assertEqual(check_first_pass_intents(frame, dict(self.obs, tooltips=[{}]), self.matches), [])
        self.assertEqual(check_first_pass_intents(frame, self.obs, dict(self.matches, alignment="ambiguous")), [])
        self.assertEqual(check_first_pass_intents(self.frame(face(tilt=False)), self.obs, self.matches), [])
        for changes in [dict(intent="攻击+减益"), dict(intent="添加状态牌×2"), dict(intent="防守"),
                        dict(intent_hits=1), dict(intent_damage=0)]:
            obs = dict(self.obs, enemies=[dict(self.enemy, **changes)])
            self.assertEqual(check_first_pass_intents(frame, obs, self.matches), [])
        for text in [None, "紫色恶魔脸图标，减益", "紫色图标，减益", "减益"]:
            self.enemy.update(intent=text)
            self.assertEqual(len(check_first_pass_intents(frame, self.obs, self.matches)), 1)
            self.assertEqual(self.enemy["intent"], "召唤")
        self.assertEqual(intent_parts(dict(intent="紫色小脸"))[0]["kind"], "other")

    def test_local_verification_and_reread_are_separate(self):
        frame = self.frame(face())
        self.assertIn("召唤", intent_detail(frame, self.matches)[0]["text"])
        client = FakeClient(LlmResult(True, text=json.dumps({"E1": {"icons": ["debuff"], "raw_text": None}})))
        self.enemy.update(intent="召唤")
        report = read_enemy_intents(frame, self.obs, self.matches, client, time.monotonic()+5, None, verify_icon=True)
        self.assertEqual(report["pixel_verified"], 1)
        self.assertEqual(len(client.messages), 0)
        self.enemy.update(intent="攻击", intent_damage=1, intent_hits=1)
        report = read_enemy_intents(frame, self.obs, self.matches, client, time.monotonic()+5, None,
                                    verify_icon=True, check_escape=True)
        self.assertEqual(len(client.messages), 1)
        self.assertIn('icons=["summon"]', client.messages[0][0]["content"][-1]["text"])
        self.assertEqual(report["items"]["E1"]["first_pass"], ["攻击", 1, 1])
        self.assertEqual(report["items"]["E1"]["shape_check"], "summon")
        self.assertEqual(report["items"]["E1"]["resolved"], ["召唤", None, None])

    def test_multiple_enemies_keep_their_own_attack_digits_and_positions(self):
        image = Image.new("RGB", (400, 142), "#1a2518")
        image.paste(face(), (0, 0))
        draw = ImageDraw.Draw(image)
        draw.line((268, 62, 293, 43), fill="red", width=7)
        draw.text((261, 66), "12", fill="white", font_size=22)
        frame = self.frame(image)
        self.matches["rows"].append(dict(self.row, index=1, intent_source_box=(200, 0, 400, 142)))
        enemy2 = dict(self.enemy, intent="攻击", intent_damage=12, intent_hits=1)
        self.obs["enemies"].append(enemy2)
        hint = intent_hint(frame, self.matches)
        self.assertIn("敌人1：", hint)
        self.assertNotIn("敌人2", hint)
        self.assertEqual(len(check_first_pass_intents(frame, self.obs, self.matches)), 1)
        answer = {"E1": {"icons": ["summon"], "raw_text": None}, "E2": {"icons": ["summon"], "raw_text": None}}
        client = FakeClient(LlmResult(True, text=json.dumps(answer)))
        report = read_enemy_intents(frame, self.obs, self.matches, client, time.monotonic()+5, None)
        self.assertEqual(report["items"]["E2"]["pixel_guard"], "summon_conflicts_with_sword")
        self.assertEqual([e["intent"] for e in self.obs["enemies"]], ["召唤", "攻击"])
        adapter = Sts2AnalysisAdapter()
        focus = adapter.tactics(self.obs, [], adapter.context(self.obs))
        self.assertEqual(focus["按敌人索引的攻击小计"], [None, 12])
        self.assertEqual(focus["当前意图"], ["召唤", "攻击"])
        self.assertNotIn("部分意图或攻击数字未知", focus)
        answer["E2"] = {"icons": ["attack", "summon"], "raw_text": "12"}
        client.result.text = json.dumps(answer)
        report = read_enemy_intents(frame, self.obs, self.matches, client, time.monotonic()+5, None)
        self.assertEqual(report["items"]["E2"]["pixel_guard"], "unconfirmed_summon")
        self.assertEqual(report["items"]["E2"]["resolved"], ["攻击", 12, 1])

    def test_only_animation_can_reuse_a_summon(self):
        before = Image.new("RGB", (1280, 720), "#1a2518")

        def add_bar(image, x, y):
            draw = ImageDraw.Draw(image)
            draw.rectangle((x, y, x+136, y+3), fill=(241, 55, 62))
            draw.rectangle((x+52, y-4, x+82, y+7), fill=(144, 0, 0))
            draw.rectangle((x+54, y-1, x+79, y+4), fill=(255, 246, 226))

        add_bar(before, 185, 421)
        add_bar(before, 760, 420)
        before.paste(face(), (700, 190))
        after = before.copy()
        after.paste(face(-20, 11), (700, 190))
        self.enemy.update(intent="召唤")
        row = dict(self.row, intent_hint="summon", intent_source_box=(700, 190, 900, 332))
        reading = dict(game_profile="sts2", observation=self.obs, image=dict(submitted_size=[1280, 720]),
                       monster_gallery=dict(rows=[row]),
                       icon_gallery=dict(rows=[dict(anchor=[185, 421]), dict(anchor=[760, 420])]))
        self.assertTrue(same_combat_view(before, after, reading))
        spawned = after.copy()
        add_bar(spawned, 1020, 347)
        self.assertFalse(same_combat_view(before, spawned, reading))
        for x, y in [(740, 251), (753, 424), (820, 444), (91, 598), (29, 667)]:
            changed = after.copy()
            ImageDraw.Draw(changed).rectangle((x, y, x+6, y+7), fill="white")
            self.assertFalse(same_combat_view(before, changed, reading))
        after.paste(face(tilt=False), (700, 190))
        self.assertFalse(same_combat_view(before, after, reading))

    def test_compound_summon_keeps_the_sword_and_rejects_missing_digits(self):
        image = face(24)
        draw = ImageDraw.Draw(image)
        draw.line((58, 42, 82, 65), fill="red", width=7)
        draw.text((52, 62), "8", fill="white", font_size=20)
        frame = self.frame(image)
        self.assertIn("保留攻击", intent_hint(frame, self.matches))
        self.assertEqual(self.row["intent_hint"], "summon_mixed")
        self.enemy.update(intent="召唤")
        self.assertEqual(check_first_pass_intents(frame, self.obs, self.matches)[0]["previous"], "召唤")
        self.assertIsNone(self.enemy["intent"])
        self.assertIsNotNone(Sts2AnalysisAdapter().automatic_hold(self.obs))
        for icons, raw, expected in [
            (["summon"], None, [None, None, None]),
            (["attack", "summon"], None, [None, None, None]),
            (["attack", "summon"], "8", ["攻击+召唤", 8, 1]),
            (["summon", "attack"], "4×2", ["召唤+攻击", 4, 2]),
        ]:
            self.enemy.update(intent="召唤", intent_damage=None, intent_hits=None)
            answer = {"E1": {"icons": icons, "raw_text": raw}}
            client = FakeClient(LlmResult(True, text=json.dumps(answer, ensure_ascii=False)))
            report = read_enemy_intents(frame, self.obs, self.matches, client, time.monotonic()+5, None,
                                        verify_icon=True, check_escape=True)
            self.assertEqual(len(client.messages), 1)
            self.assertEqual(report["items"]["E1"]["resolved"], expected)
        self.assertEqual(check_first_pass_intents(frame, self.obs, self.matches), [])
        self.assertEqual(intent_parts(self.enemy), [{"kind": "summon"}, {"kind": "attack", "damage": 4, "hits": 2}])
        adapter = Sts2AnalysisAdapter()
        self.assertEqual(adapter.tactics(self.obs, [], adapter.context(self.obs))["已知攻击意图合计"], 8)
        self.assertIsNone(adapter.automatic_hold(self.obs))

    def test_a_purple_card_with_a_counter_does_not_become_a_face(self):
        image = Image.new("RGB", (200, 142), "#123321")
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((87, 39, 115, 77), radius=4, fill="#9363d8")
        draw.rectangle((93, 49, 108, 66), fill="#4b306b")
        draw.text((75, 69), "3", fill="white", font_size=18)
        frame = self.frame(image)
        self.assertFalse(summon_icon(image))
        self.assertNotIn("召唤", intent_hint(frame, self.matches))
        self.assertEqual(self.row["intent_hint"], "card_count")
        self.assertEqual(check_first_pass_intents(frame, self.obs, self.matches), [])
