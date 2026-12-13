"""Synthetic badge geometry and simulated local responses; no live model or private images."""

import base64
import copy
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from guanyi.ai.llm_client import LlmResult
from guanyi.app.vision_service import VisionService
from guanyi.vision.card_upgrades import verify_card_upgrades
from guanyi.vision.hand_geometry import title_panel
from guanyi.vision.hand_slots import verify_hand_slots
from guanyi.vision.images import prepare_image
from test_vision import FakeClient, valid_observation


def card(name="打击", cost=1):
    return dict(name=name, cost=cost, upgraded=name.endswith("+"))


class HandSlotTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "frame.png"
        self.frame = self.draw_badges()
        self.hand = [card("防御"), dict(card("笨拙", None), playable=False), card(), card()]
        self.rows = {"C1": card("防御"), "C3": card(), "C4": card(), "C5": card()}

    def draw_badges(self, xs=(245, 425, 515, 605), *, light=True, scale=1, numeral="white"):
        image = Image.new("RGB", (960, 540), "#302818")
        draw = ImageDraw.Draw(image)
        for x in xs:
            draw.ellipse((x-11, 439, x+11, 461), fill="red")
            if light:
                draw.rectangle((x-1, 446, x+1, 454), fill=numeral)
        image.resize((960*scale, 540*scale), Image.Resampling.NEAREST).save(self.path)
        return prepare_image(self.path, keep_source=True)

    def check(self, hand, rows, frame=None):
        client = FakeClient(LlmResult(ok=True, text=json.dumps(rows), finish_reason="stop"))
        report = verify_hand_slots(frame or self.frame, hand, client, time.monotonic()+5, None, self.root)
        self.assertEqual(len(client.messages), 1)
        return report

    def check_upgrade(self, frame, hand, answer):
        text = answer if isinstance(answer, str) else json.dumps(answer)
        client = FakeClient(LlmResult(ok=True, text=text, finish_reason="stop"))
        report, _ = verify_card_upgrades(frame, {"hand": hand}, client, time.monotonic()+5, None, self.root)
        self.assertEqual(len(client.messages), 1)
        content = client.messages[0][0]["content"]
        submitted = base64.b64decode(content[0]["image_url"]["url"].split(",")[1])
        self.assertEqual(Path(report["image_path"]).read_bytes(), submitted)
        return report, content[1]["text"]

    def test_upgrade_panel_keeps_only_disputed_original_indices_and_native_boxes(self):
        frame = self.draw_badges((249, 339, 429, 519, 609), scale=3)
        hand = [card("防御"), dict(card("愤怒", 0), upgraded=True), card("愤怒+", 0),
                card(), dict(card("耸肩无视"), upgraded=True)]
        answer = {"C2": {"visible_name": "愤怒", "has_plus": "no"},
                  "C5": {"visible_name": "耸肩无视＋", "has_plus": "yes"}}
        report, prompt = self.check_upgrade(frame, hand, answer)
        self.assertEqual(report["crop_layout"], "title_panel")
        self.assertEqual(list(report["boxes"]), ["C2", "C5"])
        self.assertEqual(report["oriented_source_size"], [2880, 1620])
        self.assertGreater(report["boxes"]["C5"][2], frame.size[0])
        self.assertGreater(report["boxes"]["C5"][3], 450*3 + 40*1.5)
        self.assertNotIn("耸肩无视", prompt)
        self.assertEqual([c["upgraded"] for c in hand], [False, False, True, False, True])
        self.assertEqual(hand[4]["name"], "耸肩无视＋")
        self.assertEqual(report["resolved"], 2)

    def test_orange_numerals_can_locate_titles_but_cannot_change_hand_count(self):
        frame = self.draw_badges((294, 384, 474, 564), numeral="#ff8c31")
        hand = [card(), dict(card("防御"), upgraded=True), card(), card()]
        report, _ = self.check_upgrade(frame, hand, {"C2": {"visible_name": "防御", "has_plus": "no"}})
        self.assertEqual(report["crop_layout"], "title_panel")
        self.assertFalse(hand[1]["upgraded"])
        client = FakeClient()
        self.assertIsNone(verify_hand_slots(frame, hand + [card()], client, time.monotonic()+5, None))
        self.assertFalse(client.messages)

    def test_uncertain_upgrade_geometry_keeps_the_original_whole_hand(self):
        regular = self.draw_badges((249, 339, 429, 519, 609))
        for frame, cost in [(self.frame, 1), (regular, "X"), (regular, None),
                            (self.draw_badges((249, 362, 429, 519, 609)), 1),
                            (self.draw_badges((205, 295, 385, 475, 565)), 1)]:
            hand = [card(cost=cost), card(), dict(card("防御"), upgraded=True), card(), card()]
            report, prompt = self.check_upgrade(frame, hand, {"C3": {"visible_name": "防御", "has_plus": "no"}})
            self.assertEqual(report["crop_layout"], "full_hand")
            self.assertEqual(report["crop_box"], [0, int(540*.72), 960, 540])
            self.assertIn("第3张", prompt)
            self.assertIs(hand[2]["upgraded"], False)
        with regular.native_image() as image:
            self.assertEqual(title_panel(image, image.size, {0: (900, 450)}, include_suffix=True), (None, {}))

    def test_upgrade_panel_does_not_overwrite_a_different_or_ambiguous_title(self):
        frame = self.draw_badges((294, 384, 474, 564))
        for name, plus in [("打击+", "yes"), ("防御+", "no"), ("防御", "yes"), (None, "no"), ("防御+", "unclear")]:
            hand = [card(), dict(card("防御"), upgraded=True), card(), card()]
            report, _ = self.check_upgrade(frame, hand, {"C2": {"visible_name": name, "has_plus": plus}})
            self.assertEqual(report["resolved"], 0)
            self.assertIn("conflict", report["items"]["C2"])
            self.assertEqual(hand[1]["name"], "防御")
            self.assertIsNone(hand[1]["upgraded"])
        for text in ('{"C2":{},"C2":{"visible_name":"防御","has_plus":"no"}}', '{"C2":1}'):
            hand = [card(), dict(card("防御"), upgraded=True), card(), card()]
            report, _ = self.check_upgrade(frame, hand, text)
            self.assertEqual(report["error"], "invalid_upgrade_check")
            self.assertIsNone(hand[1]["upgraded"])

    def test_native_crops_keep_unpriced_gap_and_read_all_paid_slots(self):
        frame = self.draw_badges(scale=3)
        hand = copy.deepcopy(self.hand)
        report = self.check(hand, self.rows, frame)
        self.assertEqual(report["source_sha256"], frame.source_sha256)
        self.assertEqual(list(report["boxes"]), list(self.rows))
        self.assertGreater(report["boxes"]["C5"][2], frame.size[0])
        self.assertEqual((report["first_count"], report["inserted_index"]), (4, 4))
        self.assertEqual(hand, self.hand + [card()])
        self.assertTrue(Path(report["image_path"]).is_file())

    def test_duplicate_in_middle_keeps_upgrade_and_following_card(self):
        hand = [card("防御"), card("愤怒+", 0), card("愤怒", 0)]
        rows = {"C1": hand[0], "C2": hand[1], "C3": hand[1], "C4": hand[2]}
        report = self.check(hand, rows, self.draw_badges((285, 375, 465, 555)))
        self.assertEqual(report["inserted_index"], 2)
        self.assertEqual(hand, list(rows.values()))

    def test_extra_repeat_needs_centre_alignment_and_an_exact_shorter_reread(self):
        from guanyi.ai.vision_grammar import vision_output_format
        frame = self.draw_badges((294, 384, 474, 564))
        original = [card("防御"), card(), card(), card(), card("愤怒+", 0)]
        rows = {"C1": original[0], "C2": card(), "C3": card(), "C4": original[-1]}
        hand = copy.deepcopy(original)
        client = FakeClient(LlmResult(ok=True, text=json.dumps(rows)))
        report = verify_hand_slots(frame, hand, client, time.monotonic()+5, None)
        self.assertEqual(report["removed_index"], 3)
        self.assertEqual(report["removed_card"], card())
        self.assertEqual(hand, list(rows.values()))
        self.assertIn("grammar", vision_output_format(client.options[0]["response_format"]))
        for invalid in [dict(rows, C1=card()), dict(rows, C2=card("打击+")), dict(rows, C3=card(cost=0))]:
            hand = copy.deepcopy(original)
            self.assertEqual(self.check(hand, invalid, frame)["error"], "unconfirmed_duplicate")
            self.assertEqual(hand, original)
        # An unmatched cost badge at an edge or between red badges cannot justify deletion.
        for xs in [(339, 429, 519, 609), (249, 339, 429, 519), (249, 339, 519, 609)]:
            self.assertIsNone(verify_hand_slots(self.draw_badges(xs), original, client, time.monotonic()+5, None))
        self.assertEqual(len(client.messages), 1)

    def test_no_extra_call_on_consistent_uncertain_or_irregular_layout(self):
        client = FakeClient()
        for frame, hand in [(self.frame, self.hand + [card()]), (self.frame, None), (self.frame, []),
                            (self.frame, [card(cost="X")] + self.hand[1:]),
                            (self.frame, [card(), card(cost=None), card(), card()]),
                            (self.draw_badges(light=False), self.hand),
                            (self.draw_badges((245, 390, 515, 605)), self.hand)]:
            self.assertIsNone(verify_hand_slots(frame, hand, client, time.monotonic()+5, None))
        self.assertEqual(client.messages, [])

    def test_never_copy_from_a_neighbour_or_override_disagreement(self):
        for rows in [dict(self.rows, C5=card("防御")), dict(self.rows, C5=card("打击+")),
                     dict(self.rows, C1=card()), dict(self.rows, C4=card(cost=True)),
                     dict(self.rows, C5=card(cost=None)), dict(self.rows, C5=dict(card(), upgraded=True)),
                     dict(self.rows, C5=None), dict(self.rows, C2=card()), {"C1": card("防御")}]:
            with self.subTest(rows=rows):
                hand = copy.deepcopy(self.hand)
                self.assertEqual(self.check(hand, rows)["error"], "unconfirmed_duplicate")
                self.assertEqual(hand, self.hand)

    def test_deadline_cancellation_incomplete_and_duplicate_keys_do_not_modify_hand(self):
        answer = json.dumps(self.rows)
        cancel = threading.Event()
        for reason, text, finish in [("timeout", answer, "stop"), ("cancelled", answer, "stop"),
                                     ("incomplete", answer, "length"),
                                     ("invalid_hand_check", '{"C1":null,' + answer[1:], "stop")]:
            cancel.clear()
            hand = copy.deepcopy(self.hand)
            client = FakeClient(LlmResult(ok=True, text=text, finish_reason=finish))
            if reason == "cancelled":
                client.chat = Mock(side_effect=lambda *a, **kw: cancel.set() or client.result)
            deadline = time.monotonic() + (-1 if reason == "timeout" else 5)
            report = verify_hand_slots(self.frame, hand, client, deadline, cancel)
            self.assertEqual(report["error"], reason)
            self.assertEqual(hand, self.hand)
            if reason == "timeout":
                self.assertFalse(client.messages)

    def test_service_binds_raw_and_review_usage_only_to_new_local_path(self):
        value = valid_observation()
        value["hand"] = [card("防御"), card("笨拙"), card(), card()]
        first = LlmResult(ok=True, text=json.dumps(value), usage={"total_tokens": 15})
        for backend, mode, rows in [("local", None, self.rows), ("local", None, {}),
                                    ("local", "adaptive", None), ("local", "full", None), ("cloud", None, None)]:
            with self.subTest(backend=backend, mode=mode, rows=rows):
                second = LlmResult(ok=True, text=json.dumps(rows), usage={"total_tokens": 9})
                client = Mock(model="test", chat=Mock(side_effect=[first, second]))
                service = VisionService(client=client, local_client=client)
                with patch("guanyi.app.vision_service.match_status_icons", return_value={"rows": [], "gallery_size": 0}), \
                     patch("guanyi.app.vision_service.match_monsters", return_value={"rows": []}):
                    result = service.recognize(self.path, game="sts2", backend=backend, local_review=mode, save=False)
                self.assertTrue(result["ok"], result["error"])
                self.assertEqual(result["raw_response"], first.text)
                self.assertEqual(client.chat.call_count, 1 if rows is None else 2)
                self.assertEqual(len(result["observation"]["hand"]), 5 if rows else 4)
                self.assertIsNone(result["observation"]["hand"][1]["cost"])
                if rows is None:
                    self.assertNotIn("hand_pass", result)
                    continue
                self.assertEqual(result["first_pass_usage"], {"total_tokens": 15})
                self.assertEqual(result["usage"], {"total_tokens": 24})
                self.assertNotIn("image_path", result["hand_pass"])
                review = client.chat.call_args.args[0][0]["content"]
                self.assertNotIn("打击", review[-1]["text"])
                if rows:
                    self.assertEqual(result["normalizations"][-1]["field"], "hand[4]")
                else:
                    self.assertEqual(result["status"], "partial")
                    self.assertIn("手牌顺序与数量", result["summary"])
