"""Synthetic badge geometry and simulated local responses; no live model or private images."""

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

    def draw_badges(self, xs=(245, 425, 515, 605), *, light=True, scale=1):
        image = Image.new("RGB", (960, 540), "#302818")
        draw = ImageDraw.Draw(image)
        for x in xs:
            draw.ellipse((x-11, 439, x+11, 461), fill="red")
            if light:
                draw.rectangle((x-1, 446, x+1, 454), fill="white")
        image.resize((960*scale, 540*scale), Image.Resampling.NEAREST).save(self.path)
        return prepare_image(self.path, keep_source=True)

    def check(self, hand, rows, frame=None):
        client = FakeClient(LlmResult(ok=True, text=json.dumps(rows), finish_reason="stop"))
        report = verify_hand_slots(frame or self.frame, hand, client, time.monotonic()+5, None, self.root)
        self.assertEqual(len(client.messages), 1)
        return report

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
