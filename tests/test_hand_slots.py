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
from guanyi.vision.card_upgrades import check_overlapping_upgrades, verify_card_upgrades
from guanyi.vision.hand_geometry import aligned_badges, title_panel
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


class OverlappingTitleTests(unittest.TestCase):
    """Artificial title strokes: no real cards, card dictionary, or model calls."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "overlap.png"
        self.value = valid_observation()
        self.value["hand"] = [card("灰牌", None), card("灰牌", None), card("测试牌名"),
                              card("相邻手牌", 0), card("其他", 2)]

    def draw_title(self, shape="cross", *, offset=0, lift=0, title="#91ff18", scale=1, letters=4):
        image = Image.new("RGB", (1920, 1080), "#383838")
        draw = ImageDraw.Draw(image)
        y, pitch = 905, 152 + (letters - 4)*9
        first = round(image.width/2 - .09*image.height) + offset
        neighbour = first + pitch
        for i in range(3):
            x = first + i*pitch
            cy = y - (lift if i == 2 else 0)
            draw.ellipse((x-22, cy-22, x+22, cy+22), fill="#e32c20")
            draw.rectangle((x-2, cy-8, x+2, cy+8), fill="white")
        # The first two cards have no red badge. Only the third has green text.
        if shape == "cross":
            start, mid = neighbour-29, y+11
            draw.line((start, mid, start+8, mid), fill=title, width=2)
            draw.line((start+4, mid-4, start+4, mid+4), fill=title, width=2)
        else:
            start, mid = neighbour-23, y+7
            if shape in ("occluded", "bar", "detached"):
                draw.rectangle((start, mid, start+2, mid+1), fill=title)
            if shape in ("occluded", "stem", "detached"):
                draw.rectangle((start+4, mid+3, start+5, mid+5), fill=title)
            if shape == "detached":
                draw.rectangle((start+4, mid-3, start+7, mid+1), fill="black")
        for n in range(1, letters + 1):
            x = start - n*18
            draw.rectangle((x, mid-7, x+14, mid+7), outline=title, width=2)
        if shape == "glow":
            draw.line((first+30, mid-12, neighbour-14, mid-12), fill="#91ff18", width=3)
        if scale != 1:
            image = image.resize((1920*scale, 1080*scale), Image.Resampling.NEAREST)
        image.save(self.path)
        return prepare_image(self.path, keep_source=True)

    def test_badge_gaps_preserve_index_and_original_cost_at_native_scale(self):
        for shape, scale in [("cross", 1), ("occluded", 1), ("occluded", 2)]:
            with self.subTest(shape=shape, scale=scale):
                frame = self.draw_title(shape, scale=scale)
                value = copy.deepcopy(self.value)
                value["hand"][2]["upgraded"] = None
                with frame.native_image() as im:
                    self.assertEqual(list(aligned_badges(im, 5)), [2, 3, 4])
                changes = check_overlapping_upgrades(frame, value)
                self.assertEqual(len(changes), 1)
                self.assertEqual(changes[0]["shape"], shape)
                self.assertEqual(changes[0]["field"], "hand[2]")
                self.assertIsNone(changes[0]["previous"]["upgraded"])
                self.assertGreater(changes[0]["box"][0], 900*scale)
                expected = copy.deepcopy(self.value["hand"])
                expected[2] = card("测试牌名+")
                self.assertEqual(value["hand"], expected)
                self.assertFalse(check_overlapping_upgrades(frame, value))

    def test_no_upgrade_from_colour_glow_single_stroke_or_uncovered_fragments(self):
        for shape in ("plain", "glow", "bar", "stem", "detached"):
            with self.subTest(shape=shape):
                self.assertFalse(check_overlapping_upgrades(self.draw_title(shape), self.value))
        self.assertFalse(check_overlapping_upgrades(self.draw_title(title="white"), self.value))
        self.assertFalse(self.value["hand"][2]["upgraded"])

    def test_different_title_lengths_and_repeated_names_stay_in_their_slots(self):
        for name in ("甲乙丙", "甲乙丙丁戊"):
            value = copy.deepcopy(self.value)
            value["hand"][2:4] = [card(name), card(name)]
            changes = check_overlapping_upgrades(self.draw_title(letters=len(name)), value)
            self.assertEqual([c["hand_index"] for c in changes], [2])
            self.assertEqual(value["hand"][2:4], [card(name + "+"), card(name)])

    def test_badge_background_without_numeral_cannot_confirm_neighbour(self):
        self.draw_title("occluded")
        with Image.open(self.path) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        neighbour, y = aligned_badges(image, 5)[3]
        draw.rectangle((neighbour-5, y-9, neighbour+5, y+9), fill="#ed8021")
        image.save(self.path)
        self.assertFalse(check_overlapping_upgrades(prepare_image(self.path), self.value))

    def test_skip_unreliable_fan_conflicts_and_other_scenes(self):
        for frame in (self.draw_title(offset=65), self.draw_title(lift=68)):
            self.assertFalse(check_overlapping_upgrades(frame, self.value))
        frame = self.draw_title()
        for change in [dict(cost=None), dict(cost="X"), dict(name="不符"), dict(name=None),
                       dict(name="已有加号＋"), dict(upgraded=True)]:
            value = copy.deepcopy(self.value)
            value["hand"][2].update(change)
            self.assertFalse(check_overlapping_upgrades(frame, value))
        for change in [dict(scene="reward"), dict(tooltips=[{}]), dict(hand=self.value["hand"][1:])]:
            self.assertFalse(check_overlapping_upgrades(frame, dict(self.value, **change)))

    def test_shared_after_first_pass_without_new_messages_or_changes_to_raw(self):
        frame = self.draw_title("occluded")
        raw = json.dumps(self.value, ensure_ascii=False)
        for backend, game in [("cloud", "sts2"), ("local", "sts2"), ("cloud", "generic")]:
            with self.subTest(backend=backend, game=game):
                client = FakeClient(LlmResult(ok=True, text=raw, finish_reason="stop"))
                service = VisionService(client=client, local_client=client)
                with patch("guanyi.app.vision_service.match_status_icons", return_value=None):
                    result = service.recognize(frame, game=game, backend=backend, save=False)
                self.assertTrue(result["ok"], result["error"])
                self.assertEqual(len(client.messages), 1)
                self.assertEqual(result["raw_response"], raw)
                if game == "sts2":
                    self.assertEqual(result["observation"]["hand"][2], card("测试牌名+"))
                    self.assertIn("第3张 测试牌名+", result["summary"])
                    self.assertIn("hand_check_ms", result["gallery_timings"])
                    self.assertEqual(result["normalizations"][-1]["shape"], "occluded")
                    self.assertEqual(result["attached_crops"], ["hand"] if backend == "local" else [])
                else:
                    self.assertEqual(result["observation"]["hand"], self.value["hand"])
