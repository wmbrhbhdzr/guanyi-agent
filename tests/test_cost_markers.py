"""Synthetic card corners, fake model outputs and player edits only."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from guanyi.ai.llm_client import LlmResult
from guanyi.analysis.sts2 import Sts2AnalysisAdapter
from guanyi.app.observation_service import ObservationService
from guanyi.app.vision_service import VisionService
from guanyi.core.errors import ValidationError
from guanyi.observation.contracts import adapter_for
from guanyi.vision.cost_markers import check_cost_markers
from guanyi.vision.images import prepare_image
from guanyi.vision.schema import ObservationError, observation_warnings, parse_observation
from scripts.eval_hybrid import unmarked_cards
from test_observation_review import recognition
from test_vision import FakeClient, valid_observation


class CostMarkerTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "image.png"
        self.obs = valid_observation()
        self.obs["hand"] = [dict(name="牌甲", cost=0, upgraded=False), dict(name="任意牌", cost=None, upgraded=False),
                            dict(name="牌乙", cost="X", upgraded=False)]
        self.obs["enemies"][0]["intent"] = "攻击+蓝色向上箭头，增益"

    def frame(self, cover=None, offset=0):
        im = Image.new("RGB", (1920, 1080), "#383838")
        draw = ImageDraw.Draw(im)
        x = 863
        for dx in (-180, 180):
            cx = x + dx + offset
            draw.ellipse((cx-22, 878, cx+22, 922), fill="red")
            draw.rectangle((cx-3, 893, cx+3, 907), fill="white")
        if cover == "strip":
            draw.rectangle((x-80, 897, x+100, 921), fill="#bc95be")
        elif cover != "blank":
            draw.polygon([(x-3, 909), (x+12, 897), (x+100, 897), (x+100, 921), (x+12, 921)], fill="#bc95be")
            if cover:
                draw.ellipse((x-22, 878, x+22, 922), fill=cover)
        im.save(self.path)
        return prepare_image(self.path, keep_source=True)

    def test_shared_model_boundary_preserves_raw_with_no_extra_message(self):
        frame = self.frame()
        raw = json.dumps(self.obs, ensure_ascii=False)
        for backend, game in (("cloud", "sts2"), ("local", "sts2"), ("cloud", "generic")):
            client = FakeClient(LlmResult(ok=True, text=raw, finish_reason="stop"))
            with patch("guanyi.app.vision_service.match_status_icons", return_value=None):
                v = VisionService(client=client, local_client=client).recognize(frame, game=game, backend=backend, save=False)
            self.assertTrue(v["ok"], v["error"])
            self.assertEqual(len(client.messages), 1)
            self.assertEqual(v["raw_response"], raw)
            self.assertEqual(v["observation"]["enemies"], self.obs["enemies"])
            if game == "generic":
                self.assertNotIn("intent_details", v)
                self.assertEqual(v["observation"]["hand"], self.obs["hand"])
                continue
            self.assertEqual(v["intent_details"], [[dict(kind="attack", damage=10, hits=1), dict(kind="buff")]])
            self.assertIn("意图：攻击、增益", v["summary"])
            self.assertIn("无费用标记，升级不适用", v["summary"])
            self.assertFalse(observation_warnings(v["observation"], game=game))
            self.assertEqual(v["normalizations"][-1]["previous"], self.obs["hand"][1])
            hand = v["observation"]["hand"]
            self.assertEqual(hand[::2], self.obs["hand"][::2])
            self.assertEqual(hand[1], dict(name="任意牌", cost=None, upgraded=None, cost_marked=False))
            with self.assertRaises(ObservationError):  # the model cannot supply this derived flag
                parse_observation(json.dumps(v["observation"]))

    def test_absence_of_a_red_badge_is_not_evidence(self):
        before = copy.deepcopy(self.obs)
        for cover in ("blank", "strip", "#787878", "red", "black"):
            self.assertFalse(check_cost_markers(self.frame(cover), self.obs))
        self.assertFalse(check_cost_markers(self.frame(offset=50), self.obs))
        self.assertEqual(self.obs, before)
        self.assertTrue(observation_warnings(self.obs, game="sts2"))
        frame = self.frame()
        for change in (dict(tooltips=[{}]), dict(scene="reward"), dict(hand=before["hand"][:2])):
            self.assertFalse(check_cost_markers(frame, dict(self.obs, **change)))
        for edit in (dict(upgraded=True), dict(name="牌＋"), dict(cost=0), dict(cost="X")):
            obs = copy.deepcopy(self.obs)
            obs["hand"][1].update(edit)
            self.assertFalse(check_cost_markers(frame, obs))

    def test_explicit_no_marker_survives_review_and_can_be_cleared(self):
        service = ObservationService(self.path.parent)
        tid = service.create(recognition())["task_id"]
        path = ["hand", 0, "cost"]
        task = service.set_value(tid, 0, path, "无")
        self.assertFalse(any(p.startswith("hand.") for p in task["check"]["unknown_fields"]))
        with self.assertRaises(ValidationError):
            service.set_value(tid, 1, ["hand", 0, "upgraded"], False)
        service.save(tid, 1)
        service = ObservationService(self.path.parent)
        saved = service.load(tid)
        payload = saved["payload"]
        self.assertIs(payload["hand"][0]["cost_marked"], False)
        self.assertIsNone(payload["hand"][0]["upgraded"])
        self.assertEqual(saved["original"]["hand"][0]["cost"], 1)
        adapter = Sts2AnalysisAdapter()
        self.assertEqual(adapter.context(payload)[0]["allowed_target_indices"], [])
        errors, warnings = adapter._check_action(dict(action="play_card", card_index=0, target_index=0), payload)
        self.assertIn("无费用标记", errors[0])
        self.assertNotIn("升级状态未知", str(warnings))
        task = service.set_value(tid, saved["revision"], path, None)
        self.assertNotIn("cost_marked", task["payload"]["hand"][0])
        self.assertIn("hand.0.upgraded", task["check"]["unknown_fields"])
        self.assertEqual(task["edits"][-1]["before"], "无")
        task = service.set_value(tid, task["revision"], path, "无")
        task = service.set_value(tid, task["revision"], ["hand", 0, "name"], "新牌")
        self.assertNotIn("cost_marked", task["payload"]["hand"][0])

    def test_reject_mixed_or_forged_values_and_count_only_explicit_labels(self):
        card = self.obs["hand"][1]
        card.update(cost_marked=False, upgraded=None)
        with self.assertRaises(ValidationError):
            adapter_for("generic").validate(self.obs)
        for edit in (dict(upgraded=False), dict(cost=0), dict(cost="X"), dict(name="牌+"), dict(cost_marked=0)):
            obs = copy.deepcopy(self.obs)
            obs["hand"][1].update(edit)
            with self.assertRaises(ValidationError):
                adapter_for("sts2").validate(obs)
        before = copy.deepcopy(self.obs)
        before["hand"].append(dict(name="被挡", cost=None, upgraded=None))
        result = unmarked_cards({"hand": [card] * 4}, before)
        self.assertEqual(result, dict(total=1, matched=1, marked=2, false_positive=2, ungraded=1))
