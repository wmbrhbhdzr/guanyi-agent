"""Synthetic pixels and model replies; never consult a player record or llama-server."""

import base64
import copy
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from guanyi.ai.llm_client import LlmResult
from guanyi.app.vision_service import VisionService
from guanyi.vision.enemy_rows import verify_enemy_rows
from guanyi.vision.images import prepare_image
from guanyi.vision.sts2_monsters import read_enemy_intents
from test_vision import FakeClient, valid_observation


class EnemyRowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "board.png"
        self.image = Image.new("RGB", (1920, 1080), "#302818")
        draw = ImageDraw.Draw(self.image)
        self.rows = []
        self.bars = []
        for i, hp in enumerate([21, 16, 19]):
            x, y = 500 + 120*i, 330 + (i%2)*20
            draw.rectangle((2*x, 2*y-3, 2*x+165, 2*y+3), fill="#f1373e")
            draw.text((2*x+55, 2*y-12), f"{hp}/30", fill="white", font_size=19)
            self.rows.append(dict(index=i, anchor=[x, y], span=[x, x+83], blue_rim=False,
                                  candidate={"name": "同形敌人", "center": [x+40, y-50]},
                                  intent_source_box=[x*2, 342, x*2+180, 480]))
            self.bars.append(dict(hp=hp, max_hp=30, block=0))
        self.image.save(self.path)
        self.frame = prepare_image(self.path, max_edge=960, keep_source=True)
        self.obs = valid_observation()
        self.obs["enemies"][0].update(**self.bars[1], name="同形敌人")
        self.client = FakeClient(LlmResult(ok=True, finish_reason="stop", text=json.dumps({"bars": self.bars})))

    def verify(self, cancel=None, timeout=5):
        return verify_enemy_rows(self.frame, self.obs, {"rows": self.rows}, self.client,
                                 time.monotonic()+timeout, cancel, self.root)

    def test_only_continuous_native_strip_and_count_free_contract(self):
        before = self.obs["enemies"][0]
        report = self.verify()
        self.assertEqual(report["inserted_indices"], [0, 2])
        self.assertEqual([e["hp"] for e in self.obs["enemies"]], [21, 16, 19])
        self.assertIs(self.obs["enemies"][1], before)
        for i in [0, 2]:
            self.assertTrue(self.rows[i]["recovered"])
            for field in ["name", "intent", "intent_damage", "intent_hits", "statuses"]:
                self.assertIsNone(self.obs["enemies"][i][field])
        self.assertEqual(len(self.client.messages), 1)
        message, = self.client.messages[0]
        pixels, prompt = message["content"]
        self.assertNotIn("同形敌人", prompt["text"])
        self.assertNotIn("16", prompt["text"])
        data = base64.b64decode(pixels["image_url"]["url"].split(",")[1])
        self.assertEqual(Path(report["image_path"]).read_bytes(), data)
        with Image.open(io.BytesIO(data)) as crop:
            self.assertEqual(crop.tobytes(), self.image.crop(report["source_box"]).tobytes())
        schema = self.client.options[0]["response_format"]["json_schema"]["schema"]
        self.assertNotIn("minItems", schema["properties"]["bars"])
        self.assertGreater(schema["properties"]["bars"]["maxItems"], len(self.rows))

    def test_uncertain_alignment_never_triggers_a_call(self):
        for override in ({"candidate": None}, {"candidate": {"name": "不同", "center": [660, 300]}},
                         {"blue_rim": True}, {"span": [510, 710]}, {"intent_source_box": None}):
            with patch.dict(self.rows[1], override):
                self.assertIsNone(self.verify())
        with patch.dict(self.obs, tooltips=[{"owner": "enemy"}]):
            self.assertIsNone(self.verify())
        for hp in (None, 0):
            with patch.dict(self.obs["enemies"][0], hp=hp):
                self.assertIsNone(self.verify())
        self.obs["enemies"] *= 3
        self.assertIsNone(self.verify())
        self.assertEqual(self.client.messages, [])

    def test_invalid_incomplete_or_ambiguous_answers_preserve_first_pass(self):
        before = copy.deepcopy(self.obs)
        a, b, c = self.bars
        for bars in ([], [b, c], [a, a, b], [a, dict(b, hp=15), c], [a, dict(b, hp=None), c],
                     [a, b, dict(c, block=4)], [a, b, dict(c, hp=31)], [a, b, dict(c, hp=True)],
                     [a, b, dict(c, name="编造")], [a, b, None]):
            self.client.result.text = json.dumps({"bars": bars})
            self.assertNotIn("inserted_indices", self.verify())
            self.assertEqual(self.obs, before)
        self.client.result.text = '{"bars":[],"bars":[]}'
        self.assertEqual(self.verify()["error"], "invalid_bar_check")
        self.assertFalse(any("recovered" in row for row in self.rows))

    def test_known_rows_must_be_an_ordered_subsequence(self):
        self.obs["enemies"].append({**self.obs["enemies"][0], **self.bars[0]})
        self.assertNotIn("inserted_indices", self.verify())
        self.obs["enemies"].reverse()
        self.assertEqual(self.verify()["inserted_indices"], [2])

    def test_model_failure_deadline_and_cancellation_never_insert(self):
        cancel = threading.Event()
        cancel.set()
        self.assertEqual(self.verify(cancel)["error"], "cancelled")
        self.assertEqual(self.verify(timeout=-1)["error"], "timeout")
        self.assertEqual(self.client.messages, [])
        cancel.clear()
        self.client.result.finish_reason = "length"
        self.assertEqual(self.verify()["error"], "incomplete")
        self.client.result.finish_reason = "stop"

        def stop(*args, **kwargs):
            cancel.set()
            return self.client.result

        self.client.chat = stop
        self.assertEqual(self.verify(cancel)["error"], "cancelled")
        self.assertEqual(len(self.obs["enemies"]), 1)

    def test_recovered_red_icon_with_digits_needs_readable_attack(self):
        self.verify()
        answer = {f"E{i}": {"icons": ["debuff"], "raw_text": "8"} for i in range(1, 4)}
        self.client.result.text = json.dumps(answer)
        with patch("guanyi.vision.sts2_monsters._analyze_intent_crop", return_value=(True, 40, False, False)):
            report = read_enemy_intents(self.frame, self.obs, {"rows": self.rows}, self.client,
                                        time.monotonic()+5, None, check_escape=True)
        self.assertEqual(report["items"]["E1"]["pixel_guard"], "unresolved_recovered_icon_with_digits")
        self.assertIsNone(self.obs["enemies"][0]["intent"])
        self.assertNotIn("pixel_guard", report["items"]["E2"])

    def test_service_keeps_raw_first_and_counts_review_once(self):
        raw = json.dumps(self.obs)
        first = LlmResult(ok=True, text=raw, finish_reason="stop", usage={"total_tokens": 90})
        self.client.result.usage = {"total_tokens": 17}
        gallery = {"rows": [dict(row, owner="enemy", matches=[]) for row in self.rows], "gallery_size": 11}
        with patch("guanyi.app.vision_service.match_status_icons", return_value=gallery), \
                patch("guanyi.app.vision_service.match_monsters", return_value={"rows": self.rows, "templates": 4}), \
                patch("guanyi.app.vision_service.read_enemy_intents", return_value={"checked": 0}), \
                patch.object(self.client, "chat", side_effect=[first, self.client.result]) as chat:
            result = VisionService(client=object(), local_client=self.client).recognize(
                self.path, backend="local", game="sts2", save=False)
        self.assertEqual(chat.call_count, 2)
        self.assertTrue(result["ok"], result["error"])
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["raw_response"], raw)
        self.assertEqual(result["first_pass_usage"]["total_tokens"], 90)
        self.assertEqual(result["usage"]["total_tokens"], 107)
        self.assertEqual(result["enemy_row_pass"]["inserted_indices"], [0, 2])
        self.assertIn("补入敌人 1、3", result["summary"])
