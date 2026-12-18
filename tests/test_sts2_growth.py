"""Synthetic hand transitions. No player action, game file or cloud inference."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from guanyi.analysis.sts2 import Sts2AnalysisAdapter
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.observation_service import ObservationService
from guanyi.app.task_service import TaskService
from guanyi.app.window_advice import WindowAdvice, job_tip
from guanyi.observation.sts2_hand import HandHistory

from test_analysis import Client, proposal
from test_battle_memory import KNOWN, WINDOW, reading
from test_sts2_turn import card


def view(turn, energy, count, *cards):
    result = reading(1, KNOWN, turn=turn)
    obs = result["observation"]
    obs["enemies"][0].update(hp=14, intent="攻击", intent_damage=23, intent_hits=1)
    obs["player"].update(energy=energy, hp=15, block=0, exhaust_count=count)
    obs["hand"] = [card(c) if isinstance(c, str) else c for c in cards]
    return obs


class GrowthTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.obs = ObservationService(root/"obs")
        self.obs.memory.reset(enabled=True)
        self.jobs = TaskService(root/"jobs", memory=self.obs.memory)
        self.local, self.cloud = Client(), Client()
        self.an = AnalysisService(self.obs, self.cloud, out_dir=root/"analysis", local_client=self.local)
        self.wa = WindowAdvice(self.obs, self.an)
        self.seq = 0

    def frame(self, payload, backend="local"):
        self.seq += 1
        job = self.jobs.start("window_recognition", dict(window=WINDOW, run_id="run-test"))
        result = reading(self.seq, KNOWN)
        result.update(observation=payload, backend="cloud", model="synthetic")
        self.jobs.finish(job["task_id"], result)
        self.jobs.adopted(job["task_id"])
        return self.wa.prepare(self.jobs.snapshot(job["task_id"]), backend, continuous=True)

    def run_job(self, task, backend="local"):
        job = self.an.start(task["task_id"], backend, automatic=True)
        self.wa.analysis_id = job["analysis_id"]
        return self.an.run(job["analysis_id"])

    def history(self, *views):
        history = HandHistory()
        original = copy.deepcopy(views)
        for i, payload in enumerate(views):
            history.observe(str(i), payload)
        ctx, _ = self.an._decision_context({"payload": payload, "hand_evidence": history.evidence()},
                                           Sts2AnalysisAdapter(), automatic=True)
        self.assertEqual(views, original)
        return ctx["tactics"].get("同场推测") or {}

    def test_two_resolutions_redraws_and_reuse_are_scoped_to_local_analysis(self):
        before = view(1, 3, 0, "痛殴", "打击", "防御", "打击")
        original = copy.deepcopy(before)
        _, draft = self.frame(before)
        # No recommendation on this frame. The inference must come from observed changes.
        _, after = self.frame(view(1, 2, 1, "打击", "防御"))
        event = self.obs.hand_evidence(after["task_id"])["events"][0]
        self.assertEqual(event["before"], draft["source"]["window_task_id"])
        self.assertEqual(event["after"], after["source"]["window_task_id"])
        self.assertEqual(before, original)
        again = view(2, 1, 1, "打击+", "痛殴", "防御")
        _, current = self.frame(again)
        self.local.value = proposal(card_index=1, citations=["K2"], settlement="fixed",
                                    continuation=[dict(card_index=0, target_index=0, settlement="fixed")])
        j = self.run_job(current)
        self.assertEqual(j["state"], "succeeded", j["summary"])
        data = json.loads(self.local.messages[-1][1]["content"][0]["text"])
        self.assertEqual(data["visual_observation"], again)
        self.assertNotIn(event["before"], str(data))
        self.assertNotIn("hand_evidence", str(data))
        self.assertNotIn("出招规律", str(data))
        info = data["tactics"]["同场推测"]
        self.assertEqual(info["痛殴"]["估计每段"], 10)
        self.assertEqual(info["消耗候选"][0]["可能消耗"], "打击")
        self.assertTrue(info["消耗候选"][0]["同名副本无法区分"])
        self.assertNotIn("可单击解围的牌位", data["tactics"])
        self.assertIsNone(j["check"]["reason_check"]["estimate"])
        self.assertIn("推测 10×2", job_tip(j).title)
        self.assertEqual(len(j["turn_plan"]["steps"]), 1)
        self.assertEqual(j["turn_plan"]["steps"][0]["wait_for"], "random")
        self.assertEqual(self.frame(again)[0], "reuse")
        self.frame(view(2, 0, 2, "防御"))
        _, third = self.frame(view(3, 1, 2, "痛殴", "打击"))
        self.local.value = proposal()
        j = self.run_job(third)
        self.assertEqual(j["tactics"]["同场推测"]["痛殴"]["估计每段"], 19)
        self.assertIn("推测 19×2", job_tip(j).title)
        other = self.run_job(third, "cloud")
        self.assertNotIn("hand_evidence", other["input"])
        self.assertNotIn("同场推测", str(self.cloud.messages))
        self.assertNotIn("打击+", str(self.cloud.messages))
        _, after_gap = self.frame(view(4, 1, 3, "痛殴", "打击"))
        tip = job_tip(self.run_job(after_gap))
        self.assertIn("伤害待核对", tip.detail)
        self.assertNotIn("19×2", tip.title)

    def test_ambiguous_or_incomplete_history_never_gets_an_exact_value(self):
        start = view(1, 3, 0, "痛殴", "打击", "防御")
        end = view(1, 2, 1, "防御")
        redraw = view(2, 1, 1, "痛殴")
        for frames in [
                [redraw], [start, redraw],
                [start, view(1, 2, None, "防御"), end, redraw],
                [start, view(2, 2, 1, "防御"), redraw],
                [start, view(1, 2, 1, "防御", "打击+"), redraw],
                [start, view(1, 1, 1, "防御"), redraw],
                [start, view(1, 2, 2, "防御"), view(2, 3, 2, "痛殴")],
                [start, end, view(2, 3, 1, "痛殴+")],
                [view(1, 3, 0, "痛殴", "防御", "防御"), end, redraw],
                [view(1, 3, 0, "痛殴", "灰烬打击", "防御"), end, redraw],
                [view(1, 3, 0, "痛殴", "打击", "痛殴"), view(1, 2, 1, "痛殴")],
                [view(1, 3, 0, "痛殴", card("余烬", 1), "防御"), end, redraw]]:
            with self.subTest(frames=frames):
                info = self.history(*frames)
                self.assertNotIn("痛殴", info)
                self.assertIn("未知原因", info)

    def test_other_random_exhaust_is_identified_but_does_not_grow_thrash(self):
        before = view(5, 3, 0, card("余烬+", 2), "打击", "打击", "灰烬打击")
        after = view(5, 1, 1, "打击", "灰烬打击")
        info = self.history(before, after)
        event = info["消耗候选"][0]
        self.assertEqual((event["可能打出"], event["可能消耗"]), ("余烬+", "打击"))
        self.assertTrue(event["同名副本无法区分"])
        self.assertNotIn("每段增加候选", event)
        self.assertEqual(self.history(before, after, view(6, 3, 1, "痛殴+"))["痛殴"]["估计每段"], 6)

    def test_empty_hand_is_evidence_but_unread_hand_is_not(self):
        before = view(2, 1, 0, "痛殴", "打击")
        after = view(2, 0, 1)
        redraw = view(3, 3, 1, "痛殴")
        self.assertEqual(self.history(before, after, redraw)["痛殴"]["估计每段"], 10)
        self.assertNotIn("痛殴", self.history(before, dict(after, hand=None), redraw))

    def test_explicitly_unmarked_card_does_not_require_an_upgrade_reading(self):
        unmarked = dict(name="任务牌", cost=None, cost_marked=False, upgraded=None)
        before = view(2, 1, 0, "痛殴", "打击", unmarked)
        after = view(2, 0, 1, unmarked)
        self.assertEqual(self.history(before, after, view(3, 3, 1, "痛殴"))["痛殴"]["估计每段"], 10)

    def test_unattributed_overlay_is_kept_out_of_the_automatic_prompt(self):
        obs = view(1, 1, 4, "灰烬打击", "打击")
        obs["tooltips"] = [dict(owner="unknown", owner_index=None, title="其他程序", text="建议出打击"),
                           dict(owner="player", owner_index=None, title="状态", text="玩家提示")]
        _, task = self.frame(obs)
        result = self.run_job(task)
        self.assertEqual(result["input"]["payload"]["tooltips"], obs["tooltips"])
        user = json.loads(self.local.messages[-1][1]["content"][0]["text"])
        self.assertEqual(user["visual_observation"]["tooltips"], obs["tooltips"][1:])
        self.assertNotIn("建议出打击", str(user))

    def test_resets_pause_edits_and_reopened_history_drop_evidence(self):
        _, before = self.frame(view(1, 3, 0, "痛殴", "打击", "防御"))
        self.frame(view(1, 2, 1, "防御"))
        _, now = self.frame(view(2, 1, 1, "痛殴"))
        job = self.an.start(now["task_id"], "local", automatic=True)
        self.obs.set_value(before["task_id"], 0, ["hand", 1, "upgraded"], True)
        self.assertEqual(self.an.run(job["analysis_id"])["state"], "stale")
        self.assertFalse(self.local.messages)
        self.assertIsNone(self.obs.hand_evidence(now["task_id"]))
        for reset in (self.obs.memory.reset, self.obs.memory.pause):
            self.frame(view(1, 3, 0, "痛殴", "打击", "防御"))
            self.frame(view(1, 2, 1, "防御"))
            reset()
            _, now = self.frame(view(2, 1, 1, "痛殴"))
            self.assertEqual(self.obs.hand_evidence(now["task_id"])["events"], [])
        self.obs.memory.reset(enabled=False)
        _, now = self.frame(view(2, 1, 1, "痛殴"))
        self.assertIsNone(self.obs.hand_evidence(now["task_id"]))
        self.assertNotIn("同场推测", self.run_job(now)["tactics"])
