"""Automatic window advice must not turn recognition into a player confirmation."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from guanyi.app.analysis_service import AnalysisService
from guanyi.app.observation_service import ObservationService
from guanyi.app.task_service import TaskService
from guanyi.app.window_advice import WindowAdvice, job_tip
from guanyi.core.errors import ValidationError
from test_analysis import Client, Retriever
from test_battle_memory import WINDOW, KNOWN, reading
from test_sts2_turn import card
from test_vision import valid_observation


class WindowAdviceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.obs = ObservationService(self.root/"obs")
        self.obs.memory.reset(enabled=True)
        self.jobs = TaskService(self.root/"tasks", memory=self.obs.memory)
        self.local, self.cloud = Client(), Client()
        self.service = AnalysisService(self.obs, self.cloud, Retriever(), self.root/"analysis",
                                       local_client=self.local)
        self.advice = WindowAdvice(self.obs, self.service)
        self.seq = 0

    def capture(self, payload=None, **overrides):
        self.seq += 1
        task = self.jobs.start("window_recognition", dict(window=WINDOW, run_id="run-x"))
        result = reading(self.seq, KNOWN)
        result.update(observation=valid_observation() if payload is None else payload,
                      backend="cloud", model="fake-vision", capture_path="missing.png")
        result.update(overrides)
        self.jobs.finish(task["task_id"], result)
        self.jobs.adopted(task["task_id"])
        self.last = self.jobs.snapshot(task["task_id"])
        return self.last

    def run_advice(self, backend="local"):
        mode, task = self.advice.prepare(self.capture(), backend)
        self.assertEqual(mode, "ready")
        job = self.service.start(task["task_id"], backend=backend, automatic=True)
        self.advice.analysis_id = job["analysis_id"]
        return task, self.service.run(job["analysis_id"])

    def test_current_window_text_only_no_enemy_rule_injection_either_backend(self):
        for backend, client in [("local", self.local), ("cloud", self.cloud)]:
            task, job = self.run_advice(backend)
            self.assertEqual(job["state"], "succeeded", job["summary"])
            self.assertEqual(job["backend"], backend)
            self.assertEqual(job["image_status"], "unreviewed_text_only")
            self.assertTrue(job["automatic"])
            self.assertEqual((task["state"], task["revision"]), ("review", 0))
            self.assertEqual(task["source"]["window_task_id"], self.last["task_id"])
            self.assertEqual(task["source"]["model"], "fake-vision")
            self.assertEqual(job["input"]["payload"], task["original"])
            self.assertIn("未经玩家核对", client.messages[-1][0]["content"])
            self.assertEqual([p["type"] for p in client.messages[-1][1]["content"]], ["text"])
            self.assertNotIn("行动与出招规律", json.dumps(client.messages[-1], ensure_ascii=False))
            self.assertNotIn("battle_memory", json.dumps(client.messages[-1]))
            with self.assertRaises(ValidationError):
                self.obs.confirmed_input(task["task_id"])
            with self.assertRaises(ValidationError):
                self.service.start(task["task_id"])
        self.assertEqual((len(self.local.messages), len(self.cloud.messages)), (1, 1))

    def test_skips_transitions_missing_cards_dead_enemies_and_ambiguous_alignment(self):
        values = [dict(scene="reward"), dict(turn=None), dict(hand=None), dict(hand=[]),
                  dict(hand=[dict(name=None, cost=1, upgraded=False)]),
                  dict(hand=[dict(name="打击", cost=None, upgraded=False)]),
                  dict(enemies=[])]
        for changes in (dict(hp=None), dict(hp=0), dict(block=None), dict(intent=None),
                        dict(intent_damage=None), dict(intent_hits=None), dict(intent="攻击2×3")):
            obs = valid_observation()
            obs["enemies"][0].update(changes)
            values.append(dict(enemies=obs["enemies"]))
        for changes in values:
            obs = valid_observation()
            obs.update(changes)
            mode, tip = self.advice.prepare(self.capture(obs), "local")
            self.assertEqual(mode, "skip", changes)
            self.assertTrue(tip.detail)
        for opts in (dict(game_profile="generic"), dict(monster_gallery={"alignment":"ambiguous"})):
            self.assertEqual(self.advice.prepare(self.capture(**opts), "local")[0], "skip")
        self.assertFalse(self.obs.list_saved())
        self.assertEqual(self.local.messages, [])

    def test_count_mismatch_reports_both_counts_without_starting_a_decision(self):
        mode, tip = self.advice.prepare(self.capture(monster_gallery=dict(rows=[], alignment="ambiguous"),
                                       icon_gallery=dict(rows=[dict(owner="player")])), "local")
        self.assertEqual(mode, "skip")
        self.assertIn("1 名敌人", tip.detail)
        self.assertIn("0 条敌人血条", tip.detail)
        self.assertTrue(tip.retry_vision)
        self.assertFalse(self.local.messages)

    def test_unknown_name_is_not_an_implicit_acceptance_or_new_identity(self):
        first = self.capture()
        task = self.obs.create(first["output"], run_id="run-x")
        self.obs.save(task["task_id"], 0, True)
        obs = valid_observation()
        obs["enemies"][0]["name"] = None
        mode, task = self.advice.prepare(self.capture(obs), "local")
        self.assertEqual(mode, "ready")
        self.assertEqual(task["battle_memory"]["rows"][0]["candidate"], "敌人")
        self.assertIsNone(task["payload"]["enemies"][0]["name"])
        self.assertIsNone(self.obs.automatic_input(task["task_id"])["payload"]["enemies"][0]["name"])
        self.obs.adopt_candidate(task["task_id"], 0, 0)
        with self.assertRaises(ValidationError):
            self.service.start(task["task_id"], automatic=True)

    def test_uncosted_curse_is_not_a_missing_cost_or_a_free_card(self):
        payload = valid_observation()
        payload["hand"].append(dict(name="笨拙", cost=None, upgraded=False))
        mode, draft = self.advice.prepare(self.capture(payload), "local")
        self.assertEqual(mode, "ready")
        job = self.service.start(draft["task_id"], backend="local", automatic=True)
        self.advice.analysis_id = job["analysis_id"]
        answer = self.service.run(job["analysis_id"])
        self.assertEqual(answer["state"], "succeeded")
        self.assertIsNone(answer["input"]["payload"]["hand"][1]["cost"])
        rules = json.loads(self.local.messages[0][1]["content"][0]["text"])["public_target_rules"]
        self.assertEqual(rules[1]["allowed_target_indices"], [])
        payload["hand"][1].update(cost_marked=False, upgraded=None, playable=False)
        payload["enemies"][0].update(intent="攻击")
        result, saved = self.advice.prepare(self.capture(payload), "local", continuous=True)
        self.assertEqual((result, saved["analysis_id"]), ("reuse", job["analysis_id"]))

    def test_visible_shield_conflict_is_not_a_zero_block_decision(self):
        payload = valid_observation()
        payload["player"]["block"] = 0
        mode, tip = self.advice.prepare(self.capture(payload, icon_gallery={
            "rows": [dict(owner="player", index=0, blue_rim=True)]}), "local")
        self.assertEqual(mode, "skip")
        self.assertIn("格挡", tip.detail)

    def test_no_payable_cards_preserves_unknown_block_and_rechecks_frame_without_a_model(self):
        for backend, current in (("local", True), ("cloud", True), ("local", False)):
            payload = valid_observation()
            payload["player"].update(energy=0, block=None)
            payload["hand"] = [card("防御") for _ in range(3)]
            frame = self.capture(payload, icon_gallery={"rows": [dict(owner="player", index=0, blue_rim=False)]})
            mode, draft = self.advice.prepare(frame, backend, allow_empty=True)
            self.assertEqual(mode, "ready")
            job = self.service.start(draft["task_id"], backend=backend, automatic=True)
            result = self.service.run(job["analysis_id"], current_check=lambda: current)
            self.assertEqual(result["state"], "succeeded" if current else "stale")
            self.assertIsNone(result["input"]["payload"]["player"]["block"])
            if current:
                self.assertEqual(result["proposal"]["action"], "end_turn")
                self.assertEqual(result["check"]["scope"], "no_payable_cards")
                self.assertEqual(result["attempts"], 0)
            else:
                self.assertIsNone(result["proposal"])
        self.assertFalse(self.local.messages or self.cloud.messages)

    def test_unknown_block_still_holds_if_a_card_may_be_playable(self):
        for c in (card("愤怒", 0), card("打击", "X"), card("打击", None),
                  dict(card("打击", None), cost_marked=False, upgraded=None), dict(card("打击"), name=None)):
            with self.subTest(card=c):
                payload = valid_observation()
                payload["player"].update(energy=0, block=None)
                payload["hand"] = [card("防御"), c]
                mode, tip = self.advice.prepare(self.capture(payload), "local", allow_empty=True)
                self.assertEqual(mode, "skip")
        payload = valid_observation()
        payload["player"].update(energy=0, block=0)
        frame = self.capture(payload, icon_gallery={"rows": [dict(owner="player", index=0, blue_rim=True)]})
        mode, tip = self.advice.prepare(frame, "local", allow_empty=True)
        self.assertEqual(mode, "skip")
        self.assertIn("蓝框", tip.detail)

    def test_dynamic_changes_must_not_reuse_old_advice(self):
        for changes in (dict(block=3), dict(hp=19), dict(intent_damage=9, intent="攻击"),
                        dict(statuses=[dict(name="力量", amount=2)])):
            self.run_advice()
            payload = valid_observation()
            payload["enemies"][0].update(changes)
            self.assertEqual(self.advice.prepare(self.capture(payload), "local", continuous=True)[0], "ready")
        self.run_advice()
        payload = valid_observation()
        payload["hand"][0]["cost"] = 0
        self.assertEqual(self.advice.prepare(self.capture(payload), "local", continuous=True)[0], "ready")

    def test_ringing_waits_for_payment_then_holds_only_this_turn(self):
        self.service.retriever = None
        p = valid_observation()
        p["player"].update(statuses=[dict(name="昏眩", amount=None)], hp=14, block=0)
        p["enemies"][0].update(hp=23, intent="攻击", intent_damage=15, statuses=[])
        p["hand"] = [card("打击"), card("坚毅"), card("打击"), card("防御")]
        _, task = self.advice.prepare(self.capture(p), "local", continuous=True)
        job = self.service.start(task["task_id"], backend="local", automatic=True)
        self.advice.analysis_id = job["analysis_id"]
        answer = self.service.run(job["analysis_id"])
        self.assertEqual(answer["turn_plan"]["play_limit"], 1)
        self.assertEqual(self.advice.prepare(self.capture(p), "local", continuous=True)[0], "reuse")
        p["player"].update(block=7, energy=2, statuses=[])
        p["hand"] = p["hand"][2:]
        for _ in range(2):
            mode, tip = self.advice.prepare(self.capture(p), "local", continuous=True)
            self.assertEqual(mode, "skip")
            self.assertEqual(tip.title, "等待下一回合")
            self.assertIsNone(self.advice.analysis_id)
        p["turn"] += 1
        self.assertEqual(self.advice.prepare(self.capture(p), "local", continuous=True)[0], "ready")

    def test_fresh_automatic_drafts_never_seed_memory(self):
        first, _ = self.run_advice()
        obs = copy.deepcopy(first["payload"])
        obs["enemies"][0]["name"] = None
        new = self.capture(obs)
        self.assertIsNone(new["output"]["battle_memory"]["rows"][0]["candidate"])

    def test_same_decision_ignores_notes_but_not_energy_backend_or_explicit_refresh(self):
        first, job = self.run_advice()
        payload = copy.deepcopy(first["payload"])
        payload["uncertainties"] = ["画面边缘裁切"]
        mode, last = self.advice.prepare(self.capture(payload), "local", continuous=True)
        self.assertEqual((mode, last["analysis_id"]), ("reuse", job["analysis_id"]))
        self.assertEqual(len(self.local.messages), 1)
        payload["player"]["energy"] -= 1
        self.assertEqual(self.advice.prepare(self.capture(payload), "local", continuous=True)[0], "ready")
        self.run_advice()
        self.assertEqual(self.advice.prepare(self.capture(), "local", continuous=False)[0], "ready")
        self.run_advice()
        self.assertEqual(self.advice.prepare(self.capture(), "cloud", continuous=True)[0], "ready")

    def test_pending_random_action_is_not_reused_across_backend_battle_or_manual_capture(self):
        self.service.retriever = None
        for change in ("backend", "battle", "manual", "different_hp", "changed_cost", "publication"):
            with self.subTest(change=change):
                self.advice.reset()
                hand = valid_observation()
                hand["enemies"][0].update(hp=70, max_hp=70, statuses=[], intent="攻击")
                hand["hand"] = [card("打击"), card("余烬", 2)]
                _, draft = self.advice.prepare(self.capture(hand), "local", continuous=True)
                job = self.service.start(draft["task_id"], "local", automatic=True)
                self.advice.analysis_id = job["analysis_id"]
                initial = self.service.run(job["analysis_id"])
                self.assertEqual(initial["turn_plan"]["steps"][-1]["wait_for"], "random")
                hand["hand"].pop(0)
                hand["player"]["energy"] -= 1
                hand["enemies"][0]["hp"] -= 5 if change == "different_hp" else 6
                if change == "changed_cost":
                    hand["hand"][0]["cost"] = 1
                if change == "battle":
                    self.obs.memory.reset()
                backend = "cloud" if change == "backend" else "local"
                mode, draft = self.advice.prepare(self.capture(hand), backend, continuous=change != "manual")
                self.assertEqual(mode, "ready")
                if change in ("backend", "battle", "manual"):
                    self.assertIsNone(self.advice.pending_plan)
                else:
                    self.assertEqual(self.advice.pending_plan, initial["analysis_id"])
                job = self.service.start(draft["task_id"], backend, automatic=True)
                calls = len(self.local.messages) + len(self.cloud.messages)
                result = self.service.run(job["analysis_id"], pending_plan=self.advice.pending_plan,
                                          current_check=lambda: change != "publication")
                if change == "publication":
                    self.assertEqual(result["state"], "stale")
                    self.assertFalse(result.get("turn_plan"))
                    self.assertNotEqual(job_tip(result).kind, "suggestion")
                else:
                    self.assertEqual(result["state"], "succeeded")
                    self.assertNotIn("continued_from", result)
                    self.assertEqual(len(self.local.messages) + len(self.cloud.messages), calls+1)

    def test_non_window_cancelled_unadopted_and_restored_are_ineligible(self):
        for changes in (dict(kind="image_recognition"), dict(state="cancelled"), dict(adopted=False)):
            with self.assertRaises(ValidationError):
                self.advice.prepare(dict(self.capture(), **changes), "local")
        with self.assertRaises(ValidationError):
            self.advice.prepare(self.capture(capture=dict(WINDOW, pid=900)), "local")
        task, _ = self.run_advice()
        reopened = ObservationService(self.obs.out_dir)
        reopened.load(task["task_id"])
        with self.assertRaises(ValidationError):
            reopened.automatic_input(task["task_id"])

    def test_edits_invalidate_suggestions_and_confirmation_uses_new_revision(self):
        task, job = self.run_advice()
        key = task["task_id"]
        self.obs.set_value(key, 0, ["player", "hp"], 20)
        self.assertEqual(self.service.snapshot(job["analysis_id"])["state"], "stale")
        self.obs.save(key, 1, True)
        manual = self.service.start(key, backend="local")
        self.assertEqual(manual["observation_revision"], 2)
        self.assertEqual(manual["input"]["payload"]["player"]["hp"], 20)
        with self.assertRaises(ValidationError):
            self.service.start(key, backend="local", automatic=True)

    def test_punctuation_only_abstention_retries_once_locally(self):
        for backend, reason, count in (("local", ",", 2), ("local", "手牌被遮挡", 1), ("cloud", ",", 1)):
            client = self.local if backend == "local" else self.cloud
            client.messages.clear()
            client.value.update(action="abstain", card_index=None, target_index=None,
                                reason=reason, evidence=[], citations=[])
            _, job = self.run_advice(backend)
            self.assertEqual(job["state"], "abstained")
            self.assertEqual(len(client.messages), count)
            self.assertEqual("empty_abstention" in job["decision_trace"], count == 2)
            self.assertIn("模型", job_tip(job).title)

    def test_blocked_action_not_displayed(self):
        self.local.value["card_index"] = 20
        _, job = self.run_advice()
        self.assertEqual(job["state"], "blocked")
        tip = job_tip(job)
        self.assertEqual(tip.kind, "error")
        self.assertIn("动作", tip.title)
        self.assertIn("手牌索引越界", tip.detail)
        self.assertIn("看本回合", tip.detail)
        self.assertNotIn("未采用 ·", tip.detail)
        self.assertNotIn(job["candidate"]["reason"], tip.detail)

    def test_blocked_reason_shows_only_the_check_and_reuses_the_failure(self):
        self.local.value["reason"] = "打击造成99点伤害。"
        _, job = self.run_advice()
        self.assertEqual(job["state"], "blocked")
        mode, last = self.advice.prepare(self.capture(), "local", continuous=True)
        self.assertEqual((mode, last["analysis_id"]), ("reuse", job["analysis_id"]))
        tip = job_tip(last, continuous=True)
        self.assertIn("理由", tip.title)
        self.assertEqual(tip.kind, "error")
        self.assertIn("未采用 · 第1张「打击」 → 敌人1「敌人」", tip.detail)
        self.assertNotIn("第1张", job_tip(dict(last, candidate_check={"ok": True})).detail)
        self.assertIn(job["check"]["errors"][0], tip.detail)
        self.assertIn("重新识图", tip.detail)
        self.assertNotIn("99", tip.detail)
        self.assertEqual(len(self.local.messages), 1)

    def test_estimated_finisher_keeps_original_slot_and_uses_checked_text(self):
        self.service.retriever = None
        payload = valid_observation()
        payload["player"]["block"] = 0
        payload["hand"] = [card("防御"), card("打击"), card("防御"), card("黏液"), card("打击")]
        enemy = dict(name="树叶史莱姆（中）", hp=32, max_hp=32, statuses=[], block=0,
                     intent="添加状态牌×2", intent_damage=None, intent_hits=None)
        payload["enemies"] = [enemy, dict(enemy, hp=2, max_hp=14, name="树叶史莱姆（小）", intent="添加状态牌×1")]
        for backend, client, reason in (
            ("local", self.local, "优先针对血量极低的小史莱姆施压，利用其2点血量特性实现快速击杀。"),
            ("cloud", self.cloud, "优先针对树叶史莱姆（小）的极低血量施压，直接造成斩杀。"),
        ):
            client.value.update(card_index=4, target_index=1, reason=reason, citations=["K2"],
                                evidence=["payload.player.energy", "payload.hand[4].name", "payload.hand[4].cost"])
            mode, task = self.advice.prepare(self.capture(payload), backend)
            self.assertEqual(mode, "ready")
            job = self.service.run(self.service.start(task["task_id"], backend=backend, automatic=True)["analysis_id"])
            self.assertEqual(job["state"], "succeeded", job["summary"])
            self.assertEqual(job["candidate"]["reason"], reason)
            self.assertIn("估算", job["proposal"]["reason"])
            self.assertNotIn(reason, job["summary"])
            self.assertEqual(job_tip(job).kind, "suggestion")
            self.assertEqual((job["proposal"]["card_index"], job["proposal"]["target_index"]), (4, 1))
            self.assertEqual(job["turn_plan"]["steps"][-1]["wait_for"], "draw")
            self.assertEqual(len(client.messages), 1)

    def test_superseded_running_job_is_stale_without_reclassifying_its_draft(self):
        self.local.callback = self.advice.reset
        task, job = self.run_advice()
        self.assertEqual(job["state"], "stale")
        self.assertIsNone(job["proposal"])
        self.assertEqual(self.obs.snapshot(task["task_id"])["state"], "review")
