"""Small synthetic regressions with the bundled rules, no live service or game."""

from copy import deepcopy
import json
import tempfile
import unittest
from unittest.mock import patch

from guanyi.analysis import sts2_experience
from guanyi.analysis.sts2 import Sts2AnalysisAdapter
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.play_plan import automatic_actions, manual_choice
from guanyi.app.window_advice import WindowAdvice
from guanyi.ui.analysis_panel import decision_details
from test_analysis import Client
from test_model_segment import move, sequence
from test_sts2_turn import card
from test_vision import valid_observation


class ExperienceTests(unittest.TestCase):
    def setUp(self):
        self.payload = valid_observation()
        self.enemy = self.payload["enemies"][0]
        self.enemy.update(hp=64, max_hp=64, statuses=[], intent="添加状态牌×3",
                          intent_damage=None, intent_hits=None)
        self.payload["player"].update(block=0, exhaust_count=0)
        self.payload["hand"] = [card("打击"), card("痛击", 2)]
        self.client = Client()
        self.adapter = Sts2AnalysisAdapter()
        self.service = AnalysisService(self, self.client, local_client=self.client,
                                       out_dir=self.enterContext(tempfile.TemporaryDirectory()))

    def automatic_input(self, oid):
        return dict(payload=deepcopy(self.payload), revision=0, run_id="test", game="sts2",
                    source={"kind": "window"})

    def snapshot(self, oid):
        return dict(revision=0, state="review")

    def hand_evidence(self, oid):
        return None

    def end_automatic(self):
        pass

    def lookup(self):
        context, _ = self.service._decision_context(self.automatic_input("obs"), self.adapter, automatic=True)
        before = deepcopy(context)
        message, trace = sts2_experience.for_request(context)
        self.assertEqual(before, context)
        self.assertEqual(message, {**before, **trace["message"]})
        self.assertLessEqual(set(trace["message"]), {"本局联动", "经验参考"})
        if "经验参考" in trace["message"]:
            self.assertEqual(trace["message"]["经验参考"], sts2_experience.PRINCIPLES[trace["family"]])
        if not trace["rule"]:
            self.assertIs(message, context)
        return trace

    def run_job(self, value, backend="local"):
        self.client.value = value
        task = self.service.start("obs", backend, automatic=True)
        result = self.service.run(task["analysis_id"])
        self.assertEqual(result["state"], "succeeded", result)
        return result, json.loads(self.client.messages[-1][1]["content"][0]["text"])

    def test_compare_both_orders_without_rewriting_any_model_step(self):
        self.enemy["statuses"] = [dict(name="寄生物", amount=None)]
        for first, second, loss in [(1, 0, 17), (0, 1, 14)]:
            job, message = self.run_job(sequence(move(first, 0), move(second, 0), reason="合计造成17点伤害。"))
            exp = job["decision_trace"]["experience"]
            self.assertEqual(exp["rule"], "易伤与有效伤害")
            self.assertEqual(exp["basis"]["with_bonus"]["hp_after"], [47])
            self.assertEqual(exp["basis"]["without_bonus"]["hp_after"], [50])
            self.assertEqual(exp["basis"]["extra_hp_loss"], 3)
            self.assertIn("打击[0]从6伤变9伤", message["本局联动"])
            self.assertIn(message["本局联动"], decision_details(job))
            self.assertEqual(message["经验参考"], exp["message"]["经验参考"])
            self.assertNotIn("basis", message)
            self.assertNotIn("经验参考", job["tactics"])
            self.assertEqual([s.get("card_index") for s in automatic_actions(job)], [first, second, None])
            self.assertEqual(job["check"]["segment"]["hp_loss"], [loss])
            self.assertEqual(bool(job["check"]["reason_check"]["errors"]), loss != 17)
            self.assertIn(f"扣血{loss}", job["summary"])

    def test_indices_propagate_and_shield_is_not_hp_loss(self):
        self.payload["hand"] = [card("痛击", 2), card("防御"), card("打击+")]
        self.enemy.update(block=5)
        exp = self.lookup()
        self.assertIn("打击+[2]从9伤变13伤", exp["message"]["本局联动"])
        self.assertEqual(exp["basis"]["with_bonus"]["hp_loss"], [16])
        self.payload["hand"] = [card("打击"), card("战栗")]
        self.assertEqual(self.lookup()["basis"]["with_bonus"]["hp_loss"], [4])

    def test_last_energy_compares_block_without_overriding_the_attack(self):
        self.enemy.update(hp=55, intent="攻击", intent_damage=4, intent_hits=1)
        self.payload["hand"] = [card("打击"), card("彼岸咆哮", 3), card("打击"), card("防御"), card("痛击", 2)]
        for backend in ("local", "cloud"):
            for last, target, loss in [(0, 0, 4), (3, None, 0)]:
                job, msg = self.run_job(sequence(move(4, 0), move(last, target)), backend)
                exp = job["decision_trace"]["experience"]
                self.assertEqual(exp["rule"], "易伤与防守取舍")
                self.assertEqual(exp["basis"]["with_bonus"]["hp_after"], [38])
                self.assertEqual(exp["basis"]["defended"]["hp_after"], [47])
                self.assertEqual(exp["basis"]["saved_hp"], 4)
                self.assertIn("防御[3]", msg["本局联动"])
                self.assertNotIn("basis", msg)
                self.assertEqual(job["check"]["segment"]["uncovered"], loss)
                self.assertEqual([s.get("card_index") for s in automatic_actions(job)], [4, last, None])
                self.assertNotIn("correction", job["decision_trace"])

    def test_partial_block_and_lethal_followup_change_the_tradeoff(self):
        self.enemy.update(hp=20, intent="攻击", intent_damage=11, intent_hits=1,
                          statuses=[dict(name="力量", amount=7)])
        self.payload["hand"] = [card("打击"), card("防御"), card("打击"), card("挑衅")]
        for _ in range(2):
            exp = self.lookup()
            self.assertEqual(exp["rule"], "易伤与防守取舍")
            b = exp["basis"]
            self.assertEqual((b["saved_hp"], b["damage_given_up"]), (5, 9))
            self.assertEqual((b["combined"]["block_gain"], b["combined"]["hp_after"]), (6, [2]))
            self.assertEqual((b["defended"]["block_gain"], b["defended"]["hp_after"]), (11, [11]))
            self.assertEqual([self.payload["hand"][i]["name"] for i in b["defended"]["cards"]],
                             ["挑衅", "打击", "防御"])
            self.payload["hand"].reverse()
        self.enemy["hp"] = 18
        clear = self.lookup()
        self.assertEqual(clear["basis"]["combined"]["hp_after"], [0])
        self.assertIn("wait", clear["message"]["本局联动"])
        self.assertNotIn("经验参考", clear["message"])

    def test_single_upgrade_is_a_conditional_comparison_not_a_continuation(self):
        self.enemy.update(hp=29, intent="攻击", intent_damage=11, intent_hits=1,
                          statuses=[dict(name="力量", amount=7)])
        self.payload["hand"] = [card("打击"), card("武装"), card("防御"), card("打击"), card("挑衅")]
        for backend in ("cloud", "local"):
            job, msg = self.run_job(sequence(move(4, 0), move(1, upgrade=0), finish="wait"), backend)
            exp = job["decision_trace"]["experience"]
            self.assertEqual(exp["rule"], "单张升级与格挡")
            b = exp["basis"]
            self.assertEqual((b["energy_at_choice"], b["upgrade_target"]), (1, 0))
            for key, loss in (("defended", 9), ("conditional_after_choice", 13)):
                self.assertEqual(b[key]["block_gain"], 11)
                self.assertEqual(b[key]["hp_loss"], [loss])
            self.assertIn("升级后再打", msg["本局联动"])
            self.assertNotIn("conditional_after_choice", str(msg))
            self.assertEqual(job["turn_plan"]["finish"], "wait")
            self.assertNotIn("segment", job["check"])
            self.assertEqual([s["card_index"] for s in automatic_actions(job)], [4])
            self.assertIn("原第 1 张", manual_choice(job)[1])
        # The model may choose a different copy or use an ordinary guard.
        other, _ = self.run_job(sequence(move(4, 0), move(1, upgrade=3), finish="wait"))
        self.assertIn("原第 4 张", manual_choice(other)[1])
        guard, _ = self.run_job(sequence(move(4, 0), move(0, 0), move(2)))
        self.assertEqual(guard["check"]["segment"]["cards"], [4, 0, 2])
        self.enemy["hp"] = 18
        self.assertEqual(self.lookup()["basis"]["combined"]["hp_after"], [0])
        self.enemy["hp"] = 20
        self.payload["hand"].reverse()
        b = self.lookup()["basis"]
        self.assertEqual(b["upgrade_slot"], 3)
        self.assertEqual(b["conditional_after_choice"]["hp_after"], [7])
        self.payload["hand"].pop(1)
        self.assertEqual(self.lookup()["basis"]["conditional_after_choice"]["hp_loss"], [13])

    def test_upgrade_requires_a_payable_attack_and_verified_gain(self):
        self.enemy.update(hp=30, intent="攻击", intent_damage=5, intent_hits=1)
        self.payload["player"]["energy"] = 2
        self.payload["hand"] = [card("武装"), card("打击"), card("防御")]
        self.assertEqual(self.lookup()["basis"]["conditional_after_choice"]["hp_loss"], [9])
        for hit in (card("打击+"), card("打击", 2), dict(card("打击"), upgraded=None), card("余烬")):
            self.payload["hand"][1] = hit
            self.assertNotEqual(self.lookup()["rule"], "单张升级与格挡")
        self.payload["hand"][1] = card("打击")
        self.payload["player"]["statuses"] = [dict(name="势不可当", amount=6)]
        self.assertNotEqual(self.lookup()["rule"], "单张升级与格挡")

    def test_idle_block_and_no_retain_do_not_filter_actions(self):
        self.enemy.update(hp=47, intent="增益", statuses=[dict(name="易伤", amount=1)])
        self.payload["hand"] = [card("打击"), card("火焰屏障", 2), card("防御"), card("愤怒", 0), card("防御")]
        for backend in ("cloud", "local"):
            job, msg = self.run_job(sequence(move(3, 0), move(0, 0)), backend)
            self.assertEqual(job["decision_trace"]["experience"]["basis"]["slots"], [1, 2, 4])
            self.assertIn("不触发反伤", msg["本局联动"])
            self.assertEqual(job["check"]["segment"]["hp_loss"], [18])
            self.assertEqual(job["check"]["segment"]["energy_left"], 2)
            self.assertEqual([s.get("card_index") for s in automatic_actions(job)], [3, 0, None])
        original = sequence(move(3, 0), move(0, 0), move(2), move(4), reason="再打两张防御，保留火焰屏障。")
        job, _ = self.run_job(original)
        self.assertIn("跨回合保留", job["check"]["trigger_note"])
        self.assertNotIn("保留火焰屏障", job["summary"])
        self.assertEqual(job["model_sequence"], original)
        self.assertEqual([s.get("card_index") for s in automatic_actions(job)], [3, 0, 2, 4, None])
        for reason, finish in (("不保留火焰屏障。", "end_turn"), ("保留火焰屏障。", "wait")):
            job, _ = self.run_job(sequence(move(3, 0), move(0, 0), reason=reason, finish=finish))
            self.assertNotIn("trigger_note", job["check"])
        self.payload["hand"][1]["keywords"] = ["保留"]
        self.assertNotIn("trigger_note", self.run_job(original)[0]["check"])

    def test_no_idle_block_hint_with_triggers_or_incomplete_information(self):
        self.payload["hand"] = [card("防御"), card("打击")]
        for extra in (card("势不可当", 2), card("全身撞击"), card("感染", None), card("耸肩无视")):
            with self.subTest(extra), patch.dict(self.payload, hand=self.payload["hand"]+[extra]):
                self.assertNotEqual(self.lookup()["rule"], "无来袭时的格挡")
        for intent in (None, "攻击"):
            self.enemy.update(intent=intent, intent_damage=None)
            self.assertNotEqual(self.lookup()["rule"], "无来袭时的格挡")

    def test_no_defensive_bias_without_verified_savings(self):
        self.enemy.update(intent="攻击", intent_damage=5, intent_hits=1)
        self.payload["hand"].append(card("防御"))
        self.payload["player"]["block"] = 2
        self.assertEqual(self.lookup()["basis"]["saved_hp"], 3)
        self.payload["player"]["block"] = 5
        self.assertEqual(self.lookup()["rule"], "易伤与有效伤害")
        self.payload["player"]["block"] = 0
        for guard in (card("武装"), card("耸肩无视"), card("防御", 2), dict(card("防御"), upgraded=None)):
            self.payload["hand"][-1] = guard
            self.assertEqual(self.lookup()["rule"], "易伤与有效伤害")
        self.payload["hand"][-1] = card("防御")
        self.enemy.update(intent="增益", intent_damage=None, intent_hits=None)
        self.assertEqual(self.lookup()["rule"], "易伤与有效伤害")

    def test_no_hint_if_only_theoretical_or_unaffordable(self):
        for patch_enemy in ({"statuses": [dict(name="易伤", amount=1)]},
                            {"statuses": [dict(name="人工制品", amount=1)]},
                            {"statuses": None}, {"hp": 8}, {"block": 30},
                            {"hp": 16, "statuses": [dict(name="寄生物", amount=None)]}):
            with self.subTest(patch_enemy), patch.dict(self.enemy, patch_enemy):
                self.assertIsNone(self.lookup()["rule"])
        self.payload["player"]["energy"] = 2
        self.assertIsNone(self.lookup()["rule"])
        self.payload["player"]["energy"] = 3
        self.payload["hand"][1]["upgraded"] = None
        self.assertIsNone(self.lookup()["rule"])

    def test_single_kill_and_urgent_pressure_have_priority(self):
        self.payload["enemies"].append(dict(self.enemy, hp=32))
        self.enemy.update(hp=8)
        self.assertEqual(self.lookup()["rule"], "目标和过量伤害")
        self.enemy.update(intent="攻击", intent_damage=24, intent_hits=1)
        self.payload["player"].update(hp=22, statuses=[dict(name="敏捷", amount=None)])
        self.payload["hand"].extend([card("武装+"), card("踩踏+", 3)])
        exp = self.lookup()
        self.assertEqual(exp["rule"], "存活和防守")
        self.assertIn("至少还需减免3点", exp["message"]["本局联动"])
        self.assertIn("无法确认最终格挡", exp["message"]["本局联动"])
        self.assertNotIn("example", exp["basis"])
        job, _ = self.run_job(sequence(move(2), finish="wait", reason="当前能量不足以支付防御（1费）。"))
        self.assertNotIn("能量不足", job["summary"])

    def test_conditional_block_and_discount_use_current_resources(self):
        self.enemy.update(intent="攻击", intent_damage=15, intent_hits=1)
        self.payload["player"]["exhaust_count"] = 3
        self.payload["hand"] = [card("防御"), card("邪眼"), card("战栗")]
        exp = self.lookup()
        self.assertEqual(exp["basis"]["second"]["block_gain"], 8)
        self.assertEqual(exp["basis"]["after_exhaust"]["block_gain"], 16)
        self.payload["hand"] = [card("打击"), card("愤怒", 0), card("踩踏", 2)]
        exp = self.lookup()
        self.assertEqual(exp["basis"]["prices"], [2, 1, 0])
        self.assertEqual(exp["basis"]["example"]["energy_left"], 2)

    def test_sharing_a_principle_preserves_specific_evidence_and_model_choices(self):
        self.enemy.update(intent="攻击", intent_damage=4, intent_hits=1)
        self.payload["hand"] = [card("打击"), card("痛击", 2), card("防御")]
        first = self.lookup()
        self.payload["hand"] = [card("打击"), card("防御"), card("防御")]
        second = self.lookup()
        self.assertEqual(second["basis"]["example"]["cards"], [1])
        self.assertIn("已挡满", second["message"]["本局联动"])
        self.payload["hand"].append(card("感染", None))
        job, msg = self.run_job(sequence(move(0, 0), move(1), move(2)))
        third = job["decision_trace"]["experience"]
        self.assertEqual([x["rule"] for x in (first, second, third)], ["易伤与防守取舍", "存活和防守", "回合末留手伤害"])
        self.assertEqual({x["message"]["经验参考"] for x in (first, second, third)},
                         {sts2_experience.PRINCIPLES["存活和防守"]})
        self.assertEqual(third["basis"]["guard"]["cards"], [1, 2])
        self.assertEqual(job["check"]["segment"]["cards"], [0, 1, 2])
        self.assertIn("存活和防守 · 回合末留手伤害", decision_details(job))
        self.assertNotIn("family", msg)

    def test_spare_energy_is_only_counted_after_needed_block(self):
        self.enemy.update(intent="攻击", intent_damage=4, intent_hits=1)
        self.payload["hand"] = [card("防御"), card("防御"), card("无惧疼痛")]
        self.payload["player"]["energy"] = 2
        hit = self.lookup()
        self.assertEqual(hit["basis"]["with_power"]["cards"], [0, 2])
        self.assertEqual(hit["message"]["本局联动"].count("防御[0]"), 1)
        self.enemy["intent_damage"] = 9
        self.assertNotIn("with_power", self.lookup()["basis"])
        self.payload["player"]["energy"] = 3
        self.assertEqual(self.lookup()["basis"]["with_power"]["cards"], [0, 1, 2])

    def test_held_damage_does_not_hide_certain_exhaust_or_discount(self):
        self.enemy.update(intent="攻击", intent_damage=6, intent_hits=1, hp=17)
        self.payload["hand"] = [card("无惧疼痛"), card("战栗"), card("防御"), card("感染", None)]
        hit = self.lookup()
        self.assertEqual(hit["basis"]["activated"]["uncovered"], 1)
        self.assertEqual(hit["basis"]["late"]["uncovered"], 4)
        self.assertIn("感染", hit["message"]["本局联动"])
        self.payload["enemies"].append(dict(self.enemy, hp=35))
        self.payload["hand"] = [card("打击"), card("踩踏", 3), card("感染", None), card("防御")]
        hit = self.lookup()
        self.assertEqual(hit["rule"], "攻击降费")
        self.assertEqual(hit["basis"]["direct"]["uncovered"], 15)
        self.assertEqual(hit["basis"]["example"]["uncovered"], 9)
        self.assertEqual(hit["basis"]["prices"], [3, 2])
        self.enemy["hp"] = 35
        self.assertEqual(self.lookup()["rule"], "回合末留手伤害")

    def test_random_payoffs_are_conditional_and_within_this_turn(self):
        self.enemy.update(intent="攻击", intent_damage=12, intent_hits=1)
        self.payload["hand"] = [card("余烬", 2), card("防御"), card("邪眼")]
        hit = self.lookup()
        self.assertIn("不能保证", hit["message"]["本局联动"])
        self.assertNotIn("after_exhaust", hit["basis"])
        self.payload["hand"].pop(1)
        only = self.lookup()["message"]
        self.assertIn("只剩邪眼", only["本局联动"])
        self.assertNotIn("经验参考", only)
        self.payload["hand"] = [card("惊逃", 2), card("打击"), card("防御")]
        self.assertIn("本回合末", self.lookup()["message"]["经验参考"])

    def test_both_backends_get_the_same_hint_but_not_raw_evidence(self):
        answer = sequence(move(1, 0), move(0, 0))
        local, original = self.run_job(answer)
        cloud, message = self.run_job(answer, "cloud")
        self.assertEqual(message, original)
        self.assertIn("本局联动", message)
        self.assertEqual(local["decision_trace"]["system"], cloud["decision_trace"]["system"])
        self.assertIn("云端决策 · 经验检索", decision_details(cloud))
        for job in (local, cloud):
            exp = job["decision_trace"]["experience"]
            self.assertEqual(exp["version"], job["settings"]["experience_version"])
            self.assertEqual(message["本局联动"], exp["message"]["本局联动"])
            self.assertNotIn("basis", message)
            self.assertNotIn("hand_evidence", message)
        self.payload["hand"].pop()
        for backend in ("cloud", "local"):
            job, message = self.run_job(sequence(move(0, 0)), backend)
            self.assertIsNone(job["decision_trace"]["experience"]["rule"])
            self.assertNotIn("经验参考", message)
            self.assertNotIn("本局联动", message)

    def test_cloud_text_only_excludes_cross_frame_history_even_from_prepared_input(self):
        data = self.automatic_input("obs")
        data["hand_evidence"] = {"events": [{"before": "private-task-id", "removed": [{"name": "痛殴"}]}]}
        self.service.attach_image = False
        with patch.object(self, "automatic_input", return_value=data):
            task = self.service.start("obs", "cloud", automatic=True)
            self.assertNotIn("hand_evidence", task["input"])
            self.assertIn("hand_evidence", data)
            self.client.value = sequence(move(1, 0), move(0, 0))
            job = self.service.run(task["analysis_id"])
        body = self.client.messages[-1][1]["content"]
        self.assertIn("本局联动", json.loads(body))
        self.assertEqual(job["image_status"], "unreviewed_text_only")
        for value in ("同场推测", "痛殴", "private-task-id", "image_url", "出招规律"):
            self.assertNotIn(value, body)

    def test_cache_key_and_pending_suffix_follow_experience_version(self):
        advice = WindowAdvice(self, self.service)
        for backend in ("local", "cloud"):
            advice.key = ("window", advice._decision_version(backend), "hand")
            self.assertTrue(advice.version_matches(backend))
            self.assertFalse(advice.version_matches("local" if backend == "cloud" else "cloud"))
            with patch.object(self.client, "model", "other-model", create=True):
                self.assertFalse(advice.version_matches(backend))
            job, _ = self.run_job(sequence(move(0, 0)), backend)
            with patch.object(sts2_experience, "VERSION", "next"):
                self.assertFalse(advice.version_matches(backend))
                self.assertEqual(self.service.snapshot(job["analysis_id"])["state"], "stale")
                task = self.service.start("obs", backend, automatic=True)
                self.assertIsNone(self.service._remaining_plan(job["analysis_id"], task, {}, self.adapter))
                self.service.cancel(task["analysis_id"])

    def test_equal_bonus_compares_actual_loss_pressure_and_budget_before_slot(self):
        self.enemy.update(hp=40, max_hp=40)
        self.payload["hand"] = [card("挑衅"), card("防御"), card("愤怒", 0), card("打击"), card("痛击", 2)]
        for _ in range(2):
            exp = self.lookup()
            self.assertIn("痛击", exp["message"]["本局联动"])
            self.assertNotIn("挑衅", exp["message"]["本局联动"])
            self.assertEqual(exp["basis"]["combined"]["hp_loss"], [26])
            self.assertEqual(exp["basis"]["combined"]["energy_left"], 0)
            self.payload["hand"].reverse()
        # Hint ranking must never remove the other source of vulnerability.
        job, _ = self.run_job(sequence(move(0, 0), move(2, 0)), "cloud")
        self.assertEqual(job["check"]["segment"]["cards"], [0, 2])
        self.enemy.update(intent="攻击", intent_damage=6, intent_hits=1)
        self.assertIn("挑衅", self.lookup()["message"]["本局联动"])
        self.payload["player"]["energy"] = 1
        cheap = self.lookup()
        self.assertEqual(cheap["basis"]["with_bonus"]["hp_loss"], [9])
        self.assertNotIn("combined", cheap["basis"])
        self.assertNotIn("两次攻击", cheap["message"]["经验参考"])

    def test_split_preview_reports_pressure_after_both_hits_and_equal_cost_block(self):
        self.enemy.update(hp=8, intent="攻击", intent_damage=8, intent_hits=1)
        self.payload["enemies"].append(dict(self.enemy, hp=14, intent_damage=3))
        self.payload["hand"] = [card("痛击", 2), card("打击"), card("防御")]
        exp = self.lookup()
        self.assertEqual(exp["basis"]["split"]["uncovered"], 3)
        self.assertEqual(exp["basis"]["defend"]["uncovered"], 0)
        self.payload["enemies"][1]["hp"] = 4
        clear = self.lookup()
        self.assertIn("全部离场", clear["message"]["本局联动"])
        self.assertNotIn("经验参考", clear["message"])
        self.assertNotIn("仍有3点", clear["message"]["本局联动"])
        self.assertEqual(clear["basis"]["split"]["hp_after"], [0, 0])

    def test_area_clear_replaces_draw_hint_but_never_the_model_choice(self):
        self.enemy.update(hp=3, intent="攻击", intent_damage=11, intent_hits=1)
        self.payload["enemies"].append(dict(self.enemy, hp=8, intent_damage=3))
        self.payload["hand"] = [card("打击"), card("防御"), card("防御"), card("彼岸咆哮", 3), card("黏液")]
        reason = "彼岸咆哮可同时击倒两名敌人，需等群攻结算后的新画面。"
        for backend in ("cloud", "local"):
            job, msg = self.run_job(sequence(move(3), finish="wait", reason=reason), backend)
            exp = job["decision_trace"]["experience"]
            self.assertEqual(exp["rule"], "目标和过量伤害")
            self.assertEqual(exp["basis"]["damage"], [18, 18])
            self.assertEqual(exp["basis"]["direct"]["hp_loss"], [3, 8])
            self.assertIn("彼岸咆哮[3]", msg["本局联动"])
            self.assertNotIn("经验参考", msg)
            self.assertIn("从手中打出立即", str(msg["knowledge"]))
            self.assertEqual(job["check"]["segment"]["hp_after"], [0, 0])
            self.assertEqual(job["check"]["reason_check"]["errors"], [])
            self.assertIn(reason, job["summary"])
            self.assertEqual(job["turn_plan"]["finish"], "wait")
            self.assertEqual([(s["card_index"], s["target_index"]) for s in automatic_actions(job)], [(3, None)])
        for bad in (reason.replace("两名", "三名"), reason.replace("彼岸咆哮", "防御"),
                    reason.replace("新画面", "新画面并回能")):
            job, _ = self.run_job(sequence(move(3), finish="wait", reason=bad))
            self.assertNotIn(bad, job["summary"])
            self.assertIn("敌人2扣血8", job["summary"])
        other, _ = self.run_job(sequence(move(0, 0), move(1), move(2)), "cloud")
        self.assertEqual(other["check"]["segment"]["cards"], [0, 1, 2])
        self.assertEqual(other["check"]["segment"]["hp_after"], [0, 8])
        self.assertEqual(other["turn_plan"]["finish"], "end_turn")

    def test_area_clear_requires_a_single_affordable_resolved_hit(self):
        self.enemy.update(hp=18, block=1)
        self.payload["player"]["exhaust_count"] = 4
        self.payload["hand"] = [card("彼岸咆哮", 3)]
        self.assertIsNone(self.lookup()["rule"])  # No second hit from the exhaust pile.
        self.payload["hand"][0] = card("彼岸咆哮+", 3)
        clear = self.lookup()["basis"]
        self.assertEqual((clear["damage"], clear["hp_and_block"]), ([24], [19]))
        self.assertEqual(clear["direct"]["hp_loss"], [18])
        for patch_enemy in ({"statuses": [dict(name="寄生物", amount=None)]},
                            {"statuses": None}, {"block": None}, {"block": 7}):
            with self.subTest(patch_enemy), patch.dict(self.enemy, patch_enemy):
                self.assertIsNone(self.lookup()["rule"])
        self.payload["player"]["energy"] = 2
        self.assertIsNone(self.lookup()["rule"])
        self.enemy.update(hp=4, block=0)
        self.payload["hand"] = [card("黏液"), card("闪电霹雳")]
        self.assertEqual(self.lookup()["basis"]["direct"]["cards"], [1])

    def test_same_draw_and_conditional_block_boundaries_on_both_backends(self):
        self.payload["hand"] = [card("势不可当", 2), card("防御"), card("耸肩无视")]
        for backend in ("local", "cloud"):
            job, message = self.run_job(sequence(move(0), move(1), finish="wait"), backend)
            rules = message["public_target_rules"]
            self.assertIn("格挡会触发随机攻击", rules[0]["结算"])
            self.assertIn("wait", rules[2]["结算"])
            self.assertEqual(job["turn_plan"]["steps"][-1]["wait_for"], "random")
            reverse, _ = self.run_job(sequence(move(1), move(0)), backend)
            self.assertEqual(reverse["turn_plan"]["finish"], "end_turn")
        self.payload["player"]["statuses"] = [dict(name=None, amount=1)]
        job, message = self.run_job(sequence(move(1), finish="wait"), "cloud")
        self.assertEqual(message["tactics"]["分段决策"]["可确定效果的牌位"], [])
        self.assertNotIn("可继续", message["public_target_rules"][1]["结算"])
        self.assertEqual(job["turn_plan"]["boundary"], "玩家状态需核对")

    def test_exhaust_power_status_preserves_complete_model_order_and_targets(self):
        self.payload["player"]["statuses"] = [dict(name="无惧疼痛", amount=3)]
        self.payload["enemies"] = [
            dict(self.enemy, hp=n, intent="攻击", intent_damage=6, intent_hits=1)
            if n in (20, 19) else dict(self.enemy, hp=n, intent="增益+添加状态牌×1")
            for n in (20, 18, 19, 21)]
        self.payload["hand"] = [card("打击"), card("打击"), card("挑衅"), card("愤怒", 0), card("武装+")]
        answer = sequence(move(4), move(3, 0), move(2, 0), move(0, 0),
                          reason="先用武装+升级手牌并获得格挡，再集中攻击一名敌人，剩余能量用于挑衅减伤。")
        for backend in ("local", "cloud"):
            job, msg = self.run_job(answer, backend)
            self.assertEqual(job["source_gaps"], [])
            self.assertEqual(msg["tactics"]["分段决策"]["需要核对的牌位"], [])
            self.assertEqual(job["model_sequence"], answer)
            self.assertNotIn("continuation_check", job["turn_plan"])
            self.assertNotIn("correction", job["decision_trace"])
            actions = automatic_actions(job)
            self.assertEqual([(a.get("card_index"), a.get("target_index")) for a in actions[:-1]],
                             [(4, None), (3, 0), (2, 0), (0, 0)])
            self.assertEqual(actions[-1]["action"], "end_turn")
            facts = job["check"]["segment"]
            self.assertEqual((facts["hp_after"], facts["block_gain"], facts["energy_left"]),
                             ([0, 18, 19, 21], 12, 0))
            self.assertIn(answer["reason"], job["summary"])
        self.payload["player"]["statuses"] = [dict(name="未收录的能力", amount=3)]
        job, _ = self.run_job(answer)
        self.assertIn("未收录的能力", job["turn_plan"]["boundary"])

    def test_exhaust_only_triggers_on_actual_exhaust(self):
        self.payload["hand"] = [card("无惧疼痛"), card("战栗"), card("防御")]
        for order, expected in [((0, 1), 8), ((1, 0), 5)]:
            actions = [move(i, 0 if i == 1 else None) for i in order]
            job, _ = self.run_job(sequence(*actions, move(2)))
            self.assertEqual(job["check"]["segment"]["block_gain"], expected)
        self.payload["player"]["statuses"] = [dict(name="无惧疼痛", amount=4)]
        job, _ = self.run_job(sequence(move(1, 0), move(2)))
        self.assertEqual(job["check"]["segment"]["block_gain"], 9)
        self.payload["player"]["statuses"][0]["amount"] = None
        job, _ = self.run_job(sequence(move(2), move(1, 0), finish="wait"))
        self.assertEqual(job["turn_plan"]["model_steps"], 2)
        self.assertIn("核对实际格挡", job["turn_plan"]["boundary"])
        self.payload["player"]["statuses"] = [dict(name="势不可当", amount=6)]
        job, _ = self.run_job(sequence(move(0), move(1, 0), finish="wait"))
        self.assertEqual(job["turn_plan"]["steps"][-1]["wait_for"], "random")

    def test_power_uses_spare_energy_without_inventing_block_from_infection(self):
        self.enemy.update(intent="眩晕")
        self.payload["player"]["energy"] = 2
        infection = dict(name="感染", cost=None, cost_marked=False, upgraded=None)
        self.payload["hand"] = [card("防御"), card("无惧疼痛"), infection, deepcopy(infection)]
        job, msg = self.run_job(sequence(move(0), move(1)), "cloud")
        self.assertIn("部署本身不加格挡", msg["本局联动"])
        self.assertEqual(msg["tactics"]["分段决策"]["可确定效果的牌位"], [0, 1])
        self.assertEqual(job["check"]["segment"]["block_gain"], 5)
        self.assertEqual(job["turn_plan"]["end_damage"]["total_uncovered"], 1)
        single, _ = self.run_job(sequence(move(0), reason="均无可见攻击意图，无需为敌人攻击堆格挡。"))
        self.assertEqual(single["check"]["reason_check"]["errors"], [])
        self.assertEqual([a.get("card_index") for a in automatic_actions(single)], [0, None])
        self.payload["player"]["energy"] = 1
        self.assertNotIn("with_power", self.lookup()["basis"])

    def test_sole_power_after_guard_keeps_pass_legal_and_explains_held_damage(self):
        self.enemy.update(intent="眩晕")
        self.payload["player"].update(energy=1, block=5, exhaust_count=None)
        self.payload["hand"] = [card("无惧疼痛"), card("感染", None), card("感染", None)]
        for backend in ("cloud", "local"):
            job, msg = self.run_job(sequence(move(0), reason="格挡能吸收大部分回合末状态牌伤害。"), backend)
            exp = job["decision_trace"]["experience"]
            self.assertEqual(exp["rule"], "余费与持续能力")
            self.assertIn("唯一可打", msg["本局联动"])
            self.assertEqual(exp["basis"]["with_power"]["block_gain"], 0)
            self.assertEqual(exp["basis"]["with_power"]["uncovered"], 1)
            self.assertEqual(job["check"]["reason_check"]["errors"], [])
            self.assertEqual(job["turn_plan"]["end_damage"]["total_uncovered"], 1)
            passed, _ = self.run_job(sequence(), backend)
            self.assertEqual(automatic_actions(passed), [dict(action="end_turn")])
        wrong, _ = self.run_job(sequence(move(0), reason="格挡能阻止添加状态牌。"))
        self.assertIn("不能阻止", wrong["check"]["trigger_note"])
        self.payload["hand"].append(dict(card("打击"), upgraded=None))
        self.assertNotIn("唯一可打", str(self.lookup()["message"]))

    def test_exhaust_defense_compares_trigger_order_and_checks_lethal_claim(self):
        self.enemy.update(intent="攻击", intent_damage=11, intent_hits=1, hp=28)
        self.payload["enemies"] += [dict(self.enemy, hp=33, intent_damage=8),
                                    dict(self.enemy, hp=15, intent="添加状态牌×1", intent_damage=None, intent_hits=None)]
        self.payload["hand"] = [card("打击"), card("打击"), card("无惧疼痛"), card("防御"), card("战栗")]
        exp = self.lookup()
        b = exp["basis"]
        self.assertEqual(exp["rule"], "消耗触发格挡")
        self.assertEqual((b["activated"]["block_gain"], b["activated"]["uncovered"]), (8, 11))
        self.assertEqual((b["late"]["uncovered"], b["saved_hp"]), (14, 3))
        self.assertEqual(b["pair"]["hp_after"], [28, 33, 3])
        job, _ = self.run_job(sequence(move(2), move(4, 1), move(3)), "cloud")
        self.assertEqual(job["check"]["segment"]["targets"], [None, 1, None])
        self.assertEqual(job["check"]["segment"]["uncovered"], 11)
        alt, _ = self.run_job(sequence(move(0, 2), move(1, 2), move(3), reason="两张打击可击倒小史莱姆。"))
        self.assertIn("无法证实击杀", str(alt["check"]["reason_check"]["errors"]))
        self.assertEqual(alt["check"]["segment"]["uncovered"], 14)
        self.assertNotIn("correction", alt["decision_trace"])
        self.payload["player"]["statuses"] = [dict(name="势不可当", amount=6)]
        self.assertNotEqual(self.lookup()["rule"], "消耗触发格挡")

    def test_focus_and_conditional_upgrade_follow_live_target_and_hand_indices(self):
        self.enemy.update(intent="攻击", intent_damage=11, intent_hits=1, hp=28)
        self.payload["enemies"] += [dict(self.enemy, hp=33, intent="添加状态牌×2", intent_damage=None,
                                          intent_hits=None, statuses=[dict(name="易伤", amount=2)]),
                                    dict(self.enemy, hp=15, intent_damage=3)]
        self.payload["player"].update(statuses=[dict(name="无惧疼痛", amount=3)], exhaust_count=1)
        self.payload["hand"] = [card("愤怒", 0), card("挑衅"), card("武装"), card("彼岸咆哮", 3), card("打击")]
        for k, target in ((2, 3), (0, 1)):
            b = self.lookup()["basis"]
            self.assertEqual(b["focus"]["targets"], [k, k, k])
            self.assertEqual(b["focus"]["hp_after"][k], 0)
            self.assertEqual(b["split"]["hp_after"][k], 6)
            self.assertEqual((b["focus"]["uncovered"], b["split"]["uncovered"]), (5, 8))
            choice = b["conditional_upgrade"]
            self.assertEqual((choice["upgrade_target"], choice["block_gain"], choice["uncovered"]), (target, 11, 0))
            self.payload["hand"].reverse()
            self.payload["enemies"].reverse()
        job, _ = self.run_job(sequence(move(1, 2), move(0, 2), move(4, 2), move(2, upgrade=3), finish="wait"))
        self.assertEqual([a["target_index"] for a in automatic_actions(job)], [2, 2, 2])
        self.assertEqual(manual_choice(job)[0], 3)
        self.assertIn("彼岸咆哮", manual_choice(job)[1])
        self.assertNotIn("segment", job["check"])
        early, _ = self.run_job(sequence(move(2, upgrade=1), finish="wait"))
        self.assertIn("挑衅", manual_choice(early)[1])
        split, _ = self.run_job(sequence(move(0, 2), move(1, 0), move(4, 0)))
        self.assertEqual(split["check"]["segment"]["hp_after"], [19, 33, 9])
        self.assertEqual(split["turn_plan"]["finish"], "end_turn")
        for change in (dict(block=4), dict(statuses=[dict(name="寄生物", amount=None)]),
                       dict(statuses=None), dict(intent_damage=None)):
            with self.subTest(change), patch.dict(self.payload["enemies"][2], change):
                self.assertNotEqual(self.lookup()["rule"], "易伤与集中攻击")

    def test_debuff_and_unplayable_quest_do_not_hide_damage_comparison(self):
        self.enemy.update(hp=30, intent="卡牌减益", statuses=[dict(name="寄生物", amount=None)])
        self.payload["hand"] = [card("打击"), card("藏宝图"), card("防御"), card("彼岸咆哮", 3), card("愤怒", 0)]
        answer = sequence(move(4, 0), move(3), reason="格挡不能阻止减益，利用能量输出。")
        job, msg = self.run_job(answer)
        self.assertIn("格挡不能阻止减益", msg["本局联动"])
        self.assertEqual(job["decision_trace"]["experience"]["basis"]["area"]["hp_loss"], [24])
        self.assertEqual(job["check"]["segment"]["hp_after"], [6])
        self.assertNotIn("trigger_note", job["check"])
        other, _ = self.run_job(sequence(move(4, 0), move(0, 0), move(2), reason="再补防御应对减益。"))
        self.assertIn("不能阻止减益", other["check"]["trigger_note"])
        self.assertEqual(other["check"]["segment"]["cards"], [4, 0, 2])
        self.assertNotIn("correction", other["decision_trace"])
        self.enemy.update(intent="攻击+减益", intent_damage=6, intent_hits=1)
        self.assertNotEqual(self.lookup()["rule"], "无来袭时的格挡")

    def test_one_upgrade_can_target_another_copy_or_the_barrier(self):
        self.enemy.update(hp=46, intent="攻击", intent_damage=4, intent_hits=4)
        self.payload["hand"] = [card("武装"), card("防御"), card("武装"), card("火焰屏障", 2), card("痛击", 2)]
        for target in (2, 3):
            job, msg = self.run_job(sequence(move(0, upgrade=target), finish="wait"))
            basis = job["decision_trace"]["experience"]["basis"]
            self.assertEqual(basis["conditional_other"], dict(block=17, retaliation=16))
            self.assertEqual(basis["conditional_barrier"], dict(block=21, retaliation=24))
            self.assertEqual(msg["public_target_rules"][0]["首步可升级的原索引"], [1, 2, 3, 4])
            self.assertEqual(job["turn_plan"]["steps"][0]["upgrade_index"], target)
            self.assertEqual(manual_choice(job)[0], 0)
            with self.assertRaises(ValueError):
                automatic_actions(job)
        self.payload["player"].update(energy=2, block=5)
        self.payload["hand"] = [card("防御"), card("火焰屏障", 2), card("痛击", 2), card("武装+")]
        self.assertEqual(self.lookup()["basis"]["retaliation"], 16)

    def test_upgrade_compares_equal_prices_and_keeps_either_choice(self):
        self.enemy.update(hp=47, statuses=[dict(name="易伤", amount=1)],
                          intent="攻击", intent_damage=4, intent_hits=4)
        self.payload["hand"] = [card("防御"), card("地狱狂徒", 2), card("武装+"), card("打击")]
        hit = self.lookup()
        self.assertEqual(hit["rule"], "持续增益和升级")
        self.assertEqual(hit["basis"]["direct_hit"]["hp_after"], [34])
        self.assertEqual(hit["basis"]["future_trigger"]["hp_after"], [47])
        self.assertIn("本次不抽牌、不攻击", hit["message"]["本局联动"])
        self.assertNotIn("经验参考", hit["message"])
        for last, target, loss in [(3, 0, 13), (1, None, 0)]:
            reason = "覆盖全部来袭。" if loss else "地狱狂徒触发抽牌，自动打出已有打击。"
            job, message = self.run_job(sequence(move(2), move(0), move(last, target), reason=reason))
            self.assertEqual(message["tactics"]["按当前费用最多可打张数"], 3)
            row = message["tactics"]["持续能力比较"][0]
            self.assertEqual(row["群体升级后"]["能力费用"], 1)
            self.assertIn("自动打出0张", message["public_target_rules"][1]["结算"])
            self.assertEqual([s.get("card_index") for s in automatic_actions(job)], [2, 0, last, None])
            facts = job["check"]["segment"]
            self.assertEqual((facts["costs"], facts["block_gain"], facts["hp_loss"]), ([1, 1, 1], 13, [loss]))
            self.assertIn("仍有3点伤害未覆盖", job["summary"])
            self.assertNotIn(reason, job["summary"])
            self.assertEqual("触发说明" in job["summary"], not loss)
            self.assertNotIn("correction", job["decision_trace"])

    def test_deployment_and_a_real_draw_have_different_boundaries(self):
        self.payload["player"]["statuses"] = [dict(name="地狱狂徒", amount=None)]
        self.payload["hand"] = [card("地狱狂徒", 2), card("打击"), card("黏液")]
        job, message = self.run_job(sequence(move(0), move(2), finish="wait",
                                            reason="地狱狂徒后打黏液触发抽牌，等待抽牌结算。"))
        sources = [r for r in message["knowledge"] if "地狱狂徒" in r["title"]]
        self.assertEqual(len(sources), 2)
        for source in sources:
            self.assertIn("不会自动打出已有手牌", str(source))
        self.assertEqual([s.get("wait_for") for s in job["turn_plan"]["steps"]], [None, "draw"])
        self.assertNotIn(job["check"]["trigger_note"], job["check"]["reason_check"]["errors"])
        self.assertNotIn("correction", job["decision_trace"])
