"""Small synthetic regressions with the bundled rules, no live service or game."""

from copy import deepcopy
import json
import tempfile
import unittest
from unittest.mock import patch

from guanyi.analysis import sts2_experience
from guanyi.analysis.sts2 import Sts2AnalysisAdapter
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.play_plan import automatic_actions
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

    def test_local_only_and_unmatched_requests_have_no_extra_fields(self):
        job, message = self.run_job(sequence(move(0, 0)), "cloud")
        self.assertNotIn("experience", job["decision_trace"])
        self.assertNotIn("本局联动", message)
        self.payload["hand"].pop()
        job, message = self.run_job(sequence(move(0, 0)))
        self.assertIsNone(job["decision_trace"]["experience"]["rule"])
        self.assertNotIn("经验参考", message)
        self.assertNotIn("本局联动", message)

    def test_cache_key_and_pending_suffix_follow_experience_version(self):
        advice = WindowAdvice(self, self.service)
        advice.key = ("window", sts2_experience.VERSION, "hand")
        self.assertTrue(advice.version_matches("local"))
        job, _ = self.run_job(sequence(move(0, 0)))
        with patch.object(sts2_experience, "VERSION", "next"):
            self.assertFalse(advice.version_matches("local"))
            self.assertTrue(advice.version_matches("cloud"))
            self.assertEqual(self.service.snapshot(job["analysis_id"])["state"], "stale")
            task = self.service.start("obs", "local", automatic=True)
            self.assertIsNone(self.service._remaining_plan(job["analysis_id"], task, {}, self.adapter))

    def test_upgrade_compares_equal_prices_and_keeps_either_choice(self):
        self.enemy.update(hp=47, statuses=[dict(name="易伤", amount=1)],
                          intent="攻击", intent_damage=4, intent_hits=4)
        self.payload["hand"] = [card("防御"), card("地狱狂徒", 2), card("武装+"), card("打击")]
        hit = self.lookup()
        self.assertEqual(hit["rule"], "持续增益和升级")
        self.assertEqual(hit["basis"]["direct_hit"]["hp_after"], [34])
        self.assertEqual(hit["basis"]["future_trigger"]["hp_after"], [47])
        self.assertIn("本次不抽牌、不攻击", hit["message"]["本局联动"])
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
