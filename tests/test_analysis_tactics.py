"""Synthetic reviewed positions and model responses. No local data or network."""

import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from guanyi.ai.llamacpp import request_format
from guanyi.analysis import config
from guanyi.analysis.sts2 import Sts2AnalysisAdapter, tactical_summary
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.observation_service import ObservationService
from test_analysis import Client, proposal
from test_observation_review import recognition


class TacticsTests(unittest.TestCase):
    def setUp(self):
        self.adapter = Sts2AnalysisAdapter()
        self.service = AnalysisService(None, client=object())
        self.p = recognition()["observation"]
        self.p["player"].update(hp=22, block=0, energy=3)
        self.p["enemies"][0].update(intent="攻击+增益", intent_damage=7, intent_hits=3)
        self.p["hand"] = [dict(name="突破+", cost=1, upgraded=True),
                          dict(name="防御", cost=1, upgraded=False)]

    def context(self):
        return self.service._decision_context({"payload": self.p}, self.adapter)[0]

    def check(self, **changes):
        candidate = proposal(**{"target_index": None, **changes})
        return self.adapter.check(candidate, self.p, self.service._sources(self.p))

    def test_full_payment_blocks_promises_not_the_action(self):
        self.p["hand"][0] = dict(name="踩踏+", cost=3, upgraded=True)
        self.assertEqual(self.context()["tactics"]["仅付费后余能量（按手牌索引）"], [0, 2])
        for changes in (dict(reason="为后续出牌保留选择。"), dict(cautions=["仍可出牌"]),
                        dict(reason="此后还有能量。")):
            result = self.check(**changes)
            self.assertTrue(result["basic_ok"])
            self.assertFalse(result["ok"])
            self.assertIn("能量为零", result["errors"][0])
        result = self.check(reason="用尽当前能量，无法继续出牌。")
        self.assertTrue(result["ok"])
        self.assertIn("当前能量用尽", str(result["warnings"]))
        self.assertTrue(self.check(reason="剩余能量不足再出牌。")["ok"])
        self.assertFalse(self.check(reason="剩余能量不足再出牌，但仍有能量。")["ok"])
        self.p["hand"][0]["cost"] = 1  # confirmed discount, not the printed base cost
        self.assertTrue(self.check(reason="为后续出牌保留选择。")["ok"])

    def test_only_other_eligible_zero_cost_cards_support_continuation(self):
        self.p["hand"][0] = dict(name="防御", cost=3, upgraded=False)
        for cost, playable, ok in ((0, True, True), (0, False, False), ("X", True, False), (None, True, False)):
            self.p["hand"][1].update(cost=cost, playable=playable)
            self.assertEqual(self.check(reason="还能继续出牌。")["ok"], ok)
            self.assertFalse(self.check(reason="为后续保留能量。")["ok"])
        self.p["hand"][0]["cost"] = "X"
        self.assertNotIn("仅付费后余能量（按手牌索引）", self.context()["tactics"])

    def test_direct_loss_is_compared_to_pressure_without_predicting_damage(self):
        ctx = self.context()
        risks = ctx["tactics"]["自损牌"]
        self.assertEqual(risks, [{"card_index": 0, "card_source_id": "K1", "自损": 1, "高风险": True}])
        self.assertNotIn("优先比较的其他牌位", ctx["tactics"])
        schema = request_format([{"role":"system", "content":""},
                                 {"role":"user", "content":json.dumps(ctx)}])
        self.assertNotIn("enum", schema["properties"]["card_index"])
        self.assertEqual(ctx["public_target_rules"][0]["allowed_target_indices"], [None])
        note = tactical_summary(self.p, ctx["tactics"], ctx["knowledge"], selected=1)
        self.assertIn("自损 1 点生命（K1）", note)
        self.assertIn("意图不等于最终扣血", note)
        for block in (1, None):
            self.p["player"]["block"] = block
            self.assertNotIn("生存提醒", self.context()["tactics"])
        self.p["player"].update(block=99, hp=1)
        self.assertIn("生存提醒", self.context()["tactics"])  # block is not HP

    def test_loss_follows_each_slots_upgrade_and_its_own_effect_line(self):
        self.p["hand"] += [dict(name="突破", cost=1, upgraded=up) for up in (False, None)]
        self.p["hand"] += [dict(name="突破+", cost=9, upgraded=True),
                           dict(name="突破+", cost=1, upgraded=False)]
        sources = self.service._sources(self.p)
        rules = self.adapter.context(self.p, sources)
        for base in ("失去3点生命。", "敌人失去3点生命。", "回合结束时，失去3点生命。", "失去3点最大生命。"):
            sources[0]["text"] = f"- 效果：{base}\n- 升级后：失去1点生命。"
            risks = self.adapter.tactics(self.p, sources, rules)["自损牌"]
            actual = [(r["card_index"], r["自损"]) for r in risks]
            self.assertEqual(actual, [(0, 1), (2, 3)] if base.startswith("失去3点生命") else [(0, 1)])

    def test_risky_choice_requires_acknowledgement_and_player_hp(self):
        evidence = ["payload.player.hp"]
        reason = "承担自损风险，优先压低敌方血量。"
        self.assertFalse(self.check(reason=reason)["ok"])
        self.assertFalse(self.check(evidence=evidence)["ok"])
        self.assertFalse(self.check(reason="避免自损风险。", evidence=evidence)["ok"])
        self.assertTrue(self.check(reason=reason, evidence=evidence)["ok"])
        self.p["player"]["hp"] = 60
        self.assertTrue(self.check()["ok"])
        self.assertFalse(self.check(cautions=["不会自损"])["ok"])

    def mixed_intents(self):
        attack = self.p["enemies"][0]
        self.p["enemies"] = [dict(attack, intent="添加状态牌×2", intent_damage=None, intent_hits=None),
                             dict(attack, hp=0), dict(attack, intent=None), attack]

    def test_attack_claim_requires_live_attackers_intent_not_just_a_valid_path(self):
        self.mixed_intents()
        ctx = self.context()
        note = tactical_summary(self.p, ctx["tactics"], ctx["knowledge"])
        self.assertIn("攻击来源：敌人4：21", note)
        reason = "敌人意图为攻击且当前格挡不足，先获得格挡。"

        def check(*paths):
            return self.check(card_index=1, citations=["K2"], reason=reason, evidence=list(paths))

        wrong = check("payload.player.block", "payload.enemies[0].intent", "payload.enemies[1].intent",
                      "payload.enemies[2].intent_damage", "payload.enemies[3].hp")
        self.assertTrue(wrong["basic_ok"])
        self.assertFalse(wrong["ok"])
        self.assertIn("攻击敌人", wrong["errors"][0])
        for path in ("payload.enemies[3].intent", "payload.enemies.3.intent_damage"):
            self.assertTrue(check(path)["ok"])
        self.p["enemies"][3]["intent_damage"] = None
        self.assertTrue(check("payload.enemies[3].intent")["ok"])
        self.assertFalse(check("payload.enemies[3].intent_damage")["ok"])
        self.assertNotIn("已知攻击意图合计", self.context()["tactics"])

    def test_target_specific_claim_cannot_borrow_another_attackers_evidence(self):
        self.p["enemies"] *= 2
        self.p["hand"][0] = dict(name="打击", cost=1, upgraded=False)
        args = dict(target_index=0, reason="优先针对目标的攻击意图施压。")
        self.assertFalse(self.check(**args, evidence=["payload.enemies[1].intent"])["ok"])
        self.assertTrue(self.check(**args, evidence=["payload.enemies[0].intent"])["ok"])

    def test_other_intents_and_player_attack_do_not_require_enemy_attack(self):
        self.p["enemies"][0].update(intent="逃跑", intent_damage=None, intent_hits=None)
        self.assertNotIn("缓解当前攻击压力", config.system_prompt(self.context()["tactics"]))
        self.assertTrue(self.check(reason="敌人没有攻击意图，先使用攻击牌。")["ok"])
        self.assertFalse(self.check(cautions=["需要缓解当前攻击压力。"])["ok"])

    def test_trace_matches_actual_local_request_after_formatting_without_transport_details(self):
        from guanyi.ai.llamacpp import LlamaCppTextClient
        ctx = self.context()
        messages = [dict(role="system", content="test"), dict(role="user", content=json.dumps(ctx))]
        trace = {}
        with patch("guanyi.ai.llamacpp._local_chat") as chat:
            LlamaCppTextClient().chat(messages, timeout=1, decision_trace=trace)
        packet = chat.call_args.args[0]
        self.assertEqual(set(trace), {"system", "schema"})
        self.assertEqual(trace["system"], packet["messages"][0]["content"])
        self.assertIn("allowed_evidence_paths", trace["system"])
        self.assertEqual(trace["schema"], packet["response_format"]["json_schema"]["schema"])
        self.assertNotIn("decision_trace", packet)

    def test_local_schema_prioritizes_real_attackers_without_removing_other_fields(self):
        self.mixed_intents()
        ctx = self.context()

        def paths():
            messages = [{"role": "system", "content": ""}, {"role": "user", "content": json.dumps(ctx)}]
            schema = request_format(messages)
            allowed = json.loads(messages[1]["content"])["allowed_evidence_paths"]
            self.assertEqual(schema["properties"]["evidence"]["items"]["enum"], allowed)
            return allowed

        ordered = paths()
        self.assertEqual(ordered[0], "payload.enemies[3].intent")
        self.assertIn("payload.enemies[0].intent", ordered)
        ctx["tactics"] = {}
        self.assertCountEqual(ordered, paths())

    def test_both_backends_keep_bad_candidate_but_not_a_recommendation(self):
        with tempfile.TemporaryDirectory() as root:
            obs = ObservationService(Path(root) / "obs")
            task = obs.create({**recognition(), "observation": self.p, "image_path": None})
            oid = task["task_id"]
            obs.save(oid, 0, confirm=True)
            client = Client()
            client.value = proposal(target_index=None, reason="为后续出牌保留选择。")
            service = AnalysisService(obs, client, local_client=client, out_dir=Path(root) / "jobs")
            for backend in ("local", "cloud"):
                job = service.run(service.start(oid, backend)["analysis_id"])
                self.assertEqual(job["prompt_version"], "analysis-v19")
                self.assertEqual(job["state"], "blocked")
                self.assertTrue(job["check"]["basic_ok"])
                self.assertIsNone(job["proposal"])
                self.assertEqual(job["candidate"], client.value)
                self.assertIn("自损风险", job["summary"])
                self.assertIn("自损 1 点生命（K1）", job["summary"])
            self.assertEqual(len(client.messages), 2)
            self.assertEqual(client.messages[0], client.messages[1])
