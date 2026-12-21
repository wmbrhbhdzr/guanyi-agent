"""Decision request boundaries and conditional previews, using synthetic observations."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from guanyi.analysis import config
from guanyi.analysis.sts2 import Sts2AnalysisAdapter
from guanyi.analysis.sts2_options import checked_block_reason, first_action_note, first_action_options
from guanyi.analysis.sts2_turn import _Turn, build_turn, remaining_turn, turn_lines
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.play_plan import automatic_actions
from guanyi.observation.sts2_hand import HandHistory
from guanyi.ui.analysis_panel import decision_details
from test_analysis import Client, proposal
from test_sts2_turn import card
from test_vision import valid_observation


class FirstActionTests(unittest.TestCase):
    def setUp(self):
        self.payload = valid_observation()
        self.player = self.payload["player"]
        self.player.update(energy=1, block=0, exhaust_count=0)
        self.enemy = self.payload["enemies"][0]
        self.enemy.update(statuses=[], intent="攻击", intent_damage=9)
        self.payload["hand"] = [card("打击"), card("坚毅"), card("防御")]
        self.adapter = Sts2AnalysisAdapter()

    def context(self, evidence=None):
        data = dict(payload=self.payload, hand_evidence=evidence)
        return AnalysisService(None, client=object())._decision_context(data, self.adapter, automatic=True)[0]

    def test_power_comparison_includes_followup_defense_and_only_delayed_trigger(self):
        self.payload["hand"] = [card("防御"), card("打击"), card("防御"), card("地狱狂徒", 2)]
        self.player.update(energy=3)
        self.enemy.update(intent_damage=11)
        ctx = self.context()
        power = ctx["tactics"]["持续能力比较"][0]
        self.assertEqual((power["不部署先补防仍需承受"], power["先部署再补防仍需承受"]), (1, 6))
        self.assertIn("立即抽牌0张", ctx["public_target_rules"][3]["结算"])
        # v19 compared openers separately. Keep that offline check on its original input format.
        legacy = deepcopy(ctx)
        del legacy["tactics"]["分段决策"]
        before = deepcopy(legacy)
        prompt, compact = first_action_options(legacy)
        self.assertEqual(legacy, before)
        self.assertNotIn("settlement", prompt)
        self.assertEqual([r["补防后未覆盖来袭"] for r in compact["本帧各首步试算"]], [1, 1, 1, 6])
        self.assertNotIn("随机牌位", ctx["tactics"])
        bad = proposal(card_index=3, target_index=None, reason="先触发抽牌。", citations=["K3"])
        result = self.adapter.check(bad, self.payload, ctx["knowledge"], tactics=ctx["tactics"])
        self.assertTrue(result["ok"])
        self.assertIn("之后抽到", result["reason_check"]["checked_reason"])
        self.enemy.update(intent="增益", intent_damage=None, intent_hits=None)
        self.assertIsNone(first_action_options(self.context()))

    def test_conditional_energy_slot_is_filtered_only_for_the_first_move(self):
        self.player.update(energy=2)
        self.payload["hand"] = [card("被遗忘的仪式"), card("战栗"), card("痛击", 2)]
        ctx = self.context()
        self.assertEqual(ctx["public_target_rules"][0]["allowed_target_indices"], [])
        self.assertFalse(ctx["public_target_rules"][0]["unplayable"])
        result = self.adapter.check(proposal(target_index=None), self.payload, ctx["knowledge"], tactics=ctx["tactics"])
        self.assertFalse(result["basic_ok"])
        self.assertIn("自身消耗", result["errors"][0])
        self.assertEqual([s.get("card_index") for s in build_turn(ctx, proposal(card_index=1))["steps"]],
                         [1, 0, 2, None])
        self.player.update(exhaust_count=3)
        self.assertEqual(self.context()["public_target_rules"][0]["allowed_target_indices"], [None])

    def test_all_payable_slots_remain_in_hand_order_and_checks_keep_full_sources(self):
        self.player.update(statuses=[dict(name="力量", amount=2)])
        ctx = self.context()
        before = deepcopy(ctx)
        text, compact = first_action_options(ctx)
        self.assertEqual(ctx, before)
        self.assertIn("只够打一张", text)
        self.assertNotIn("card_index=", text)
        self.assertNotIn("建议先比较的牌位", compact["tactics"])
        rows = compact["本帧各首步试算"]
        self.assertEqual([r["card_index"] for r in rows], [0, 1, 2])
        self.assertEqual([r["target_index"] for r in rows], [0, None, None])
        self.assertEqual([r["未覆盖来袭"] for r in rows], [9, 2, 4])
        self.assertEqual([r["预计回合末玩家生命"] for r in rows], [59, 66, 64])
        self.assertEqual(rows[0]["citations"], ctx["public_target_rules"][0]["single_hits"][0]["citations"])
        self.assertEqual(len(rows[0]["citations"]), 2)
        self.assertTrue(rows[1]["随机消耗一张手牌"])
        self.assertNotIn("single_hits", compact["public_target_rules"][0])
        self.assertIn("single_hits", ctx["public_target_rules"][0])
        self.assertEqual([s["text"] for s in compact["knowledge"]], [s["text"] for s in ctx["knowledge"]])

    def test_fixed_hit_before_random_exhaust_compares_both_targets_including_block(self):
        self.player.update(energy=3)
        self.payload["hand"] = [card("余烬", 2), card("打击"), card("防御")]
        self.enemy.update(hp=15, block=4, intent_damage=12)
        self.payload["enemies"].append(dict(self.enemy, hp=19, block=2, intent_damage=7,
                                              statuses=[dict(name="易伤", amount=1)]))
        for expected in ([19, 12], [12, 19]):
            ctx = self.context()
            result = first_action_options(ctx)[1]
            rows = result["本帧各首步试算"]
            self.assertEqual([r["未覆盖来袭"] for r in rows[:2]], expected)
            self.assertNotIn("预计回合末玩家生命", rows[0])
            self.assertEqual([r["target_index"] for r in rows], [0, 1, 0, 1, None])
            plan = build_turn(ctx, proposal(settlement="fixed", continuation=[]))
            self.assertEqual(plan["steps"][0]["wait_for"], "random")
            self.assertEqual(len(plan["steps"]), 1)
            note = first_action_note(rows, plan["steps"][0], "fixed")
            self.assertIn("漏判随机消耗", note)
            self.assertIn(f"{expected[0]} 点攻击未挡住", note)
            self.payload["enemies"].reverse()

    def test_fixed_hit_can_remove_a_host_but_random_exhaust_and_summons_end_the_plan(self):
        self.player.update(energy=3, statuses=[dict(name="力量", amount=1), dict(name="敏捷", amount=1)])
        self.enemy.update(hp=19, block=0, statuses=[dict(name="寄生物", amount=None)])
        self.payload["hand"] = [card("痛击", 2), card("余烬", 2), card("打击"), card("防御")]
        ctx = self.context()
        text, data = first_action_options(ctx)
        rows = data["本帧各首步试算"]
        self.assertEqual([r["手牌"] for r in rows], ["痛击", "余烬", "打击", "防御"])
        self.assertEqual([r["敌人剩余生命含格挡"] for r in rows[:3]], [[10], [0], [12]])
        self.assertTrue(rows[1]["随机消耗一张手牌"])
        self.assertNotIn("预计回合末玩家生命", rows[1])
        self.assertIn("比较整回合", text)
        plan = build_turn(ctx, proposal(card_index=1, target_index=0, settlement="fixed",
                                        continuation=[dict(card_index=2, target_index=0, settlement="fixed")]))
        self.assertEqual(len(plan["steps"]), 1)
        self.assertEqual(plan["steps"][0]["wait_for"], "random")
        self.assertIn("召唤", plan["boundary"])
        for change in (dict(hp=20), dict(block=1), dict(statuses=[dict(name="未知", amount=1)])):
            with self.subTest(change=change):
                self.payload["enemies"] = [dict(self.enemy, **change)]
                self.assertIsNone(first_action_options(self.context()))

    def test_only_complete_comparisons_without_dynamic_triggers_use_short_request(self):
        for change in (dict(statuses=None), dict(statuses=[dict(name="寄生物", amount=1)]),
                       dict(intent_damage=None), dict(intent_damage=70), dict(block=None)):
            with self.subTest(change=change):
                saved = self.enemy.copy()
                self.enemy.update(change)
                self.assertIsNone(first_action_options(self.context()))
                self.enemy.update(saved)
        for extra in (card("放血", 0), card("武装"), card("破灭"), card("耸肩无视"),
                      dict(card("打击"), upgraded=None), card("打击", None)):
            with self.subTest(name=extra):
                self.payload["hand"].append(extra)
                self.assertIsNone(first_action_options(self.context()))
                self.payload["hand"].pop()
        self.player["energy"] = 3
        self.assertIsNone(first_action_options(self.context()))
        self.payload["hand"].append(card("踩踏", 3))
        self.assertIsNotNone(first_action_options(self.context()))
        self.player["statuses"] = [dict(name="势不可当", amount=4)]
        self.assertIsNone(first_action_options(self.context()))

    def test_same_turn_pile_delta_is_only_a_conditional_block_estimate(self):
        self.player.update(energy=3, exhaust_count=2)
        self.payload["hand"] = [card("余烬", 2), card("防御"), card("武装"), card("邪眼"), card("打击")]
        h = HandHistory()
        h.observe("a", self.payload)
        self.player.update(energy=1, exhaust_count=3)
        self.payload["hand"] = self.payload["hand"][2:]
        h.observe("b", self.payload)
        self.assertIsNone(first_action_options(self.context()))
        ctx = self.context(h.evidence())
        p = first_action_options(ctx)[1]
        a = p["本帧各首步试算"][1]
        self.assertEqual(a["格挡下限"], 8)
        self.assertEqual(a["若同场消耗推测成立则格挡"], 16)
        self.assertIn("若本回合消耗推测成立", first_action_note([a], a, "fixed"))
        t = _Turn(ctx)
        self.assertEqual(t._block_gain(t.effects[1]), 8)
        self.assertEqual(a["未覆盖来袭"], 1)
        for key, value in (("回合", self.payload["turn"]-1), ("消耗牌堆", [1, 2]), ("能量", [2, 0])):
            changed = deepcopy(ctx)
            changed["tactics"]["同场推测"]["消耗候选"][0][key] = value
            self.assertIsNone(first_action_options(changed))

    def test_conditional_preview_cannot_dispatch_missing_card_or_change_payment(self):
        self.enemy.update(hp=43, max_hp=45, intent_damage=17)
        self.player.update(energy=3)
        self.payload["hand"] = [card("余烬", 2), card("防御"), card("邪眼"), card("打击")]
        ctx = self.context()
        q = proposal(settlement="fixed", continuation=[dict(card_index=2, target_index=None, settlement="fixed")])
        plan = build_turn(ctx, q)
        self.assertIn("可挡 16", plan["exhaust_preview"])
        self.assertIn("18 伤害", plan["exhaust_preview"])
        self.assertNotIn("邪眼", turn_lines(plan, self.payload, compact=True))
        job = dict(check={"ok": True}, state="succeeded", game="sts2", input=dict(payload=self.payload),
                   proposal=q, tactics=ctx["tactics"], sources=ctx["knowledge"], turn_plan=plan)
        self.assertEqual([s["card_index"] for s in automatic_actions(job)], [0])
        self.player["energy"] = 2
        self.assertNotIn("exhaust_preview", build_turn(self.context(), q))
        self.player.update(energy=3, exhaust_count=1)
        self.payload["hand"] = [card("坚毅"), card("灰烬打击"), card("防御")]
        q = proposal(target_index=None)
        plan = build_turn(self.context(), q)
        self.assertIn("再加 3", plan["exhaust_preview"])
        self.assertEqual(len(plan["steps"]), 1)
        self.payload["hand"].pop()
        self.assertNotIn("exhaust_preview", build_turn(self.context(), q))

    def test_avoids_a_lethal_group_hit_but_preserves_a_winning_hit(self):
        self.player.update(hp=22, energy=3, statuses=[dict(name="敏捷", amount=1),
                           dict(name="惊逃", amount=1), dict(name="虚弱", amount=1)])
        self.enemy.update(hp=48, max_hp=50, intent_damage=24)
        self.payload["hand"] = [card("踩踏+",3), card("防御"), card("武装+"), card("防御"), card("余烬",2)]
        ctx = self.context()
        self.assertIn("惊逃", _Turn(ctx).known_statuses)
        rows = first_action_options(ctx)[1]["本帧各首步试算"]
        self.assertEqual([row.get("随后仅补格挡可达") for row in rows], [0,21,24,21,None])
        self.assertEqual([row.get("补防后未覆盖来袭") for row in rows], [24,3,0,3,None])
        q = proposal(target_index=None)
        plan = build_turn(ctx, q)
        self.assertTrue(plan["order_check"]["survival"])
        self.assertEqual(plan["order_check"]["remaining"], 22)
        self.assertEqual([s.get("card_index") for s in plan["steps"]], [2,1,3,None])
        self.assertIn("惊逃 ×1", plan["power_preview"])
        self.assertIn("余烬+", plan["power_preview"])
        self.enemy["hp"] = 5
        win = build_turn(self.context(), q)
        self.assertEqual([s["card_index"] for s in win["steps"]], [0])
        self.assertNotIn("power_preview", win)
        self.enemy.update(hp=45, intent_damage=60)
        loss = build_turn(self.context(), q)
        self.assertTrue(loss["lethal_risk"])
        self.assertNotIn("order_check", loss)

    def test_mass_upgrade_replays_only_the_exact_transformed_hand(self):
        self.player.update(energy=3, statuses=[dict(name="敏捷",amount=1)])
        self.enemy.update(hp=65,max_hp=65,intent_damage=17)
        self.payload["hand"] = [card("打击"), card("武装+"), card("邪眼")]
        initial = deepcopy(self.context())
        plan = build_turn(initial, proposal())
        self.assertEqual([s.get("card_index") for s in plan["steps"]], [1,2,0,None])
        self.assertEqual(plan["steps"][1]["play_by_name"], "邪眼+")
        self.player.update(energy=2,block=6)
        self.payload["hand"] = [card("打击+"), card("邪眼+")]
        fresh = self.context()
        result = remaining_turn(initial, plan, fresh)
        self.assertEqual([s.get("card_index") for s in result["steps"]], [1,0,None])
        self.payload["hand"].reverse()
        reordered = remaining_turn(initial, plan, self.context())
        self.assertEqual([s.get("card_index") for s in reordered["steps"]], [0,1,None])
        self.payload["hand"].reverse()
        for mutate in [lambda p:p["player"].update(block=5), lambda p:p.update(turn=9),
                       lambda p:p["enemies"][0].update(intent_damage=15),
                       lambda p:p["hand"][1].update(upgraded=False),
                       lambda p:p["hand"][0].update(cost=0), lambda p:p["hand"].append(card("打击"))]:
            changed = deepcopy(fresh)
            mutate(changed["visual_observation"])
            self.assertIsNone(remaining_turn(initial, plan, changed))

    def test_conditional_block_order_is_not_executed_through_an_exhaust(self):
        self.player.update(energy=3, statuses=[dict(name="敏捷", amount=1)])
        self.enemy.update(hp=60, max_hp=60, intent_damage=27)
        self.payload["hand"] = [card("愤怒",0), card("坚毅"), card("邪眼+"), card("打击"), card("打击+")]
        ctx = self.context()
        q = proposal(card_index=1,target_index=None)
        plan = build_turn(ctx, q)
        self.assertEqual(len(plan["steps"]), 1)
        self.assertEqual(plan["steps"][0]["wait_for"], "random")
        for label in ("愤怒 → 坚毅 → 邪眼+", "20 格挡", "31 格挡", "只给 8"):
            self.assertIn(label, plan["exhaust_preview"])
        self.player["hp"] = 19
        self.assertNotIn("exhaust_preview", build_turn(self.context(),q))

    def test_end_of_turn_power_is_a_non_executable_alternative(self):
        self.player.update(energy=3)
        self.enemy.update(hp=80, max_hp=80, intent_damage=20)
        self.payload["hand"] = [card("打击"),card("惊逃",2),card("痛击",2),card("邪眼"),card("防御")]
        ctx = self.context()
        plan = build_turn(ctx, proposal())
        self.assertIn("惊逃 → 邪眼", plan["power_preview"])
        self.assertIn("目标随机", turn_lines(plan,self.payload))
        self.assertNotIn("惊逃", turn_lines(plan,self.payload,compact=True))
        power = build_turn(ctx, proposal(card_index=1,target_index=None))
        self.assertNotIn("wait_for", power["steps"][0])
        self.assertEqual([s.get("card_index") for s in power["steps"]], [1,3,None])
        self.assertNotIn("power_preview", power)

    def test_new_block_reason_requires_a_legal_self_action_and_only_missing_intent(self):
        ctx = self.context()
        q = proposal(card_index=2, target_index=None, reason="减少当前攻击压力", citations=["K3"],
                     evidence=["payload.player.energy"])
        original = deepcopy(q)
        def recheck(value):
            checked = self.adapter.check(value,self.payload,ctx["knowledge"],tactics=ctx["tactics"])
            self.assertFalse(checked["ok"])
            return checked_block_reason(ctx,value,checked)
        replacement = recheck(q)
        self.assertTrue(self.adapter.check(replacement,self.payload,ctx["knowledge"],tactics=ctx["tactics"])["ok"])
        self.assertEqual(original,q)
        for change in (dict(citations=["K2"]), dict(evidence=["payload.enemies[0].hp"]),
                       dict(target_index=0), dict(evidence=[]), dict(cautions=["还需核对"])):
            self.assertIsNone(recheck(dict(q,**change)))

    def test_only_automatic_local_small_model_uses_options_and_logs_what_it_received(self):
        inp = dict(task_id="obs", game="sts2", payload=self.payload, source=dict(kind="window"),
                   revision=0, run_id="test")
        obs = SimpleNamespace(automatic_input=lambda oid: deepcopy(inp), confirmed_input=lambda oid: deepcopy(inp),
                              hand_evidence=lambda oid: None, snapshot=lambda oid: dict(state="review", revision=0))
        for name, backend, automatic, expected in [
            ("qwen3.5-4b", "local", True, True), ("other", "local", True, False),
            ("qwen3.5-4b", "cloud", True, False), ("qwen3.5-4b", "local", False, False)
        ]:
            with self.subTest(name=name, backend=backend, automatic=automatic), TemporaryDirectory() as temp:
                client = Client()
                client.model = name
                client.value = proposal(card_index=1, target_index=None, citations=["K2"],
                                        reason="获得格挡。", settlement="fixed", continuation=[])
                svc = AnalysisService(obs, client, local_client=client, out_dir=Path(temp)/"analysis")
                j = svc.run(svc.start("obs", backend=backend, automatic=automatic)["analysis_id"])
                self.assertEqual(j["state"], "succeeded", j["summary"])
                self.assertEqual(len(client.messages), 1)
                sent = json.loads(client.messages[0][1]["content"][0]["text"])
                self.assertEqual(j["prompt_version"] == config.OPTIONS_VERSION, expected)
                self.assertEqual("本帧各首步试算" in sent, expected)
                self.assertEqual(j["decision_trace"]["rules"], sent["public_target_rules"])
                self.assertEqual(j["turn_plan"]["steps"][0]["wait_for"], "random")
                if expected:
                    self.assertEqual(j["decision_trace"]["options"], sent["本帧各首步试算"])
                    self.assertEqual(j["decision_trace"]["tactics"], sent["tactics"])
                    self.assertIn("本帧各首步试算", decision_details(j))
                    self.assertIn("仅付费后余能量（按手牌索引）", j["tactics"])
                    self.assertNotIn("仅付费后余能量（按手牌索引）", sent["tactics"])
