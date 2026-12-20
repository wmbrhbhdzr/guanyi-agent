"""Synthetic turn projections with the actual bundled card text."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from guanyi.ai.llamacpp import request_format
from guanyi.analysis.sts2 import Sts2AnalysisAdapter, parse_proposal
from guanyi.analysis.sts2_turn import _Turn, build_turn, remaining_turn, turn_lines
from guanyi.analysis.config import system_prompt
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.observation_service import ObservationService
from guanyi.app.window_advice import job_tip
from test_analysis import Client, proposal
from test_observation_review import recognition
from test_vision import valid_observation


def card(name, cost=1):
    return dict(name=name, cost=cost, upgraded=name.endswith("+"))


class TurnTests(unittest.TestCase):
    def setUp(self):
        self.adapter = Sts2AnalysisAdapter()
        self.service = AnalysisService(None, client=object())
        self.payload = valid_observation()
        self.enemy = self.payload["enemies"][0]
        self.enemy.update(statuses=[], intent="攻击")
        self.player = self.payload["player"]

    def context(self, *cards):
        self.payload["hand"] = list(cards)
        context, _ = self.service._decision_context({"payload": self.payload}, self.adapter, automatic=True)
        return context

    def plan(self, *cards, first=0, target=0):
        ctx = self.context(*cards)
        before = copy.deepcopy(ctx)
        plan = build_turn(ctx, proposal(card_index=first, target_index=target))
        self.assertEqual(ctx, before)
        steps = plan["steps"]
        slots = [s["card_index"] for s in steps if s["action"] == "play_card"]
        self.assertEqual(len(set(slots)), len(slots))
        self.assertTrue(all(s.get("energy_after", 0) >= 0 for s in steps))
        return plan

    @staticmethod
    def slots(plan):
        return [s.get("card_index", "end") for s in plan["steps"]]

    def test_multiple_plays_renumber_cards_and_keep_original_enemy_indices(self):
        self.enemy["hp"] = 4
        self.payload["enemies"].append(dict(self.enemy, hp=24, intent_damage=5))
        turn = self.plan(card("打击"), card("防御"), card("打击+"), card("笨拙", None))
        self.assertEqual(self.slots(turn), [0, 2, "end"])
        self.assertEqual(turn["steps"][1]["target_index"], 1)
        self.assertEqual(turn["steps"][1]["hand_position"], 2)
        self.assertIn("第 2 张  打击+ → 敌人 2", turn_lines(turn, self.payload))
        self.assertIn("原第3张", turn_lines(turn, self.payload, details=True))

    def test_effects_are_offered_without_ranking_or_steering_the_opener(self):
        self.enemy.update(hp=90, max_hp=90, intent_damage=23)
        self.player.update(block=0, statuses=[dict(name="敏捷", amount=1)])
        ctx = self.context(card("防御"), card("邪眼"), card("非凡技艺"), card("坚毅"))
        t = ctx["tactics"]
        self.assertNotIn("建议先比较的牌位", t)
        self.assertNotIn("首步参考", t)
        self.assertEqual(t["分段决策"]["可确定效果的牌位"], [0, 1, 2])
        self.assertEqual(t["分段决策"]["需要核对的牌位"], [])
        rules = ctx["public_target_rules"]
        self.assertEqual([r["本帧单牌估算"]["当前格挡收益下限"] for r in rules[:2]], [6, 9])
        self.assertEqual(rules[2]["本帧单牌估算"], {"力量增加": 1, "敏捷增加": 1, "当前费用": 1})
        prompt = system_prompt(t, automatic=True)
        for text in ("优先考虑 card_index", "首步参考", "只要能量可用", "先选可考虑的格挡牌"):
            self.assertNotIn(text, prompt)
        self.assertEqual([r["allowed_target_indices"] for r in rules], [[None]]*4)

    def test_power_changes_both_subsequent_effects_without_mutating_source_or_sibling(self):
        self.player.update(block=0)
        for suffix, gain in [("", 1), ("+", 2)]:
            ctx = self.context(card("非凡技艺"+suffix), card("防御"), card("打击"))
            before = copy.deepcopy(ctx)
            turn = _Turn(ctx)
            branch = turn._branch()
            self.assertFalse(branch.advance(0, None))
            self.assertFalse(branch.advance(1, None))
            self.assertFalse(branch.advance(2, 0))
            self.assertEqual((branch.strength, branch.dexterity), (gain, gain))
            self.assertEqual((branch.block, branch.health), (5+gain, [17-gain]))
            self.assertEqual((turn.block, turn.strength, turn.dexterity, turn.health), (0, 0, 0, [23]))
            self.assertEqual(before, ctx)

    def test_conditional_block_only_counts_exhaust_in_this_segment(self):
        self.player.update(block=0)
        for total in (0, 4, None):
            self.player["exhaust_count"] = total
            for suffix, base in [("", 8), ("+", 11)]:
                ctx = self.context(card("战栗"), card("邪眼"+suffix))
                initial = _Turn(ctx)
                branch = initial._branch()
                self.assertFalse(branch.advance(0, 0))
                self.assertFalse(branch.advance(1, None))
                self.assertEqual(branch.block, base * 2)
                self.assertFalse(initial.advance(1, None))
                self.assertEqual(initial.block, base)
        self.player.update(statuses=[dict(name="脆弱", amount=1), dict(name="敏捷", amount=1)])
        t = _Turn(self.context(card("邪眼")))
        self.assertFalse(t.advance(0, None))
        self.assertEqual(t.block, 6)
        self.player.update(statuses=[dict(name="势不可当", amount=3)])
        plan = self.plan(card("邪眼"), card("打击"), target=None)
        self.assertEqual(self.slots(plan), [0])
        self.assertEqual(plan["steps"][0]["wait_for"], "random")

    def test_armaments_compares_conditional_block_and_reports_manual_choice(self):
        self.player.update(block=0, exhaust_count=3, statuses=[dict(name="敏捷", amount=1), dict(name="力量", amount=1)])
        self.enemy.update(hp=28, intent_damage=23, statuses=[dict(name="缓慢", amount=0)])
        cards = [card("邪眼"), card("踩踏", 3), card("防御"), card("武装"), card("打击")]
        for a, b in ((0, 2), (2, 0)):
            cards[a], cards[b] = card("邪眼"), card("防御")
            plan = self.plan(*cards, first=3, target=None)
            self.assertEqual(plan["steps"][0]["upgrade_index"], a)
            self.assertEqual(plan["steps"][1]["play_by_name"], "邪眼+")
            tip = job_tip(dict(state="succeeded", input=dict(payload=self.payload, source={}),
                               proposal=proposal(card_index=3, target_index=None), turn_plan=plan))
            self.assertEqual(tip.auto_hold, "需要手动选牌")
            self.assertIn("升级「邪眼」", tip.detail)
        t = _Turn(self.context(card("武装+"), card("非凡技艺"), card("邪眼")))
        self.assertFalse(t.advance(0, None))
        self.assertEqual((t.effects[1].dexterity, t.effects[2].block), (2, 11))

    def test_clear_condition_or_unknown_upgrade_is_not_invented(self):
        self.player.update(block=0, energy=1, statuses=[dict(name="力量", amount=1)])
        self.enemy.update(hp=8, intent="添加状态牌×2", intent_damage=None, intent_hits=None)
        ctx = self.context(card("邪眼"), card("防御"), card("踩踏"))
        self.assertTrue(ctx["tactics"]["当前没有攻击意图"])
        self.assertNotIn("格挡", ctx["tactics"]["费用提醒"])
        self.assertEqual(ctx["public_target_rules"][2]["本帧单牌估算"]["当前各目标伤害估计"], [13])
        self.assertEqual(self.slots(build_turn(ctx, proposal(card_index=2, target_index=None))), [2])
        ctx = self.context(dict(card("邪眼"), upgraded=None), card("非凡技艺"))
        self.assertNotIn("本帧单牌估算", ctx["public_target_rules"][0])

    def test_slow_enemy_setup_precedes_attack_and_unmodelled_card_has_useful_message(self):
        self.enemy.update(intent="睡眠", intent_damage=None, intent_hits=None,
                          statuses=[dict(name="缓慢", amount=0)], hp=90, max_hp=90)
        self.player.update(block=0)
        plan = self.plan(card("打击"), card("坚毅"), card("藏宝图"), card("防御"), card("非凡技艺"))
        self.assertEqual(self.slots(plan), [4, 0, "end"])
        self.assertEqual(plan["boundary"], "")
        ctx = self.context(card("打击"), card("黑暗之拥", 2))
        plan = build_turn(ctx, proposal())
        j = dict(state="succeeded", input=dict(payload=self.payload, source={}), proposal=proposal(), turn_plan=plan)
        self.assertIn("暂不能推算", job_tip(j).detail)
        self.assertNotIn("重新采集", job_tip(j).detail)
        self.assertNotIn("自动续算", job_tip(j, continuous=True).detail)
        # Still allow a cited, affordable but unmodelled card at the very end.
        plan = build_turn(ctx, proposal(settlement="fixed",
                          continuation=[dict(card_index=1, target_index=None, settlement="unknown")]))
        self.assertEqual(self.slots(plan), [0, 1])
        self.assertEqual(plan["steps"][-1]["wait_for"], "effect")

    def test_pile_is_read_only_and_slow_tracks_already_resolved_cards(self):
        self.player.update(exhaust_count=0, statuses=[dict(name="荆棘", amount=2)])
        self.enemy.update(intent="沉睡", intent_damage=None, intent_hits=None, hp=60, max_hp=60,
                          statuses=[dict(name="缓慢", amount=0), dict(name="虚弱", amount=1)])
        ctx = self.context(card("打击"), card("坚毅"), card("灰烬打击"), card("打击"), card("防御"))
        self.assertEqual(ctx["tactics"]["随机牌位"], [1])
        self.assertIn(2, ctx["tactics"]["分段决策"]["可确定效果的牌位"])
        self.assertNotIn("部分意图或攻击数字未知", ctx["tactics"])
        self.assertFalse(any("出招规律" in s["section"] for s in ctx["knowledge"]))
        model = proposal(card_index=2, settlement="fixed",
                         continuation=[dict(card_index=3, target_index=0, settlement="fixed")])
        plan = build_turn(ctx, model)
        self.assertEqual(self.slots(plan), [2, 3, 0, "end"])
        self.assertEqual(plan["model_steps"], 2)
        self.assertEqual([s["energy_after"] for s in plan["steps"][:-1]], [2, 1, 0])
        self.assertEqual([s["hand_position"] for s in plan["steps"][:-1]], [3, 3, 1])
        self.assertIn("消耗牌堆 0 张", turn_lines(plan, self.payload, details=True))
        self.enemy.update(hp=13)
        self.enemy["statuses"][0]["amount"] = 10
        self.assertEqual(self.slots(build_turn(ctx, model)), [2, 3])
        self.enemy["statuses"][0]["amount"] = None
        self.assertEqual(self.slots(build_turn(ctx, model)), [2])
        self.assertEqual(self.player["exhaust_count"], 0)

    def test_pile_damage_uses_each_upgrade_and_the_live_target(self):
        self.player["exhaust_count"] = 2
        self.enemy.update(hp=13)
        self.assertEqual(self.slots(self.plan(card("灰烬打击"), card("打击"))), [0, 1])
        self.assertEqual(self.slots(self.plan(card("灰烬打击+"), card("打击"))), [0])
        unknown = dict(card("灰烬打击"), upgraded=None)
        self.assertIn("可能已离场", self.plan(unknown, card("打击"))["boundary"])
        self.player["exhaust_count"] = 0
        self.assertEqual(self.slots(self.plan(unknown, card("打击"))), [0, 1, "end"])
        self.player["exhaust_count"] = None
        plan = self.plan(card("灰烬打击"), card("打击"))
        self.assertEqual(self.slots(plan), [0])
        self.assertIn("消耗牌堆张数未读清", plan["boundary"])
        self.assertNotIn("wait_for", plan["steps"][0])

    def test_fatal_pressure_single_hit_beats_spending_last_energy_on_strike(self):
        self.player.update(hp=15, block=0, energy=1, exhaust_count=4, statuses=[dict(name="荆棘", amount=3)])
        self.enemy.update(hp=14, intent_damage=23,
                          statuses=[dict(name="缓慢", amount=10), dict(name="力量", amount=10)])
        ctx = self.context(card("打击"), card("防御"), card("灰烬打击"))
        focus, sources = ctx["tactics"], ctx["knowledge"]
        self.assertEqual(focus["可单击解围的牌位"], [2])
        self.assertNotIn("分段决策", focus)
        schema = request_format([{"role": "system", "content": ""},
                                 {"role": "user", "content": json.dumps(ctx)}])["properties"]
        self.assertEqual(schema["card_index"]["enum"], [2, None])
        self.assertEqual(schema["action"]["enum"], ["play_card", "abstain"])
        for bad in [proposal(), proposal(action="end_turn", card_index=None, target_index=None)]:
            check = self.adapter.check(bad, self.payload, sources, tactics=focus)
            self.assertTrue(any("单击解围" in e for e in check["errors"]))
        rule = ctx["public_target_rules"][2]
        good = proposal(card_index=2, citations=rule["single_hits"][0]["citations"])
        check = self.adapter.check(good, self.payload, sources, tactics=focus)
        self.assertTrue(check["ok"], check)
        hit = check["reason_check"]["estimate"]
        self.assertEqual((hit["base"], hit["damage"], hit["hp_loss"], hit["hp_after"]), (18, 19, 14, 0))
        self.assertEqual(ctx["public_target_rules"][0]["single_hits"][0]["hp_after"], 8)
        plan = build_turn(ctx, good)
        self.assertEqual(self.slots(plan), [2])
        self.assertIn("牌面 18", turn_lines(plan, self.payload))
        self.assertFalse(self.adapter.check(dict(good, citations=[rule["card_source_id"]]),
                                            self.payload, sources, tactics=focus)["ok"])

    def test_pile_single_hit_needs_a_readable_count_target_and_supported_statuses(self):
        self.player.update(hp=9, block=0, energy=1, exhaust_count=4)
        self.enemy.update(hp=21)
        hand = [card("灰烬打击+"), card("打击")]
        self.assertEqual(self.context(*hand)["tactics"]["可单击解围的牌位"], [0])
        for key, value in [("statuses", [dict(name="缓慢", amount=1)]),
                           ("statuses", [dict(name="寄生物", amount=1)]),
                           ("statuses", [dict(name="难以杀灭", amount=9)]),
                           ("statuses", None), ("block", 3), ("hp", 23)]:
            before = self.enemy[key]
            self.enemy[key] = value
            self.assertNotIn("可单击解围的牌位", self.context(*hand)["tactics"])
            self.enemy[key] = before
        self.payload["enemies"].append(dict(self.enemy))
        self.assertNotIn("可单击解围的牌位", self.context(*hand)["tactics"])
        self.payload["enemies"].pop()
        for key, value in [("upgraded", None), ("cost", 2), ("cost", None), ("playable", False)]:
            self.assertNotIn("可单击解围的牌位", self.context({**hand[0], key: value}, hand[1])["tactics"])
        self.player["exhaust_count"] = None
        ctx = self.context(*hand)
        self.assertNotIn("single_hits", ctx["public_target_rules"][0])
        self.assertNotIn("可单击解围的牌位", ctx["tactics"])

    def test_slow_digit_is_percentage_not_a_number_of_cards(self):
        self.enemy.update(hp=14, statuses=[dict(name="缓慢", amount=10)])
        self.assertEqual(self.slots(self.plan(card("打击"), card("打击"), card("打击"))), [0, 1, 2])
        self.enemy["hp"] = 13
        self.assertEqual(self.slots(self.plan(card("打击"), card("打击"), card("打击"))), [0, 1])

    def test_overhead_sleep_does_not_imply_a_wake_trigger(self):
        self.enemy.update(intent="睡眠", intent_damage=None, intent_hits=None)
        self.player["exhaust_count"] = 0
        hand = [card("灰烬打击"), card("打击")]
        self.assertEqual(self.slots(self.plan(*hand)), [0, 1, "end"])
        for name in ["沉睡", "熟睡"]:
            self.enemy.update(statuses=[dict(name=name, amount=2)])
            plan = self.plan(*hand)
            self.assertEqual(self.slots(plan), [0])
            self.assertIn("苏醒", plan["boundary"])

    def test_exhaust_self_updates_the_count_once_and_stops_at_other_triggers(self):
        self.player.update(exhaust_count=1, energy=4)
        self.enemy.update(hp=12)
        plan = self.plan(card("岿然不动", 2), card("灰烬打击"), card("打击"), target=None)
        self.assertEqual(self.slots(plan), [0, 1])
        self.assertEqual(plan["steps"][1]["exhaust_count"], 2)
        self.player["statuses"] = [dict(name="黑暗之拥", amount=1)]
        plan = self.plan(card("岿然不动", 2), card("灰烬打击"), target=None)
        self.assertEqual(self.slots(plan), [0])

    def test_model_sequence_cannot_repeat_a_card_or_cross_a_random_step(self):
        self.player["exhaust_count"] = 0
        self.enemy.update(hp=70, max_hp=70)
        ctx = self.context(card("灰烬打击"), card("余烬", 2), card("打击"), card("打击"))
        def model(*slots):
            return proposal(settlement="fixed", continuation=[
                dict(card_index=i, target_index=0, settlement="fixed") for i in slots])
        for slots in [(1, 2), (0, 1), (23, 2), (2, 3, 1)]:
            plan = build_turn(ctx, model(*slots))
            self.assertEqual(self.slots(plan), [0, 1])
            self.assertEqual(plan["steps"][-1]["wait_for"], "random")
            self.assertEqual(plan["continuation_check"]["first_unused"], 3 if slots[0] == 1 else 2)
            self.assertTrue(plan["continuation_check"]["reason"])
        self.assertIn("动作可用", build_turn(ctx, model(2, 3))["continuation_check"]["reason"])
        plan = build_turn(ctx, dict(model(2), card_index=1))
        self.assertEqual(self.slots(plan), [1])
        self.assertIn("随机", plan["boundary"])
        plan = build_turn(ctx, dict(model(), settlement="random"))
        self.assertEqual(self.slots(plan), [0, 1])

    def test_model_may_put_a_new_unknown_outcome_last_without_inventing_it(self):
        ctx = self.context(card("打击"), card("破灭"), card("打击"))
        moves = [dict(card_index=1, target_index=None, settlement="draw"),
                 dict(card_index=2, target_index=0, settlement="fixed")]
        plan = build_turn(ctx, proposal(settlement="fixed", continuation=moves))
        self.assertEqual(self.slots(plan), [0, 1])
        self.assertEqual(plan["steps"][-1]["wait_for"], "effect")
        moves[0]["target_index"] = 0
        self.assertEqual(self.slots(build_turn(ctx, proposal(settlement="fixed", continuation=moves))), [0, 2])
        first = proposal(card_index=1, target_index=None, settlement="fixed", continuation=moves[1:])
        self.assertEqual(self.slots(build_turn(ctx, first)), [1])
        self.assertEqual(ctx["tactics"]["可支付的未知顶牌效果"], [1])
        self.assertIn("未知", build_turn(ctx, first)["boundary"])
        self.assertEqual(self.plan(card("破灭"), target=None)["steps"][0]["wait_for"], "effect")
        self.player["energy"] = 0
        self.assertNotIn("可支付的未知顶牌效果", self.context(card("破灭"))["tactics"])

    def test_partial_sequences_and_invalid_types_are_rejected(self):
        move = dict(card_index=1, target_index=0, settlement="fixed")
        valid = proposal(settlement="fixed", continuation=[move])
        for data in [valid, proposal()]:
            self.assertEqual(parse_proposal(json.dumps(data)), data)
        for bad in [proposal(continuation=[]), proposal(settlement="fixed"), dict(valid, settlement="go"),
                    dict(valid, continuation=[move]*30), dict(valid, continuation=[{"card_index": 2}]),
                    *[dict(valid, continuation=[dict(move, **change)]) for change in [
                        {"card_index": True}, {"target_index": False}, {"settlement": "safe"}, {"cost": 0}]]]:
            with self.assertRaises(ValueError):
                parse_proposal(json.dumps(bad))

    def test_both_backends_request_one_checked_sequence_and_archive_raw_tail_only(self):
        self.player["exhaust_count"] = 0
        ctx = self.context(card("灰烬打击"), card("打击"), card("打击"))
        schema = request_format([{"role": "system", "content": ""},
                                 {"role": "user", "content": json.dumps(ctx)}])
        self.assertIn("settlement", schema["required"])
        self.assertEqual(schema["properties"]["continuation"]["maxItems"], 2)
        with tempfile.TemporaryDirectory() as root:
            obs, client = ObservationService(Path(root)/"obs"), Client()
            task = obs.create({**recognition(), "observation": self.payload, "image_path": None})
            obs.save(task["task_id"], 0, confirm=True)
            service = AnalysisService(obs, client, local_client=client, out_dir=Path(root)/"jobs")
            client.value = proposal(settlement="fixed", continuation=[
                dict(card_index=2, target_index=0, settlement="fixed"),
                dict(card_index=999, target_index=None, settlement="choice")])
            for backend in ["local", "cloud"]:
                job = service.run(service.start(task["task_id"], backend)["analysis_id"])
                self.assertEqual(job["state"], "succeeded", job["summary"])
                self.assertIn("continuation", client.messages[-1][0]["content"])
                self.assertNotIn("continuation", job["proposal"])
                self.assertEqual(job["model_sequence"]["continuation"], client.value["continuation"])
                self.assertEqual(self.slots(job["turn_plan"]), [0, 2, 1, "end"])
                self.assertEqual(job["turn_plan"]["model_steps"], 2)
                self.assertNotIn("999", job_tip(job).title)
            self.assertEqual(len(client.messages), 2)

    def test_repeated_defense_only_until_the_gap_is_filled(self):
        self.player.update(block=0)
        turn = self.plan(card("防御"), card("防御"), card("防御"), card("打击"), target=None)
        self.assertEqual(self.slots(turn), [0, 1, 3, "end"])
        self.assertEqual([s["hand_position"] for s in turn["steps"][:-1]], [1, 1, 2])

    def test_surplus_block_only_when_every_payable_card_is_plain_defense(self):
        self.player.update(block=10)
        focus = self.context(card("防御"), card("防御+"), card("笨拙", None))["tactics"]
        self.assertEqual(focus["allowed_actions"], ["end_turn", "abstain"])
        for other in [card("耸肩无视"), card("打击"), card("打击", None), card("火焰屏障", 2)]:
            self.assertNotIn("allowed_actions", self.context(card("防御"), other)["tactics"])
        self.player.update(block=5)
        turn = self.plan(card("防御"), card("防御"), target=None)
        self.assertIn("余 2 能量", turn["note"])

    def test_free_card_after_energy_runs_out_and_no_double_payment(self):
        self.player.update(energy=1)
        turn = self.plan(card("打击"), card("愤怒+", 0), card("打击"))
        self.assertEqual(self.slots(turn), [0, 1, "end"])
        self.assertEqual([s.get("energy_after") for s in turn["steps"]], [0, 0, None])

    def test_effective_discount_uses_visible_cost_and_new_attacks_only(self):
        turn = self.plan(card("打击"), card("踩踏+", 3))
        self.assertEqual(self.slots(turn), [0, 1, "end"])
        self.assertEqual(turn["steps"][1]["cost"], 2)
        self.assertEqual(turn["steps"][1]["energy_after"], 0)

    def test_early_discounted_attack_is_rechecked_with_original_and_new_citations(self):
        self.player.update(block=0, statuses=[dict(name="荆棘", amount=3)])
        self.enemy.update(hp=220, max_hp=252, intent_damage=18, intent="攻击+增益",
                          statuses=[dict(name="易伤", amount=1), dict(name="横冲直撞", amount=150)])
        # This confirmed hand explicitly marks the unplayable slot, even without a card cache.
        self.context(dict(card("藏宝图", None), cost_marked=False, upgraded=None, playable=False), card("坚毅"),
                     card("打击"), card("踩踏+", 3), card("打击"))
        with tempfile.TemporaryDirectory() as root:
            obs, client = ObservationService(Path(root)/"obs"), Client()
            task = obs.create({**recognition(), "observation": self.payload, "image_path": None})
            obs.save(task["task_id"], 0, confirm=True)
            service = AnalysisService(obs, client, local_client=client, out_dir=Path(root)/"jobs")
            # The optional card cache can add 藏宝图 before the bundled sources.
            sources = service.inspect_knowledge(task["task_id"])["sources"]
            refs = {source["title"]: source["id"] for source in sources}
            strike, stomp = refs["【打击】STRIKE_IRONCLAD"], refs["【踩踏】STOMP"]
            client.value = proposal(card_index=3, target_index=None, reason="先用群攻。",
                                    evidence=["payload.hand[3].cost"], citations=[stomp], settlement="fixed",
                                    continuation=[dict(card_index=2, target_index=0, settlement="fixed")])
            for backend in ("cloud", "local"):
                job = service.run(service.start(task["task_id"], backend)["analysis_id"])
                self.assertEqual(job["state"], "succeeded", job["summary"])
                plan = job["turn_plan"]
                self.assertEqual(self.slots(plan), [2, 4, 3, "end"])
                self.assertEqual([s["hand_position"] for s in plan["steps"][:-1]], [3, 4, 3])
                self.assertEqual([s["cost"] for s in plan["steps"][:-1]], [1, 1, 1])
                self.assertEqual([s["energy_after"] for s in plan["steps"][:-1]], [2, 1, 0])
                self.assertEqual([plan["order_check"][k] for k in ("before", "after")], [22, 40])
                self.assertNotIn("model_steps", plan)
                self.assertEqual(job["candidate"]["card_index"], 3)
                self.assertEqual(json.loads(job["raw_response"]), client.value)
                self.assertEqual(job["proposal"]["citations"], [strike, stomp])
                self.assertEqual(job["proposal"]["target_index"], 0)
                self.assertIn("第3张 打击", job_tip(job).compact)
                self.assertIn("降费", job_tip(job).detail)

    def test_discount_compares_targets_after_group_damage_not_just_the_easy_kill(self):
        self.player.update(energy=3, block=0, statuses=[dict(name="力量", amount=1)])
        self.enemy.update(hp=7, block=0, intent="增益", intent_damage=None, intent_hits=None)
        danger = dict(self.enemy, name="甲", hp=18, intent="攻击", intent_damage=6, intent_hits=1)
        other = dict(self.enemy, name="乙", hp=17)
        hand = [card("打击"), card("踩踏", 3), card("防御")]
        for enemies in ([self.enemy, other, danger], [other, danger, self.enemy],
                        [dict(danger, name=None, hp=20), self.enemy, danger, other]):
            self.payload["enemies"] = enemies
            plan = self.plan(*hand, first=1, target=None)
            self.assertEqual(self.slots(plan), [0, 1, "end"])
            self.assertEqual(plan["steps"][0]["target_index"], enemies.index(danger))
            self.assertEqual([step["cost"] for step in plan["steps"][:2]], [1, 2])
            self.assertEqual(plan["order_check"]["after"]-plan["order_check"]["before"], 5)
        # A trigger between these two cards cannot be treated as a known outcome.
        self.payload["enemies"] = [self.enemy, dict(danger, statuses=[dict(name="寄生物", amount=1)])]
        self.assertEqual(self.slots(self.plan(*hand, first=1, target=None)), [1, "end"])

    def test_discount_replacement_keeps_required_single_hit_modifiers(self):
        self.enemy.update(hp=70, max_hp=70, statuses=[dict(name="缓慢", amount=10)])
        self.player["statuses"] = [dict(name="力量", amount=2)]
        ctx = self.context(card("踩踏+", 3), card("打击"))
        plan = build_turn(ctx, proposal(target_index=None))
        self.assertEqual(self.slots(plan), [1, 0, "end"])
        rules, sources = ctx["public_target_rules"], ctx["knowledge"]
        opener = self.adapter.reordered_opener(plan, sources, rules)
        self.assertEqual(opener["citations"], rules[1]["single_hits"][0]["citations"] + [rules[0]["card_source_id"]])
        check = self.adapter.check(opener, self.payload, sources, tactics=ctx["tactics"])
        self.assertTrue(check["ok"], check)
        self.assertEqual(check["reason_check"]["estimate"]["damage"], 8)

    def test_discount_keeps_defensive_choice_and_rechecks_alternative_on_remaining_hand(self):
        self.player.update(hp=49, block=0)
        self.enemy.update(hp=220, max_hp=252, intent_damage=18,
                          statuses=[dict(name="易伤", amount=1), dict(name="横冲直撞", amount=150)])
        hand = [card("坚毅"), card("打击"), card("踩踏+", 3), card("打击")]
        ctx = copy.deepcopy(self.context(*hand))
        plan = build_turn(ctx, proposal(card_index=1))
        self.assertEqual(self.slots(plan), [1, 3, 0])
        self.assertEqual(plan["steps"][-1]["wait_for"], "random")
        alt = plan["alternative"]
        self.assertEqual([alt[k] for k in ("card_index", "hand_position", "cost", "damage", "forgone_block")],
                         [2, 2, 1, 22, 7])
        self.assertIn("末步可改用第2张 踩踏+", turn_lines(plan, self.payload))
        self.assertNotIn("4.", turn_lines(plan, self.payload))
        tip = job_tip(dict(state="succeeded", input=dict(payload=self.payload, source={}),
                           proposal=proposal(card_index=1), turn_plan=plan), continuous=True)
        self.assertNotIn("末步可改用", tip.title)
        self.assertIn("随机消耗手牌", tip.detail)
        self.assertIn("多约22伤害，少7格挡", turn_lines(plan, self.payload, details=True))
        self.player["energy"] = 1
        self.enemy["hp"] = 202
        current = self.context(card("坚毅"), card("踩踏+", 1))
        suffix = remaining_turn(ctx, plan, current)
        self.assertEqual(self.slots(suffix), [0])
        self.assertEqual(suffix["alternative"]["card_index"], 1)
        self.assertEqual(suffix["alternative"]["damage"], 22)
        self.player["hp"] = 18
        self.assertNotIn("alternative", build_turn(current, proposal(target_index=None)))

    def test_free_hit_after_group_attack_can_fund_block_and_other_attacks(self):
        self.enemy.update(hp=59, max_hp=59, block=0, intent_damage=7, intent_hits=1)
        self.payload["enemies"].append(dict(self.enemy, hp=51, intent="增益", intent_damage=None, intent_hits=None))
        self.player.update(energy=3, block=0)
        hand = [card("打击"), card("愤怒", 0), card("邪眼"), card("踩踏", 3), card("打击")]
        for cards in (hand, hand[::-1]):
            area = cards.index(hand[3])
            ctx = self.context(*cards)
            plan = build_turn(ctx, proposal(card_index=area, target_index=None, settlement="fixed",
                                           continuation=[dict(card_index=0, target_index=0, settlement="fixed")]))
            steps = plan["steps"]
            self.assertCountEqual(self.slots(plan), [0, 1, 2, 3, 4, "end"])
            self.assertEqual([s["cost"] for s in steps[:-1]], [0, 1, 1, 0, 1])
            self.assertEqual(steps[3]["card_index"], area)
            self.assertEqual([s["energy_after"] for s in steps[:-1]], [3, 2, 1, 1, 0])
            self.assertEqual(plan["order_check"]["block_after"], 8)
            self.assertEqual(plan["order_check"]["after"], 42)
            opener = self.adapter.reordered_opener(plan, ctx["knowledge"], ctx["public_target_rules"])
            self.assertEqual(opener["card_index"], cards.index(hand[1]))
            self.assertIn(ctx["public_target_rules"][area]["card_source_id"], opener["citations"])
            self.assertTrue(self.adapter.check(opener, self.payload, ctx["knowledge"], tactics=ctx["tactics"])["ok"])

    def test_free_follow_up_cannot_delay_lethal_or_assume_an_unseen_trigger(self):
        self.player.update(energy=2, block=0)
        self.enemy.update(hp=12, block=0, intent_damage=8, intent_hits=1)
        cards = [card("踩踏", 2), card("愤怒", 0), card("防御")]
        self.assertEqual(self.slots(self.plan(*cards, target=None)), [0])
        self.enemy.update(hp=49, max_hp=49)
        self.assertEqual(self.slots(self.plan(*cards, target=None)), [1, 0, 2, "end"])
        self.player["statuses"] = [dict(name="势不可当", amount=1)]
        self.assertEqual(self.slots(self.plan(*cards, target=None)), [0, 1, "end"])

    def test_discount_uses_current_cost_and_stops_at_unknowns_and_triggers(self):
        self.player.update(energy=2, block=0)
        self.enemy.update(hp=90, max_hp=90)
        hand = [card("踩踏+", 2), card("打击"), card("打击"), card("打击")]
        plan = self.plan(*hand, target=None)
        self.assertEqual(self.slots(plan), [1, 2, 0, "end"])
        self.assertEqual(plan["steps"][2]["cost"], 0)
        for other in (card("打击", 2), card("坚毅"), dict(card("打击"), upgraded=None), card("余烬", 1)):
            self.assertEqual(self.slots(self.plan(hand[0], other, target=None)), [0, "end"])
        self.enemy["hp"] = 15
        self.assertEqual(self.slots(self.plan(*hand, target=None)), [0])
        self.enemy.update(hp=90, statuses=[dict(name="横冲直撞", amount=69)])
        self.assertNotIn("order_check", self.plan(*hand, target=None))
        self.enemy["statuses"][0]["amount"] = 84
        plan = self.plan(card("打击"), card("打击"))
        self.assertEqual(self.slots(plan), [0])
        self.assertIn("眩晕", plan["boundary"])
        self.enemy["block"] = 6
        self.assertEqual(self.slots(self.plan(card("打击"), card("打击"))), [0, 1])
        for amount in (None, 0, 90):
            self.enemy["statuses"][0]["amount"] = amount
            self.assertEqual(self.slots(self.plan(card("打击"), card("打击"))), [0])

    def test_ordering_compares_vulnerable_discount_and_strength_before_damage(self):
        self.enemy.update(hp=60, max_hp=60, intent="增益", intent_damage=None, intent_hits=None)
        ctx = self.context(card("打击+"), card("痛击", 2))
        self.assertNotIn("建议先比较的牌位", ctx["tactics"])
        # Once block is covered, playing Bash first empowers the upgraded strike.
        turn = self.plan(card("防御", 0), card("打击+"), card("痛击", 2), target=None)
        self.assertEqual(self.slots(turn), [0, 2, 1, "end"])
        turn = self.plan(card("防御", 0), card("踩踏+", 3), card("打击"), target=None)
        self.assertEqual(self.slots(turn), [0, 2, 1, "end"])
        self.assertEqual(turn["steps"][2]["cost"], 2)
        self.player.update(energy=1)
        turn = self.plan(card("防御", 0), card("燃烧"), card("打击"), target=None)
        self.assertEqual(self.slots(turn), [0, 2, "end"])
        self.enemy["statuses"] = [dict(name=None, amount=1)]
        self.player.update(energy=3)
        self.assertNotIn("建议先比较的牌位", self.context(card("打击+"), card("痛击", 2))["tactics"])

    def test_checked_plan_corrects_order_even_if_another_target_has_an_unknown_status(self):
        self.player.update(block=0, energy=3, statuses=[dict(name="荆棘", amount=3)])
        self.enemy.update(hp=3, max_hp=6, intent="添加状态牌×3", intent_damage=None, intent_hits=None,
                          statuses=[dict(name=None, amount=None), dict(name="爪牙", amount=None)])
        self.payload["enemies"].append(dict(self.enemy, hp=50, max_hp=74, intent="攻击+增益",
                                            intent_damage=8, intent_hits=1, statuses=[]))
        self.context(card("坚毅"), card("防御"), card("打击+"), card("痛击", 2), card("防御"))
        with tempfile.TemporaryDirectory() as root:
            obs, client = ObservationService(Path(root)/"obs"), Client()
            task = obs.create({**recognition(), "observation": self.payload, "image_path": None})
            obs.save(task["task_id"], 0, confirm=True)
            service = AnalysisService(obs, client, local_client=client, out_dir=Path(root)/"jobs")
            client.value = proposal(card_index=2, target_index=1, citations=["K3"], settlement="fixed",
                                    evidence=["payload.hand[2].name", "payload.enemies[1].hp"],
                                    continuation=[dict(card_index=3, target_index=1, settlement="fixed")])
            for backend in ["local", "cloud"]:
                job = service.run(service.start(task["task_id"], backend)["analysis_id"])
                self.assertEqual(job["state"], "succeeded", job["summary"])
                plan = job["turn_plan"]
                self.assertEqual(self.slots(plan), [3, 2, "end"])
                self.assertEqual([s["hand_position"] for s in plan["steps"][:2]], [4, 3])
                self.assertEqual([s["energy_after"] for s in plan["steps"][:2]], [1, 0])
                self.assertEqual([s["target_index"] for s in plan["steps"][:2]], [1, 1])
                self.assertEqual([plan["order_check"][k] for k in ("before", "after")], [17, 21])
                self.assertNotIn("model_steps", plan)
                self.assertEqual(job["candidate"]["card_index"], 2)
                self.assertEqual(json.loads(job["raw_response"]), client.value)
                self.assertEqual(job["model_sequence"]["continuation"], client.value["continuation"])
                self.assertEqual(job["proposal"]["card_index"], 3)
                self.assertEqual(job["proposal"]["citations"], ["K4"])
                self.assertIn("payload.hand[3].name", job["proposal"]["evidence"])
                self.assertTrue(job["check"]["ok"])
                self.assertIn("程序调整", job["summary"])
                self.assertNotIn("剩余41", job["summary"])
                self.assertIn("第4张 痛击 → 敌人2", job_tip(job).compact)
                self.assertIn("易伤", job_tip(job).detail)
            self.assertEqual(len(client.messages), 2)
            client.value["citations"] = ["K4"]
            blocked = service.run(service.start(task["task_id"], "local")["analysis_id"])
            self.assertEqual(blocked["state"], "blocked")
            self.assertFalse(blocked.get("turn_plan"))

    def test_order_uses_effects_not_names_and_keeps_random_or_draw_last(self):
        self.enemy.update(hp=60, max_hp=60)
        for setup, gain in [("燃烧", 2), ("预备打击", 3), ("战栗", 4), ("闪电霹雳", 4)]:
            with self.subTest(setup=setup):
                turn = self.plan(card("打击+"), card(setup))
                self.assertEqual(self.slots(turn), [1, 0, "end"])
                order = turn["order_check"]
                self.assertEqual(order["after"] - order["before"], gain)
        self.player.update(energy=5)
        for last, kind in [(card("余烬", 2), "random"), (card("耸肩无视"), "draw")]:
            turn = self.plan(card("打击+"), card("痛击", 2), last)
            self.assertEqual(self.slots(turn), [1, 0, 2])
            self.assertEqual(turn["steps"][-1]["wait_for"], kind)
            self.assertEqual(turn["order_check"]["after"], 21)
        self.assertEqual(self.slots(self.plan(card("余烬", 2), card("痛击", 2), card("打击"))), [0])

    def test_reorder_keeps_each_target_and_recalculates_discounted_costs(self):
        self.enemy.update(hp=60, max_hp=60, statuses=[])
        self.payload["enemies"].append(dict(self.enemy, hp=51))
        self.player.update(block=20)
        ctx = self.context(card("打击"), card("痛击", 2), card("坚毅"))
        move = dict(card_index=1, target_index=1, settlement="fixed")
        plan = build_turn(ctx, proposal(target_index=0, settlement="fixed", continuation=[move]))
        self.assertEqual(self.slots(plan), [0, 1, "end"])
        self.assertEqual([s["target_index"] for s in plan["steps"][:2]], [0, 1])
        self.assertNotIn("order_check", plan)
        self.payload["enemies"].pop()
        self.player.update(energy=4)
        plan = self.plan(card("打击"), card("踩踏+", 3), card("燃烧"))
        self.assertEqual(self.slots(plan), [2, 0, 1, "end"])
        self.assertEqual([s["cost"] for s in plan["steps"][:3]], [1, 1, 2])
        self.assertEqual(plan["steps"][2]["energy_after"], 0)

    def test_no_order_override_on_ties_unknown_effects_or_invalid_targets(self):
        cards = [card("打击+"), card("痛击", 2)]
        for state, amount in [("易伤", 1), ("人工制品", 1), ("难以杀灭", 9), ("振翅", 2), (None, None)]:
            with self.subTest(status=state):
                self.enemy.update(statuses=[dict(name=state, amount=amount)])
                self.assertNotIn("order_check", self.plan(*cards))
        self.enemy.update(statuses=[])
        self.assertNotIn("order_check", self.plan(dict(card("打击"), upgraded=None), cards[1]))
        self.assertNotIn("order_check", self.plan(*cards, first=1))
        self.enemy.update(hp=9)
        self.assertEqual(self.slots(self.plan(*cards)), [0])
        self.enemy.update(hp=20)
        turn = self.plan(*cards)
        self.assertEqual(self.slots(turn), [1, 0])
        self.assertEqual(turn["order_check"]["after"], 20)
        self.assertIn("清空", turn["boundary"])
        self.enemy.update(hp=19, statuses=[dict(name="寄生物", amount=1)])
        self.assertNotIn("order_check", self.plan(*cards))
        self.enemy.update(hp=50, statuses=[])
        self.player.update(energy=2)
        self.assertEqual(self.slots(self.plan(*cards)), [0, "end"])

    def test_checked_numeric_opener_and_direct_group_hit_have_separate_evidence(self):
        self.player.update(block=0, statuses=[dict(name="荆棘", amount=3)])
        self.enemy.update(name="墨宝", hp=15, intent_damage=1, intent_hits=3,
                          statuses=[dict(name="虚弱", amount=1)])
        self.payload["enemies"].insert(0, dict(self.enemy, name=None, hp=10))
        self.payload["enemies"].append(dict(self.enemy, hp=12))
        self.context(card("打击+"), card("笨拙", None), card("踩踏+", 3), card("防御"), card("打击"))
        with tempfile.TemporaryDirectory() as root:
            obs, client = ObservationService(Path(root)/"obs"), Client()
            service = AnalysisService(obs, client, local_client=client, out_dir=Path(root)/"jobs")
            client.value = proposal(target_index=1, reason="优先针对墨宝（血量15）施压，利用升级后的打击+造成9点伤害。")

            def run():
                task = obs.create({**recognition(), "observation": self.payload, "image_path": None})
                obs.save(task["task_id"], 0, confirm=True)
                return service.run(service.start(task["task_id"], "local")["analysis_id"])

            job = run()
            self.assertEqual(job["state"], "succeeded", job["summary"])
            self.assertEqual(job["candidate"], client.value)
            self.assertEqual(job["candidate_check"]["reason_check"]["estimate"]["damage"], 9)
            self.assertEqual(self.slots(job["turn_plan"]), [2])
            self.assertEqual(job["turn_plan"]["order_check"]["original_slots"], [0, 2])
            step = job["turn_plan"]["steps"][0]
            self.assertEqual((step["hand_position"], step["cost"], step["energy_after"]), (3, 3, 0))
            self.assertEqual(job["proposal"]["citations"], ["K3"])
            self.assertIsNone(job["proposal"]["target_index"])
            self.assertIsNone(job["check"]["reason_check"]["estimate"])
            self.assertNotIn("打击+", job["summary"])
            self.assertEqual(job_tip(job).compact, "第3张 踩踏+")
            self.assertIn("群攻", job_tip(job).detail)

            self.enemy["block"] = 1
            self.assertEqual(run()["state"], "blocked")  # No verified single-hit estimate.
            self.enemy.update(block=0, hp=16)
            job = run()
            self.assertEqual(self.slots(job["turn_plan"]), [0, 2])
            self.assertEqual(job["turn_plan"]["steps"][1]["cost"], 2)
            self.assertIn("估算", job["proposal"]["reason"])
            self.assertNotIn("血量15", job["summary"])
            self.assertEqual(job["candidate"], client.value)
            self.assertEqual(len(client.messages), 3)

    def test_group_hit_cannot_skip_needed_damage_discount_or_death_trigger(self):
        self.enemy.update(hp=15, block=1)
        other = dict(self.enemy, hp=11, block=0)
        self.payload["enemies"].append(other)
        hand = [card("打击", 0), card("踩踏+", 3)]
        self.assertEqual(self.slots(self.plan(*hand)), [0, 1])
        self.enemy["block"] = 0
        self.player["energy"] = 2
        self.assertEqual(self.slots(self.plan(*hand)), [0, 1])
        self.player["energy"] = 3
        self.assertEqual(self.slots(self.plan(*hand)), [1])
        other["statuses"] = [dict(name="寄生物", amount=1)]
        plan = self.plan(*hand)
        self.assertEqual(self.slots(plan), [0, 1])
        self.assertIn("召唤", plan["boundary"])

    def test_stunned_group_compares_discount_and_selects_the_target_that_survives_area_damage(self):
        self.enemy.update(hp=17, block=0, intent="眩晕", intent_damage=None, intent_hits=None)
        self.payload["enemies"].append(dict(self.enemy, hp=12))
        for target in [0, 1]:
            ctx = self.context(card("踩踏+", 3), card("打击"), card("防御"))
            self.assertNotIn("部分意图或攻击数字未知", ctx["tactics"])
            self.assertNotIn("已知攻击意图合计", ctx["tactics"])
            self.assertNotIn("建议先比较的牌位", ctx["tactics"])
            self.assertNotIn("首步参考", ctx["tactics"])
            turn = build_turn(ctx, proposal(card_index=1, target_index=target))
            self.assertEqual(self.slots(turn), [1, 0])
            self.assertEqual(turn["steps"][1]["cost"], 2)
            self.assertIn("清空", turn["boundary"])
            self.payload["enemies"].reverse()

    def test_ordering_can_defeat_a_threat_before_paying_for_surplus_defense(self):
        self.enemy.update(hp=12, block=0)
        self.player.update(block=0, energy=2)
        turn = self.plan(card("燃烧", 0), card("防御"), card("打击"), card("打击"), target=None)
        self.assertEqual(self.slots(turn), [0, 2, 3])
        self.assertIn("清空", turn["boundary"])

    def test_no_play_after_last_target_or_when_damage_modifiers_unreliable(self):
        self.enemy.update(hp=7)
        turn = self.plan(card("打击+"), card("打击"))
        self.assertEqual(self.slots(turn), [0])
        self.assertIn("清空", turn["boundary"])
        self.enemy["statuses"] = [{"name": "荆棘", "amount": 2}]
        turn = self.plan(card("打击"), card("打击"))
        self.assertEqual(self.slots(turn), [0])
        self.assertIn("受击", turn["boundary"])

    def test_death_trigger_allows_followups_until_lethal_with_actual_status_rules(self):
        self.player.update(block=0, statuses=[dict(name="荆棘", amount=3)])
        self.enemy.update(hp=58, max_hp=61, intent="添加状态牌×3", intent_hits=None, intent_damage=None,
                          statuses=[dict(name="寄生物", amount=None), dict(name="虚弱", amount=1)])
        turn = self.plan(card("坚毅"), card("痛击", 2), card("黑暗之拥", 2), card("打击"),
                         card("防御"), card("笨拙", None), card("防御+"), first=1)
        self.assertEqual(self.slots(turn), [1, 3, "end"])
        self.assertEqual([s["hand_position"] for s in turn["steps"][:-1]], [2, 3])
        self.assertEqual(turn["steps"][1]["energy_after"], 0)
        self.enemy.update(hp=38, intent="攻击", intent_hits=4, intent_damage=4)
        self.enemy["statuses"][1]["name"] = "易伤"
        hand = [card("打击") for _ in range(4)] + [card("余烬", 2)]
        turn = self.plan(*hand)
        self.assertEqual(self.slots(turn), [0, 4])
        self.assertEqual(turn["steps"][1]["hand_position"], 4)
        self.assertEqual(turn["steps"][1]["target_index"], 0)
        self.assertEqual(turn["steps"][1]["energy_after_payment"], 0)
        self.assertEqual(turn["steps"][1]["wait_for"], "random")
        self.assertIn("随机消耗手牌", turn["boundary"])
        self.enemy.update(hp=18)
        turn = self.plan(*hand)
        self.assertEqual(self.slots(turn), [0, 1])
        self.assertIn("召唤", turn["boundary"])
        self.enemy["statuses"][1]["name"] = None
        self.assertIn("受击", self.plan(*hand)["boundary"])

    def test_unknown_upgrade_continues_only_if_both_attack_values_leave_a_valid_target(self):
        cards = [dict(card("打击"), upgraded=None) for _ in range(3)]
        self.enemy.update(hp=14, block=0)
        turn = self.plan(*cards)
        self.assertEqual(self.slots(turn), [0, 1])
        self.assertIn("可能已离场", turn["boundary"])
        self.enemy.update(hp=8, block=0)
        self.assertEqual(self.slots(self.plan(*cards)), [0])
        self.enemy.update(hp=30, block=0)
        self.assertEqual(self.slots(self.plan(*cards)), [0, 1, 2, "end"])
        self.assertTrue(all(c["upgraded"] is None for c in cards))

    def test_block_absorbs_first_hit_and_strength_is_applied_only_once(self):
        self.enemy.update(hp=8, block=4)
        self.player["statuses"] = [{"name": "力量", "amount": 3}]
        turn = self.plan(card("打击"), card("打击"), card("打击"))
        self.assertEqual(self.slots(turn), [0, 1])
        self.assertIn("清空", turn["boundary"])

    def test_safely_applies_energy_gain_but_does_not_spend_health_implicitly(self):
        self.player.update(energy=1)
        turn = self.plan(card("放血", 0), card("痛击", 2), card("打击"), target=None)
        self.assertEqual(self.slots(turn), [0, 1, 2, "end"])
        self.assertEqual(turn["steps"][0]["energy_after"], 3)
        self.player.update(hp=1)
        turn = self.plan(card("打击"), card("放血", 0))
        self.assertEqual(self.slots(turn), [0])
        self.assertIn("风险", turn["boundary"])

    def test_conditional_refund_needs_an_earlier_exhaust_in_the_same_sequence(self):
        self.player.update(energy=1)
        for pile in (0, 2, None):
            self.player["exhaust_count"] = pile
            turn = self.plan(card("被遗忘的仪式"), card("痛击", 2), target=None)
            self.assertEqual(self.slots(turn), [0])
            self.assertIn("此前是否消耗", turn["boundary"])
            self.assertEqual(turn["steps"][0]["energy_after_payment"], 0)
            self.assertNotIn("energy_after", turn["steps"][0])
            self.assertEqual(turn["steps"][0]["wait_for"], "effect")
        self.player["energy"] = 2
        turn = self.plan(card("打击"), card("被遗忘的仪式"), card("痛击", 2))
        self.assertEqual(self.slots(turn), [0])
        self.assertIn("消耗过牌", turn["boundary"])
        self.assertNotIn("生命代价", turn["boundary"])

    def test_random_actions_are_terminal_and_targets_are_not_invented(self):
        self.enemy.update(hp=45, max_hp=45)
        self.payload["enemies"].append(dict(self.enemy, hp=22, intent_damage=3))
        for name, cost, target in [("坚毅", 1, None), ("余烬", 2, 0), ("飞剑回旋镖", 1, None)]:
            with self.subTest(name=name):
                turn = self.plan(card("打击"), card(name, cost))
                self.assertEqual(self.slots(turn), [0, 1])
                step = turn["steps"][-1]
                self.assertEqual(step["target_index"], target)
                self.assertEqual(step["hand_position"], 1)
                self.assertEqual(step["wait_for"], "random")
                self.assertIn("随机", turn["boundary"])
                self.assertNotIn("energy_after", step)
                first = self.plan(card(name, cost), card("打击"), card("愤怒", 0), target=target)
                self.assertEqual(self.slots(first), [0])
                self.assertEqual(first["steps"][0]["energy_after_payment"], 3-cost)
                self.assertNotIn("结束回合", turn_lines(first, self.payload))

    def test_random_last_still_respects_payment_rules_and_surviving_targets(self):
        self.enemy.update(hp=4)
        self.payload["enemies"].append(dict(self.enemy, hp=22, intent_damage=3))
        turn = self.plan(card("打击"), card("余烬", 2), card("余烬+", 2))
        self.assertEqual(self.slots(turn), [0, 2])
        self.assertEqual(turn["steps"][-1]["target_index"], 1)
        for skipped in [card("余烬", 3), card("余烬", None), dict(card("余烬"), playable=False),
                        dict(card("余烬"), cost_marked=False)]:
            turn = self.plan(card("打击"), skipped)
            self.assertEqual([s["card_index"] for s in turn["steps"] if s["action"] == "play_card"], [0])

    def test_random_target_hint_preserves_a_payable_deterministic_opener(self):
        self.player.update(energy=2)
        self.payload["enemies"].append(dict(self.enemy, hp=20))
        ctx = self.context(card("飞剑回旋镖"), card("打击"))
        self.assertEqual(ctx["tactics"]["随机目标牌位"], [0])
        self.assertNotIn("建议先比较的牌位", ctx["tactics"])
        self.assertEqual(ctx["public_target_rules"][0]["allowed_target_indices"], [None])
        turn = build_turn(ctx, proposal(card_index=1))
        self.assertEqual(self.slots(turn), [1, 0])
        self.assertIsNone(turn["steps"][-1]["target_index"])
        self.assertNotIn("随机目标牌位", self.context(card("余烬", 2))["tactics"])

    def test_one_fixed_attack_can_leave_the_second_enemy_for_random_exhaust_card(self):
        self.enemy.update(hp=21)
        self.payload["enemies"].append(dict(self.enemy, hp=2, intent="增益", intent_damage=None, intent_hits=None))
        ctx = self.context(card("打击"), card("余烬+", 2))
        self.assertNotIn("首步参考", ctx["tactics"])
        turn = build_turn(ctx, proposal(target_index=1))
        self.assertEqual([s["target_index"] for s in turn["steps"]], [1, 0])
        self.assertEqual(turn["steps"][-1]["wait_for"], "random")

    def test_matching_prefix_reindexes_the_surviving_enemy_but_never_passes_a_random_step(self):
        self.enemy.update(hp=3)
        self.payload["enemies"].append(dict(self.enemy, hp=25, intent_damage=7))
        initial = copy.deepcopy(self.context(card("打击"), card("余烬", 2), card("打击")))
        plan = build_turn(initial, proposal())
        self.assertEqual(self.slots(plan), [0, 1])
        self.assertEqual(plan["steps"][1]["target_index"], 1)
        self.payload["enemies"].pop(0)
        self.player["energy"] -= 1
        actual = self.context(card("余烬", 2), card("打击"))
        before = copy.deepcopy(actual)
        rest = remaining_turn(initial, plan, actual)
        self.assertEqual(actual, before)
        self.assertEqual(self.slots(rest), [0])
        self.assertEqual(rest["steps"][0]["target_index"], 0)
        self.assertEqual(rest["steps"][0]["source_id"], "K1")
        self.assertEqual(rest["steps"][0]["wait_for"], "random")
        self.assertIsNone(remaining_turn(initial, plan, self.context(card("打击"))))

    def test_different_state_does_not_suppress_a_fresh_decision(self):
        initial = copy.deepcopy(self.context(card("打击"), card("余烬", 2), card("打击")))
        plan = build_turn(initial, proposal())
        self.enemy["hp"] -= 6
        self.player["energy"] -= 1
        actual = self.context(card("余烬", 2), card("打击"))
        self.assertIsNotNone(remaining_turn(initial, plan, actual))
        for path, value in [(("turn",), 3), (("player","energy"), 1), (("player","block"), 10),
                            (("hand",0,"cost"), 1), (("hand",1,"upgraded"), True),
                            (("enemies",0,"hp"), 15), (("enemies",0,"intent_damage"), 4),
                            (("enemies",0,"statuses"), [dict(name="易伤", amount=1)])]:
            with self.subTest(path=path):
                changed = copy.deepcopy(actual)
                row = changed["visual_observation"]
                for key in path[:-1]:
                    row = row[key]
                row[path[-1]] = value
                self.assertIsNone(remaining_turn(initial, plan, changed))
        self.assertIsNone(remaining_turn(initial, plan, self.context(card("打击"), card("余烬", 2))))

    def test_trigger_after_power_and_block_or_draw_is_the_last_step(self):
        self.player["statuses"] = [{"name": "势不可当", "amount": 6}]
        turn = self.plan(card("打击"), card("防御"), card("铁斩波"))
        self.assertEqual(self.slots(turn), [0, 2])
        self.assertIn("随机攻击", turn["boundary"])
        self.assertEqual(turn["steps"][-1]["target_index"], 0)
        self.player.update(statuses=[], energy=4)
        turn = self.plan(card("势不可当", 2), card("耸肩无视"), card("防御"), target=None)
        self.assertEqual(self.slots(turn), [0, 1])
        self.assertEqual(turn["steps"][-1]["wait_for"], "random")
        self.assertIn("随机攻击", turn["boundary"])
        self.assertIn("抽牌", turn["boundary"])
        self.assertEqual(self.player["statuses"], [])

    def test_delayed_draw_trigger_draws_nothing_until_a_draw_step(self):
        self.player.update(energy=4, block=0)
        self.enemy.update(intent="添加状态牌×2", intent_damage=None, intent_hits=None, hp=26)
        for power in (card("地狱狂徒", 2), card("地狱狂徒+")):
            turn = self.plan(power, card("打击"), card("耸肩无视"), target=None)
            self.assertEqual(self.slots(turn), [0, 1, 2])
            self.assertEqual([v.get("wait_for") for v in turn["steps"]], [None, None, "draw"])
        self.player.update(energy=3)
        cards = [card("打击"), card("地狱狂徒", 2), card("打击"), card("黏液")]
        self.assertEqual(self.slots(self.plan(*cards)), [0, 1, "end"])
        self.enemy.update(hp=12)
        self.assertEqual(self.slots(self.plan(*cards)), [0, 2])
        self.player["statuses"] = [dict(name="地狱狂徒", amount=None)]
        ctx = self.context(*cards)
        self.assertEqual(len([r for r in ctx["knowledge"] if "地狱狂徒" in r["title"]]), 2)
        self.assertEqual(self.slots(self.plan(card("打击"), card("防御"))), [0, "end"])

    def test_bash_adds_vulnerable_after_the_hit_and_requires_correct_numbers(self):
        self.enemy.update(hp=40)
        ctx = self.context(card("痛击", 2), card("打击"))
        self.assertEqual(ctx["public_target_rules"][0]["single_hits"][0]["hp_after"], 32)
        trial = _Turn(ctx)
        self.assertFalse(trial.advance(0, 0))
        self.assertFalse(trial.advance(1, 0))
        self.assertEqual(trial.health, [23])
        for index, number, expected in ((0,8,True), (0,12,False), (1,6,False)):
            value = proposal(card_index=index, citations=[f"K{index+1}"],
                             reason=f"利用{self.payload['hand'][index]['name']}造成{number}点伤害并施加易伤。")
            result = self.adapter.check(value, self.payload, ctx["knowledge"], tactics=ctx["tactics"])
            self.assertEqual(result["ok"], expected)

    def test_infested_only_triggers_on_death_and_does_not_change_bash_damage(self):
        self.enemy.update(name="目标", hp=64, max_hp=64, statuses=[dict(name="寄生物", amount=None)],
                          intent="添加状态牌×3", intent_damage=None, intent_hits=None)
        self.player.update(energy=3, block=0, exhaust_count=0)
        ctx = self.context(card("防御"), card("愧疚", None), card("打击"), card("被遗忘的仪式"), card("痛击", 2))
        reason = "优先针对敌人添加状态牌×3的意图施压，痛击可造成8点伤害并附加易伤。"
        value = proposal(card_index=4, citations=["K5"], reason=reason,
                         evidence=["payload.player.energy", "payload.hand[4].name", "payload.hand[4].cost",
                                   "payload.enemies[0].intent"])

        def check(proposal, sources=None):
            return self.adapter.check(proposal, self.payload, sources or ctx["knowledge"], tactics=ctx["tactics"])

        verified = check(value)
        self.assertTrue(verified["ok"], verified)
        hit = verified["reason_check"]["estimate"]
        self.assertEqual((hit["damage"], hit["hp_after"], hit["vulnerable_stacks"]), (8, 56, 2))
        self.assertIn("再施加易伤", verified["reason_check"]["checked_reason"])
        self.assertNotIn("施压", verified["reason_check"]["checked_reason"])
        self.assertNotIn("施压", system_prompt(ctx["tactics"], automatic=True))
        self.assertEqual(self.slots(build_turn(ctx, value)), [4, 2, "end"])
        detailed = "消耗2点能量对敌人造成8点伤害，降低其血量并施加易伤，为后续回合输出创造优势"
        self.assertTrue(check(dict(value, reason=detailed))["ok"])
        self.assertTrue(check(dict(value, reason="花费2费对敌人1造成8点伤害。"))["ok"])
        self.assertIn("费用不符", check(dict(value, reason="花费1费对敌人1造成8点伤害。"))["errors"][0])
        self.assertIn("目标", check(dict(value, reason="花费2费对敌人2造成8点伤害。"))["errors"][0])
        for bad in (detailed.replace("2点能量", "1点能量"), detailed.replace("8点", "9点"),
                    detailed.replace("对敌人", "对敌人2"), detailed.replace("对敌人", "对玩家"),
                    detailed.replace("易伤", "虚弱"), detailed + "，直接击杀敌人。"):
            self.assertFalse(check(dict(value, reason=bad))["ok"], bad)
        for changed in (dict(reason=reason.replace("8点", "12点")), dict(citations=["K3"]),
                        dict(reason="打击可造成8点伤害并附加易伤。"),
                        dict(card_index=2, citations=["K3"], reason="打击可造成6点伤害并附加易伤。")):
            self.assertFalse(check(dict(value, **changed))["ok"])
        missing = check(value, [s for s in ctx["knowledge"] if "INFESTED" not in s["title"]])
        self.assertIn("寄生物", missing["errors"][0])
        self.enemy["statuses"].append(dict(name="未知状态", amount=None))
        unsupported = check(value)
        self.assertIn("未知状态", unsupported["errors"][0])
        self.assertIsNone(unsupported["reason_check"]["estimate"])
        self.enemy["statuses"].pop()
        self.enemy["hp"] = 8
        self.assertIn("召唤", check(value)["errors"][0])
        lethal = self.context(card("痛击", 2), card("打击"))
        self.assertNotIn("single_hits", lethal["public_target_rules"][0])
        plan = build_turn(lethal, proposal())
        self.assertIn("召唤", plan["boundary"])
        self.assertEqual(self.slots(plan), [0])

    def test_verified_hit_keeps_action_when_model_prose_misreads_intent(self):
        self.enemy.update(name="目标", hp=64, max_hp=64, statuses=[dict(name="寄生物", amount=None)],
                          intent="添加状态牌×3", intent_damage=None, intent_hits=None)
        self.player.update(energy=3, block=0)
        self.payload["hand"] = [card("痛击", 2), card("打击")]
        with tempfile.TemporaryDirectory() as root:
            obs, client = ObservationService(Path(root)/"obs"), Client()
            service = AnalysisService(obs, client, local_client=client, out_dir=Path(root)/"jobs")
            task = obs.create({**recognition(), "observation": self.payload, "image_path": None})
            obs.save(task["task_id"], 0, confirm=True)
            client.value = proposal(reason="痛击消耗2点能量对敌人造成8点伤害，符合当前回合攻击意图",
                                    evidence=["payload.hand[0].cost", "payload.enemies[0].intent"])
            def run():
                return service.run(service.start(task["task_id"], "local")["analysis_id"])
            job = run()
            self.assertEqual(job["state"], "succeeded", job["summary"])
            self.assertEqual(self.slots(job["turn_plan"]), [0, 1, "end"])
            self.assertEqual(job["candidate"], client.value)
            self.assertTrue(job["program_reason"])
            self.assertFalse(job["candidate_check"]["ok"])
            self.assertNotIn("符合当前回合攻击意图", job["summary"])
            self.assertIn("8点伤害", job["proposal"]["reason"])
            for change in [dict(target_index=3), dict(citations=["K2"]), dict(evidence=["payload.missing"])]:
                client.value = proposal(reason="符合当前回合攻击意图", **change)
                self.assertEqual(run()["state"], "blocked")

    def test_clear_claim_is_scoped_to_the_target_and_hit_keeps_attack_pressure(self):
        self.enemy["hp"] = 8
        self.payload["enemies"].append(dict(self.enemy, hp=20))
        ctx = self.context(card("痛击", 2), card("打击"))
        for index, text, expected in [(0, "利用痛击清场。", "其他敌人仍需处理"),
                      (1, "直接攻击以消除当前攻击压力。", "仍需应对其攻击"),
                      (1, "先对敌人造成直接伤害，缓解当前攻击压力。", "仍需应对其攻击")]:
            value = proposal(card_index=index, citations=[f"K{index+1}"], reason=text,
                             evidence=["payload.enemies[0].intent"])
            result = self.adapter.check(value, self.payload, ctx["knowledge"], tactics=ctx["tactics"])
            self.assertTrue(result["ok"])
            self.assertIn(expected, result["reason_check"]["checked_reason"])
            self.assertEqual(value["reason"], text)

    def test_a_future_turn_trigger_is_distinct_from_an_immediate_random_effect(self):
        # Supply the power text explicitly so the optional full catalogue is not needed.
        ctx = self.context(card("燃烧+"), card("打击"), card("飞剑回旋镖"))
        ctx["visual_observation"]["hand"][0] = card("好勇斗狠+")
        ctx["public_target_rules"][0].update(id="AGGRESSION", name="好勇斗狠+")
        ctx["knowledge"][0].update(title="【好勇斗狠】AGGRESSION", text=(
            '- 基本：类型 能力\n- 效果：在你的回合开始时，将你弃牌堆的一张随机攻击牌放入你的手牌并将其升级。'
            '\n- 升级：{"add_innate": true}'))
        turn = build_turn(ctx, proposal(target_index=None))
        self.assertEqual(self.slots(turn), [0, 1, 2])
        self.assertEqual([s.get("wait_for") for s in turn["steps"]], [None, None, "random"])
        self.assertIn("随机选择", turn["boundary"])

    def test_variable_cost_random_target_does_not_invent_an_energy_balance(self):
        # Simulate a changed cost with a bundled random-target rule.
        ctx = self.context(card("打击"), card("飞剑回旋镖", "X"))
        plan = build_turn(ctx, proposal())
        self.assertEqual(self.slots(plan), [0, 1])
        last = plan["steps"][-1]
        self.assertEqual(last["wait_for"], "random")
        self.assertIsNone(last["target_index"])
        self.assertNotIn("energy_after_payment", last)

    def test_unknown_upgrade_only_uses_randomness_shared_by_both_versions(self):
        unknown = dict(card("余烬", 2), upgraded=None)
        turn = self.plan(card("打击"), unknown)
        self.assertEqual(self.slots(turn), [0, 1])
        self.assertEqual(turn["steps"][1]["wait_for"], "random")
        self.assertNotIn("随机牌位", self.context(dict(card("坚毅"), upgraded=None))["tactics"])

    def test_draw_and_unresolved_choice_end_the_chain(self):
        for name in ("耸肩无视", "坚毅+"):
            turn = self.plan(card(name), card("打击"), target=None)
            self.assertEqual(bool(turn["steps"][0].get("needs_choice")), name == "坚毅+")
            self.assertEqual(self.slots(turn), [0])
            self.assertTrue(turn["boundary"])
            self.assertNotIn("随机", turn["boundary"])

    def test_self_exhaust_updates_the_pile_and_ash_only_reads_it(self):
        self.enemy.update(hp=196, max_hp=252, intent_damage=20,
                          statuses=[dict(name="横冲直撞", amount=150), dict(name="力量", amount=2)])
        self.player.update(block=0, exhaust_count=1)
        plan = self.plan(card("打击"), card("防御"), card("防御+"), card("战栗"),
                         card("笨拙", None), first=3)
        self.assertEqual(self.slots(plan), [3, 2, 1, "end"])
        plan = self.plan(card("战栗"), card("灰烬打击"), card("灰烬打击"))
        self.assertEqual(self.slots(plan), [0, 1, 2, "end"])
        self.assertEqual([s.get("exhaust_count") for s in plan["steps"]], [None, 2, 2, None])
        self.assertFalse(any(s.get("wait_for") for s in plan["steps"]))
        self.assertEqual(self.player["exhaust_count"], 1)
        self.enemy["statuses"][0]["name"] = None
        self.assertIn("目标状态", self.plan(card("战栗"), card("打击"))["boundary"])

    def test_stun_threshold_beats_upgrade_and_has_a_checked_alternative(self):
        self.player.update(hp=31, block=0, exhaust_count=3)
        self.enemy.update(hp=190, max_hp=252, intent_damage=22, intent="攻击+增益",
                          statuses=[dict(name="横冲直撞", amount=150), dict(name="力量", amount=4),
                                    dict(name="易伤", amount=2)])
        cards = [card("余烬", 2), card("武装"), card("打击"), card("打击"), card("灰烬打击")]
        ctx = self.context(*cards)
        self.assertNotIn("建议先比较的牌位", ctx["tactics"])
        plan = self.plan(*cards, first=4)
        self.assertEqual(self.slots(plan), [4, 2, 3])
        self.assertEqual(plan["steps"][-1]["stun_threshold"], 150)
        self.assertIn("眩晕", plan["boundary"])
        self.assertIn("武装升级「灰烬打击」 → 灰烬打击+ → 打击", turn_lines(plan, self.payload))
        self.player["hp"] = 15
        self.assertNotIn("upgrade_alternative", self.plan(*cards, first=4))
        self.enemy["hp"] = 168
        self.player["energy"] = 2
        self.assertEqual(self.slots(self.plan(*cards[:-1], first=2)), [2, 3])
        guard = self.plan(*cards[:-1], first=1, target=None)
        self.assertEqual(self.slots(guard), [1, 2, "end"])
        self.assertEqual(guard["steps"][0]["upgrade_index"], 2)
        self.assertEqual(guard["steps"][1]["play_by_name"], "打击+")

    def test_free_stun_prioritizes_the_upgraded_copy_and_shows_one_line_of_play(self):
        self.player.update(hp=14, block=0, energy=3, statuses=[dict(name="荆棘", amount=3)])
        self.enemy.update(hp=151, max_hp=252, intent_damage=24, intent="攻击+增益",
                          statuses=[dict(name="横冲直撞", amount=150), dict(name="力量", amount=6)])
        cards = [card("防御"), card("武装"), card("打击"), card("打击"), card("愤怒", 0)]
        ctx = self.context(*cards)
        self.assertNotIn("建议先比较的牌位", ctx["tactics"])
        for first in range(len(cards)):
            with self.subTest(first=first):
                plan = self.plan(*cards, first=first, target=None if first < 2 else 0)
                self.assertEqual(self.slots(plan), [1, 4])
                self.assertEqual(plan["steps"][0]["upgrade_index"], 4)
                self.assertEqual(plan["steps"][-1]["stun_threshold"], 150)
                self.assertEqual(plan["steps"][-1]["play_by_name"], "愤怒+")
                self.assertEqual([s["play_by_name"] for s in plan["if_stunned"]], ["打击", "打击"])
                self.assertEqual([s["energy_after"] for s in plan["steps"] + plan["if_stunned"]], [2, 2, 1, 0])
                self.assertNotIn("copy_alternative", plan)
                if first != 1:
                    opener = self.adapter.reordered_opener(plan, ctx["knowledge"], ctx["public_target_rules"])
                    self.assertTrue(self.adapter.check(opener, self.payload, ctx["knowledge"], tactics=ctx["tactics"])["ok"])
        tip = job_tip(dict(state="succeeded", input=dict(payload=self.payload, source={}),
                           proposal=proposal(card_index=1, target_index=None), turn_plan=plan), continuous=True)
        self.assertEqual(tip.title, "第 2 张  武装（升愤怒） → 愤怒+\n若已眩晕，再打 打击 ×2")
        self.assertEqual(tip.compact, "第2张 武装 → 升级愤怒")
        self.assertEqual(tip.auto_hold, "需要手动选牌")
        self.assertIn("手动出「武装」", tip.detail)
        self.assertNotIn("结束回合", tip.title)
        self.assertEqual(self.enemy["intent_damage"], 24)
        self.assertEqual(self.enemy["statuses"][1]["amount"], 6)

    def test_upgrade_copy_preference_cannot_change_kill_or_survival_thresholds(self):
        cards = [card("武装"), card("打击"), card("愤怒", 0), card("打击")]
        self.player.update(hp=14, energy=3, block=0)
        self.enemy.update(hp=22, max_hp=60, intent="增益", intent_damage=None, intent_hits=None)
        plan = self.plan(*cards, target=None)
        self.assertEqual(plan["steps"][0]["upgrade_index"], 2)
        self.assertEqual(self.slots(plan)[-1], "end")
        self.enemy["hp"] = 21
        plan = self.plan(*cards, target=None)
        self.assertEqual(plan["steps"][0]["upgrade_index"], 1)
        self.assertEqual(plan["steps"][1]["play_by_name"], "打击+")
        self.assertIn("清空", plan["boundary"])
        self.enemy.update(hp=60, intent="攻击", intent_damage=26, intent_hits=1)
        plan = self.plan(card("武装"), card("防御"), card("愤怒", 0), target=None)
        self.assertEqual(plan["steps"][0]["upgrade_index"], 1)
        self.assertIn("防御+", [s.get("play_by_name") for s in plan["steps"]])

    def test_player_ringing_checks_one_defense_against_the_full_intent_both_backends(self):
        self.player.update(hp=14, energy=3, block=0, statuses=[dict(name="荆棘", amount=3),
                                                           dict(name="昏眩", amount=None)])
        self.enemy.update(hp=105, max_hp=252, intent_damage=15, statuses=[dict(name="易伤", amount=1)])
        cards = [card("防御"), card("坚毅"), card("打击"), card("打击"), card("防御")]
        ctx = self.context(*cards)
        self.assertNotIn("分段决策", ctx["tactics"])
        self.assertEqual(ctx["tactics"]["本回合出牌上限"], 1)
        self.assertEqual(ctx["tactics"]["单牌应对"]["card_index"], 1)
        self.assertNotIn("建议先比较的牌位", ctx["tactics"])
        self.assertEqual(ctx["tactics"]["出牌上限依据"], "K5")
        for first in range(len(cards)):
            plan = self.plan(*cards, first=first, target=0 if first in (2, 3) else None)
            self.assertEqual(self.slots(plan), [1])
            self.assertEqual(plan["block_gain"], 7)
            self.assertEqual(plan["steps"][0]["wait_for"], "random")
            self.assertNotIn("alternative", plan)
        with tempfile.TemporaryDirectory() as root:
            obs, client = ObservationService(Path(root)/"obs"), Client()
            task = obs.create({**recognition(), "observation": self.payload, "image_path": None})
            obs.save(task["task_id"], 0, confirm=True)
            service = AnalysisService(obs, client, local_client=client, out_dir=Path(root)/"jobs")
            client.value = proposal(card_index=2, reason="优先针对敌人当前攻击意图施压。",
                                    evidence=["payload.enemies[0].intent", "payload.hand[2].name"],
                                    citations=["K3"], settlement="fixed",
                                    continuation=[dict(card_index=3, target_index=0, settlement="fixed")])
            for backend in ("local", "cloud"):
                job = service.run(service.start(task["task_id"], backend)["analysis_id"])
                self.assertEqual(job["state"], "succeeded", job["summary"])
                self.assertEqual(json.loads(job["raw_response"]), client.value)
                self.assertEqual(job["candidate"]["card_index"], 2)
                self.assertEqual(job["proposal"]["card_index"], 1)
                self.assertIsNone(job["proposal"]["target_index"])
                self.assertTrue(job["candidate_check"]["ok"] and job["check"]["ok"])
                self.assertEqual(self.slots(job["turn_plan"]), [1])
                self.assertEqual({s["title"] for s in job["sources"] if s["id"] in job["proposal"]["citations"]},
                                 {"【坚毅】TRUE_GRIT", "【昏眩】RINGING"})
                self.assertNotIn("再看本回合剩余操作", job["summary"])
                tip = job_tip(job, continuous=True)
                self.assertEqual(tip.title, "第 2 张  坚毅")
                self.assertEqual(tip.detail, "昏眩限一张 · 格挡 7 · 随机消耗手牌")
                self.assertEqual(tip.wait_for, "random")

    def test_ringing_can_kill_or_interrupt_but_never_play_a_second_card(self):
        self.player.update(hp=9, block=1, statuses=[dict(name="昏眩", amount=None)])
        self.enemy.update(hp=9, intent_damage=5, intent_hits=2, statuses=[dict(name="易伤", amount=1)])
        cards = [card("防御"), card("打击"), card("愤怒", 0)]
        plan = self.plan(*cards, target=None)
        self.assertEqual(self.slots(plan), [2])
        self.assertNotIn("if_stunned", plan)
        self.enemy.update(hp=23, statuses=[dict(name="横冲直撞", amount=17)])
        plan = self.plan(*cards, target=None)
        self.assertEqual(self.slots(plan), [2])
        self.assertEqual(plan["steps"][-1]["stun_threshold"], 17)
        self.assertNotIn("if_stunned", plan)
        self.enemy.update(hp=6, statuses=[])
        self.assertEqual(self.context(*cards)["tactics"]["可单击解围的牌位"], [1, 2])
        self.assertEqual(self.slots(self.plan(*cards, first=1)), [1])
        self.enemy.update(hp=23, intent="增益", intent_damage=None, intent_hits=None)
        ctx = self.context(*cards)
        plan = build_turn(ctx, proposal(card_index=1, settlement="fixed",
                                       continuation=[dict(card_index=2, target_index=0, settlement="fixed")]))
        self.assertEqual(self.slots(plan), [1])
        self.assertNotIn("单牌应对", ctx["tactics"])
        self.player.update(statuses=[])
        self.enemy.update(statuses=[dict(name="昏眩", amount=None)])
        self.assertNotIn("本回合出牌上限", self.context(*cards)["tactics"])

    def test_ringing_defense_checks_actual_cost_modifiers_and_unread_status(self):
        self.enemy.update(hp=23, intent_damage=10, intent_hits=2)
        self.player.update(hp=14, block=0, energy=1, statuses=[dict(name="昏眩", amount=None),
                           dict(name="敏捷", amount=1), dict(name="脆弱", amount=1)])
        cards = [card("打击"), card("防御"), card("坚毅+"), card("火焰屏障", 2)]
        plan = self.plan(*cards)
        self.assertEqual(self.slots(plan), [2])
        self.assertEqual(plan["block_gain"], 7)
        self.assertIn("选择", plan["boundary"])
        self.assertNotIn("lethal_risk", plan)
        plan = self.plan(*cards[:2])
        self.assertTrue(plan["lethal_risk"])
        self.assertEqual(plan["block_gain"], 4)
        self.player["block"] = 20
        self.assertEqual(self.slots(self.plan(*cards)), [0])
        self.player["block"] = 0
        self.player["statuses"][1]["amount"] = None
        self.assertNotIn("单牌应对", self.context(*cards)["tactics"])
        self.assertEqual(len(self.plan(*cards)["steps"]), 1)

    def test_stun_with_one_energy_or_only_free_upgraded_attack(self):
        self.player.update(energy=1, block=10, hp=14)
        self.enemy.update(hp=71, max_hp=120, intent_damage=24, statuses=[dict(name="横冲直撞", amount=69)])
        cards = [card("打击"), card("打击"), card("愤怒+", 0)]
        self.assertNotIn("建议先比较的牌位", self.context(*cards)["tactics"])
        for first, follow in ((2, 0), (0, 2)):
            plan = self.plan(*cards, first=first)
            self.assertEqual(self.slots(plan), [first])
            self.assertEqual([s["card_index"] for s in plan["if_stunned"]], [follow])
            self.assertEqual(plan["if_stunned"][0]["energy_after"], 0)
            self.assertNotIn("copy_alternative", plan)
        plan = self.plan(card("武装"), card("打击"), card("愤怒", 0), target=None)
        self.assertEqual(self.slots(plan), [0, 2])
        self.assertEqual(plan["steps"][0]["upgrade_index"], 2)
        self.assertEqual(plan["steps"][1]["play_by_name"], "愤怒+")
        self.assertNotIn("if_stunned", plan)

    def test_stun_preview_stops_at_uncertainty_and_never_reuses_a_predicted_state(self):
        self.enemy.update(hp=83, max_hp=120, statuses=[dict(name="横冲直撞", amount=79)])
        cards = [card("打击"), card("余烬", 2), card("耸肩无视"), card("愤怒", 0)]
        original = copy.deepcopy(self.context(*cards))
        plan = self.plan(*cards)
        self.assertEqual(self.slots(plan), [0])
        self.assertEqual([s["card_index"] for s in plan["if_stunned"]], [3])
        for attack in [dict(card("打击"), upgraded=None), card("余烬", 2), card("耸肩无视")]:
            self.assertNotIn("if_stunned", self.plan(attack, card("打击"),
                                                     target=None if attack["name"] == "耸肩无视" else 0))
        for status in [dict(name="横冲直撞", amount=None), dict(name="未知", amount=5)]:
            self.enemy["statuses"] = [status]
            self.assertNotIn("if_stunned", self.plan(*cards))
        self.enemy.update(hp=77, statuses=[], intent="眩晕", intent_damage=None, intent_hits=None)
        self.player.update(energy=2)
        self.assertIsNone(remaining_turn(original, plan, self.context(*cards[1:])))

    def test_stun_preview_counts_paid_hits_for_discounts_and_preserves_primary_lethal(self):
        self.enemy.update(hp=83, max_hp=120, statuses=[dict(name="横冲直撞", amount=79)])
        self.player.update(energy=2)
        plan = self.plan(card("愤怒", 0), card("踩踏+", 3))
        self.assertEqual([s["cost"] for s in plan["if_stunned"]], [2])
        self.enemy.update(hp=20, statuses=[dict(name="横冲直撞", amount=18)])
        self.player.update(energy=3)
        plan = self.plan(card("武装"), card("打击"), card("打击"), card("愤怒", 0), target=None)
        self.assertNotIn("copy_alternative", plan)
        self.assertEqual(len(plan["if_stunned"]), 2)

    def test_upgrade_before_attack_rechecks_the_opener_and_does_not_move_real_cards(self):
        self.enemy.update(hp=80, max_hp=80)
        self.player.update(energy=3, block=0, exhaust_count=4)
        self.context(card("灰烬打击"), card("武装"), card("打击"))
        with tempfile.TemporaryDirectory() as root:
            obs, client = ObservationService(Path(root)/"obs"), Client()
            task = obs.create({**recognition(), "observation": self.payload, "image_path": None})
            obs.save(task["task_id"], 0, confirm=True)
            service = AnalysisService(obs, client, local_client=client, out_dir=Path(root)/"jobs")
            client.value = proposal(reason="优先针对敌人施压。", citations=["K1"], settlement="fixed",
                                    continuation=[dict(card_index=1, target_index=None, settlement="choice")])
            for backend in ("local", "cloud"):
                job = service.run(service.start(task["task_id"], backend)["analysis_id"])
                self.assertEqual(job["state"], "succeeded", job["summary"])
                plan = job["turn_plan"]
                self.assertEqual(self.slots(plan), [1, 0, 2, "end"])
                self.assertEqual(plan["steps"][0]["upgrade_index"], 0)
                self.assertEqual(plan["steps"][1]["base_damage"], 22)
                self.assertEqual(job["candidate"]["card_index"], 0)
                self.assertIsNone(job["proposal"]["target_index"])
                self.assertEqual(job["proposal"]["citations"], ["K2", "K1"])
                self.assertEqual(job["input"]["payload"]["hand"], self.payload["hand"])
                tip = job_tip(job)
                self.assertIn("武装 → 升级灰烬打击", tip.compact)
                self.assertIn("灰烬打击+", tip.title)
                self.assertNotIn("敌人 1", tip.title)
                self.assertIn("按牌名", tip.detail)

    def test_upgrade_targets_use_remaining_energy_and_visible_edition(self):
        self.enemy.update(hp=100, max_hp=100, intent_damage=18)
        self.player.update(energy=2, block=0, exhaust_count=3)
        for name in ("打击", "防御"):
            plan = self.plan(card("武装"), card("余烬", 2), card(name), target=None)
            self.assertEqual(plan["steps"][0]["upgrade_index"], 2)
            self.assertEqual(plan["steps"][1]["play_by_name"], name + "+")
        plan = self.plan(card("武装"), card("打击"), card("防御"), target=None)
        self.assertEqual(plan["steps"][0]["upgrade_index"], 2)
        self.assertEqual(plan["steps"][1]["play_by_name"], "防御+")
        self.player["energy"] = 3
        plan = self.plan(card("武装"), card("余烬", 2), card("打击"), target=None)
        self.assertEqual(self.slots(plan), [0, 1])
        self.assertEqual(plan["steps"][1]["play_by_name"], "余烬+")
        self.assertEqual(plan["steps"][1]["wait_for"], "random")
        plan = self.plan(card("武装+"), card("打击"), card("灰烬打击"), target=None)
        self.assertTrue(plan["steps"][0]["upgrade_all"])
        self.assertEqual([s.get("play_by_name") for s in plan["steps"][1:3]], ["灰烬打击+", "打击+"])
        self.assertEqual(plan["steps"][1]["base_damage"], 18)
        plan = self.plan(card("武装"), card("打击+"), dict(card("防御"), upgraded=None), target=None)
        self.assertEqual(self.slots(plan), [0])
        self.assertIn("未读清", plan["boundary"])
        self.assertNotIn("upgrade_index", plan["steps"][0])
        self.player["statuses"] = [dict(name="势不可当", amount=5)]
        plan = self.plan(card("武装"), card("打击"), target=None)
        self.assertEqual(self.slots(plan), [0])
        self.assertEqual(plan["steps"][0]["upgrade_index"], 1)
        self.assertEqual(plan["steps"][0]["wait_for"], "random")

    def test_upgrade_with_only_a_draw_or_surplus_block_has_no_fixed_follow_up(self):
        self.player.update(energy=2, block=20)
        plan = self.plan(card("武装"), card("防御"), target=None)
        self.assertEqual(self.slots(plan), [0, "end"])
        plan = self.plan(card("武装"), card("耸肩无视"), target=None)
        self.assertEqual(self.slots(plan), [0, 1])
        self.assertEqual(plan["steps"][1]["play_by_name"], "耸肩无视+")
        self.assertEqual(plan["steps"][1]["wait_for"], "draw")
        self.assertNotIn("hand_position", plan["steps"][1])

    def test_draw_can_be_last_without_projecting_the_new_hand(self):
        turn = self.plan(card("打击"), card("耸肩无视"), card("防御"))
        self.assertEqual(self.slots(turn), [0, 2, 1])
        self.assertIn("抽牌", turn["boundary"])
        self.assertFalse(any(step["action"] == "end_turn" for step in turn["steps"]))

    def test_status_trigger_keeps_payable_defense_and_stops_after_block(self):
        self.player["statuses"] = [{"name": "势不可当", "amount": 6}]
        ctx = self.context(card("薪火之源", 2), card("防御"))
        self.assertEqual([r["card_index"] for r in ctx["tactics"]["可考虑的格挡牌"]], [1])
        self.assertEqual(ctx["tactics"]["随机牌位"], [1])
        first = build_turn(ctx, proposal(target_index=None))
        self.assertEqual(self.slots(first), [0, 1])
        self.assertIn("随机攻击", first["boundary"])
        bad = proposal(card_index=1, target_index=None, citations=["K1"])
        self.assertFalse(self.adapter.check(bad, self.payload, ctx["knowledge"], tactics=ctx["tactics"])["ok"])

    def test_flutter_counter_stops_at_stun_and_minions_stop_on_leader_defeat(self):
        self.enemy.update(statuses=[dict(name="振翅", amount=2)])
        turn = self.plan(card("打击"), card("打击"), card("打击"))
        self.assertEqual(self.slots(turn), [0, 1])
        self.assertIn("眩晕", turn["boundary"])
        self.enemy.update(statuses=[], hp=4)
        self.payload["enemies"].append(dict(self.enemy, hp=10, statuses=[dict(name="爪牙", amount=None)]))
        turn = self.plan(card("打击"), card("打击"))
        self.assertEqual(self.slots(turn), [0])
        self.assertIn("爪牙", turn["boundary"])

    def test_unknown_cost_cannot_be_guessed_or_justify_end_turn(self):
        ctx = self.context(card("打击", None), card("防御"))
        self.assertIsNone(self.adapter.automatic_hold(self.payload))
        self.assertEqual(ctx["public_target_rules"][0]["allowed_target_indices"], [])
        end = proposal(action="end_turn", card_index=None, target_index=None)
        self.assertFalse(self.adapter.check(end, self.payload, ctx["knowledge"], tactics=ctx["tactics"])["ok"])
        turn = build_turn(ctx, proposal(card_index=1, target_index=None))
        self.assertEqual(self.slots(turn), [1])
        self.assertIn("费用", turn["boundary"])

    def test_schema_allows_random_slots_and_does_not_force_abstention(self):
        def schema(*cards):
            ctx = self.context(*cards)
            return request_format([{"role":"system", "content":""},
                                   {"role":"user", "content":json.dumps(ctx)}])["properties"]
        props = schema(card("坚毅"), card("打击"), card("笨拙", None))
        self.assertEqual(props["card_index"]["enum"], [0, 1, None])
        self.assertIn("play_card", props["action"]["enum"])
        props = schema(card("余烬"), card("飞剑回旋镖"))
        self.assertIn("play_card", props["action"]["enum"])
        self.assertNotEqual(props["card_index"], {"type":"null"})
        self.assertNotEqual(props["target_index"], {"type":"null"})
        props = schema(card("飞剑回旋镖"))
        self.assertEqual(props["target_index"], {"type":"null"})
        self.assertIn("play_card", props["action"]["enum"])

    def test_one_request_for_the_whole_plan_and_no_stale_steps(self):
        self.context(card("打击"), card("防御"), card("打击"))
        with tempfile.TemporaryDirectory() as root:
            obs = ObservationService(Path(root)/"obs")
            task = obs.create({**recognition(), "observation": self.payload, "image_path": None})
            oid = task["task_id"]
            obs.save(oid, 0, confirm=True)
            client = Client()
            service = AnalysisService(obs, client, local_client=client, out_dir=Path(root)/"jobs")
            for backend in ("local", "cloud"):
                job = service.run(service.start(oid, backend)["analysis_id"])
                self.assertEqual(job["state"], "succeeded", job["summary"])
                self.assertEqual(self.slots(job["turn_plan"]), [0, 1, 2, "end"])
                self.assertIn("结束回合", job_tip(job).title)
                self.assertEqual(job["proposal"], client.value)
                self.assertIn("原第3张", job["summary"])
            self.assertEqual(len(client.messages), 2)
            obs.transition(oid, 1, "review")
            self.assertIsNone(service.snapshot(job["analysis_id"])["turn_plan"])

    def test_random_opener_requires_valid_target_and_citation_on_both_backends(self):
        self.context(card("飞剑回旋镖"))
        with tempfile.TemporaryDirectory() as root:
            obs = ObservationService(Path(root)/"obs")
            task = obs.create({**recognition(), "observation": self.payload, "image_path": None})
            oid = task["task_id"]
            obs.save(oid, 0, confirm=True)
            client = Client()
            client.value = proposal(target_index=None)
            service = AnalysisService(obs, client, local_client=client, out_dir=Path(root)/"jobs")
            for backend in ("cloud", "local"):
                client.value = proposal(target_index=None, reason="随机攻击后再打打击。", cautions=["随后结束回合。"])
                job = service.run(service.start(oid, backend)["analysis_id"])
                self.assertEqual(job["state"], "succeeded", job["summary"])
                self.assertEqual(self.slots(job["turn_plan"]), [0])
                self.assertIn("随机", job_tip(job).detail)
                self.assertIn("结算后重新采集", job_tip(job).detail)
                self.assertEqual(job["proposal"], client.value)
                self.assertNotIn("再打打击", job["summary"])
                self.assertNotIn("随后结束回合", job["summary"])
                self.assertNotIn("敌人 1", job_tip(job).title)
                self.assertNotIn("结束回合", job_tip(job).title)
                for value in [proposal(target_index=0), proposal(target_index=None, citations=[])]:
                    client.value = value
                    bad = service.run(service.start(oid, backend)["analysis_id"])
                    self.assertEqual(bad["state"], "blocked")
                    self.assertIsNone(bad["proposal"])
                    self.assertFalse(bad.get("turn_plan"))
