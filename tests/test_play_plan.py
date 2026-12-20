"""Offline STS2 decisions, using bundled card rules only."""

from copy import deepcopy
import unittest

from guanyi.analysis.sts2 import Sts2AnalysisAdapter
from guanyi.analysis.sts2_turn import build_turn
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.play_plan import automatic_actions
from test_analysis import proposal
from test_sts2_turn import card
from test_vision import valid_observation


class PlayPlanTests(unittest.TestCase):
    def setUp(self):
        self.service = AnalysisService(None, client=object())
        self.adapter = Sts2AnalysisAdapter()
        self.payload = valid_observation()
        self.enemy = self.payload["enemies"][0]
        self.enemy.update(statuses=[], intent="攻击", hp=60, max_hp=60)
        self.player = self.payload["player"]

    def test_uncertain_lethal_payment_requires_a_fresh_read_before_sending(self):
        from guanyi.core.errors import UnreadFrame
        self.player.update(hp=20, block=0, statuses=[dict(name=None,amount=1)])
        self.enemy.update(intent_damage=20)
        job = self.job(card("踩踏+",3),card("防御"),target=None)
        with self.assertRaisesRegex(UnreadFrame,"存活"):
            automatic_actions(job)
        self.player["hp"] = 21
        self.assertEqual(automatic_actions(self.job(card("踩踏+",3),card("防御"),target=None))[0]["card_index"],0)

    def job(self, *cards, first=0, target=0):
        self.payload["hand"] = list(cards)
        context, _ = self.service._decision_context({"payload": self.payload}, self.adapter, automatic=True)
        opener = (proposal(action="end_turn", card_index=None, target_index=None) if first is None
                  else proposal(card_index=first, target_index=target))
        plan = build_turn(context, opener)
        if plan and plan.get("order_check"):
            opener = self.adapter.reordered_opener(plan, context["knowledge"], context["public_target_rules"])
        return dict(game="sts2", state="succeeded", input={"payload": self.payload}, check={"ok": True},
                    sources=context["knowledge"], tactics=context["tactics"], proposal=opener, turn_plan=plan)

    def line(self, job):
        before = deepcopy(job)
        actions = automatic_actions(job)
        self.assertEqual(job, before)
        return [step.get("card_index", "end") for step in actions]

    def test_holds_original_indices_and_recomputes_positions(self):
        self.enemy.update(hp=4)
        self.payload["enemies"].append(dict(self.enemy, hp=24, intent_damage=5))
        job = self.job(card("打击"), card("防御"), card("打击+"), card("笨拙", None))
        self.assertEqual(self.line(job), [0, 2, "end"])
        step = automatic_actions(job)[1]
        self.assertEqual((step["hand_position"], step["target_index"]), (2, 1))
        job["turn_plan"]["steps"][1]["target_index"] = 0
        self.assertEqual(self.line(job), [0])

    def test_projected_kills_keep_original_slots_through_the_pass(self):
        self.enemy.update(hp=4)
        self.payload["enemies"].extend([dict(self.enemy, hp=3), dict(self.enemy, hp=24)])
        job = self.job(card("打击"), card("打击"), card("打击"))
        # The execution check derives its own prediction, even for identical enemies.
        job["turn_plan"]["steps"][1]["expected_alive"] = [True, False, True]
        self.assertEqual(self.line(job), [0, 1, 2, "end"])
        actions = automatic_actions(job)
        self.assertEqual([s["target_index"] for s in actions[:-1]], [0, 1, 2])
        self.assertEqual([s.get("expected_alive") for s in actions],
                         [None, [False, True, True], [False, False, True], [False, False, True]])
        job["turn_plan"]["steps"].pop()
        self.assertEqual(automatic_actions(job), actions)

    def test_last_attacker_dies_then_end_with_unused_energy_and_a_playable_refund(self):
        self.enemy.update(intent="添加状态牌×1", intent_damage=None, intent_hits=None)
        self.payload["enemies"].append(dict(self.enemy, hp=9, intent="攻击", intent_damage=6, intent_hits=1))
        self.player.update(block=0, energy=3, exhaust_count=0)
        with_ritual = [card("被遗忘的仪式"), card("防御"),
                       dict(card("受伤", None), cost_marked=False, upgraded=None)]
        job = self.job(card("打击"), card("打击"), *with_ritual, target=1)
        self.assertEqual(self.line(job), [0, 1, "end"])
        self.assertEqual(automatic_actions(job)[-1], dict(action="end_turn", expected_alive=[True, False]))
        self.assertEqual(job["turn_plan"]["boundary"], "")
        self.assertIn("余 1 能量", job["turn_plan"]["note"])
        # Only an explicit pass may skip playable cards.
        job["turn_plan"]["steps"].pop()
        self.assertEqual(self.line(job), [0, 1])
        self.payload["enemies"].pop()
        self.player.update(energy=1)
        job = self.job(*with_ritual, first=None)
        self.assertFalse(self.adapter.no_payable_cards(self.payload))
        self.assertEqual(automatic_actions(job), [dict(action="end_turn")])
        self.assertEqual(job["tactics"]["allowed_actions"], ["end_turn", "abstain"])
        end = dict(job["proposal"], reason="当前能量不足。")
        check = self.adapter.check(end, self.payload, job["sources"], tactics=job["tactics"])
        self.assertTrue(check["ok"])
        self.assertIn("无需消耗", check["reason_check"]["checked_reason"])

    def test_refund_does_not_authorize_skipping_a_useful_or_unknown_play(self):
        self.player.update(energy=1, block=0)
        ritual = card("被遗忘的仪式+")
        for other in (card("防御"), card("邪眼"), card("打击"), card("痛击", 2),
                      card("耸肩无视"), card("愤怒", 0), card("打击", None), card("非凡技艺")):
            with self.subTest(card=other):
                job = self.job(ritual, other, first=None)
                self.assertNotIn("结束依据", job["tactics"])
                with self.assertRaises(ValueError):
                    automatic_actions(job)
        self.player["block"] = 20
        for statuses in (None, [dict(name="势不可当", amount=3)], [dict(name="黑暗之拥", amount=1)]):
            self.player["statuses"] = statuses
            with self.assertRaises(ValueError):
                automatic_actions(self.job(ritual, card("防御"), first=None))

    def test_confirmed_exhaust_can_fund_a_real_followup(self):
        self.player.update(energy=2, exhaust_count=0)
        for name, gained in (("被遗忘的仪式", 3), ("被遗忘的仪式+", 4)):
            job = self.job(card("战栗"), card(name), card("痛击", 2))
            self.assertEqual(self.line(job), [0, 1, 2, "end"])
            self.assertEqual(automatic_actions(job)[1]["energy_after"], gained)
        # Even after the trigger, do not exhaust a card just to end with more energy.
        self.assertEqual(self.line(self.job(card("战栗"), card("被遗忘的仪式"))), [0, "end"])

    def test_ritual_cannot_pay_for_itself_as_opener_or_after_a_power(self):
        self.player.update(energy=3, block=0, exhaust_count=0)
        self.enemy.update(intent="增益", intent_damage=None, intent_hits=None)
        hand = [card("被遗忘的仪式"), card("痛击", 2), card("打击"), card("打击")]
        job = self.job(*hand, card("地狱狂徒", 2), first=4, target=None)
        self.assertNotIn("随机牌位", job["tactics"])
        self.assertEqual(self.line(job), [4, 2, "end"])
        self.assertEqual(job["turn_plan"]["steps"][0]["energy_after"], 1)
        self.player.update(statuses=[dict(name="地狱狂徒", amount=None)], energy=1)
        self.assertEqual(self.line(self.job(*hand, first=2)), [2, "end"])
        with self.assertRaisesRegex(ValueError, "回能"):
            automatic_actions(self.job(*hand, target=None))
        # A stale tail must not bypass the executor's own effect replay.
        self.player.update(energy=3, statuses=[])
        forged = self.job(*hand, card("地狱狂徒", 2), first=4, target=None)
        forged["turn_plan"]["steps"][1] = dict(action="play_card", card_index=0, target_index=None)
        self.assertEqual(self.line(forged), [4])
        self.assertEqual(self.line(self.job(card("防御"), card("打击"), hand[0], card("打击"), first=1)),
                         [1, 3, "end"])

    def test_inactive_refund_is_not_a_reason_to_skip_attacks_or_exhaust_payoffs(self):
        self.player.update(energy=1, block=0, exhaust_count=0)
        ritual = card("被遗忘的仪式")
        job = self.job(ritual, card("痛击", 2), first=None)
        self.assertEqual(self.line(job), ["end"])
        self.assertIn("不能回能", str(job["tactics"]))
        with self.assertRaises(ValueError):
            automatic_actions(self.job(ritual, card("打击"), first=None))
        for other in (card("邪眼"), card("灰烬打击")):
            self.player.update(energy=2)
            job = self.job(ritual, other, target=None)
            self.assertEqual(self.line(job), [0])
            self.assertNotIn("energy_after", automatic_actions(job)[0])
        self.assertEqual(self.line(self.job(ritual, ritual, first=None)), ["end"])
        self.assertEqual(self.line(self.job(ritual, ritual, card("痛击", 2), target=None)), [0])
        self.player.update(statuses=[dict(name="黑暗之拥", amount=1)])
        job = self.job(ritual, card("打击"), target=None)
        self.assertEqual(self.line(job), [0])

    def test_redirect_only_a_redundant_strike_with_exact_health_and_defense(self):
        self.enemy.update(hp=8, intent="添加状态牌×1", intent_damage=None, intent_hits=None)
        self.payload["enemies"].append(dict(self.enemy, hp=30, name="另一个敌人"))
        job = self.job(card("打击"), card("痛击", 2), card("防御"), card("打击"), first=3)
        self.assertEqual(self.line(job), [1, 3, "end"])
        actions = automatic_actions(job)
        self.assertEqual([s["target_index"] for s in actions[:2]], [0, 1])
        self.assertEqual(actions[1]["expected_alive"], [False, True])
        self.assertEqual([s["hand_position"] for s in actions[:2]], [2, 3])
        self.assertTrue(job["turn_plan"]["order_check"]["redirect"])
        self.enemy.update(block=1)
        self.assertEqual([a.get("target_index") for a in automatic_actions(
            self.job(card("打击"), card("痛击", 2)))[:2]], [0, 0])
        self.enemy.update(block=0)
        self.payload["enemies"][1].update(statuses=[dict(name=None, amount=None)])
        self.assertNotIn("order_check", self.job(card("打击"), card("痛击", 2))["turn_plan"])

    def test_upgrade_plain_hit_only_with_spare_payment_and_no_lost_defense(self):
        self.enemy.update(intent_damage=4)
        self.player.update(energy=3, block=0)
        cards = [card("防御"), card("痛击", 2), card("受伤", None), card("防御"), card("打击")]
        job = self.job(*cards, first=4)
        self.assertEqual(self.line(job), [1, 0, "end"])
        self.assertEqual([job["turn_plan"]["order_check"][k] for k in ("before", "after")], [6, 8])
        self.assertFalse(job["turn_plan"]["order_check"]["redirect"])
        self.enemy.update(intent_damage=9)
        self.assertEqual(self.line(self.job(*cards, first=4)), [4, 0, 3, "end"])
        self.enemy.update(intent_damage=4)
        cards[-1] = card("打击+")
        self.assertEqual(self.line(self.job(*cards, first=4)), [4, 0, "end"])

    def test_area_attack_and_draw_after_kill(self):
        self.enemy.update(hp=3)
        self.payload["enemies"].extend([dict(self.enemy, hp=3), dict(self.enemy, hp=24)])
        job = self.job(card("踩踏+", 3), target=None)
        self.assertEqual(automatic_actions(job)[1], {"action": "end_turn", "expected_alive": [False, False, True]})
        job = self.job(card("打击"), card("耸肩无视"))
        self.assertEqual(self.line(job), [0, 1])
        draw = automatic_actions(job)[1]
        self.assertEqual(draw["expected_alive"], [False, True, True])
        self.assertEqual(draw["wait_for"], "draw")

    def test_checked_plan_can_decline_surplus_random_block_but_cannot_forge_a_pass(self):
        self.enemy.update(intent="睡眠", intent_damage=None, intent_hits=None,
                          statuses=[dict(name="缓慢", amount=0)])
        self.player.update(block=0, energy=3)
        job = self.job(card("打击"), card("坚毅"), card("藏宝图"), card("防御"), card("非凡技艺"))
        self.assertEqual(self.line(job), [4, 0, "end"])
        with self.assertRaises(ValueError):
            self.line(self.job(card("坚毅"), first=None))
        self.player["statuses"] = [dict(name="势不可当", amount=3)]
        job = self.job(card("打击"), card("坚毅"))
        job["turn_plan"]["steps"] = [job["turn_plan"]["steps"][0], dict(action="end_turn")]
        job["turn_plan"]["boundary"] = ""
        self.assertEqual(self.line(job), [0])

    def test_fatal_life_payment_cannot_be_dispatched_even_with_a_reason(self):
        self.player.update(hp=3)
        with self.assertRaisesRegex(ValueError, "自损"):
            automatic_actions(self.job(card("放血", 0), card("打击"), target=None))

    def test_rejected_model_tail_cannot_block_a_checked_ordinary_action(self):
        job = self.job(card("打击"), card("打击"))
        job["turn_plan"]["model_steps"] = 1
        job["model_sequence"] = dict(settlement="fixed", continuation=[
            dict(card_index=99, target_index=None, settlement="fixed"),
            dict(card_index=1, target_index=None, settlement="choice")])
        self.assertEqual(self.line(job), [0, 1, "end"])
        job["turn_plan"].pop("model_steps")
        job["turn_plan"]["continuation_check"] = dict(first_unused=2, reason="牌位无效")
        self.assertEqual(self.line(job), [0, 1, "end"])

    def test_free_attack_creates_checked_discount_before_end_turn(self):
        self.enemy.update(hp=63, max_hp=63, block=0, intent_damage=6, intent_hits=1)
        self.player.update(energy=3, block=0)
        job = self.job(card("打击"), card("邪眼"), card("踩踏", 3),
                       card("打击"), card("愤怒", 0), first=2, target=None)
        self.assertEqual(self.line(job), [4, 0, 3, 2, 1, "end"])
        self.assertEqual([s.get("cost") for s in automatic_actions(job)], [0, 1, 1, 0, 1, None])
        job["turn_plan"]["steps"][3]["cost"] = 1
        self.assertEqual(self.line(job), [4, 0, 3])

    def test_discounts_do_not_create_free_energy(self):
        job = self.job(card("打击"), card("踩踏+", 3))
        self.assertEqual(self.line(job), [0, 1, "end"])
        self.assertEqual(automatic_actions(job)[1]["cost"], 2)
        for key, bad in (("cost", 0), ("energy_after", 7), ("card_index", 0),
                         ("card_index", True), ("target_index", 0), ("hand_position", 2)):
            changed = deepcopy(job)
            changed["turn_plan"]["steps"][1][key] = bad
            self.assertEqual(self.line(changed), [0])

    def test_implicit_end_only_after_complete_and_exhausted_line(self):
        self.player["energy"] = 1
        job = self.job(card("打击"), card("打击"))
        job["turn_plan"]["steps"].pop()
        self.assertEqual(self.line(job), [0, "end"])
        job["turn_plan"]["boundary"] = "需核对结算"
        self.assertEqual(self.line(job), [0])
        job = self.job(card("打击"), card("愤怒", 0))
        self.assertEqual(self.line(job), [0, 1, "end"])
        job["turn_plan"]["steps"].pop(1)
        self.assertEqual(self.line(job), [0])
        job["turn_plan"]["steps"].pop()
        self.assertEqual(self.line(job), [0])
        self.player["energy"] = 3
        job = self.job(card("打击"))
        job["turn_plan"]["steps"].pop()
        self.assertEqual(self.line(job), [0, "end"])

    def test_standalone_end_requires_known_hand_and_no_useful_play(self):
        job = self.job(first=None)
        job.pop("tactics")
        job.update(sources=[], check={"ok": True, "scope": "empty_hand"})
        self.assertEqual(automatic_actions(job), [{"action": "end_turn"}])
        self.assertEqual(self.line(self.job(card("打击", 4), first=None)), ["end"])
        self.player.update(block=10)
        self.assertEqual(self.line(self.job(card("防御"), first=None)), ["end"])
        for cost in (1, 0, None, "X"):
            with self.assertRaises(ValueError):
                automatic_actions(self.job(card("打击", cost), first=None))
        job = self.job(first=None)
        self.payload["hand"] = None
        with self.assertRaises(ValueError):
            automatic_actions(job)

    def test_draw_random_and_elimination_stop_even_if_a_suffix_is_present(self):
        for name, timing in (("耸肩无视", "draw"), ("飞剑回旋镖", "random"), ("坚毅", "random")):
            job = self.job(card(name), card("打击"), target=None)
            job["turn_plan"]["steps"].append({"action": "end_turn"})
            self.assertEqual(self.line(job), [0])
            self.assertEqual(automatic_actions(job)[0]["wait_for"], timing)
        self.enemy["hp"] = 1
        job = self.job(card("打击"))
        self.assertEqual(self.line(job), [0])
        self.assertEqual(automatic_actions(job)[0]["wait_for"], "effect")

    def test_pass_after_draw_rechecks_hand_and_cannot_authorize_another_action(self):
        self.player.update(energy=0, block=None)
        job = self.job(card("防御"), first=None)
        job.update(turn_plan=None, check={"ok": True, "scope": "no_payable_cards"})
        self.assertTrue(automatic_actions(job)[0]["require_unplayable"])
        for cost in (0, "X", None):
            changed = deepcopy(job)
            changed["input"]["payload"]["hand"][0]["cost"] = cost
            with self.assertRaises(ValueError):
                automatic_actions(changed)
        for changed in (dict(job, check={"ok": True}), dict(job, proposal=proposal()),
                        dict(job, turn_plan={"steps": [job["proposal"]]})):
            with self.assertRaises(ValueError):
                automatic_actions(changed)

    def test_ringing_limit_stops_after_one_but_cannot_skip_pending_effects(self):
        self.player["statuses"] = [dict(name="昏眩", amount=None)]
        self.assertEqual(self.line(self.job(card("打击"), card("打击"))), [0, "end"])
        self.assertEqual(self.line(self.job(card("坚毅"), card("打击"), target=None)), [0])
        self.enemy.update(hp=4)
        self.assertEqual(self.line(self.job(card("打击"), card("打击"))), [0])

    def test_unsupported_suffix_keeps_prefix_without_ending(self):
        job = self.job(card("打击"), card("打击"))
        for flag in (dict(needs_choice=True), dict(upgrade_index=0), dict(play_by_name="打击+"),
                     dict(action="abstain"), dict(card_index=5)):
            bad = deepcopy(job)
            bad["turn_plan"]["steps"][1].update(flag)
            self.assertEqual(self.line(bad), [0])
        job["turn_plan"]["steps"][0]["wait_for"] = "effect"
        self.assertEqual(self.line(job), [0])
        self.assertEqual(automatic_actions(job)[0]["wait_for"], "effect")

    def test_choice_stops_before_play_including_an_unmarked_model_step(self):
        for name in ("坚毅+", "武装"):
            job = self.job(card(name), card("打击"), target=None)
            with self.assertRaises(ValueError):
                automatic_actions(job)
        job = self.job(card("打击"), card("打击"))
        job["model_sequence"] = dict(settlement="fixed",
                                     continuation=[dict(card_index=1, target_index=0, settlement="choice")])
        self.assertEqual(self.line(job), [0])
        job["model_sequence"]["settlement"] = "choice"
        with self.assertRaises(ValueError):
            automatic_actions(job)
        job["candidate"] = proposal(card_index=1)
        self.assertEqual(self.line(job), [0])

    def test_model_cannot_invent_a_move_before_or_after_the_checked_line(self):
        job = self.job(card("打击"), card("打击"))
        for update in ({"state": "stale"}, {"check": {"ok": False}}, {"restored": True},
                       {"proposal": None}, {"proposal": proposal(card_index=1)}):
            with self.assertRaises(ValueError):
                automatic_actions(dict(job, **update))
        job.update(proposal=None, continued_from="old", check=dict(ok=True, scope="verified_remaining_steps"))
        self.assertEqual(self.line(job), [0, 1, "end"])
        job["turn_plan"]["steps"].insert(1, {"action": "end_turn"})
        self.assertEqual(self.line(job), [0])

    def test_refuse_wrong_target_or_overbudget_opener(self):
        job = self.job(card("打击"))
        for bad in (False, None, -1, 1):
            with self.assertRaises(ValueError):
                changed = deepcopy(job)
                changed["proposal"]["target_index"] = changed["turn_plan"]["steps"][0]["target_index"] = bad
                automatic_actions(changed)
        self.player["energy"] = 0
        with self.assertRaises(ValueError):
            automatic_actions(job)
