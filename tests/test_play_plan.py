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
