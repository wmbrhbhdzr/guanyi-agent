"""Synthetic decisions with real card rules. Never open a game or send model requests."""
import copy
import json
import tempfile
import unittest

from guanyi.ai.llamacpp import request_format
from guanyi.analysis.sts2 import Sts2AnalysisAdapter, parse_proposal
from guanyi.analysis.sts2_turn import build_turn, remaining_turn
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.play_plan import automatic_actions, manual_choice
from guanyi.exec.bridge import encode
from test_analysis import Client
from test_vision import valid_observation


def move(i, target=None, upgrade=None):
    return dict(card_index=i, target_index=target, upgrade_index=upgrade)


def sequence(*moves, finish="end_turn", reason="兼顾进攻和防守。"):
    return dict(steps=list(moves), finish=finish, reason=reason)


class ModelSegmentTests(unittest.TestCase):
    def setUp(self):
        self.payload = valid_observation()
        self.payload["enemies"][0].update(statuses=[], hp=23)
        self.adapter = Sts2AnalysisAdapter()
        self.client = Client()
        self.service = AnalysisService(self, client=self.client, local_client=self.client,
                                       out_dir=self.enterContext(tempfile.TemporaryDirectory()))

    def automatic_input(self, oid):
        return dict(payload=copy.deepcopy(self.payload), revision=0, run_id="test", game="sts2",
                    source={"kind": "window"})

    def hand_evidence(self, oid):
        return None

    def snapshot(self, oid):
        return {"revision": 0, "state": "review"}

    def hand(self, *names):
        self.payload["hand"] = [dict(name=name, upgraded=name.endswith("+"), cost=1) for name in names]

    def run_model(self, value, backend="local"):
        self.client.value = value
        job = self.service.start("obs", backend, automatic=True)
        return self.service.run(job["analysis_id"])

    def test_both_backends_keep_original_indices_and_explicit_spare_energy_end(self):
        self.hand("打击", "防御", "打击")
        for backend in ["local", "cloud"]:
            value = sequence(move(2, 0), move(1))
            job = self.run_model(value, backend)
            self.assertEqual(job["model_sequence"], value)
            self.assertEqual(job["turn_plan"]["model_steps"], 2)
            actions = automatic_actions(job)
            self.assertEqual([a.get("card_index") for a in actions], [2, 1, None])
            self.assertEqual(actions[-1]["action"], "end_turn")
            self.assertEqual(actions[1]["energy_after"], 1)
            self.assertNotIn("settlement", job["decision_trace"]["system"])
            self.assertEqual(job["decision_trace"]["references"], "program")
            job["turn_plan"]["steps"][1]["card_index"] = 0
            with self.assertRaises(ValueError):
                automatic_actions(job)

    def test_only_explicit_end_can_pass(self):
        self.hand("打击")
        self.assertEqual(automatic_actions(self.run_model(sequence())), [{"action": "end_turn"}])
        self.assertEqual(self.run_model(sequence(finish="abstain"))["state"], "abstained")
        for value in (sequence(finish="wait"), sequence(move(0, 0), finish="abstain"),
                      {"steps": [], "reason": "结束"}, {"steps": []}):
            self.assertEqual(self.run_model(value)["state"], "failed")
        with self.assertRaises(ValueError):
            parse_proposal('{"steps": [], "finish": "end_turn"')
        self.payload["player"]["energy"] = 1
        job = self.run_model(sequence(move(0, 0), finish="wait"))
        self.assertEqual([a["action"] for a in automatic_actions(job)], ["play_card"])

    def test_no_substitution_no_implicit_pass(self):
        self.hand("打击", "防御", "打击")
        self.payload["player"]["energy"] = 2
        for bad in (move(0, 0), move(1, 0), move(2, 5), move(True), move(2, 0, 1)):
            job = self.run_model(sequence(move(0, 0), bad, move(1)))
            self.assertEqual(job["turn_plan"]["continuation_check"]["first_unused"], 2)
            self.assertEqual([a["card_index"] for a in automatic_actions(job)], [0])
        job = self.run_model(sequence(move(1), move(2, 0), move(0, 0)))
        self.assertIn("能量", job["turn_plan"]["boundary"])
        self.assertEqual(len(automatic_actions(job)), 2)
        self.assertEqual(self.run_model(sequence(move(0, 9)))["state"], "blocked")

    def test_kill_does_not_retarget_and_ordinary_kill_can_continue(self):
        self.hand("打击", "打击")
        enemy = self.payload["enemies"][0]
        self.payload["enemies"].append(dict(enemy, name="乙"))
        enemy["hp"] = 3
        self.assertEqual(len(automatic_actions(self.run_model(sequence(move(0, 0), move(1, 0))))), 1)
        actions = automatic_actions(self.run_model(sequence(move(0, 0), move(1, 1))))
        self.assertEqual(actions[1]["expected_alive"], [False, True])
        self.assertEqual(actions[-1]["action"], "end_turn")
        enemy["statuses"] = [dict(name="寄生物", amount=1)]
        job = self.run_model(sequence(move(0, 0), move(1, 1)))
        self.assertEqual(len(automatic_actions(job)), 1)
        self.assertIn("召唤", job["turn_plan"]["boundary"])

    def test_random_draw_and_unknown_top_are_terminal(self):
        for card in ("坚毅", "耸肩无视", "破灭"):
            self.hand("打击", card, "防御")
            job = self.run_model(sequence(move(0, 0), move(1), move(2)))
            actions = automatic_actions(job)
            self.assertEqual(len(actions), 2, (card, job["summary"]))
            self.assertTrue(actions[-1]["wait_for"])
            self.assertEqual(job["turn_plan"]["finish"], "wait")

    def test_upgrade_is_explicit_and_mass_upgrade_keeps_original_slot(self):
        self.hand("武装", "打击", "打击")
        job = self.run_model(sequence(move(0, upgrade=2), move(1, 0)))
        self.assertEqual(job["turn_plan"]["steps"][0]["upgrade_index"], 2)
        self.assertIn("原第 3 张", manual_choice(job)[1])
        with self.assertRaises(ValueError):
            automatic_actions(job)
        job = self.run_model(sequence(move(0)))
        self.assertNotIn("upgrade_index", job["turn_plan"]["steps"][0])
        self.hand("武装+", "打击", "打击")
        job = self.run_model(sequence(move(0), move(2, 0)))
        actions = automatic_actions(job)
        self.assertEqual(len(actions), 3)
        msg = json.loads(encode(self.payload, actions[1])[2:])
        self.assertTrue(msg["upgraded"])
        self.assertEqual(msg["index"], 2)
        self.assertFalse(self.payload["hand"][2]["upgraded"])

    def test_bad_explanation_separate_from_identity_and_safety(self):
        self.hand("痛击", "防御")
        self.payload["enemies"][0].update(intent="添加状态牌×3", intent_damage=None, intent_hits=None)
        job = self.run_model(sequence(move(0, 0), reason="应对攻击意图，造成999点伤害"))
        self.assertTrue(job["program_reason"])
        self.assertNotIn("999", job["summary"])
        self.assertIn("999", job["raw_response"])
        self.assertTrue(job["check"]["reason_check"]["errors"])
        self.assertEqual(automatic_actions(job)[0]["card_index"], 0)
        for reason in ("先打出防御。", "先攻击敌人2"):
            self.assertEqual(self.run_model(sequence(move(0, 0), reason=reason))["state"], "blocked")

    def test_zero_payoff_is_not_a_play_restriction(self):
        self.hand("被遗忘的仪式", "防御")
        self.payload["player"].update(exhaust_count=0, block=30)
        job = self.run_model(sequence(move(0), finish="wait"))
        self.assertEqual(automatic_actions(job)[0]["card_index"], 0)
        self.assertEqual(job["decision_trace"]["rules"][0]["allowed_target_indices"], [None])
        ctx, _ = self.service._decision_context(job["input"], self.adapter, automatic=True)
        schema = request_format([{"role": "user", "content": json.dumps(ctx)}])
        self.assertEqual(schema["required"], ["steps", "finish", "reason"])
        self.assertEqual(schema["properties"]["steps"]["items"]["properties"]["card_index"]["enum"], [0, 1])

    def test_rebound_suffix_keeps_wait_and_indices(self):
        self.hand("防御", "坚毅", "打击")
        before, _ = self.service._decision_context(self.automatic_input("obs"), self.adapter, automatic=True)
        plan = build_turn(before, sequence(move(0), move(1), finish="wait"))
        self.payload["hand"].pop(0)
        self.payload["player"].update(block=10, energy=2)
        now, _ = self.service._decision_context(self.automatic_input("obs"), self.adapter, automatic=True)
        remaining = remaining_turn(before, plan, now)
        self.assertEqual(remaining["rebound_sequence"]["steps"], [move(0)])
        self.assertEqual(remaining["finish"], "wait")
