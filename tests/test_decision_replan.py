"""Synthetic responses and bundled card text only. No game actions or external requests."""
import json
import tempfile
import unittest
from copy import deepcopy

from guanyi.ai.llamacpp import request_format
from guanyi.ai.llm_client import LlmResult
from guanyi.analysis.sts2 import Sts2AnalysisAdapter
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.play_plan import automatic_actions
from guanyi.app.window_advice import job_tip
from guanyi.ui.analysis_panel import decision_details
from test_model_segment import move, sequence
from test_sts2_turn import card
from test_vision import valid_observation


def status(name):
    return dict(name=name, cost=None, cost_marked=False, upgraded=None)


class Replies:
    model = "simulation"

    def __init__(self, values):
        self.values = iter(values)
        self.requests = []

    def chat(self, messages, **kwargs):
        self.requests.append((deepcopy(messages), kwargs["deadline"]))
        val = next(self.values)
        if callable(val):
            val = val()
        if isinstance(val, LlmResult):
            return val
        return LlmResult(ok=True, text=json.dumps(val, ensure_ascii=False), finish_reason="stop",
                         model=self.model, attempts=1, cost={"cost_total_yuan": .01},
                         usage={"total_tokens": 100, "prompt_tokens_details": {"cached_tokens": 10}})


class ReplanTests(unittest.TestCase):
    def setUp(self):
        self.payload = valid_observation()
        self.enemy = self.payload["enemies"][0]
        self.enemy.update(hp=34, max_hp=64, block=0, statuses=[], intent="添加状态牌×3",
                          intent_damage=None, intent_hits=None)
        self.payload["player"].update(energy=3, block=0)
        self.payload["hand"] = [card("防御"), card("打击"), card("防御"), card("打击"), status("感染")]
        self.bad = sequence(move(0), move(1, 0), move(2), move(3, 0))
        self.good = sequence(move(3, 0), move(0), move(1, 0))
        self.revision = 0
        self.folder = self.enterContext(tempfile.TemporaryDirectory())

    def automatic_input(self, oid):
        return dict(payload=deepcopy(self.payload), revision=self.revision, run_id="run", game="sts2",
                    source=dict(kind="window"))

    def hand_evidence(self, oid):
        return None

    def snapshot(self, oid):
        return dict(revision=self.revision, state="review")

    def analyze(self, *answers, current_check=None, backend="local"):
        self.client = Replies(answers)
        self.svc = AnalysisService(self, self.client, local_client=self.client, out_dir=self.folder)
        self.aid = self.svc.start("obs", backend, automatic=True)["analysis_id"]
        return self.svc.run(self.aid, current_check=current_check)

    def test_replans_from_original_once_and_dispatches_only_the_adopted_reply(self):
        for backend in ("local", "cloud"):
            frames = iter([True, True])
            j = self.analyze(self.bad, self.good, backend=backend, current_check=lambda: next(frames))
            self.assertEqual(j["state"], "succeeded", j.get("summary"))
            self.assertEqual(len(self.client.requests), 2)
            (a, d1), (b, d2) = self.client.requests
            self.assertEqual(d1, d2)
            a = json.loads(a[-1]["content"][0]["text"])
            b = json.loads(b[-1]["content"])
            self.assertIn("第4步", b.pop("重新决策"))
            self.assertEqual(a, b)
            self.assertEqual(a["本局联动"], j["decision_trace"]["experience"]["message"]["本局联动"])
            self.assertNotIn("basis", a)
            self.assertEqual(j["attempts"], 2)
            self.assertEqual(j["usage"]["total_tokens"], 200)
            self.assertEqual(j["cost"]["cost_total_yuan"], .02)
            trace = j["decision_trace"]["correction"]
            self.assertEqual(trace["original"]["model_sequence"], self.bad)
            self.assertEqual(trace["reply"]["model_sequence"], self.good)
            self.assertEqual(trace["issue"]["code"], "energy")
            self.assertEqual(trace["selected"], "reply")
            self.assertEqual(j["model_sequence"], self.good)
            self.assertEqual(j["check"]["segment"]["hp_after"], [22])
            self.assertEqual([s.get("card_index") for s in automatic_actions(j)], [3, 0, 1, None])
            self.assertIn("首次原答", decision_details(j))
            self.assertIn("感染留手", job_tip(j).detail)
            self.assertEqual(j["turn_plan"]["end_damage"]["uncovered"], 0)

    def test_explicit_counts_get_one_new_decision_not_an_inferred_swap(self):
        reason = ("若留手“感染”将受3点伤害。现有0格挡，打出一张“防御”可获5格挡。"
                  "剩余2点能量打出两张“打击”共12点伤害，虽未击杀但已削弱。")
        mismatch = sequence(move(0), move(1, 0), move(2), reason=reason)
        different = sequence(move(2), move(0), move(3, 0), reason="打出两张防御和一张打击。")
        for answer in [self.good, different]:
            job = self.analyze(mismatch, answer)
            self.assertEqual(job["state"], "succeeded")
            self.assertEqual(len(self.client.requests), 2)
            audit = job["decision_trace"]["correction"]
            self.assertEqual(audit["issue"]["code"], "card_counts")
            self.assertEqual(audit["issue"]["declared"], {"防御": 1, "打击": 2})
            self.assertEqual(audit["issue"]["played"], {"防御": 2, "打击": 1})
            self.assertIn("打击[1, 3]", audit["feedback"])
            self.assertNotIn("无法证实击杀", str(audit["original_check"]))
            self.assertIn("出牌张数不一致", decision_details(job))
            self.assertIn("出牌张数不一致", job["summary"])
            self.assertEqual(job["model_sequence"], answer)
            self.assertEqual([s.get("card_index") for s in automatic_actions(job)],
                             [m["card_index"] for m in answer["steps"]] + [None])

    def test_second_count_conflict_never_dispatches_an_ambiguous_answer(self):
        mismatch = sequence(move(0), move(1, 0), move(2), reason="先打出1张‘防御’和2张「打击」。")
        for first in (mismatch, self.bad):
            job = self.analyze(first, mismatch)
            self.assertEqual(len(self.client.requests), 2)
            self.assertEqual(job["state"], "blocked")
            self.assertIsNone(job["proposal"])
            self.assertIsNone(job["turn_plan"])
            self.assertEqual(job["decision_trace"]["correction"]["selected"], "none")
            self.assertIn("动作对应防御2张", job["summary"])
            with self.assertRaises(ValueError):
                automatic_actions(job)

    def test_count_check_ignores_alternatives_partial_counts_and_boundaries(self):
        two_guards = sequence(move(0), move(1, 0), move(2))
        for reason in ["若打出一张防御，再打出两张打击。", "打出一张防御和两张打击不划算。",
                       "打出一张防御，或打出两张打击。", "可以选择打出一张防御，再打出两张打击。",
                       "手中有两张打击。打出一张防御。", "打出两张打击。", "先打出一张防御，再打出一张打击。",
                       "打出一张防御，再打出两张攻击牌。", "打出一张打击，随后打出两张防御。",
                       "打出一张防御，打出两张打击。改为多挡伤害。", "虽未击杀但已经削弱敌人。"]:
            with self.subTest(reason=reason):
                job = self.analyze(dict(two_guards, reason=reason))
                self.assertEqual(len(self.client.requests), 1)
                self.assertEqual(job["state"], "succeeded")
        self.assertEqual(job["check"]["reason_check"]["errors"], [])
        positive = self.analyze(dict(two_guards, reason="首击未击杀，最后一击击杀。"))
        self.assertIn("无法证实击杀", str(positive["check"]["reason_check"]["errors"]))
        line = dict(two_guards, reason="打出一张防御，再打出两张打击。")
        self.assertEqual(self.analyze(dict(line, finish="wait"))["state"], "succeeded")
        self.assertEqual(len(self.client.requests), 1)
        self.payload["hand"][3] = card("打击+")
        self.assertEqual(self.analyze(line)["state"], "succeeded")
        self.assertEqual(len(self.client.requests), 1)

    def test_incomplete_cloud_reasoning_has_no_executable_steps_or_vision_advice(self):
        partial = LlmResult(ok=False, error={"code": "empty_response"}, finish_reason="length",
                            usage={"completion_tokens": 1800, "completion_tokens_details": {"reasoning_tokens": 1800}})
        job = self.analyze(partial, backend="cloud")
        self.assertEqual(job["state"], "failed")
        self.assertEqual(job["error"]["code"], "output_limit")
        self.assertIn("推理占 1800", job["summary"])
        self.assertNotIn("参考图", job["error"]["action"])
        self.assertIsNone(job["proposal"])
        self.assertEqual(len(self.client.requests), 1)

    def test_first_error_target_and_repeated_slot_each_get_one_retry(self):
        for problem in [sequence(move(1, 7)), sequence(move(1, 0), move(1, 0)),
                        sequence(move(0, 0)), sequence(move(4))]:
            j = self.analyze(problem, self.good)
            self.assertEqual(j["model_sequence"], self.good)
            self.assertEqual(len(self.client.requests), 2)

    def test_fallback_is_one_safe_prefix_never_an_implicit_pass(self):
        bad_again = sequence(move(1, 0), move(1, 0))
        for second, slots in [(bad_again, [1]), (sequence(move(3, 99)), [0, 1, 2]), ({}, [0, 1, 2])]:
            j = self.analyze(self.bad, second)
            self.assertEqual(j["state"], "succeeded")
            self.assertEqual(len(self.client.requests), 2)
            self.assertEqual([s["card_index"] for s in automatic_actions(j)], slots)
            self.assertEqual(j["turn_plan"]["finish"], "wait")
        j = self.analyze(self.bad, sequence(finish="abstain"))
        self.assertEqual(j["state"], "abstained")
        self.assertIsNone(j["turn_plan"])

    def test_no_retry_for_normal_boundary_prose_or_uncertainty(self):
        for name in ("坚毅", "耸肩无视", "武装", "破灭"):
            self.payload["hand"][0] = card(name)
            j = self.analyze(sequence(move(0), move(1, 0)))
            self.assertEqual(len(self.client.requests), 1)
            self.assertEqual(j["turn_plan"]["finish"], "wait")
            self.assertNotIn("end_damage", j["turn_plan"])
        self.payload["hand"][0] = card("防御")
        j = self.analyze(sequence(move(0), reason="提前结束回合就能规避感染伤害"))
        self.assertEqual(len(self.client.requests), 1)
        self.assertTrue(j["program_reason"])
        self.assertNotIn("规避感染", j["summary"])
        self.assertEqual(j["turn_plan"]["end_damage"]["damage"], 3)

    def test_stale_frame_or_cancel_never_authorizes_a_retry_or_dispatch(self):
        for frames, calls in [([False], 1), ([True, False], 2)]:
            states = iter(frames)
            j = self.analyze(self.bad, self.good, current_check=lambda: next(states))
            self.assertEqual((j["state"], len(self.client.requests)), ("stale", calls))
            self.assertIsNone(j["proposal"])

        def cancel():
            self.svc.cancel(self.aid)
            return True

        j = self.analyze(self.bad, current_check=cancel)
        self.assertEqual((j["state"], len(self.client.requests)), ("cancelled", 1))

        def edit():
            self.revision += 1
            return self.good

        j = self.analyze(self.bad, edit)
        self.assertEqual(j["state"], "stale")
        self.assertIsNone(j["proposal"])

    def test_model_change_and_failed_requests_do_not_release_the_old_prefix(self):
        for response, state in [
                (LlmResult(ok=True, model="changed", text=json.dumps(self.good), finish_reason="stop"), "stale"),
                (LlmResult(ok=False, error={"code": "timeout"}), "timeout"),
                (LlmResult(ok=False, error={"code": "network_error"}), "failed")]:
            job = self.analyze(self.bad, response)
            self.assertEqual(job["state"], state)
            self.assertIsNone(job["proposal"])
            self.assertEqual(len(self.client.requests), 2)

    def test_payment_bound_is_not_applied_to_dynamic_costs_or_free_cards(self):
        def limit():
            ctx, _ = AnalysisService(self, client=object())._decision_context(
                self.automatic_input("obs"), Sts2AnalysisAdapter(), automatic=True)
            schema = request_format([{"role": "user", "content": json.dumps(ctx)}])
            self.assertEqual(schema["required"], ["reason", "steps", "finish"])
            return schema["properties"]["steps"]["maxItems"]

        self.assertEqual(limit(), 3)
        for extra in (card("愤怒", 0), card("踩踏", 3), card("放血", 0), card("武装+"), card("坚毅")):
            self.payload["hand"][0] = extra
            self.assertEqual(limit(), 4, extra)

    def test_already_played_upgrade_target_is_identified_without_choosing_a_replacement(self):
        self.payload["hand"] = [card("武装"), card("武装"), card("火焰屏障", 2)]
        bad = sequence(move(2), move(0, upgrade=2), finish="wait")
        good = sequence(move(0, upgrade=1), finish="wait")
        job = self.analyze(bad, good)
        feedback = job["decision_trace"]["correction"]["feedback"]
        self.assertIn("升级目标索引2", feedback)
        self.assertIn("第1步已经打出", feedback)
        self.assertEqual(job["model_sequence"], good)
        self.assertEqual(job["turn_plan"]["steps"][0]["upgrade_index"], 1)

    def test_held_damage_shares_block_without_conflating_enemy_intent(self):
        self.payload["hand"] = [card("防御"), status("感染"), status("感染"), status("灼伤")]
        self.enemy.update(intent="攻击", intent_damage=4, intent_hits=1)
        j = self.analyze(sequence(move(0)))
        self.assertEqual(j["tactics"]["已知攻击意图合计"], 4)
        end = j["turn_plan"]["end_damage"]
        self.assertEqual((end["damage"], end["uncovered"], end["total_uncovered"]), (8, 3, 7))
        self.assertEqual([s["card_index"] for s in end["cards"]], [1, 2, 3])
        self.payload["player"]["hp"] = 7
        self.assertTrue(self.analyze(sequence(move(0)))["turn_plan"]["lethal_risk"])

    def test_removed_card_and_unknown_upgrade_do_not_supply_fake_damage(self):
        self.payload["hand"] = [card("毒素"), status("凋萎"), status("感染")]
        j = self.analyze(sequence(move(0)))
        self.assertEqual(j["tactics"]["回合末伤害待核对牌位"], [1])
        self.assertEqual(j["tactics"]["全部留手时已知伤害"], 8)
        self.assertEqual(j["turn_plan"]["end_damage"]["damage"], 3)
        self.payload["hand"][1].update(name="凋萎+", upgraded=True)
        j = self.analyze(sequence())
        self.assertEqual(j["turn_plan"]["end_damage"]["damage"], 14)
