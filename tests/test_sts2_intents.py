"""Synthetic intent transcriptions, not inference or gameplay results."""

import copy
import unittest

from guanyi.analysis.sts2 import Sts2AnalysisAdapter
from guanyi.analysis.sts2_tactics import attacking, check_pressure
from guanyi.vision.schema import observation_warnings, summarize_observation
from guanyi.vision.sts2_intents import intent_label, intent_parts
from scripts.eval_hybrid import intent_groups, score
from test_vision import valid_observation


class IntentTests(unittest.TestCase):
    def test_ordered_components_and_independent_numbers(self):
        enemy = dict(intent_damage=6, intent_hits=2)
        expected = [dict(kind="attack", damage=6, hits=2), dict(kind="status_card", count=3),
                    dict(kind="buff"), dict(kind="defend")]
        for text in ("攻击+添加状态牌×3+蓝色向上箭头，增益+盾牌，防守",
                     "攻击、添加3张状态牌、增益、防御", "攻击（6×2），状态牌 x 3 ＋ 增益, 防守"):
            with self.subTest(text=text):
                parts = intent_parts(dict(enemy, intent=text))
                self.assertEqual(parts, expected)
                self.assertEqual(intent_label(parts), "攻击、添加状态牌×3、增益、防御")

    def test_purple_card_description_needs_an_explicit_adjacent_status_label(self):
        payload = valid_observation()
        enemy = payload["enemies"][0]
        enemy.update(intent_damage=None, intent_hits=None, intent="蓝色向上箭头，增益+紫色竖卡片，添加状态牌×1")
        self.assertEqual(intent_parts(enemy), [dict(kind="buff"), dict(kind="status_card", count=1)])
        self.assertIsNone(Sts2AnalysisAdapter().automatic_hold(payload))
        self.assertEqual(intent_parts(dict(intent="紫色卡牌形图标，添加2张状态牌+攻击",
                                          intent_damage=6, intent_hits=1)),
                         [dict(kind="status_card", count=2), dict(kind="attack", damage=6, hits=1)])
        for word in ("紫色竖卡片", "紫色竖卡片，效果不明", "紫色竖卡片，减益",
                     "紫色竖卡片，添加状态牌×0", "紫色竖卡片+添加状态牌×1", "紫色竖卡片，攻击"):
            enemy.update(intent=word)
            with self.subTest(word=word):
                self.assertTrue(Sts2AnalysisAdapter().automatic_hold(payload))

    def test_shape_alone_negation_and_unknowns_are_not_interpreted(self):
        for text in ("蓝色向上箭头", "红色向下箭头", "盾牌", "不会攻击", "攻击力", "状态牌×0", "沙漏"):
            self.assertEqual(intent_parts(dict(intent=text)), [dict(kind="other", text=text)])
            self.assertFalse(attacking(dict(intent=text)))
        self.assertEqual(intent_parts(dict(intent=None)), [])
        self.assertEqual(intent_parts(dict(intent="添加状态牌+沙漏+卡牌减益+减益+减益")), [
            dict(kind="status_card", count=None), dict(kind="other", text="沙漏"),
            dict(kind="card_debuff"), dict(kind="debuff"), dict(kind="debuff")])

    def test_strict_and_structured_scores_are_separate(self):
        target = valid_observation()
        target["enemies"][0]["intent"] = "攻击、添加状态牌×2、防御"
        actual = copy.deepcopy(target)
        row = actual["enemies"][0]
        row["intent"] = "攻击+添加2张状态牌+防守"
        self.assertEqual(intent_groups(actual, target), dict(total=1, extra=0, strict=0, equivalent=1))
        self.assertEqual(len(score(actual, target)["differences"]), 1)
        for text in ("攻击+防守+添加2张状态牌", "攻击+添加状态牌+防守", "攻击+添加3张状态牌+防守",
                     "攻击+卡牌减益+防守", "攻击+添加2张状态牌+防守+防守", "攻击9×1+添加2张状态牌+防守"):
            row["intent"] = text
            self.assertEqual(intent_groups(actual, target)["equivalent"], 0)

    def test_confirmed_text_drives_pressure_and_evidence_with_no_stale_projections(self):
        payload = valid_observation()
        enemy = payload["enemies"][0]
        enemy.update(intent="攻击、添加状态牌×5、增益", intent_damage=7, intent_hits=2)
        payload["enemies"] += [dict(enemy, hp=0), dict(enemy, intent="卡牌减益", intent_damage=None, intent_hits=None)]
        before = copy.deepcopy(payload)
        adapter = Sts2AnalysisAdapter()
        def tactics():
            return adapter.tactics(payload, [], adapter.context(payload))
        focus = tactics()
        self.assertEqual(focus["当前意图"], ["攻击、添加状态牌×5、增益", None, "卡牌减益"])
        self.assertEqual(focus["按敌人索引的攻击小计"], [14, None, None])
        self.assertEqual(focus["已知攻击意图合计"], 14)
        proposal = dict(reason="应对攻击意图。", cautions=[], target_index=None, evidence=focus["攻击意图依据"])
        errors = []
        check_pressure(proposal, payload, errors)
        self.assertEqual(errors, [])
        self.assertEqual(payload, before)
        enemy["intent"] = "添加状态牌×5"
        self.assertNotIn("已知攻击意图合计", tactics())
        check_pressure(proposal, payload, errors)
        self.assertTrue(errors)
        self.assertIn("数字归属", summarize_observation(payload, game="sts2"))

    def test_no_borrowing_digits_when_missing_contradictory_or_repeated(self):
        payload = valid_observation()
        row = payload["enemies"][0]
        adapter = Sts2AnalysisAdapter()
        for label, hits in (("攻击+添加状态牌×3", None), ("攻击9×1", 1), ("攻击+攻击", 1), ("攻击10×3", None)):
            row.update(intent=label, intent_hits=hits)
            focus = adapter.tactics(payload, [], adapter.context(payload))
            self.assertNotIn("已知攻击意图合计", focus)
            self.assertTrue(focus["部分意图或攻击数字未知"])
            self.assertEqual(intent_parts(row)[0]["hits"], None if label == "攻击+攻击" else hits)
            if label != "攻击+添加状态牌×3":
                self.assertTrue(observation_warnings(payload, game="sts2"))
