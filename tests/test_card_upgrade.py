"""Upgrade tri-state contract; pixel behavior is separately checked online."""

import json
import unittest

from guanyi.vision.schema import parse_observation, summarize_observation
from guanyi.vision.prompts import build_messages, PROMPT_VERSION
from guanyi.analysis.sts2 import Sts2AnalysisAdapter
from test_vision import valid_observation
from test_analysis import proposal


class UpgradeTests(unittest.TestCase):
    def test_01_tri_state_and_visible_suffix_survive_parse(self):
        value=valid_observation()
        value['hand']=[{'name':'打击+','cost':1,'upgraded':True},
                       {'name':'防御','cost':1,'upgraded':False},
                       {'name':None,'cost':None,'upgraded':None}]
        parsed=parse_observation(json.dumps(value))
        self.assertEqual([c['upgraded'] for c in parsed['hand']],[True,False,None])
        summary=summarize_observation(parsed)
        for phrase in ('打击+','已升级','未升级','升级状态未识别'):
            self.assertIn(phrase,summary)

    def test_02_sts2_visual_rules_not_applied_to_generic(self):
        class Frame:
            data_uri='data:image/png;base64,fixture'
        generic=build_messages(Frame())[0]['content']
        adapted=build_messages(Frame(),game='sts2')[0]['content']
        self.assertNotIn('绿色名称并带',generic)
        for phrase in ('绿色名称并带','upgraded=false','外框','遮挡'):
            self.assertIn(phrase,adapted)
        self.assertEqual(PROMPT_VERSION,'vision-v7')

    def test_transcribed_plus_consistent_on_both_sts2_backends(self):
        from guanyi.vision.profiles import apply_rules
        for name, before in (("愤怒+", False), ("防御＋", None)):
            for game, local in (("sts2", True), ("sts2", False), ("generic", False)):
                with self.subTest(name=name, game=game, local=local):
                    value = valid_observation()
                    card = {"name":name, "cost":0, "upgraded":before}
                    value["hand"] = [card]
                    changes = apply_rules(value, game, check_enemy_names=local)
                    if game == "sts2":
                        self.assertIs(card["upgraded"], True)
                        self.assertEqual(changes[0]["previous"], before)
                    else:
                        self.assertIs(card["upgraded"], before)

    def test_03_upgraded_suffix_resolves_base_target_rule(self):
        adapter=Sts2AnalysisAdapter()
        self.assertEqual(adapter.rule_for('打击+')['target'],'AnyEnemy')
        self.assertEqual(adapter.rule_for('防御＋')['target'],'Self')

    def test_04_known_upgrade_does_not_raise_unknown_warning(self):
        value=valid_observation();value['hand'][0]['upgraded']=False
        result=Sts2AnalysisAdapter().check(proposal(),value,[{'id':'K1'}])
        self.assertFalse(any('升级状态未知' in w for w in result['warnings']))
        value['hand'][0]['upgraded']=None
        result=Sts2AnalysisAdapter().check(proposal(),value,[{'id':'K1'}])
        self.assertTrue(any('升级状态未知' in w for w in result['warnings']))

    def test_05_unplayable_card_unknown_upgrade_not_actionable_uncertainty(self):
        value=valid_observation()
        value['hand'].append({'name':'笨拙','cost':None,'upgraded':None,'playable':False})
        result=Sts2AnalysisAdapter().check(proposal(),value,[{'id':'K1'}])
        self.assertFalse(any('升级状态未知' in w for w in result['warnings']))
