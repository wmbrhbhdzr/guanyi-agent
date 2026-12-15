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
        self.assertIn('不按牌名补值', adapted)
        local = build_messages(Frame(), game='sts2', local=True, include_hand_crop=False)[0]['content']
        for prompt in (local, adapted):
            for rule in ('笨拙', '具有虚无', '不可打出的诅咒牌', '所有伤害和生命减少效果'):
                self.assertNotIn(rule, prompt)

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

    def test_06_local_sts2_prompt_excludes_frame_and_gold_banner(self):
        import io
        from PIL import Image
        from guanyi.vision.images import ImageFrame

        buf = io.BytesIO()
        size = (320, 180)
        Image.new('RGB', size, 'black').save(buf, format='PNG')
        frame = ImageFrame(buf.getvalue(), 'fixture.png', size, size, 'fixture')
        local_sts2 = build_messages(frame, game='sts2', local=True)[0]['content']
        local_generic = build_messages(frame, game='generic', local=True)[0]['content']
        for phrase in ('金色稀有标题底', '外框', '遮挡', 'null'):
            self.assertIn(phrase, local_sts2)
        self.assertNotIn('金色稀有标题底', local_generic)

    def test_07_verify_card_upgrades_skips_consistent_hand(self):
        import time
        from PIL import Image
        from guanyi.vision.card_upgrades import verify_card_upgrades

        class FakeFrame:
            source_sha256 = 'abc'
            def native_image(self):
                return Image.new('RGB', (400, 300), 'black')

        class ShouldNotCall:
            def chat(self, *args, **kwargs):
                raise AssertionError('should not call client when no contradiction')

        obs = valid_observation()
        obs['hand'] = [
            {'name': '势不可当', 'cost': 2, 'upgraded': False},
            {'name': '愤怒+', 'cost': 0, 'upgraded': True},
            {'name': '打击', 'cost': 1, 'upgraded': None},
        ]
        report, changes = verify_card_upgrades(FakeFrame(), obs, ShouldNotCall(), time.monotonic() + 10, None)
        self.assertEqual(report['checked'], 0)
        self.assertEqual(changes, [])

    def test_08_verify_card_upgrades_handles_three_verdicts(self):
        import time
        from types import SimpleNamespace
        from PIL import Image
        from guanyi.vision.card_upgrades import verify_card_upgrades

        class FakeFrame:
            source_sha256 = 'abc'
            def native_image(self):
                return Image.new('RGB', (640, 360), 'black')

        class FakeClient:
            def __init__(self, payload):
                self.payload = payload
            def chat(self, *args, **kwargs):
                return SimpleNamespace(
                    ok=True,
                    finish_reason='stop',
                    text=json.dumps(self.payload, ensure_ascii=False),
                    usage={'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15},
                    latency_ms=12.0,
                    model='qwen3.5-4b',
                    error=None,
                )

        # 1. Misjudged upgrade (no plus) -> False
        obs = valid_observation()
        obs['hand'] = [{'name': '势不可当', 'cost': 2, 'upgraded': True}]
        report, changes = verify_card_upgrades(
            FakeFrame(), obs, FakeClient({'C1': {'visible_name': '势不可当', 'has_plus': 'no'}}),
            time.monotonic() + 10, None,
        )
        self.assertEqual(report['checked'], 1)
        self.assertEqual(report['resolved'], 1)
        self.assertIs(obs['hand'][0]['upgraded'], False)
        self.assertEqual(obs['hand'][0]['name'], '势不可当')
        self.assertEqual(changes[0]['field'], 'hand[0].upgraded')

        # 2. Missed '+' suffix in first pass -> True and restore '+'
        obs2 = valid_observation()
        obs2['hand'] = [{'name': '愤怒', 'cost': 0, 'upgraded': True}]
        report2, changes2 = verify_card_upgrades(
            FakeFrame(), obs2, FakeClient({'C1': {'visible_name': '愤怒+', 'has_plus': 'yes'}}),
            time.monotonic() + 10, None,
        )
        self.assertEqual(report2['resolved'], 1)
        self.assertIs(obs2['hand'][0]['upgraded'], True)
        self.assertEqual(obs2['hand'][0]['name'], '愤怒+')
        self.assertEqual(changes2[0]['field'], 'hand[0].name')

        # 3. Occluded / unclear tail -> None
        obs3 = valid_observation()
        obs3['hand'] = [{'name': '势不可当', 'cost': 2, 'upgraded': True}]
        report3, changes3 = verify_card_upgrades(
            FakeFrame(), obs3, FakeClient({'C1': {'visible_name': None, 'has_plus': 'unclear'}}),
            time.monotonic() + 10, None,
        )
        self.assertEqual(report3['resolved'], 0)
        self.assertIsNone(obs3['hand'][0]['upgraded'])
        self.assertEqual(changes3[0]['field'], 'hand[0].upgraded')
