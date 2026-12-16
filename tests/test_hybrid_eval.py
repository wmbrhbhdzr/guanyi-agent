"""Hybrid harness: synthetic images and responses only, no model service or network."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from guanyi.ai.llm_client import LlmResult
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.observation_service import ObservationService
from guanyi.core.errors import ValidationError
from guanyi.vision.images import prepare_image
from scripts import eval_hybrid as ev
from test_analysis import proposal, Retriever
from test_vision import FakeClient, valid_observation


class HybridTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.frame = self.root / 'frame.png'
        Image.new('RGB', (320, 180), '#b87941').save(self.frame)
        meta = prepare_image(self.frame).metadata()
        original = valid_observation()
        self.rec = dict(ok=True, game_profile='sts2', request_id='visual-fixture', image=meta,
                        image_path=str(self.frame), observation=original, backend='cloud')
        self.source = ObservationService(self.root / 'data/observations')
        first = self.source.create(self.rec)
        edit = self.source.set_value(first['task_id'], 0, ['player', 'energy'], 2)
        self.task = self.source.save(first['task_id'], edit['revision'], confirm=True)
        self.case = dict(key='sample', path=str(self.frame), sha=meta['source_sha256'],
                         submitted=meta['submitted_sha256'], task_id=first['task_id'],
                         revision=self.task['revision'], confirmed=self.task['payload'])
        self.cloud = FakeClient(LlmResult(ok=True, model=ev.CLOUD, text=json.dumps(original), attempts=1,
                                         finish_reason='stop', usage={'prompt_tokens': 123, 'completion_tokens': 50},
                                         cost={'cost_total_yuan': .001}))
        self.cloud.model, self.cloud.retries = ev.CLOUD, 0
        self.cloud.base_url, self.cloud.api_key = 'https://api.deepseek.com', 'fixture'
        self.local = FakeClient(LlmResult(ok=True, model='fixture', text=json.dumps(proposal()), attempts=1,
                                         finish_reason='stop'))
        self.local.model, self.local.max_tokens = 'fixture', 384
        for helper in (patch.object(ev, 'ROOT', self.root), patch.object(ev, 'local_ready'),
                       patch.object(ev, 'LlamaCppTextClient', return_value=self.local),
                       patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('unexpected network'))):
            helper.start()
            self.addCleanup(helper.stop)

    def preview(self):
        # The synthetic image is below gallery layout size. Use whatever local fallback is installed.
        old = ev.VisionService(client=self.cloud).recognize(self.frame, game='sts2', backend='cloud', save=False)
        self.cloud.messages.clear()
        ev.save(self.root / 'baseline.json', {**old, 'backend': 'local'})
        ev.save(self.root / 'index.json', {'sample': str(self.root / 'baseline.json')})
        ev.save(self.root / 'inputs.json', {'sample': self.case})
        return ev.prepare(self.root / 'inputs.json', self.root / 'index.json', self.root / 'plan')

    def test_missing_local_manifests_use_bundled_references(self):
        with (patch.object(ev.sts2_icons, 'CACHE', self.root / 'no-icons'),
              patch.object(ev.sts2_monsters, 'CACHE', self.root / 'no-monsters')):
            snapshot = ev.gallery_snapshot()
            self.assertEqual(snapshot['icons'], ev.sha((ev.sts2_icons.BUNDLED / 'references.json').read_bytes()))
            self.assertEqual(snapshot['icons'], snapshot['monsters'])

    def test_preflight_is_local_and_changes_block_upload(self):
        plan = self.preview()
        ev.validate_plan(plan)
        self.assertFalse(self.cloud.messages or self.local.messages)
        self.assertNotIn('base64,', json.dumps(plan))
        plan['cases'][0]['request']['texts'][0] += 'changed'
        with self.assertRaisesRegex(ValueError, '授权清单不同'):
            ev.evaluate(plan, self.root / 'run', cloud=self.cloud, max_requests=1, budget=1)
        self.assertFalse(self.cloud.messages or self.local.messages)
        self.frame.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, '原图重复或被替换'):
            ev.validate_plan(plan)

    def test_live_path_confirms_an_isolated_copy_and_cannot_repeat(self):
        plan = self.preview()
        folder = self.root / 'run'
        report = ev.evaluate(plan, folder, cloud=self.cloud, max_requests=1, budget=1)
        self.assertEqual((report['cloud_requests'], report['completed'], report['accepted']), (1, 1, 1))
        row = report['cases'][0]
        self.assertEqual(row['score']['differences'][0]['read'], 3)
        self.assertEqual(row['score']['differences'][0]['expected'], 2)
        self.assertIsNone(report['human_review_ms'])
        self.assertEqual(report['intent_groups'], row['intent_groups'])
        self.assertEqual(row['analysis']['image_status'], 'confirmed_text_only')
        self.assertNotEqual(row['task_id'], row['analysis']['observation_id'])
        parts = self.local.messages[0][1]['content']
        self.assertEqual([p['type'] for p in parts], ['text'])
        self.assertEqual(json.loads(parts[0]['text'])['visual_observation']['player']['energy'], 2)
        self.assertEqual(ev.checked_task(plan['cases'][0]), self.task)
        with self.assertRaises(FileExistsError):
            ev.evaluate(plan, folder, cloud=self.cloud, max_requests=1, budget=1)
        self.assertEqual(len(self.cloud.messages), 1)

    def test_unknown_cost_stops_and_never_calls_local(self):
        plan = self.preview()
        self.cloud.result = LlmResult(ok=False, model=ev.CLOUD, error={'code': 'timeout'}, attempts=1)
        with self.assertRaisesRegex(ValueError, 'timeout'):
            ev.evaluate(plan, self.root / 'run', cloud=self.cloud, max_requests=1, budget=1)
        result = ev.read(self.root / 'run/summary.json')
        self.assertEqual(result['unknown_cost'], ['sample'])
        self.assertEqual((result['cloud_requests'], result['cloud_retries']), (1, 0))
        self.assertIsNone(result['pipeline'])
        self.assertFalse(self.local.messages)

    def test_stale_confirmation_and_missing_budget_stop_before_request(self):
        plan = self.preview()
        self.source.transition(self.task['task_id'], self.task['revision'], 'review')
        with self.assertRaisesRegex(ValidationError, '尚未确认'):
            ev.validate_plan(plan)
        for count, budget in ((1, 1), (0, .01), (0, float('nan')), (0, float('inf'))):
            with self.assertRaises(ValueError):
                ev.allow_next(count, 1, 0, budget)
        self.assertFalse(self.cloud.messages or self.local.messages)

    def test_review_revision_invalidates_old_suggestion_without_touching_source(self):
        obs = ObservationService(self.root / 'reviews')
        service = AnalysisService(obs, client=object(), retriever=Retriever(), out_dir=self.root / 'analysis')
        result = ev.decide(service, self.rec, self.task, self.local)
        self.assertEqual(result['state'], 'succeeded')
        obs.transition(result['observation_id'], result['observation_revision'], 'review')
        stale = service.snapshot(result['analysis_id'])
        self.assertEqual((stale['state'], stale['proposal']), ('stale', None))
        self.assertEqual(ev.checked_task(self.case), self.task)

    def test_no_request_on_mismatched_source_or_duplicated_call(self):
        bad = copy.deepcopy(self.rec)
        bad['image']['submitted_sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, '不是同一张图'):
            ev.review_result(self.source, bad, self.task)
        gate = ev.VisionGate()
        service = ev.VisionService(client=gate)
        for _ in range(2):
            service.recognize(self.frame, game='sts2', backend='cloud', save=False)
        self.assertIn('重复请求', gate.problem)
        self.assertFalse(gate.forwarded)

    def test_intent_groups_are_symmetric_and_require_matching_numbers_and_order(self):
        expected = valid_observation()
        expected['enemies'] = [dict(intent='增益'), dict(intent='红色向下箭头，减益'),
                               dict(intent='攻击+增益', intent_damage=4, intent_hits=2), dict(intent='添加状态牌×3')]
        actual = copy.deepcopy(expected)
        actual['enemies'][0]['intent'] = '蓝色向上箭头，增益'
        actual['enemies'][1]['intent'] = '减益'
        self.assertEqual(ev.intent_groups(actual, expected), dict(total=4, strict=2, equivalent=4, extra=0))
        self.assertEqual(ev.intent_groups(expected, actual), ev.intent_groups(actual, expected))
        self.assertEqual(len(ev.score(actual, expected)['differences']), 2)
        actual['enemies'][0]['intent_damage'] = 0
        actual['enemies'][1]['intent'] = '红色向下箭头'
        actual['enemies'][2]['intent_hits'] = 1
        actual['enemies'][3]['intent'] = '添加状态牌×2'
        actual['enemies'].append(dict(intent='逃跑'))
        self.assertEqual(ev.intent_groups(actual, expected), dict(total=4, strict=0, equivalent=0, extra=1))
        actual['enemies'] = list(reversed(expected['enemies']))
        self.assertEqual(ev.intent_groups(actual, expected)['equivalent'], 0)
        actual['enemies'] = [dict(intent='增益'), {}, dict(intent='攻击+蓝色向上箭头，增益', intent_damage=4, intent_hits=2)]
        self.assertEqual(ev.intent_groups(actual, expected)['equivalent'], 2)

    def test_differences_and_extras_are_not_mixed(self):
        expected = valid_observation()
        expected['hand'][0]['upgraded'] = None
        actual = copy.deepcopy(expected)
        actual['hand'][0]['upgraded'] = False
        actual['player']['energy'] = None
        result = ev.score(actual, expected)
        self.assertEqual((result['total']-result['matched'], result['extra']), (1, 1))
        self.assertEqual(ev.totals([result])['exact'], 0)
        self.assertEqual(ev.timing(list(range(1, 28)))['p95_ms'], 26)
