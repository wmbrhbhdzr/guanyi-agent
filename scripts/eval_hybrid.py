"""Frozen STS2 screenshot evaluation: prepare locally; send images only in the explicit live mode."""

import argparse
import base64
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guanyi.ai.llamacpp import LOCAL_MODEL, LlamaCppTextClient
from guanyi.ai.llm_client import LlmClient, LlmResult, compute_cost
from guanyi.analysis import config as analysis_config
from guanyi.analysis.sts2 import Sts2AnalysisAdapter
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.observation_service import ObservationService
from guanyi.app.vision_service import VisionService
from guanyi.vision import config, sts2_icons, sts2_monsters
from guanyi.vision.prompts import STS2_CLOUD_PROMPT_VERSION
from guanyi.vision.schema import load_unique_json, parse_observation
from guanyi.vision.sts2_intents import intent_parts
from scripts.eval_local_icons import fields


CLOUD = 'deepseek-flash'
PROMPT = STS2_CLOUD_PROMPT_VERSION + '-gallery'
# Reserve more than the inspected text bytes + two image allowances + message framing.
# This is an estimate in yuan, not a billing-provider hard limit.
INPUT_RESERVE = 16384
OUTPUT_LIMIT = 4096


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return load_unique_json(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def score(observation, reference):
    actual, target = fields(observation), fields(reference)
    diff, extras = [], []
    for key in target:
        if actual.get(key) != target[key]:
            diff.append(dict(field=key, expected=target[key], read=actual.get(key)))
    for key in actual:
        if key not in target:
            extras.append(dict(field=key, read=actual[key]))
    return dict(matched=len(target)-len(diff), total=len(target), extra=len(extras),
                differences=diff, extra_fields=extras)


def intent_groups(observation, reference):
    """Secondary diagnostic, never used to relax strict field or frame scores."""

    def groups(value):
        for i, enemy in enumerate(value.get('enemies') or []):
            group = tuple(enemy.get(key) for key in ('intent', 'intent_damage', 'intent_hits'))
            if group != (None, None, None):
                yield i, group

    def meaning(group):
        text, damage, hits = group
        # Keep stray numbers on non-attacks visible, too.
        return intent_parts(dict(intent=text, intent_damage=damage, intent_hits=hits)), damage, hits

    actual, target = dict(groups(observation)), dict(groups(reference))
    return dict(total=len(target), extra=len(actual.keys() - target.keys()),
                strict=sum(actual.get(i) == group for i, group in target.items()),
                equivalent=sum(i in actual and meaning(actual[i]) == meaning(group) for i, group in target.items()))


def unmarked_cards(observation, reference):
    """Old null costs are unlabelled, not evidence for or against a missing badge."""
    actual = {i for i, c in enumerate(observation.get('hand') or []) if c.get('cost_marked') is False}
    hand = reference.get('hand') or []
    expected = {i for i, c in enumerate(hand) if c.get('cost_marked') is False}
    marked = {i for i, c in enumerate(hand) if c.get('cost') is not None}
    return dict(total=len(expected), matched=len(actual & expected), marked=len(marked),
                false_positive=len(actual & marked), ungraded=len(actual - expected - marked))


def totals(scores):
    return dict(frames=len(scores), exact=sum(not s['differences'] and not s['extra'] for s in scores),
                **{k: sum(s[k] for s in scores) for k in ('matched', 'total', 'extra')})


def gallery_snapshot():
    snapshot = {}
    for name, module in [('icons', sts2_icons), ('monsters', sts2_monsters)]:
        manifest = module.CACHE / 'manifest.json'
        if not manifest.is_file():
            manifest = module.BUNDLED / 'references.json'
        snapshot[name] = sha(manifest.read_bytes())
    return snapshot


def request_info(messages, options):
    require([m['role'] for m in messages] == ['system', 'user'] and isinstance(messages[0]['content'], str),
            '识图请求角色变化')
    require(set(options) <= {'temperature', 'thinking', 'max_tokens', 'timeout', 'deadline', 'cancel'},
            '未核对的识图参数')
    system, parts = messages[0]['content'], messages[1]['content']
    images, texts = [], []
    for part in parts:
        if part['type'] == 'text':
            texts.append(part['text'])
        else:
            require(part['type'] == 'image_url', '识图包含未知内容')
            uri = part['image_url']['url']
            require(uri.startswith('data:image/png;base64,'), '只允许本帧内联 PNG')
            images.append(sha(base64.b64decode(uri.split(',', 1)[1], validate=True)))
    require(1 <= len(images) <= 2, '不允许额外的参考图')
    require(options['max_tokens'] == OUTPUT_LIMIT and options['thinking'] == {'type': 'disabled'}
            and options['temperature'] == 0, '识图参数变化')
    text_bytes = sum(len(t.encode()) for t in [system, *texts])
    require(text_bytes + 1024 * len(images) + 1024 <= INPUT_RESERVE, '请求超出本轮输入预留')
    return dict(model=CLOUD, system_sha=sha(system.encode()), texts=texts, image_sha=images,
                messages_sha=fingerprint(messages), text_bytes=text_bytes,
                **{k: options[k] for k in ('max_tokens', 'temperature', 'thinking', 'timeout')})


class VisionGate:
    """No network by default. Compare the entire production request *before* forwarding it."""
    model = CLOUD

    def __init__(self, expected=None, client=None):
        self.expected, self.client = expected, client
        self.info = self.system = self.problem = None
        self.forwarded = False

    def chat(self, messages, **options):
        try:
            require(self.info is None, '同一帧重复请求')
            self.info = request_info(messages, options)
            self.system = messages[0]['content']
            if self.client is None:
                return LlmResult(ok=False, error={'code': 'preview_only'})
            require(self.info == self.expected, '实际图像、提示或参数与授权清单不同')
            require(self.client.model == CLOUD and self.client.retries == 0, '云端模型或重试设置变化')
        except (KeyError, TypeError, ValueError) as error:
            self.problem = str(error)
            raise
        self.forwarded = True
        return self.client.chat(messages, **options)


def checked_task(case):
    obs = ObservationService(ROOT / 'data/observations')
    task = obs.load(case['task_id'])
    confirmed = obs.confirmed_input(case['task_id'])
    meta = confirmed['source']['image']
    require(confirmed['game'] == 'sts2' and confirmed['revision'] == case['revision']
            and meta['source_sha256'] == case['sha'] and meta['submitted_sha256'] == case['submitted']
            and Path(confirmed['source']['image_path']).resolve() == Path(case['path']).resolve(),
            '原图来源、局面或修订号已改变')
    if 'confirmed' in case:
        require(confirmed['payload'] == case['confirmed'], '确认值与输入清单不同')
    if 'task_sha' in case:
        require(fingerprint(task) == case['task_sha'], '确认记录已改变，须重新预检')
    return task


def prepare(inputs, baseline, out, selected=None):
    source, index = read(inputs), read(baseline)
    keys = list(index) if selected is None else selected
    require(keys and len(keys) == len(set(keys)) and set(keys) <= index.keys(), '样本为空、重复或不在基线内')
    require(config.MODEL == CLOUD and config.STS2_CLOUD_CROPS == {'status'}, '云端策略已变更')
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(mode='sts2-confirmed-replay', cloud=CLOUD, vision_version=PROMPT,
                local=LOCAL_MODEL, analysis_version=analysis_config.PROMPT_VERSION,
                gallery=gallery_snapshot(), cases=[])
    seen = set()
    for key in keys:
        x = source[key]
        require('confirmed' in x and x['sha'] not in seen, f'{key}：缺确认版或原图重复')
        seen.add(x['sha'])
        task = checked_task(x)
        old = read(index[key])
        require(old['ok'] and old['backend'] == 'local' and old['game_profile'] == 'sts2'
                and old['image']['source_sha256'] == x['sha'] and old['image']['submitted_sha256'] == x['submitted'],
                f'{key}：本地基线图片不符')
        gate = VisionGate()
        rec = VisionService(client=gate).recognize(x['path'], game='sts2', backend='cloud', save=False)
        require(not gate.problem and (rec['error'] or {}).get('code') == 'preview_only',
                gate.problem or f'{key}：未完成请求预检')
        require(rec['prompt_version'] == PROMPT and not rec['references']
                and rec['image']['source_sha256'] == x['sha'] and gate.info['image_sha'][0] == x['submitted']
                and rec['attached_crops'] == (['status'] if len(gate.info['image_sha']) == 2 else []),
                f'{key}：主图、裁图或请求类型不符')
        icons, monsters = rec['icon_gallery'], rec['monster_gallery']
        prior_monsters = old['monster_gallery']
        require(icons['revision'] == old['icon_gallery']['revision'] and icons['gallery_size'] == old['icon_gallery']['gallery_size']
                and (not monsters['rows'] or not prior_monsters['rows'] or
                     (monsters['revision'], monsters['templates']) == (prior_monsters['revision'], prior_monsters['templates'])),
                f'{key}：图库版本不同')
        require(plan.setdefault('system', gate.system) == gate.system, '系统提示不一致')
        case = {k: x[k] for k in ('path', 'sha', 'submitted', 'task_id', 'revision')}
        case.update(key=key, task_sha=fingerprint(task), request=gate.info, crops=rec['attached_crops'],
                    icons=icons['gallery_size'], gallery_revision=icons['revision'], monsters=monsters.get('templates'),
                    enemy_rows=len(monsters['rows']), expected_enemies=len(x['confirmed']['enemies']),
                    local_baseline=dict(path=str(index[key]), version=old['prompt_version'], model=old['model'],
                                        crops=old.get('attached_crops'), elapsed_ms=old['elapsed_ms'],
                                        score=score(old['observation'], task['payload'])))
        plan['cases'].append(case)
        print(key, '主图+裁图', 1, '+', len(case['crops']), '血条/确认敌人', case['enemy_rows'], '/', case['expected_enemies'], flush=True)
    plan['baseline'] = totals([c['local_baseline']['score'] for c in plan['cases']])
    plan['crop_count'] = sum(len(c['crops']) for c in plan['cases'])
    save(out / 'plan.json', plan)
    print('仅预检，未请求模型。帧数、裁图数、清单 SHA-256：', len(keys), plan['crop_count'], sha((out/'plan.json').read_bytes()))
    return plan


def review_result(service, rec, task):
    """Replay existing player corrections in an isolated review, never in the original task."""
    require(task['state'] == 'confirmed' and task['game'] == rec['game_profile'] == 'sts2'
            and all(task['source']['image'][k] == rec['image'][k] for k in ('source_sha256', 'submitted_sha256')),
            '识图与确认版不是同一张图')
    expected = Sts2AnalysisAdapter().reviewed_payload(task['payload'], task['edits'])
    # In the visual contract an omitted optional tooltip array also means no tooltip.
    # Keep the unmodified response in the vision record. Match the frozen payload's shape.
    original = rec['observation'].copy()
    if 'tooltips' in expected:
        original.setdefault('tooltips', [])
    elif not original.get('tooltips'):
        original.pop('tooltips', None)
    review = service.create({**rec, 'observation': original}, run_id=task['run_id'])
    oid = review['task_id']

    def edit(key, value):
        nonlocal review
        if review['payload'].get(key) != value:
            review = service.set_value(oid, review['revision'], [key], value)

    if original.get('tooltips'):
        edit('tooltips', [])  # Drop old owner indices before replacing enemy rows.
    for key in ('scene', 'turn', 'player', 'hand', 'enemies', 'uncertainties'):
        edit(key, expected[key])
    if 'tooltips' in original:
        edit('tooltips', expected.get('tooltips', []))
    review = service.save(oid, review['revision'], confirm=True, note='离线回放既有确认值；并非新一轮人工核对')
    reviewed = Sts2AnalysisAdapter().reviewed_payload(review['payload'], review['edits'])
    require({'tooltips': [], **reviewed} == {'tooltips': [], **expected}, '回放的确认值不一致')
    return review, reviewed


class TextGate:
    """Inspect the actual AnalysisService boundary, not a hand-built alternative prompt."""
    def __init__(self, delegate, expected):
        self.delegate, self.expected = delegate, expected
        self.model, self.max_tokens = delegate.model, delegate.max_tokens
        self.request_sha = None

    def chat(self, messages, **options):
        require(self.request_sha is None and [m['role'] for m in messages] == ['system', 'user']
                and isinstance(messages[0]['content'], str), '分析调用不符合预期')
        parts = messages[1]['content']
        require(len(parts) == 1 and parts[0]['type'] == 'text', '本地分析只允许确认文本')
        context = json.loads(parts[0]['text'])
        require(context['visual_observation'] == self.expected, '局面被旧识图结果覆盖')
        self.request_sha = fingerprint(messages)
        return self.delegate.chat(messages, **options)


def decide(service, rec, task, local):
    review, expected = review_result(service.observations, rec, task)
    gate = TextGate(local, expected)
    service.local_client = gate
    queued = service.start(review['task_id'], backend='local')
    job = service.run(queued['analysis_id'])
    require(job['observation_id'] == review['task_id'] and job['observation_revision'] == review['revision']
            and job['input']['source']['request_id'] == rec['request_id'] and job['backend'] == 'local',
            '分析绑定了其他局面、修订版或后端')
    if job['state'] in ('succeeded', 'blocked', 'abstained'):
        require(gate.request_sha and job['image_status'] == 'confirmed_text_only' and job['model'] == gate.model
                and job['input_hash'] == fingerprint(expected) and job['attempts'] == 1, '实际分析输入、模型或请求次数异常')
    return {**{k: job.get(k) for k in ('analysis_id', 'observation_id', 'observation_revision', 'backend', 'model',
                                      'image_status', 'input_hash', 'prompt_version', 'state', 'elapsed_ms', 'usage',
                                      'attempts', 'check', 'proposal', 'error', 'saved_path', 'source_gaps')},
            'request_sha': gate.request_sha, 'actual_action': None, 'player_rating': None}


def local_ready():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def get(path):
        with opener.open('http://127.0.0.1:18080' + path, timeout=5) as response:
            return json.load(response)
    require(get('/health').get('status') == 'ok' and LOCAL_MODEL in [m['id'] for m in get('/v1/models')['data']],
            f'本机模型未就绪或未加载 {LOCAL_MODEL}，停止评测')


def archived_cases(folder, plan):
    # These records predate the new system prompt; never count them as live requests or timings.
    by_source = {(c['sha'], c['revision']): c for c in plan['cases']}
    found = []
    for path in sorted(folder.glob('*.json')):
        ref = read(path)
        if ref.get('stage') != 'status' or ref.get('revision') is None:
            continue
        case = by_source.pop((ref['sha256'], ref['revision']), None)
        if not case:
            continue
        rec = read(ref['result'])
        require(rec['ok'] and rec['backend'] == 'cloud' and rec['model'] == CLOUD and rec['prompt_version'] == ref['prompt_version']
                and rec['image']['source_sha256'] == case['sha'] and rec['image']['submitted_sha256'] == case['submitted'],
                '历史云端记录来源不符')
        found.append((case, rec))
    require(found, '没有同图同修订的云端历史记录')
    return found


def timing(values):
    if not values:
        return None
    return {'n': len(values), 'mean_ms': round(statistics.mean(values), 1), 'p50_ms': round(statistics.median(values), 2),
            'p95_ms': sorted(values)[math.ceil(.95 * len(values))-1]}


def summarize(rows, live):
    scored = [r for r in rows if 'score' in r]
    completed = [r for r in scored if r.get('analysis', {}).get('state') in ('succeeded', 'abstained', 'blocked')]
    accepted = [r for r in completed if r['analysis']['state'] == 'succeeded']
    return dict(mode='live' if live else 'archived_cloud_real_local', started=len(rows),
                completed=len(completed), accepted=len(accepted),
                cloud_requests=sum(r.get('forwarded', False) for r in rows),
                cloud_retries=sum(max(0, r.get('attempts', 0)-1) for r in rows) if live else 0,
                vision_status=dict(Counter(r.get('status', 'interrupted') for r in rows)),
                analysis_states=dict(Counter(r['analysis']['state'] for r in rows if 'analysis' in r)),
                raw=totals([r['raw_score'] for r in scored]), final=totals([r['score'] for r in scored]),
                intent_groups={key: sum(r['intent_groups'][key] for r in scored)
                               for key in ('total', 'extra', 'strict', 'equivalent')},
                unmarked_cards={key: sum(r['unmarked_cards'][key] for r in scored)
                                for key in ('total', 'matched', 'marked', 'false_positive', 'ungraded')},
                local_baseline_same_frames=totals([r['local_score'] for r in scored]),
                estimated_yuan=round(sum(r.get('estimated_yuan') or 0 for r in rows), 8),
                unknown_cost=[r['key'] for r in rows if r.get('forwarded') and r.get('estimated_yuan') is None],
                vision=timing([r['vision_ms'] for r in scored]) if live else None,
                analysis=timing([r['analysis']['elapsed_ms'] for r in completed]),
                pipeline=timing([r['pipeline_ms'] for r in completed]) if live else None,
                accepted_pipeline=timing([r['pipeline_ms'] for r in accepted]) if live else None,
                human_review_ms=None, cases=rows)


def validate_plan(plan):
    require(plan['mode'] == 'sts2-confirmed-replay' and plan['cloud'] == config.MODEL == CLOUD
            and plan['local'] == LOCAL_MODEL and plan['analysis_version'] == analysis_config.PROMPT_VERSION
            and plan['vision_version'] == PROMPT and plan['gallery'] == gallery_snapshot(), '模型、图库或协议已经变化')
    require(plan['crop_count'] == sum(len(c['crops']) for c in plan['cases']), '清单附图数量不符')
    seen = set()
    for case in plan['cases']:
        require(case['sha'] not in seen and sha(Path(case['path']).read_bytes()) == case['sha'], '原图重复或被替换')
        require(case['crops'] in ([], ['status']) and len(case['request']['image_sha']) == 1 + len(case['crops'])
                and case['request']['system_sha'] == sha(plan['system'].encode())
                and case['request']['image_sha'][0] == case['submitted'], '清单中的主图或提示不符')
        seen.add(case['sha'])
        checked_task(case)
    require(seen, '无样本')


def allow_next(count, max_requests, spent, budget):
    reserve = compute_cost(dict(prompt_tokens=INPUT_RESERVE, completion_tokens=OUTPUT_LIMIT), False)['cost_total_yuan']
    require(count < max_requests and 0 <= spent and math.isfinite(budget) and spent + reserve <= budget,
            '已到请求上限或剩余预算不足以预留下一次请求；未继续发送')


def evaluate(plan, out, archived=None, cloud=None, max_requests=0, budget=0):
    live = archived is None
    require(live == (cloud is not None), '回放和云端实测不能混用')
    if out.exists():
        raise FileExistsError(f'已有评测目录，禁止覆盖或重复请求：{out}')
    pairs = [(c, None) for c in plan['cases']] if live else archived
    if live:
        require(0 < len(pairs) <= max_requests and cloud.model == CLOUD and cloud.retries == 0, '请求范围或参数不符')
        require(cloud.base_url in ('https://api.deepseek.com', 'https://api.deepseek.com/v1') and cloud.api_key
                and not cloud.api_key.startswith('your_'), '请检查官方接口地址和密钥配置')
        allow_next(0, max_requests, 0, budget)
    local_ready()
    out.mkdir(parents=True, exist_ok=False)
    reviews = ObservationService(out / 'reviews')
    service = AnalysisService(reviews, client=object(), out_dir=out / 'analysis')
    local = LlamaCppTextClient()
    rows, spent = [], 0
    for case, saved in pairs:
        task = checked_task(case)
        if live:
            allow_next(len(rows), max_requests, spent, budget)
        row = dict(key=case['key'], sha=case['sha'], task_id=task['task_id'], revision=task['revision'],
                   stage='pending', human_review_ms=None)
        rows.append(row)
        save(out / 'summary.json', summarize(rows, live))  # An interrupted attempt must not be silently re-sent.
        start = time.perf_counter()
        try:
            if live:
                gate = VisionGate(case['request'], cloud)
                rec = VisionService(client=gate, out_dir=out / 'vision').recognize(case['path'], game='sts2', backend='cloud')
                row.update(forwarded=gate.forwarded, attempts=rec.get('attempts', 0), usage=rec['usage'],
                           estimated_yuan=rec['cost'].get('cost_total_yuan'), vision_ms=rec['elapsed_ms'])
                require(not gate.problem, gate.problem)
                require(gate.forwarded, f"{case['key']} 请求未发出：{(rec.get('error') or {}).get('code')}")
            else:
                rec = saved
            row.update(stage='vision', status=rec['status'], vision_id=rec['request_id'], vision_path=rec['saved_path'],
                       model=rec['model'], backend=rec['backend'], prompt_version=rec['prompt_version'], error=rec['error'])
            require(rec['ok'] and rec['saved_path'] and rec['model'] == CLOUD and rec['backend'] == 'cloud',
                    f"{case['key']} 识图失败或模型不符：{(rec.get('error') or {}).get('code')}，停止，不自动重试")
            if live:
                usage = rec['usage']
                require(rec['attempts'] == 1 and rec['prompt_version'] == PROMPT and rec['finish_reason'] == 'stop'
                        and rec.get('attached_crops') == case['crops'] and row['estimated_yuan'] is not None
                        and 0 < usage.get('prompt_tokens', 0) <= INPUT_RESERVE
                        and 0 < usage.get('completion_tokens', 0) <= OUTPUT_LIMIT, '用量、模型调用或附图异常，已停止')
                # Budget conservatively at peak prices even if off-peak or cached.
                spent += compute_cost({k: usage[k] for k in ('prompt_tokens', 'completion_tokens')}, False)['cost_total_yuan']
                row['reserved_spend_yuan'] = round(spent, 8)
            row['stage'] = 'review'
            try:
                result = decide(service, rec, checked_task(case), local)
                row.update(analysis=result, pipeline_ms=round((time.perf_counter()-start)*1000, 1) if live else None)
            finally:
                # A review or local failure must not erase a successful, billable vision result.
                row.update(raw_score=score(parse_observation(rec['raw_response']), task['payload']),
                           intent_groups=intent_groups(rec['observation'], task['payload']),
                           unmarked_cards=unmarked_cards(rec['observation'], task['payload']),
                           score=score(rec['observation'], task['payload']), local_score=case['local_baseline']['score'])
            require(result['state'] in ('succeeded', 'blocked', 'abstained') and result['saved_path'],
                    f"{case['key']} 本地分析异常：{result['state']} {(result['error'] or {}).get('code')}，已停止")
            row['stage'] = 'done'
            print(case['key'], row['status'], row['score']['matched'], '/', row['score']['total'],
                  '多报', row['score']['extra'], result['state'], result['elapsed_ms'], flush=True)
        finally:
            save(out / 'summary.json', summarize(rows, live))
    return summarize(rows, live)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    pre = commands.add_parser('prepare', help='仅本地预检：不请求任何模型')
    pre.add_argument('--inputs', type=Path, required=True, help='含原图、局面 ID、确认值和修订号的输入清单')
    pre.add_argument('--baseline', type=Path, required=True, help='代号到历史本地识图结果文件的映射')
    pre.add_argument('--only', nargs='+', help='仅评测指定代号，按输入顺序')
    pre.add_argument('--out', type=Path, required=True)
    replay = commands.add_parser('replay', help='读取历史云端结果，只请求本机文本模型')
    replay.add_argument('--archive', type=Path, required=True, help='历史 E 组逐帧摘要目录')
    replay.add_argument('--out', type=Path, required=True)
    live = commands.add_parser('live', help='会上传清单内的历史图并产生费用，须事先取得本轮授权')
    for command in (replay, live):
        command.add_argument('--plan', type=Path, required=True)
    live.add_argument('--approve-sha256', required=True, help='本次已核对并获准上传的 plan.json SHA-256')
    live.add_argument('--max-requests', type=int, required=True)
    live.add_argument('--budget-yuan', type=float, required=True, help='估算预算，非平台账单硬限额')
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.inputs, args.baseline, args.out, args.only)
        return
    raw = args.plan.read_bytes()
    if args.mode == 'live':
        require(sha(raw) == args.approve_sha256, '授权清单摘要不符')
    plan = load_unique_json(raw.decode('utf-8-sig'))
    validate_plan(plan)
    if args.mode == 'replay':
        report = evaluate(plan, args.out, archived=archived_cases(args.archive, plan))
    else:
        report = evaluate(plan, args.plan.parent/'live', cloud=LlmClient(model=CLOUD, retries=0),
                          max_requests=args.max_requests, budget=args.budget_yuan)
    print(json.dumps({k: v for k, v in report.items() if k != 'cases'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
