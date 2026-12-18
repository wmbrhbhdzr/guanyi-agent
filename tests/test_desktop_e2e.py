"""Fixed E2E cases: real UI/services/files, deterministic model and window adapters."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from guanyi.ai.llm_client import LlmResult
from guanyi.app.vision_service import VisionService
from guanyi.app.observation_service import ObservationService
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.service import SessionService
from guanyi.app.window_vision_service import WindowVisionService
from guanyi.app.task_service import TaskService
from guanyi.app.logging_setup import reset_loggers
from guanyi.data.store import JsonlStore
from guanyi.core.errors import StorageError
from guanyi.ui.main_window import GuanyiApp
from test_vision import FakeClient,valid_observation
from test_window_capture import FakeBackend
from test_analysis import Client,Retriever


class DesktopE2E(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="guanyi-desktop-e2e-");self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.obs=ObservationService(self.root/'obs');self.sessions=SessionService(JsonlStore(self.root/'runs'))
        self.sessions.start_run('run-e2e',game_title='《杀戮尖塔2》')
        self.vclient=FakeClient();self.aclient=Client()
        self.vision=VisionService(self.vclient,self.root/'vision')
        self.analysis=AnalysisService(self.obs,self.aclient,Retriever(),self.root/'analysis')
        self.app=GuanyiApp(service=self.sessions,observations=self.obs,vision=self.vision,analysis=self.analysis)
        self.app.withdraw();self.p=self.app.vision_panel
        self.p.window_service=WindowVisionService(self.vision,FakeBackend(),self.root/'capture')
        self.app.run_var.set('run-e2e')
        self.addCleanup(reset_loggers);self.addCleanup(self.app.destroy)

    def pump(self,predicate,timeout=4):
        deadline=time.monotonic()+timeout
        while predicate() and time.monotonic()<deadline:self.app.update();time.sleep(.005)
        self.assertFalse(predicate(),'UI did not reach terminal state')

    def capture_confirm(self):
        self.p.refresh_windows(True);self.p.capture_window(True);self.pump(lambda:self.p.busy)
        self.assertTrue(self.p.result['ok']);self.p.begin_review();self.p.editor.save(True)

    def own_save(self):
        r=self.p.record_panel;self.p.tabs.select(r);self.app.update()
        r.card_var.set(r.cards[0]);r.target_var.set(r.targets[1]);r.save()
        return r

    def test_E01_window_to_review_analysis_record_report(self):
        """单一游戏窗口→采集识别→确认→分析→采用并保存→查看复盘；1条带来源记录。"""
        self.capture_confirm();self.p.open_analysis();self.pump(lambda:self.p.analysis_busy)
        r=self.p.record_panel;self.p.tabs.select(r);self.app.update();r.mode.set('adopt');r.hp.set('0');r.enemy_hp.set('-6');r.save()
        points=self.sessions.get_decisions('run-e2e');self.assertEqual(len(points),1)
        self.assertTrue(points[0].is_consistent);self.assertTrue(Path(points[0].integration['image_evidence']['path']).exists())
        r.report();self.app.update();self.assertEqual(self.app.nb.select(),str(self.app.tab_report))
        self.assertIn('画面、分析与记录来源',self.app.report_text.get('1.0','end'))

    def test_E02_invalid_image_no_request(self):
        """选择不存在的图片→拒绝→识别按钮禁用；模型调用数0。"""
        self.assertFalse(self.p.set_image(self.root/'missing.png'))
        self.assertEqual(self.vclient.messages,[]);self.assertEqual(str(self.p.run_button.cget('state')),'disabled')

    def test_E03_ai_failure_manual_review_and_save(self):
        """模拟网络失败→明确提示→转手工填局面→确认→结束回合保存；无虚构建议。"""
        self.vclient.result=LlmResult(ok=False,error={'code':'network_error'})
        self.p.refresh_windows(True);self.p.capture_window(True);self.pump(lambda:self.p.busy)
        self.assertIn('network_error',self.p.summary_text.get('1.0','end'))
        self.p.begin_manual();e=self.p.editor
        task=self.obs.set_value(e.task['task_id'],e.task['revision'],['turn'],1);e.show_task(task);e.save(True)
        r=self.p.record_panel;self.p.tabs.select(r);self.app.update();r.kind.set('end_turn');r.save()
        self.assertIsNone(self.sessions.get_decisions('run-e2e')[0].suggestion_action)

    def test_E04_repeated_clicks_and_retry_one_record(self):
        """重复点击采集、分析与保存→每步一个活动任务→相同记录不重复写入。"""
        self.p.refresh_windows(True);self.p.capture_window(True);self.p.capture_window(True);self.pump(lambda:self.p.busy)
        self.assertEqual(len(self.vclient.messages),1)
        self.p.begin_review();self.p.editor.save(True);self.p.open_analysis();self.p.open_analysis();self.pump(lambda:self.p.analysis_busy)
        self.assertEqual(len(self.aclient.messages),1)
        r=self.own_save();r.save();self.assertEqual(len(self.sessions.get_decisions('run-e2e')),1)

    def test_E05_cancel_old_recognition_then_new_result_arrives_first(self):
        """旧识别阻塞→取消→新任务先返回→旧任务后返回；只显示新局面且旧任务保持取消。"""
        release=threading.Event();entered=threading.Event();done=threading.Event();count=[]
        def chat(messages,**kwargs):
            count.append(1);value=valid_observation()
            if len(count)==1:
                entered.set();release.wait(3);value['player']['hp']=10;done.set()
            else:value['player']['hp']=50
            return LlmResult(ok=True,text=json.dumps(value),finish_reason='stop')
        self.vclient.chat=chat
        image=self.root/'frame.png';FakeBackend().picture.save(image)
        self.p.set_image(image);self.p.game_var.set('杀戮尖塔2');self.p.recognize();old=self.p.task_id
        self.assertTrue(entered.wait(2));self.p.stop_continuous()
        self.assertFalse(self.p.busy);self.assertIsNone(self.p.result)
        self.p.recognize();new=self.p.task_id;self.pump(lambda:self.p.busy)
        try:self.assertEqual(self.p.result['observation']['player']['hp'],50)
        finally:release.set();self.assertTrue(done.wait(2))
        self.app.update();self.assertEqual(self.p.result['observation']['player']['hp'],50)
        self.assertEqual(self.p.tasks.snapshot(old)['state'],'cancelled');self.assertNotEqual(old,new)

    def test_E06_analysis_timeout_then_manual_save(self):
        """分析超时→不给可采用建议→保留局面→玩家手工操作保存；没有无限重试。"""
        self.capture_confirm();self.analysis.timeout_s=.03
        self.aclient.callback=lambda:time.sleep(.12)
        self.p.open_analysis();self.pump(lambda:self.p.analysis_busy)
        self.assertIn('超时',self.p.analysis_panel.status_var.get())
        self.own_save();self.assertIsNone(self.sessions.get_decisions('run-e2e')[0].suggestion_action)

    def test_E07_invalid_proposal_blocked_but_own_record_allowed(self):
        """越界手牌建议→程序拦下→采用按钮禁用→真实操作仍能记录。"""
        self.capture_confirm();self.aclient.value['card_index']=99
        self.p.open_analysis();self.pump(lambda:self.p.analysis_busy)
        self.assertIn('拦下',self.p.analysis_panel.status_var.get());self.own_save()
        self.assertIsNone(self.sessions.get_decisions('run-e2e')[0].suggestion_action)

    def test_E08_draft_and_cached_analysis_restoration(self):
        """新服务加载确认局面和上次成功分析→标记历史结果，不重新调用模型；旧运行态变为中断。"""
        self.capture_confirm();self.p.open_analysis();self.pump(lambda:self.p.analysis_busy)
        task=self.p.editor.task;analysis_id=self.p.analysis_panel.analysis_id
        obs=ObservationService(self.root/'obs');obs.load(task['task_id'])
        service=AnalysisService(obs,self.aclient,Retriever(),self.root/'analysis')
        count=len(self.aclient.messages);saved=service.load_saved(analysis_id)
        self.assertEqual(saved['state'],'succeeded');self.assertTrue(saved['restored']);self.assertEqual(len(self.aclient.messages),count)
        queued=self.analysis.start(task['task_id'])
        restored=AnalysisService(obs,self.aclient,Retriever(),self.root/'analysis').load_saved(queued['analysis_id'])
        self.assertEqual(restored['state'],'interrupted');self.assertIsNone(restored['proposal'])

    def test_E09_saved_record_atomic_failure_then_retry(self):
        """模拟写入失败→明确未保存→原输入可重试→成功1条，再次保存不重复。"""
        self.capture_confirm();r=self.p.record_panel;self.p.tabs.select(r);self.app.update()
        r.card_var.set(r.cards[0]);r.target_var.set(r.targets[1])
        with patch('guanyi.data.store.os.replace',side_effect=OSError('disk')):r.save()
        self.assertIn('未完成',r.status.get());self.assertEqual(self.sessions.get_decisions('run-e2e'),[])
        r.save();r.save();self.assertEqual(len(self.sessions.get_decisions('run-e2e')),1)

    def test_E10_two_confirmed_tasks_reverse_analysis_order(self):
        """两个对局的已确认局面交错发起并反序完成；任务、run_id、来源不混用。"""
        from test_observation_review import recognition
        one=self.obs.create({**recognition(),'image_path':None},'run-e2e');one=self.obs.save(one['task_id'],0,True)
        two=self.obs.create({**recognition(),'image_path':None},'run-other');two=self.obs.save(two['task_id'],0,True)
        a=self.analysis.start(one['task_id']);b=self.analysis.start(two['task_id'])
        rb=self.analysis.run(b['analysis_id']);ra=self.analysis.run(a['analysis_id'])
        self.assertEqual((ra['run_id'],rb['run_id']),('run-e2e','run-other'))
        self.assertEqual((ra['observation_id'],rb['observation_id']),(one['task_id'],two['task_id']))

    def test_E11_cancelled_success_never_reenables_review(self):
        """取消已排队但未处理的成功返回→丢弃结果，不能把取消内容再次送核对。"""
        image=self.root/'frame.png';FakeBackend().picture.save(image)
        self.p.set_image(image);self.p.game_var.set('杀戮尖塔2');self.p.recognize()
        deadline=time.monotonic()+3
        while self.p._queue.empty() and time.monotonic()<deadline:time.sleep(.005)
        self.p.stop_continuous();self.app.update()
        self.assertIsNone(self.p.result);self.assertEqual(str(self.p.review_button.cget('state')),'disabled')


class TaskStateTests(unittest.TestCase):
    def test_unadopted_success_can_be_cancelled(self):
        with tempfile.TemporaryDirectory() as td:
            tasks=TaskService(td);j=tasks.start('image',{});tasks.running(j['task_id']);tasks.finish(j['task_id'],{'ok':True})
            tasks.cancel(j['task_id']);self.assertEqual(tasks.snapshot(j['task_id'])['state'],'cancelled')

    def test_cancelled_network_backoff_does_not_retry(self):
        from guanyi.ai.llm_client import LlmClient
        client=LlmClient(api_key='fixture',retries=2);cancel=threading.Event();calls=[]
        def post(*a):calls.append(1);cancel.set();raise TimeoutError()
        client._post=post
        result=client.chat([],cancel=cancel)
        self.assertEqual(len(calls),1);self.assertEqual(result.error['code'],'cancelled')

    def test_terminal_cancel_and_interrupted_restore(self):
        with tempfile.TemporaryDirectory() as td:
            tasks=TaskService(td);job=tasks.start('image',{'run_id':'run-a'});tasks.running(job['task_id'])
            restored=TaskService(td).snapshot(job['task_id'])
            self.assertEqual(restored['state'],'interrupted');self.assertIsNone(restored['output'])
            tasks.cancel(job['task_id']);tasks.finish(job['task_id'],{'ok':True})
            self.assertEqual(tasks.snapshot(job['task_id'])['state'],'cancelled')

    def test_titles_cancel_stops_second_model_request(self):
        from PIL import Image
        cancel=threading.Event();client=FakeClient()
        def chat(*args,**kwargs):
            client.messages.append(args);cancel.set()
            return LlmResult(ok=True,text='{"game":"sts2","title":"Slay the Spire 2"}')
        client.chat=chat
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'frame.png';Image.new('RGB',(200,200),'#456789').save(path)
            result=VisionService(client,Path(td)/'out').recognize(path,game='auto',cancel=cancel)
            self.assertEqual(result['status'],'stopped');self.assertEqual(len(client.messages),1)

    def test_model_refusal_is_not_json_parse_error(self):
        from PIL import Image
        client=FakeClient(LlmResult(ok=False,error={'code':'empty_response'},finish_reason='content_filter'))
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'frame.png';Image.new('RGB',(200,200),'#456789').save(p)
            result=VisionService(client,Path(td)/'out').recognize(p)
            self.assertEqual(result['error']['code'],'model_refusal')
