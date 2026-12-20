import tempfile
import threading
import time
import unittest
from pathlib import Path

from guanyi.app.observation_service import ObservationService
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.service import SessionService
from guanyi.app.logging_setup import reset_loggers
from guanyi.data.store import JsonlStore
from guanyi.ui.main_window import GuanyiApp
from test_analysis import Client, Retriever
from test_observation_review import recognition


class AnalysisUITests(unittest.TestCase):
    def test_local_selected_before_open_uses_confirmed_text_and_shows_model(self):
        client = Client()
        client.model = "qwen3-1.7b"
        self.service.local_client = client
        self.panel.analysis_backend.set("本地")
        self.panel.open_analysis()
        self.pump()
        job = self.service.snapshot(self.view.analysis_id)
        self.assertEqual((job["backend"], job["image_status"]), ("local", "confirmed_text_only"))
        self.assertEqual(job["settings"]["model"], client.model)
        self.assertIn("本地 fake", self.view.status_var.get())
        self.assertEqual(self.client.messages, [])
        self.assertEqual([p["type"] for p in client.messages[0][1]["content"]], ["text"])

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="guanyi-analysis-ui-");self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name);self.obs=ObservationService(root/"obs");self.client=Client()
        self.service=AnalysisService(self.obs,self.client,Retriever(),root/"analysis")
        self.app=GuanyiApp(service=SessionService(JsonlStore(root/"runs")),observations=self.obs,analysis=self.service)
        self.app.withdraw();self.panel=self.app.vision_panel;self.view=self.panel.analysis_panel
        self.addCleanup(reset_loggers);self.addCleanup(self.app.destroy)
        result=recognition();result["image_path"]=None
        self.panel.result=result;self.panel.begin_review();self.panel.editor.save(True)

    def pump(self,seconds=.3):
        end=time.monotonic()+seconds
        while time.monotonic()<end:self.app.update();time.sleep(.005)

    def test_01_confirmation_connects_to_analysis_and_shows_sources(self):
        self.panel.open_analysis();self.pump()
        self.assertFalse(self.view.busy)
        self.assertIn("第1张",self.view.text.get("1.0","end"))
        self.assertIn("已引用",self.view.text.get("1.0","end"))
        self.assertEqual(self.panel.tabs.select(),str(self.view))

    def test_02_cancel_and_late_answer_not_displayed(self):
        release=threading.Event();done=threading.Event()
        def wait():release.wait(2);done.set()
        self.client.callback=wait
        self.panel.open_analysis();self.pump(.05)
        try:
            self.view.cancel();self.assertFalse(self.view.busy)
            self.assertIn("已取消",self.view.status_var.get())
        finally:release.set();self.assertTrue(done.wait(2))
        self.pump()
        self.assertNotIn("建议使用第1张",self.view.text.get("1.0","end"))

    def test_03_reedit_clears_existing_answer(self):
        self.panel.open_analysis();self.pump()
        self.panel.editor.transition("review")
        self.assertEqual(self.view.text.get("1.0","end").strip(),"")
        self.assertEqual(str(self.view.start_button.cget("state")),"disabled")

    def test_04_busy_analysis_disallows_capture_and_loading(self):
        release=threading.Event();self.client.callback=lambda:release.wait(2)
        self.panel.open_analysis();self.pump(.05)
        try:
            self.assertEqual(str(self.panel.choose_button.cget("state")),"disabled")
            self.panel.editor.transition("review");self.assertFalse(self.panel.editor.editing)
            self.view.start();self.assertEqual(len(self.service._jobs),1)
        finally:release.set()
        self.pump()

    def test_05_nonconfirmed_never_calls_model(self):
        self.panel.editor.transition("review");self.panel.open_analysis();self.pump(.1)
        self.assertEqual(self.client.messages,[])

    def test_06_analysis_controls_visible_at_minimum_size(self):
        self.app.deiconify();self.app.geometry("1100x800")
        self.panel.open_analysis();self.pump()
        for button in (self.view.start_button, self.view.cancel_button,
                       self.view.restore_button, self.view.details_button):
            self.assertTrue(button.winfo_ismapped())
            self.assertGreaterEqual(button.winfo_width(), button.winfo_reqwidth())
            self.assertLessEqual(button.winfo_rooty()+button.winfo_height(),self.app.winfo_rooty()+self.app.winfo_height())

    def test_blocked_explanation_is_labeled_only_in_analysis_and_preserved_in_history(self):
        self.client.value.update(reason="打击造成99点伤害。", cautions=["必定击杀"])
        self.panel.open_analysis()
        self.pump()
        job = self.service.snapshot(self.view.analysis_id)
        self.assertEqual(job["state"], "blocked")
        self.assertIsNone(job["proposal"])
        self.assertNotIn("99", job["summary"])
        self.assertNotIn("99", self.panel.tip.detail)
        self.assertNotEqual(self.panel.tip.kind, "suggestion")
        for restored in (False, True):
            if restored:
                self.view.restore_button.invoke()
            content = self.view.text.get("1.0", "end")
            self.assertIn("未采用 · 第1张「打击」 → 敌人1「敌人」", content)
            self.assertIn("模型原话（未采用）\n打击造成99点伤害。", content)
            self.assertIn("模型提醒（未采用）\n必定击杀", content)
            self.assertIn("理由未通过核对", content)
            self.assertIn("已引用", content)
            self.assertTrue(self.view.text.tag_ranges("unaccepted"))
            self.assertIsNone(self.panel.play.offer)
        self.client.value.update(reason="优先处理低血量目标。", cautions=[])
        self.panel.open_analysis()
        self.pump()
        self.assertNotIn("模型原话", self.view.text.get("1.0", "end"))
        self.assertFalse(self.view.text.tag_ranges("unaccepted"))
