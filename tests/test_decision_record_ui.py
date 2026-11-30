import tempfile
import time
import unittest
from pathlib import Path

from guanyi.app.observation_service import ObservationService
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.service import SessionService
from guanyi.app.logging_setup import reset_loggers
from guanyi.data.store import JsonlStore
from guanyi.ui.main_window import GuanyiApp
from test_observation_review import recognition
from test_analysis import Client,Retriever


class RecordUITests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="guanyi-record-ui-");self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.obs=ObservationService(self.root/"obs")
        self.sessions=SessionService(JsonlStore(self.root/"runs"));self.sessions.start_run("run-test")
        self.client=Client();self.analysis=AnalysisService(self.obs,self.client,Retriever(),self.root/"analysis")
        self.app=GuanyiApp(service=self.sessions,observations=self.obs,analysis=self.analysis)
        self.app.withdraw();self.panel=self.app.vision_panel;self.record=self.panel.record_panel
        self.addCleanup(reset_loggers);self.addCleanup(self.app.destroy)
        result=recognition();result["image_path"]=None;result["review_run_id"]="run-test"
        self.panel.result=result;self.panel.begin_review();self.panel.editor.save(True)

    def pump(self,seconds=.25):
        end=time.monotonic()+seconds
        while time.monotonic()<end:self.app.update();time.sleep(.005)

    def own(self):
        self.panel.tabs.select(self.record);self.app.update()
        self.record.card_var.set(self.record.cards[0]);self.record.target_var.set(self.record.targets[1])

    def test_01_own_action_without_ai_saves_and_updates_list(self):
        self.own();self.record.save()
        points=self.sessions.get_decisions("run-test")
        self.assertEqual(len(points),1);self.assertIsNone(points[0].suggestion_action)
        self.assertEqual(len(self.app.tree.get_children()),1)
        self.assertIn("已保存",self.record.status.get())

    def test_02_analysis_adoption_and_report_flow(self):
        self.panel.open_analysis();self.pump();self.panel.tabs.select(self.record);self.app.update()
        self.record.mode.set("adopt");self.record.hp.set("0");self.record.enemy_hp.set("-6");self.record.save()
        self.assertTrue(self.sessions.get_decisions("run-test")[0].is_consistent)
        self.record.report()
        self.assertEqual(self.app.nb.select(),str(self.app.tab_report))
        text=self.app.report_text.get("1.0","end")
        self.assertIn("画面、分析与记录来源",text);self.assertIn("敌人1",text)

    def test_03_repeat_save_does_not_duplicate(self):
        self.own();self.record.save();self.record.save()
        self.assertEqual(len(self.sessions.get_decisions("run-test")),1)
        self.assertIn("未重复",self.record.status.get())

    def test_04_invalid_input_stays_unsaved(self):
        self.own();self.record.turn_var.set("");self.record.save()
        self.assertEqual(self.sessions.get_decisions("run-test"),[])
        self.assertIn("未完成",self.record.status.get())

    def test_05_edit_invalidates_saving(self):
        self.own();self.panel.editor.transition("review")
        self.record.save()
        self.assertEqual(self.sessions.get_decisions("run-test"),[])

    def test_06_binding_does_not_follow_top_run_switch(self):
        self.sessions.start_run("run-other");self.app.run_var.set("run-other")
        self.own();self.record.save()
        self.assertEqual(len(self.sessions.get_decisions("run-test")),1)
        self.assertEqual(self.sessions.get_decisions("run-other"),[])

    def test_07_snapshot_switch_resets_actual_input(self):
        self.own();self.record.note.set("旧操作")
        task=self.obs.create();task=self.obs.save(task["task_id"],0,True)
        self.record.bind_task(task)
        self.assertEqual(self.record.note.get(),"")
        self.assertIsNone(self.record.saved_run)

    def test_08_record_controls_visible_at_minimum_size(self):
        self.app.deiconify();self.app.geometry("1100x800");self.own();self.app.update()
        for button in (self.record.save_button,self.record.report_button):
            self.assertTrue(button.winfo_ismapped())
            self.assertLessEqual(button.winfo_rooty()+button.winfo_height(),self.app.winfo_rooty()+self.app.winfo_height())

    def test_09_adopt_displays_exact_card_and_target(self):
        self.panel.open_analysis();self.pump();self.panel.tabs.select(self.record);self.app.update()
        self.record.mode.set("adopt")
        self.assertEqual(self.record.card_var.get(),self.record.cards[0])
        self.assertEqual(self.record.target_var.get(),self.record.targets[1])
        self.assertEqual(str(self.record.card_box.cget("state")),"disabled")
        self.record.mode.set("own")
        self.assertEqual(str(self.record.card_box.cget("state")),"readonly")
