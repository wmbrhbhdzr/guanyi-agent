"""Review page behavior and async ownership, with fake model outputs only."""

import tempfile
import time
import unittest
from pathlib import Path

from guanyi.app.observation_service import ObservationService
from guanyi.app.vision_service import VisionService
from guanyi.app.service import SessionService
from guanyi.app.logging_setup import reset_loggers
from guanyi.data.store import JsonlStore
from guanyi.ui.main_window import GuanyiApp
from test_vision import FakeClient
from test_observation_review import recognition


class ReviewUITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="guanyi-review-ui-"); self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.reviews = ObservationService(root/"observations")
        self.app = GuanyiApp(service=SessionService(JsonlStore(root/"runs")),
            vision=VisionService(client=FakeClient(), out_dir=root/"vision"), observations=self.reviews)
        self.app.withdraw(); self.panel = self.app.vision_panel; self.editor = self.panel.editor
        self.addCleanup(reset_loggers); self.addCleanup(self.app.destroy)

    def select_path(self, path):
        iid = next(i for i, value in self.editor.paths.items() if value == path)
        self.editor.tree.selection_set(iid); self.editor.select_field()

    def test_01_begin_review_pauses_continuous_and_locks_inputs(self):
        self.panel.result = recognition(); self.panel.continuous = True
        self.panel._cycle_id = self.panel.after(2000, lambda: None)
        self.panel.begin_review()
        self.assertTrue(self.editor.editing)
        self.assertFalse(self.panel.continuous)
        self.assertIsNone(self.panel._cycle_id)
        self.assertEqual(str(self.panel.choose_button.cget("state")), "disabled")
        self.assertEqual(self.panel.tabs.select(), str(self.editor))

    def test_02_edit_confirm_and_original_preserved(self):
        self.panel.result = recognition(); self.panel.begin_review()
        self.select_path(["player", "hp"]); self.editor.value_var.set("50"); self.editor.apply_field()
        self.editor.save(True)
        self.assertEqual(self.editor.task["state"], "confirmed")
        self.assertEqual(self.editor.task["payload"]["player"]["hp"], 50)
        self.assertEqual(self.editor.task["original"]["player"]["hp"], 68)
        self.assertEqual(str(self.panel.choose_button.cget("state")), "normal")

    def test_review_displays_effective_intent_but_edits_source_and_distinguishes_no_marker(self):
        self.panel.result = recognition()
        self.panel.result["observation"]["enemies"][0]["intent"] = "攻击+盾牌，防守"
        self.panel.begin_review()
        self.select_path(["enemies", 0, "intent"])
        tree = self.editor.tree
        self.assertEqual(tree.set(tree.selection()[0], "value"), "攻击、防御")
        self.assertEqual(self.editor.value_var.get(), "攻击+盾牌，防守")
        self.select_path(["hand", 0, "cost"])
        self.editor.value_var.set("无")
        self.assertTrue(self.editor.apply_field())
        self.select_path(["hand", 0, "upgraded"])
        self.assertEqual(tree.set(tree.selection()[0], "value"), "不适用")
        self.select_path(["hand", 0, "cost"])
        self.assertEqual(self.editor.value_var.get(), "无")
        self.editor.value_var.set("0")
        self.editor.save(True)
        self.assertEqual(self.editor.task["payload"]["hand"][0], dict(name="打击", cost=0, upgraded=None))

    def test_03_invalid_edit_stays_on_page_and_not_confirmed(self):
        self.panel.result = recognition(); self.panel.begin_review()
        self.select_path(["player", "hp"]); self.editor.value_var.set("-5")
        self.editor.save(True)
        self.assertTrue(self.editor.editing)
        self.assertEqual(self.editor.task["payload"]["player"]["hp"], 68)
        self.assertIn("未采用", self.editor.info_var.get())

    def test_04_save_draft_then_load_restores_changes(self):
        self.panel.result = recognition(); self.panel.begin_review()
        self.select_path(["turn"]); self.editor.value_var.set("5")
        self.editor.note_var.set("备注保留"); self.editor.apply_field()
        self.editor.save()
        task_id = self.editor.task["task_id"]
        self.assertFalse(self.editor.editing)
        self.editor.saved_var.set(task_id); self.editor.load()
        self.assertTrue(self.editor.editing)
        self.assertEqual(self.editor.task["payload"]["turn"], 5)
        self.assertEqual(self.editor.note_var.get(), "备注保留")

    def test_05_manual_fallback_and_discard(self):
        self.panel.begin_manual()
        self.assertIsNone(self.editor.task["payload"]["player"]["hp"])
        self.editor.add("hand"); self.editor.add("hand")
        self.assertEqual(len(self.editor.task["payload"]["hand"]), 2)
        self.editor.transition("discarded")
        self.assertEqual(self.editor.task["state"], "discarded")
        self.assertFalse(self.editor.editing)

    def test_06_new_input_does_not_overwrite_active_review(self):
        self.panel.result = recognition(); self.panel.begin_review()
        task = self.editor.task
        self.assertFalse(self.panel.set_image("missing.png"))
        self.assertFalse(self.editor.begin(recognition()))
        self.assertEqual(task, self.editor.task)

    def test_07_recognition_snapshots_run_before_model_returns(self):
        from PIL import Image
        root = Path(self.temp.name); image = root/"frame.png"
        Image.new("RGB", (300, 200), "#456789").save(image)
        self.app.run_var.set("run-before")
        self.panel.set_image(image); self.panel.recognize()
        self.app.run_var.set("run-after")
        end = time.monotonic()+3
        while self.panel.busy and time.monotonic()<end:
            self.app.update(); time.sleep(.01)
        self.panel.begin_review()
        self.assertEqual(self.editor.task["run_id"], "run-before")

    def test_08_confirmation_applies_last_typed_field(self):
        self.panel.result = recognition(); self.panel.begin_review()
        self.select_path(["player", "hp"]); self.editor.value_var.set("40")
        self.editor.save(True)
        self.assertEqual(self.editor.task["payload"]["player"]["hp"], 40)
        self.editor.transition("review")
        self.assertTrue(self.editor.editing)

    def test_09_confirmation_never_prefills_or_saves_player_choice(self):
        self.panel.result = recognition()
        self.panel.begin_review()
        self.editor.save(True)
        record = self.panel.record_panel
        self.assertEqual(record.task["state"], "confirmed")
        self.assertEqual(record.mode.get(), "own")
        self.assertEqual(record.card_var.get(), "")
        self.assertEqual(record.hp.get(), "")
        self.assertIsNone(record.saved_run)
        self.assertEqual(self.app.service.list_runs(), [])

    def test_10_load_and_reopen_blocked_while_recognition_busy(self):
        self.panel.result = recognition(); self.panel.begin_review(); self.editor.save(True)
        task_id = self.editor.task["task_id"]
        self.panel.busy = True
        self.editor.transition("review")
        self.assertFalse(self.editor.editing)
        self.editor.saved_var.set(task_id); self.editor.load()
        self.assertFalse(self.editor.editing)
        self.panel.busy = False

    def test_11_load_pauses_scheduled_capture_and_shows_own_source(self):
        self.panel.result = recognition(); self.panel.begin_review(); self.editor.save()
        task_id = self.editor.task["task_id"]
        self.panel.continuous = True
        self.panel._cycle_id = self.panel.after(2000, lambda: None)
        self.editor.saved_var.set(task_id); self.editor.load()
        self.assertFalse(self.panel.continuous)
        self.assertIsNone(self.panel._cycle_id)
        self.assertIn("原始图片", self.panel.preview_label.cget("text"))

    def test_12_save_controls_visible_at_minimum_window_size(self):
        self.app.deiconify(); self.app.geometry("1100x800")
        self.panel.result = recognition(); self.panel.begin_review()
        self.app.update()
        for button in (self.editor.save_button, self.editor.confirm_button, self.editor.apply_button):
            self.assertTrue(button.winfo_ismapped())
            self.assertLessEqual(button.winfo_rooty()+button.winfo_height(), self.app.winfo_rooty()+self.app.winfo_height())
