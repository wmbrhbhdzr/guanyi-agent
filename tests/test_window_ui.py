"""Drive only our own Tk window; no actual games, cloud calls or desktop input."""

import tempfile
import time
import unittest
from pathlib import Path

from guanyi.app.window_vision_service import WindowVisionService
from guanyi.app.observation_service import ObservationService
from guanyi.app.service import SessionService
from guanyi.app.logging_setup import reset_loggers
from guanyi.data.store import JsonlStore
from guanyi.ui.main_window import GuanyiApp
from test_window_capture import FakeBackend, FakeVision
from test_battle_memory import reading, KNOWN, HIDDEN


class WindowUITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="guanyi-window-ui-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.backend = FakeBackend(); self.vision = FakeVision()
        self.app = GuanyiApp(service=SessionService(JsonlStore(self.root/"runs")), vision=self.vision,
                              observations=ObservationService(self.root/"reviews"))
        self.app.withdraw()
        self.panel = self.app.vision_panel
        self.panel.window_service = WindowVisionService(self.vision, self.backend, self.root/"capture")
        self.panel.refresh_windows(True)
        self.addCleanup(reset_loggers)
        self.addCleanup(self.app.destroy)

    def pump(self, seconds=.15):
        end = time.monotonic()+seconds
        while time.monotonic()<end:
            self.app.update(); time.sleep(.005)

    def test_precision_is_a_local_mode_and_cannot_fall_through_to_cloud(self):
        for label, expected in [("本地精读", {"backend": "local", "local_review": "anchored"}),
                                ("本地识图", {"backend": "local"}), ("云端识图", {"backend": "cloud"})]:
            self.assertIn(label, self.panel.vision_backend_box["values"])
            self.panel.vision_backend.set(label)
            self.assertEqual(self.panel._vision_options(), expected)

    def test_01_auto_connect_and_preview_no_cloud(self):
        self.assertEqual(self.panel.selected_window.hwnd, 10)
        self.panel.capture_window(False); self.pump()
        self.assertEqual(self.panel.result["status"], "captured")
        self.assertEqual(self.vision.calls, [])

    def test_02_unchanged_cycle_and_stop(self):
        self.panel.interval_var.set("1"); self.panel.start_continuous(); self.pump(1.4)
        self.assertEqual(len(self.vision.calls), 1)
        self.assertEqual(self.panel.result["status"], "unchanged")
        self.panel.stop_continuous()
        self.assertIsNone(self.panel._cycle_id)
        self.assertFalse(self.panel.continuous)

    def test_03_invalid_interval_does_not_start(self):
        for value in ("0", "nan", "bad", "301"):
            self.panel.interval_var.set(value); self.panel.start_continuous()
            self.assertFalse(self.panel.continuous)
        self.assertEqual(self.vision.calls, [])

    def test_switching_profile_invalidates_unchanged_frame(self):
        self.panel.capture_window(True); self.pump()
        self.assertIsNotNone(self.panel._last_hash)
        self.panel.game_box.set("通用识别")
        self.panel.game_box.event_generate("<<ComboboxSelected>>")
        self.panel.start_continuous(); self.pump()
        self.panel.stop_continuous()
        self.assertEqual([game for _, game in self.vision.calls], ["sts2", "generic"])

    def test_04_multiple_games_require_selection(self):
        from guanyi.capture import WindowInfo
        one = self.backend.window
        another = WindowInfo(11, 101, "Slay the Spire 2", "SlayTheSpire2.exe", "sts2", True)
        self.backend.list_windows = lambda: [one, another]
        self.panel.refresh_windows(True)
        self.assertIsNone(self.panel.selected_window)
        self.panel.window_var.set(another.label); self.panel.select_window()
        self.assertEqual(self.panel.selected_window.hwnd, 11)

    def test_denied_preview_reports_capture_time_not_model_attempts(self):
        from guanyi.capture import CaptureError
        self.backend.error = CaptureError("capture_access_denied", "Windows 拒绝采集该窗口")
        self.panel.capture_window(False); self.pump()
        text = self.panel.summary_text.get("1.0", "end")
        self.assertIn("capture_access_denied", text)
        self.assertIn("采集耗时：%.1f ms" % self.panel.result["capture_elapsed_ms"], text)
        self.assertIn("未请求模型", text)
        self.assertNotIn("尝试：", text)
        self.assertNotIn("结束原因：", text)
        self.assertIn("采集未完成", self.panel.status_var.get())
        self.assertEqual(self.vision.calls, [])

    def test_05_capture_error_stops_continuous(self):
        from guanyi.capture import CaptureError
        self.backend.error = CaptureError("window_closed", "窗口已关闭")
        self.panel.start_continuous(); self.pump()
        self.assertFalse(self.panel.continuous)
        self.assertIsNone(self.panel._cycle_id)
        self.assertEqual(self.panel.result["error"]["code"], "window_closed")
        self.assertEqual(self.vision.calls, [])

    def memory_sequence(self):
        def recognize(path, game):
            self.vision.calls.append((path, game))
            n = len(self.vision.calls)
            response = reading(n, KNOWN if n == 1 else HIDDEN, turn=n)
            del response["capture"], response["capture_hash"]
            return response

        self.vision.recognize = recognize
        panel = self.panel
        self.assertFalse(panel.memory.enabled)
        panel.memory_switch.invoke()
        panel.capture_run_button.invoke()
        self.pump(.22)
        panel.review_button.invoke()
        panel.editor.confirm_button.invoke()
        first = panel.editor.task
        self.assertEqual(first["state"], "confirmed")
        self.backend.picture.putpixel((0, 0), (6, 7, 8))
        panel.capture_run_button.invoke()
        self.pump(.22)
        self.assertIn("同场记忆", panel.summary_text.get("1.0", "end"))
        self.assertEqual(panel.tabs.index("current"), 0)
        self.assertEqual(str(panel.analyze_button.cget("state")), "disabled")
        self.assertNotIn("甲", panel.json_text.get("1.0", "end"))
        return first

    def test_memory_ui_adoption_undo_and_confirmation_on_unchanged_frame(self):
        panel, editor = self.panel, self.panel.editor
        first = self.memory_sequence()
        panel.start_continuous()
        self.pump(.22)
        self.assertEqual(panel.result["status"], "unchanged")
        panel.review_button.invoke()
        self.assertTrue(editor.editing)
        self.assertFalse(panel.continuous)
        self.assertEqual(editor.memory_label.get(), "同场记忆待核对")
        self.assertIn(first["task_id"][:12], editor.memory_box.get())
        self.assertIsNone(editor.task["payload"]["enemies"][0]["name"])
        self.app.deiconify()
        self.app.geometry("1100x800")
        self.app.update()
        self.assertGreaterEqual(editor.tree.winfo_height(), 120)
        for widget in (editor.memory_button, editor.confirm_button, editor.value_entry, editor.load_button):
            self.assertTrue(widget.winfo_ismapped())
            self.assertLessEqual(widget.winfo_rooty()+widget.winfo_height(), self.app.winfo_rooty()+800)
            self.assertLessEqual(widget.winfo_rootx()+widget.winfo_reqwidth(), self.app.winfo_rootx()+1100)
        editor.note_var.set("核对")
        editor.memory_button.invoke()
        self.assertEqual(editor.value_var.get(), "甲")
        editor.memory_button.invoke()
        self.assertIsNone(editor.task["payload"]["enemies"][0]["name"])
        editor.memory_button.invoke()
        editor.confirm_button.invoke()
        self.assertEqual(editor.memory_label.get(), "玩家已确认")
        self.assertEqual(editor.task["review_note"], "核对")
        self.assertEqual(editor.task["payload"]["enemies"][0]["name"], "甲")
        self.assertIsNone(editor.task["original"]["enemies"][0]["name"])
        self.assertEqual(len(self.vision.calls), 2)
        panel.return_button.invoke()
        self.app.update()
        self.assertTrue(panel.capture_run_button.winfo_ismapped())
        self.assertLessEqual(panel._preview.width(), panel.preview_label.winfo_width())
        self.assertLessEqual(panel._preview.height(), panel.preview_label.winfo_height())
        self.assertEqual(str(panel.analyze_button.cget("state")), "normal")
        task_id = editor.task["task_id"]
        panel.review_button.invoke()
        self.assertEqual(editor.task["task_id"], task_id)
        self.assertEqual(editor.task["state"], "confirmed")
        self.assertEqual(len(editor.service.list_saved()), 2)

    def test_return_from_history_restores_current_pixels_and_draft(self):
        panel, editor = self.panel, self.panel.editor
        first = self.memory_sequence()
        panel.review_button.invoke()
        editor.memory_button.invoke()
        editor.save()
        draft = editor.task["task_id"]
        editor.saved_var.set(first["task_id"])
        editor.load()
        self.app.update()
        self.assertEqual(panel._preview_image.getpixel((0, 0)), (69, 103, 137))
        panel.return_button.invoke()
        self.app.update()
        self.assertEqual(panel._preview_image.getpixel((0, 0)), (6, 7, 8))
        self.assertEqual(str(panel.analyze_button.cget("state")), "disabled")
        panel.review_button.invoke()
        self.assertEqual(editor.task["task_id"], draft)
        self.assertTrue(editor.editing)
        self.assertEqual(editor.task["payload"]["enemies"][0]["name"], "甲")

    def test_memory_ui_switch_run_and_manual_reset(self):
        panel = self.panel
        self.memory_sequence()
        self.app.run_var.set("run-other")
        self.assertIsNone(panel.memory.battle_id)
        self.assertNotIn("甲", panel.summary_text.get("1.0", "end"))
        panel.capture_run_button.invoke()
        self.pump(.22)
        self.assertEqual(panel.result["battle_memory"]["frame_seq"], 1)
        panel.reset_button.invoke()
        self.assertIsNone(panel.memory.battle_id)
        panel.review_button.invoke()
        self.assertNotIn("battle_memory", panel.editor.task)
        panel.editor.confirm_button.invoke()
        self.assertIsNone(panel.memory.battle_id)
