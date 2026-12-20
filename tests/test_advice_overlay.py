"""Drive the actual Tk views, using a simulated game window and model clients."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

from PIL import Image, ImageDraw

from guanyi.ai.llm_client import LlmResult
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.logging_setup import reset_loggers
from guanyi.app.model_settings import SettingsStore
from guanyi.app.observation_service import ObservationService
from guanyi.app.service import SessionService
from guanyi.app.window_vision_service import WindowVisionService
from guanyi.capture import CaptureError
from guanyi.data.store import JsonlStore
from guanyi.ui.main_window import GuanyiApp
from test_analysis import Client, Retriever, proposal
from test_sts2_turn import card
from test_vision import valid_observation
from test_window_capture import FakeBackend


class Reader:
    def __init__(self):
        self.obs = valid_observation()
        self.calls = 0
        self.geometry = {}

    def recognize(self, path, game):
        self.calls += 1
        return dict(ok=True, status="partial", game_profile="sts2", backend="local", model="fake-vision",
                    summary="单帧摘要", request_id=str(self.calls), observation=self.obs, **self.geometry)


class OverlayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.reader, self.window = Reader(), FakeBackend()
        self.client, self.cloud = Client(), Client()
        self.obs = ObservationService(root/"obs")
        service = AnalysisService(self.obs, self.cloud, Retriever(), root/"analysis", local_client=self.client)
        self.app = GuanyiApp(service=SessionService(JsonlStore(root/"runs")), vision=self.reader,
                              observations=self.obs, analysis=service, settings_store=SettingsStore(root / "desktop.json"))
        self.addCleanup(reset_loggers)
        self.addCleanup(self.app.destroy)
        self.errors = []
        self.app.report_callback_exception = lambda *args: self.errors.append(args[1])
        self.app.geometry("1100x800")
        self.panel = self.app.vision_panel
        self.panel.vision_backend.set("本地识图")
        self.panel.analysis_panel.backend_var.set("本地")
        self.panel.window_service = WindowVisionService(self.reader, self.window, root/"capture")
        self.panel.overlay_button.invoke()
        self.app.update()
        self.overlay = self.panel.overlay

    def tearDown(self):
        self.assertFalse(self.errors)

    def wait(self, predicate=None):
        end = time.monotonic()+5
        predicate = predicate or (lambda: not self.panel.busy and not self.panel.analysis_busy)
        while time.monotonic() < end:
            self.app.update()
            if predicate():
                return
            time.sleep(.005)
        self.fail(f"等待界面超时，{self.errors}")

    def advance(self):
        self.assertIsNotNone(self.panel._cycle_id)
        self.panel.after_cancel(self.panel._cycle_id)
        self.panel._next_cycle()
        self.wait()

    def test_overlay_works_with_main_minimized_one_click_and_correction(self):
        self.assertTrue(self.overlay.attributes("-topmost"))
        self.assertFalse(self.panel.auto_var.get())
        self.assertTrue(self.panel.overlay_button.winfo_ismapped())
        self.assertTrue(self.panel.auto_switch.winfo_ismapped())
        self.assertEqual(self.reader.calls, 0)
        self.app.iconify()
        self.app.update()
        self.assertTrue(self.overlay.winfo_ismapped())
        self.overlay.once.invoke()
        self.wait()
        self.assertEqual(len(self.client.messages), 1)
        self.assertEqual(self.cloud.messages, [])
        self.assertIn("打击", self.overlay.headline.cget("text"))
        self.assertIn("未核对", self.overlay.route.cget("text"))
        self.assertIn("采集", self.overlay.phase.cget("text"))
        self.assertIn("打击", self.panel.summary_text.get("1.0", "end"))
        self.assertEqual(self.panel.editor.task["state"], "review")
        self.assertFalse(self.panel.editor.editing)
        draft_id = self.panel.editor.task["task_id"]
        self.overlay.toggle()
        self.app.update()
        self.assertFalse(self.overlay.content.winfo_ismapped())
        self.assertIn("打击", self.overlay.phase.cget("text"))
        self.overlay.toggle()
        self.overlay.restore()
        self.app.update()
        self.assertEqual(self.app.state(), "normal")
        self.panel.begin_review()
        self.assertEqual(self.panel.editor.task["task_id"], draft_id)
        self.assertTrue(self.panel.editor.editing)
        self.assertNotIn("打击", self.overlay.headline.cget("text"))
        self.panel.editor.save(True)
        self.assertEqual(self.obs.confirmed_input(draft_id)["revision"], 1)
        self.assertIsNone(self.panel.analysis_panel.analysis_id)

    def test_random_exhaust_resumes_from_the_surviving_card_in_the_same_turn(self):
        self.panel.analysis_service.retriever = None  # Use the bundled card rules.
        self.reader.geometry = dict(image={"submitted_size": [400, 240]},
                                    monster_gallery={"rows": [dict(index=0, anchor=[260, 140], span=[260, 320])]})
        self.panel.memory_switch.invoke()
        for survivor, target in [("打击", 0), ("防御", None)]:
            with self.subTest(survivor=survivor):
                initial = valid_observation()
                initial["enemies"][0].update(hp=70, max_hp=70, statuses=[], intent="攻击")
                initial["hand"] = [card("余烬", 2), card("打击"), card("防御")]
                self.reader.obs = initial
                self.client.value = proposal()
                calls = self.reader.calls
                if self.panel.continuous:
                    self.overlay.new_battle.invoke()
                    self.advance()
                else:
                    self.overlay.loop.invoke()
                    self.wait()
                old = self.panel.advice.analysis_id
                battle = self.panel.memory.battle_id
                tip = self.panel.tip
                self.assertIn("余烬", tip.title)
                self.assertNotIn("打击", tip.title)
                self.assertNotIn("防御", tip.title)
                self.assertNotIn("结束回合", tip.title)
                self.assertEqual(tip.wait_for, "random")
                self.assertIn("结算后自动续算", tip.detail)
                self.advance()
                self.assertEqual(self.panel.tip, tip)
                self.assertEqual((self.reader.calls, len(self.client.messages)), (calls+1, calls+1))
                outcome = deepcopy(initial)
                outcome["hand"] = [card(survivor)]
                outcome["player"]["energy"] = 1
                outcome["enemies"][0]["hp"] -= 18
                self.reader.obs = outcome
                self.window.picture.putpixel((1, 1), (calls+1, 45, 67))
                self.client.value = proposal(target_index=target)
                self.advance()
                self.assertNotEqual(self.panel.advice.analysis_id, old)
                self.assertEqual(self.panel.memory.battle_id, battle)
                self.assertIn(survivor, self.panel.tip.title)
                self.assertNotIn("余烬", self.panel.tip.title)
                job = self.panel.analysis_service.snapshot(self.panel.advice.analysis_id)
                self.assertEqual(job["input"]["payload"]["turn"], initial["turn"])
                self.assertEqual(job["input"]["payload"]["hand"], [card(survivor)])
                self.assertEqual(job["input"]["source"]["window_task_id"], self.panel.task_id)
                self.advance()
                self.assertEqual((self.reader.calls, len(self.client.messages)), (calls+2, calls+2))
                self.assertEqual(self.cloud.messages, [])

    def test_matching_strike_keeps_only_cinder_until_exhaust_has_settled(self):
        self.panel.analysis_service.retriever = None
        initial = valid_observation()
        initial["enemies"][0].update(hp=70, max_hp=70, statuses=[], intent="攻击")
        initial["player"].update(energy=4, max_energy=4, block=10)
        initial["hand"] = [card("打击"), card("余烬", 2), card("防御"), card("防御+")]
        self.reader.obs = initial
        self.overlay.loop.invoke()
        self.wait()
        first = self.panel.advice.analysis_id
        self.assertIn("第 1 张  打击", self.panel.tip.title)
        self.assertIn("第 1 张  余烬", self.panel.tip.title)
        paid = deepcopy(initial)
        paid["hand"].pop(0)
        paid["player"]["energy"] -= 1
        paid["enemies"][0]["hp"] -= 6
        self.reader.obs = paid
        self.window.picture.putpixel((1, 1), (1, 45, 67))
        self.advance()
        second = self.panel.advice.analysis_id
        job = self.panel.analysis_service.snapshot(second)
        self.assertEqual(job.get("continued_from"), first, job["summary"])
        self.assertEqual(job["attempts"], 0)
        self.assertIsNone(job["proposal"])
        self.assertEqual(job["turn_plan"]["steps"][0]["card_index"], 0)
        self.assertEqual(job["turn_plan"]["steps"][0]["source_id"], "K1")
        self.assertEqual(job["input"]["source"]["window_task_id"], self.panel.task_id)
        self.assertEqual(self.panel.tip.wait_for, "random")
        self.assertNotIn("打击", self.panel.tip.title)
        self.assertIn("第 1 张  余烬", self.panel.tip.title)
        self.assertIn("未再请求决策模型", self.panel.analysis_panel.text.get("1.0", "end"))
        self.advance()
        self.assertEqual(self.panel.advice.analysis_id, second)
        self.assertEqual((self.reader.calls, len(self.client.messages)), (2, 1))
        after = deepcopy(paid)
        after["hand"] = [card("防御+")]
        after["player"].update(energy=1, block=5)
        after["enemies"][0]["hp"] -= 18
        self.reader.obs = after
        self.client.value = proposal(target_index=None)
        self.window.picture.putpixel((1, 1), (2, 45, 67))
        self.advance()
        self.assertIn("防御+", self.panel.tip.title)
        self.assertNotIn("余烬", self.panel.tip.title)
        self.assertEqual((self.reader.calls, len(self.client.messages)), (3, 2))

    def test_manual_random_step_waits_for_an_explicit_second_capture(self):
        self.panel.analysis_service.retriever = None
        self.window.picture = Image.new("RGB", (1280, 720), "#122400")
        self.reader.obs["hand"] = [card("飞剑回旋镖")]
        self.reader.obs["enemies"][0].update(statuses=[], intent="攻击")
        self.client.value = proposal(target_index=None)
        self.overlay.once.invoke()
        self.wait()
        self.assertIn("结算后点“看本回合”", self.panel.tip.detail)
        self.assertIsNone(self.panel._cycle_id)
        self.assertEqual(len(self.client.messages), 1)
        self.reader.obs = valid_observation()
        self.client.value = proposal()
        self.overlay.once.invoke()
        self.wait()
        self.assertEqual(self.panel.result["stability_checks"], 2)
        self.assertIn("打击", self.panel.tip.title)
        self.assertEqual(len(self.client.messages), 2)
        self.assertIsNone(self.panel._cycle_id)

    def assert_background_alpha(self, overlay, expected):
        self.assertEqual(float(overlay.attributes("-alpha")), 1)
        if sys.platform == "win32":
            self.assertAlmostEqual(float(overlay.backdrop.attributes("-alpha")), expected, delta=.01)
            self.assertEqual(overlay.attributes("-transparentcolor"), overlay.CLEAR)
            self.assertEqual(overlay.headline.cget("bg"), overlay.CLEAR)

    @unittest.skipUnless(sys.platform == "win32", "需要 Windows 分层窗口")
    def test_first_show_and_backdrop_drag_leave_controls_clickable(self):
        import ctypes
        from ctypes import wintypes
        user = ctypes.WinDLL("user32")
        user.WindowFromPoint.argtypes = [wintypes.POINT]
        user.WindowFromPoint.restype = wintypes.HWND
        user.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
        user.GetWindow.restype = wintypes.HWND

        def hit(widget):
            # invoke() bypasses z-order. Resolve the actual recipient of a click.
            self.app.update()
            self.assertTrue(widget.winfo_ismapped())
            point = wintypes.POINT(widget.winfo_rootx() + widget.winfo_width() // 2,
                                   widget.winfo_rooty() + widget.winfo_height() // 2)
            self.assertEqual(user.WindowFromPoint(point), widget.winfo_id(), str(widget))
            return self.app.winfo_containing(point.x, point.y)

        def click(widget):
            target = hit(widget)
            self.assertIs(target, widget)
            for event in ("<Enter>", "<ButtonPress-1>", "<ButtonRelease-1>", "<Leave>"):
                target.event_generate(event, x=target.winfo_width() // 2, y=target.winfo_height() // 2)
                self.app.update()

        for _ in range(2):
            overlay = self.panel.overlay
            hit(overlay.transparency_button)
            hit(overlay.once)
            self.assertEqual(user.GetWindow(int(overlay.wm_frame(), 16), 4),  # GW_OWNER
                             int(overlay.backdrop.wm_frame(), 16))
            for handle in (overlay._header_bg, overlay.brand):
                # A click in a colour-keyed gap can raise the background window.
                overlay.backdrop.lift()
                start = overlay.winfo_x()
                handle.event_generate("<Button-1>", x=4, y=4)
                handle.event_generate("<B1-Motion>", x=-50, y=20)
                hit(overlay.fold_button)
                handle.event_generate("<ButtonRelease-1>", x=4, y=4)
                self.assertLess(overlay.winfo_x(), start)
                hit(overlay.once)
            click(overlay.transparency_button)
            for percent in (75, 0, 8):
                overlay.slider.set(percent)
                hit(overlay.slider)
                hit(overlay.transparency_button)
            click(overlay.fold_button)
            self.assertTrue(overlay.folded)
            click(overlay.fold_button)
            self.assertFalse(overlay.folded)
            self.app.iconify()
            hit(overlay.close_button)
            overlay.restore()
            overlay.close()
            self.app.update()
            self.panel.overlay_button.invoke()
        click(self.panel.overlay.once)
        self.wait()
        self.assertEqual(len(self.client.messages), 1)

    @unittest.skipUnless(sys.platform == "win32", "需要 Windows 分层窗口")
    def test_backdrop_follows_drag_resize_fold_and_close(self):
        import ctypes
        from ctypes import wintypes
        user = ctypes.WinDLL("user32")
        user.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        overlay = self.overlay
        background = overlay.backdrop

        def aligned():
            self.app.update()
            self.assertTrue(background.winfo_ismapped())
            self.assertEqual(overlay.winfo_geometry(), background.winfo_geometry())
            self.assert_background_alpha(overlay, .92)
            for layer in (background, overlay):
                self.assertTrue(user.GetWindowLongW(int(layer.wm_frame(), 16), -20) & 0x08000000)

        aligned()
        overlay.header.event_generate("<Button-1>", x=3, y=4)
        overlay.header.event_generate("<B1-Motion>", x=-100, y=50)
        aligned()
        overlay.transparency_button.invoke()
        aligned()
        self.assertEqual(overlay._content_bg.winfo_y(), overlay.content.winfo_y())
        overlay.toggle()
        aligned()
        self.assertFalse(overlay._content_bg.winfo_ismapped())
        overlay.toggle()
        self.app.iconify()
        aligned()
        self.assertTrue(overlay._content_bg.winfo_ismapped())
        overlay.close()
        self.assertFalse(background.winfo_exists())

    def test_transparency_preview_save_reopen_fold_and_reset(self):
        overlay = self.overlay
        self.assertFalse(overlay.transparency_bar.winfo_ismapped())
        self.app.tab_settings.analysis.key.set("unsaved")
        self.panel._last_hash = "unchanged"
        overlay.transparency_button.invoke()
        self.app.update()
        self.assertTrue(overlay.slider.winfo_ismapped())
        overlay.phase.configure(text="连续 · 采集 18:35:43")
        self.app.update()
        self.assertGreaterEqual(overlay.phase.winfo_width(), overlay.phase.winfo_reqwidth())
        overlay.slider.set(43)
        self.app.update()
        self.assert_background_alpha(overlay, .57)
        self.assertIn("43%", overlay.percent.cget("text"))
        overlay.slider.event_generate("<ButtonRelease-1>")
        self.assertEqual(self.app.store.load_transparency(), 43)
        self.assertFalse(self.app.store.path.exists())
        self.assertEqual(self.panel._last_hash, "unchanged")
        self.assertEqual(self.app.tab_settings.analysis.key.get(), "unsaved")
        overlay.toggle()
        self.app.update()
        self.assertFalse(overlay.slider.winfo_ismapped())
        self.assertFalse(overlay.transparency_button.winfo_ismapped())
        overlay.toggle()
        self.app.update()
        self.assertTrue(overlay.transparency_button.winfo_ismapped())
        overlay.close()
        self.panel.show_overlay()
        reopened = self.panel.overlay
        self.assert_background_alpha(reopened, .57)
        reopened.transparency_button.invoke()
        reopened.slider.set(100)
        self.assert_background_alpha(reopened, .25)
        reopened.slider.set(0)
        self.assert_background_alpha(reopened, 1)
        reopened.reset_button.invoke()
        self.assert_background_alpha(reopened, .92)
        self.assertEqual(self.app.store.load_transparency(), 8)
        self.assertEqual(self.reader.calls, 0)
        self.assertFalse(self.client.messages or self.cloud.messages)

    def test_new_battle_preserves_loop_and_refreshes_even_an_identical_first_hand(self):
        self.assert_background_alpha(self.overlay, .92)
        self.assertTrue(self.overlay.new_battle.winfo_ismapped())
        self.assertLessEqual(self.overlay.stop.winfo_x() + self.overlay.stop.winfo_reqwidth(),
                             self.overlay.bar.winfo_width())
        self.overlay.new_battle.invoke()
        self.assertEqual(self.reader.calls, 0)
        self.assertFalse(self.panel.continuous)
        self.assertFalse(self.panel.memory.enabled)
        self.overlay.loop.invoke()
        self.wait()
        last = self.panel.advice.analysis_id
        self.overlay.new_battle.invoke()
        self.assertTrue(self.panel.continuous)
        self.assertEqual(self.panel.tip.kind, "between")
        self.assertIsNone(self.panel.advice.analysis_id)
        self.assertIsNone(self.panel.analysis_panel.analysis_id)
        self.assertIsNone(self.panel.editor.task)
        self.assertIsNone(self.panel.record_panel.task)
        self.assertEqual(len(self.obs.list_saved()), 1)
        self.assertIsNone(self.panel._last_hash)
        self.advance()
        self.assertNotEqual(last, self.panel.advice.analysis_id)
        self.assertEqual((self.reader.calls, len(self.client.messages)), (2, 2))
        self.assertFalse(self.panel.memory.enabled)

    def test_reward_clears_suggestion_and_resumes_next_battle(self):
        self.panel.memory_switch.invoke()
        self.overlay.loop.invoke()
        self.wait()
        first = self.panel.memory.battle_id
        self.assertTrue(first)
        self.reader.obs = dict(valid_observation(), scene="reward", enemies=[], turn=None, hand=[])
        self.window.picture.putpixel((5, 10), (120, 10, 40))
        self.advance()
        self.assertIsNone(self.panel.memory.battle_id)
        self.assertEqual(self.panel.tip.kind, "between")
        self.assertIsNone(self.panel.editor.task)
        self.assertIsNone(self.panel.record_panel.task)
        self.assertIsNone(self.panel.analysis_panel.analysis_id)
        self.assertEqual(len(self.client.messages), 1)
        self.overlay.toggle()
        self.advance()
        self.assertIn("等待新战斗", self.overlay.phase.cget("text"))
        self.assertTrue(self.panel.continuous)
        self.reader.obs = valid_observation()
        self.window.picture.putpixel((5, 10), (120, 10, 41))
        self.advance()
        self.assertNotEqual(first, self.panel.memory.battle_id)
        self.assertEqual(self.panel.result["battle_memory"]["frame_seq"], 1)
        self.assertEqual(len(self.client.messages), 2)
        self.assertIn("打击", self.overlay.phase.cget("text"))

    def test_new_battle_during_analysis_rejects_late_result(self):
        release, finished = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        self.client.callback = lambda: (release.wait(3), finished.set())
        self.panel.memory_switch.invoke()
        self.overlay.loop.invoke()
        self.wait(lambda: bool(self.client.messages))
        previous = self.panel.advice.analysis_id
        self.overlay.new_battle.invoke()
        self.assertTrue(self.panel.continuous)
        self.assertIsNone(self.panel.memory.battle_id)
        self.assertIsNone(self.panel.analysis_panel.analysis_id)
        release.set()
        self.wait(finished.is_set)
        self.assertEqual(self.panel.analysis_service.snapshot(previous)["state"], "cancelled")
        self.assertNotIn("打击", self.panel.tip.title)
        self.advance()
        self.assertIn("打击", self.panel.tip.title)

    def test_new_battle_during_recognition_discards_old_window_job(self):
        release, arrived = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        original = self.reader.recognize
        self.reader.recognize = lambda *a, **kw: (arrived.set(), release.wait(3), original(*a, **kw))[-1]
        self.overlay.loop.invoke()
        self.wait(arrived.is_set)
        old = self.panel.task_id
        self.overlay.new_battle.invoke()
        self.assertTrue(self.panel.continuous)
        self.assertEqual(self.panel.tasks.snapshot(old)["state"], "cancelled")
        release.set()
        self.wait(lambda: not self.panel.window_service.busy)
        self.advance()
        self.assertEqual(len(self.client.messages), 1)
        self.assertNotEqual(old, self.panel.task_id)
        self.assertIn("打击", self.panel.tip.title)

    def test_missing_recognition_summary_can_be_reset(self):
        self.panel.result = {"ok": True, "observation": valid_observation()}
        self.app.run_var.set("run-reset")
        self.app.update()
        self.assertIn("完整结果", self.panel.summary_text.get("1.0", "end"))

    def test_hand_change_during_decision_does_not_publish_outdated_indices(self):
        self.window.picture = Image.new("RGB", (1280, 720), "#122400")
        def play():
            ImageDraw.Draw(self.window.picture).rectangle((502, 560, 620, 675), fill="white")
        self.client.callback = play
        self.overlay.loop.invoke()
        self.wait()
        self.assertTrue(self.panel.continuous)
        self.assertIsNone(self.panel.advice.analysis_id)
        self.assertEqual(self.panel.tasks.snapshot(self.panel.task_id)["advice"]["state"], "stale")
        self.assertIn("手牌已变化", self.panel.tip.title)
        self.assertNotIn("打击", self.panel.analysis_panel.text.get("1.0", "end").split("\n")[0])
        self.advance()
        self.assertIn("打击", self.panel.tip.title)
        self.assertEqual(self.panel.tip.captured_at, self.panel.result["captured_at"][11:19])

    def test_minimizing_during_decision_does_not_publish_or_restart(self):
        self.window.picture = Image.new("RGB", (1280, 720), "#122400")
        self.client.callback = lambda: setattr(self.window, "error", CaptureError("window_minimized", "窗口已最小化"))
        self.overlay.loop.invoke()
        self.wait()
        self.assertFalse(self.panel.continuous)
        self.assertIsNone(self.panel._cycle_id)
        self.assertIn("最小化", self.panel.tip.detail)
        job = self.panel.analysis_service.snapshot(self.panel.analysis_panel.analysis_id)
        self.assertIsNone(job["proposal"])
        self.assertFalse(job.get("turn_plan"))

    def test_continuous_waits_for_analysis_and_reuses_same_state(self):
        release = threading.Event()
        self.addCleanup(release.set)
        self.client.callback = lambda: release.wait(4)
        self.overlay.loop.invoke()
        self.wait(lambda: self.panel.analysis_busy)
        self.assertIsNone(self.panel._cycle_id)
        self.assertTrue(self.panel.continuous)
        self.assertEqual(str(self.overlay.once.cget("state")), "disabled")
        release.set()
        self.wait()
        self.assertEqual(self.reader.calls, 1)
        self.advance()
        self.assertEqual(self.reader.calls, 1)
        self.assertIn("打击", self.overlay.headline.cget("text"))
        self.window.picture.putpixel((5, 10), (100, 20, 30))
        self.advance()
        self.assertEqual(self.reader.calls, 2)
        self.assertEqual(len(self.client.messages), 1)
        self.assertIn("沿用", self.panel.summary_text.get("1.0", "end"))
        self.assertNotIn("沿用", self.overlay.route.cget("text"))
        self.reader.obs = valid_observation()
        self.reader.obs["player"]["energy"] = 2
        self.window.picture.putpixel((5, 10), (100, 20, 40))
        self.advance()
        self.assertEqual(len(self.client.messages), 2)
        self.assertIn("能量 2", self.overlay.meta.cget("text"))
        self.overlay.stop.invoke()
        self.assertIsNone(self.panel._cycle_id)
        self.assertFalse(self.panel.continuous)
        self.assertNotIn("打击", self.overlay.headline.cget("text"))

    def test_missing_hand_and_minimized_window_clear_advice(self):
        self.overlay.loop.invoke()
        self.wait()
        self.reader.obs = valid_observation()
        self.reader.obs.update(hand=None, turn=None)
        self.window.picture.putpixel((5, 10), (12, 3, 4))
        self.advance()
        self.assertIn("等待玩家回合", self.overlay.reason.cget("text"))
        self.assertNotIn("打击", self.overlay.headline.cget("text"))
        self.assertEqual(len(self.client.messages), 1)
        self.assertTrue(self.panel.continuous)
        self.window.error = CaptureError("window_minimized", "窗口已最小化")
        self.advance()
        self.assertFalse(self.panel.continuous)
        self.assertIn("最小化", self.overlay.reason.cget("text"))
        self.assertIsNone(self.panel._cycle_id)

    def test_pending_capture_and_decision_preserve_all_overlay_text_even_when_folded(self):
        self.overlay.loop.invoke()
        self.wait()
        self.assertIn("采集及本地识图", self.panel.status_var.get())
        self.assertIn("本地决策", self.panel.status_var.get())
        def labels():
            return [w.cget("text") for w in (self.overlay.phase, self.overlay.meta, self.overlay.headline,
                                             self.overlay.reason, self.overlay.route)]
        read, decide = threading.Event(), threading.Event()
        self.addCleanup(read.set)
        self.addCleanup(decide.set)
        original = self.reader.recognize
        self.reader.recognize = lambda *a, **kw: (read.wait(4), original(*a, **kw))[1]
        self.client.callback = lambda: decide.wait(4)
        self.window.picture.putpixel((5, 10), (100, 20, 50))
        self.reader.obs = valid_observation()
        self.reader.obs["player"]["energy"] = 2
        expanded = labels()
        self.overlay.toggle()
        compact = labels()
        self.panel.after_cancel(self.panel._cycle_id)
        self.panel._next_cycle()
        self.app.update()
        self.assertTrue(self.panel.busy)
        self.assertEqual(labels(), compact)
        read.set()
        self.wait(lambda: self.panel.analysis_busy)
        self.assertEqual(labels(), compact)
        self.overlay.toggle()
        self.assertEqual(labels(), expanded)
        decide.set()
        self.wait()
        self.assertIn("能量 2", self.overlay.meta.cget("text"))
        self.assertNotEqual(expanded, labels())

    def test_network_failure_stops_automatic_loop_without_cloud_fallback(self):
        self.client.chat = lambda *a, **kw: LlmResult(ok=False, error={"code":"network_error"})
        self.overlay.loop.invoke()
        self.wait()
        self.assertFalse(self.panel.continuous)
        self.assertIsNone(self.panel._cycle_id)
        self.assertIn("本地模型", self.overlay.reason.cget("text"))
        self.assertFalse(self.cloud.messages)

    def test_switch_run_during_analysis_drops_late_response(self):
        release, finished = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        self.client.callback = lambda: (release.wait(4), finished.set())
        self.overlay.loop.invoke()
        self.wait(lambda: bool(self.client.messages))
        self.app.run_var.set("run-next")
        release.set()
        self.wait(finished.is_set)
        self.assertFalse(self.panel.analysis_busy or self.panel.continuous)
        self.assertIsNone(self.panel._cycle_id)
        self.assertNotIn("打击", self.overlay.headline.cget("text"))

    def test_close_stops_loop_and_same_window_can_be_opened_again(self):
        self.overlay.loop.invoke()
        self.wait()
        self.overlay.close_button.invoke()
        self.assertIsNone(self.panel.overlay)
        self.assertFalse(self.panel.continuous)
        self.panel.show_overlay()
        self.assertTrue(self.panel.overlay.winfo_exists())
        self.assertEqual(len(self.client.messages), 1)

    def test_manual_refresh_during_continuous_bypasses_both_caches_once(self):
        self.overlay.loop.invoke()
        self.wait()
        self.assertEqual(self.overlay.once.cget("text"), "重新识图")
        self.overlay.once.invoke()
        self.wait()
        self.assertTrue(self.panel.continuous)
        self.assertEqual((self.reader.calls, len(self.client.messages)), (2, 2))
        self.advance()
        self.assertEqual((self.reader.calls, len(self.client.messages)), (2, 2))
        self.assertEqual(self.panel.tasks.snapshot(self.panel.task_id)["advice"]["state"], "reuse")

    def test_default_manual_and_opt_in_cloud_choice(self):
        self.panel.capture_window()
        self.wait()
        self.assertEqual(len(self.obs.list_saved()), 0)
        self.assertFalse(self.cloud.messages or self.client.messages)
        self.panel.auto_switch.invoke()
        self.panel.analysis_panel.backend_var.set("云端")
        self.panel.capture_run_button.invoke()
        self.wait()
        self.assertEqual(len(self.cloud.messages), 1)
        self.assertFalse(self.client.messages)
        self.assertIn("云端分析", self.overlay.route.cget("text"))
        self.assertIn("未经核对", self.panel.analysis_panel.status_var.get())

    def test_frame_switch_and_restore_never_promote_historical_advice(self):
        self.overlay.once.invoke()
        self.wait()
        self.panel.analysis_panel.restore()
        self.assertEqual(self.panel.tip.kind, "waiting")
        self.assertNotIn("打击", self.overlay.headline.cget("text"))
        self.reader.obs = valid_observation()
        self.reader.obs.update(scene="reward", enemies=[])
        self.overlay.once.invoke()
        self.wait()
        self.assertIsNone(self.panel.analysis_panel.analysis_id)
        self.assertNotIn("打击", self.panel.analysis_panel.text.get("1.0", "end"))
        self.assertEqual(len(self.client.messages), 1)

    def test_edited_draft_does_not_reappear_on_unchanged_pixels(self):
        self.overlay.once.invoke()
        self.wait()
        self.panel.begin_review()
        self.panel.editor.save(True)
        self.assertIsNone(self.panel._last_auto_tip)
        self.assertNotIn("自动建议", self.panel.summary_text.get("1.0", "end"))
        self.assertNotEqual(self.panel.tip.kind, "suggestion")
