"""Window session behavior with pixel fixtures; no desktop or network required."""

import hashlib
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from guanyi.capture import CaptureError, WindowInfo
from guanyi.capture.windows import classify_window
from guanyi.app.window_vision_service import WindowVisionService


class FakeBackend:
    def __init__(self):
        self.window = WindowInfo(10, 100, "Slay the Spire 2", "SlayTheSpire2.exe", "sts2", True)
        self.picture = Image.new("RGB", (400, 240), "#456789")
        self.error = None
    def list_windows(self):
        return [self.window]
    def capture(self, window):
        if self.error:
            raise self.error
        return self.picture.copy(), self.window


class FakeVision:
    def __init__(self):
        self.calls = []
    def recognize(self, path, game):
        self.calls.append((path, game))
        return {"ok": True, "status": "recognized", "summary": "test", "observation": {}, "warnings": []}


class WindowCaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="guanyi-capture-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.backend = FakeBackend(); self.vision = FakeVision()
        self.service = WindowVisionService(self.vision, self.backend, self.root)

    def test_01_discovery_classifies_game_but_not_similar_editor_title(self):
        self.assertEqual(classify_window("Slay the Spire 2", "x.exe"), ("sts2", True))
        self.assertEqual(classify_window("x", "SlayTheSpire2.exe"), ("sts2", True))
        self.assertEqual(classify_window("Slay the Spire 2 - README - VSCode", "Code.exe"), ("generic", False))
        self.assertEqual(classify_window("Plants vs Zombies", "PlantsVsZombies.exe"), ("generic", True))

    def test_02_preview_saves_only_target_pixels_and_never_requests_model(self):
        result = self.service.run_once(self.backend.window, recognize=False)
        self.assertEqual(result["status"], "captured")
        self.assertEqual(self.vision.calls, [])
        with Image.open(result["capture_path"]) as picture:
            self.assertEqual(picture.size, (400, 240))
            self.assertEqual(picture.getpixel((0, 0)), (69, 103, 137))
        self.assertEqual(result["capture"]["method"], "PrintWindow-client")
        self.assertTrue(Path(result["capture_path"]).with_name("capture.json").is_file())

    def test_03_auto_uses_detected_profile_without_title_in_client_image(self):
        result = self.service.run_once(self.backend.window)
        self.assertTrue(result["ok"])
        self.assertEqual(self.vision.calls[0][1], "sts2")

    def test_anchored_window_and_import_use_the_same_local_preset(self):
        from guanyi.app.vision_service import VisionService
        from test_vision import FakeClient
        local, cloud = FakeClient(), FakeClient()
        service = VisionService(client=cloud, local_client=local, out_dir=self.root / "vision")
        windows = WindowVisionService(service, self.backend, self.root)
        opts = dict(backend="local", local_review="anchored")
        captured = windows.run_once(self.backend.window, game="auto", **opts)
        imported = service.recognize(captured["capture_path"], game="sts2", save=False, **opts)
        for result in (captured, imported):
            self.assertTrue(result["ok"], result["error"])
            self.assertEqual(result["prompt_version"], "local-vl-v17")
            self.assertEqual(result["request_settings"]["local_review"], "anchored")
        self.assertEqual(local.messages[0], local.messages[1])
        self.assertEqual(cloud.messages, [])

    def test_cloud_window_and_import_use_the_same_sts2_preset(self):
        from guanyi.app.vision_service import VisionService
        from test_vision import FakeClient

        client = FakeClient()
        vision = VisionService(client=client, out_dir=self.root / "vision")
        windows = WindowVisionService(vision, self.backend, self.root)
        captured = windows.run_once(self.backend.window, game="auto", backend="cloud")
        imported = vision.recognize(captured["capture_path"], game="sts2", backend="cloud", save=False)
        for result in (captured, imported):
            self.assertTrue(result["ok"], result["error"])
            self.assertEqual(result["prompt_version"], "vision-v8-gallery")
            self.assertEqual(result["request_settings"]["same_frame_crops"], ["status"])
            self.assertEqual(result["references"], [])
        self.assertEqual(len(client.messages), 2)
        self.assertEqual(client.messages[0], client.messages[1])

    def test_rgb_capture_prepares_once_and_reuses_png_only_when_unscaled(self):
        from guanyi.app.vision_service import VisionService
        from guanyi.vision import images
        from test_vision import FakeClient

        client = FakeClient()
        service = VisionService(client=client, out_dir=self.root / "vision")
        windows = WindowVisionService(service, self.backend, self.root)
        for size, calls in [((400, 240), 1), ((2160, 1080), 2)]:
            self.backend.picture = Image.new("RGB", size, "#456789")
            self.backend.picture.putpixel((size[0] - 1, 0), (1, 2, 3))
            with patch.object(images, "_png", wraps=images._png) as encode, \
                    patch("guanyi.app.vision_service.prepare_image", side_effect=AssertionError("second pass")):
                got = windows.run_once(self.backend.window, game="generic")
                self.assertTrue(got["ok"], got.get("error"))
                self.assertEqual(encode.call_count, calls)
                skipped = windows.run_once(self.backend.window, previous_hash=got["capture_hash"])
                self.assertEqual(skipped["status"], "unchanged")
                self.assertGreaterEqual(skipped["capture_elapsed_ms"], 0)
                self.assertGreaterEqual(got["capture_elapsed_ms"], got["elapsed_ms"])
                self.assertEqual(encode.call_count, calls)
            source = Path(got["capture_path"])
            with Image.open(source) as original:
                self.assertEqual(original.tobytes(), self.backend.picture.tobytes())
            imported = images.prepare_image(source, keep_source=True)
            self.assertEqual(got["image"], imported.metadata())
            self.assertEqual(Path(got["image_path"]).read_bytes(), imported.png)
            digest = hashlib.sha256(self.backend.picture.tobytes() + str(size).encode("ascii"))
            self.assertEqual(got["capture_hash"], digest.hexdigest())
        self.assertEqual(len(client.messages), 2)

    def test_capture_fallback_and_resize_preserve_native_pixels(self):
        from guanyi.vision import images

        for mode, color, limit in [("RGB", "#123456", 10), ("RGB", "#456789", 1000000),
                                   ("RGBA", (100, 60, 40, 128), 1000000)]:
            source = Image.new(mode, (400, 240), color)
            path = self.root / "input.png"
            with patch.object(images, "MAX_EDGE", 200), patch.object(images, "_MAX_CACHED_PIXELS", limit):
                frame = images.prepare_capture(source, path)
            source.paste("black", (0, 0, 400, 240))
            expected = images.prepare_image(path, max_edge=frame.size[0], keep_source=True)
            self.assertEqual(frame.metadata(), expected.metadata())
            self.assertEqual(frame.native_image().tobytes(), expected.native_image().tobytes())
            self.assertEqual(frame.submitted_image().tobytes(), expected.submitted_image().tobytes())
            if limit == 10:
                self.assertIsNone(frame._native)
                self.assertIsNone(frame._preview)

    def test_capture_limits_and_save_error_prevent_model_request(self):
        from guanyi.vision import images

        with patch.object(images, "_MAX_SOURCE_BYTES", 10):
            self.assertFalse(self.service.run_once(self.backend.window)["ok"])
        with patch.object(Path, "write_bytes", side_effect=OSError("write failed")):
            self.assertFalse(self.service.run_once(self.backend.window)["ok"])
        for size, color in [((40, 200), "red"), ((400, 240), "white")]:
            self.backend.picture = Image.new("RGB", size, color)
            self.assertFalse(self.service.run_once(self.backend.window)["ok"])
        self.assertEqual(self.vision.calls, [])

    def test_04_manual_generic_is_respected(self):
        self.service.run_once(self.backend.window, game="generic")
        self.assertEqual(self.vision.calls[0][1], "generic")

    def test_05_unchanged_pixels_skip_cloud_and_changed_pixels_upload(self):
        first = self.service.run_once(self.backend.window)
        same = self.service.run_once(self.backend.window, previous_hash=first["capture_hash"])
        self.assertEqual(same["status"], "unchanged")
        self.assertEqual(len(self.vision.calls), 1)
        self.backend.picture.putpixel((1, 1), (0, 0, 0))
        changed = self.service.run_once(self.backend.window, previous_hash=first["capture_hash"])
        self.assertTrue(changed["ok"])
        self.assertEqual(len(self.vision.calls), 2)

    def test_06_closed_minimized_and_timeout_do_not_upload(self):
        for code in ("window_closed", "window_minimized", "capture_timeout", "window_changed"):
            self.backend.error = CaptureError(code, code)
            result = self.service.run_once(self.backend.window)
            self.assertEqual(result["error"]["code"], code)
        self.assertEqual(self.vision.calls, [])

    def test_07_black_frame_refused_before_cloud(self):
        self.backend.picture = Image.new("RGB", (400, 240), "black")
        result = self.service.run_once(self.backend.window)
        self.assertFalse(result["ok"])
        self.assertEqual(self.vision.calls, [])

    def test_08_stopped_before_capture_never_uploads(self):
        cancel = threading.Event(); cancel.set()
        result = self.service.run_once(self.backend.window, cancel=cancel)
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(self.vision.calls, [])

    def test_09_stop_during_capture_prevents_upload(self):
        cancel = threading.Event()
        original = self.backend.capture
        def capture(window):
            cancel.set()
            return original(window)
        self.backend.capture = capture
        result = self.service.run_once(self.backend.window, cancel=cancel)
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(self.vision.calls, [])

    def test_10_concurrent_cycle_is_refused(self):
        self.service._lock.acquire()
        try:
            result = self.service.run_once(self.backend.window)
            self.assertEqual(result["error"]["code"], "capture_busy")
            self.assertEqual(self.vision.calls, [])
        finally:
            self.service._lock.release()

    def test_11_stop_after_cloud_discards_late_answer(self):
        cancel = threading.Event()
        original = self.vision.recognize
        def recognize(path, game):
            cancel.set()
            return original(path, game)
        self.vision.recognize = recognize
        result = self.service.run_once(self.backend.window, cancel=cancel)
        self.assertEqual(result["status"], "stopped")
        self.assertTrue(result["stopped_after_request"])

    def test_12_capture_failure_does_not_switch_to_another_window(self):
        selected = self.backend.window
        self.backend.error = CaptureError("window_closed", "closed")
        result = self.service.run_once(selected)
        self.assertEqual(result["error"]["code"], "window_closed")
        self.assertIsNone(result["capture_path"])
        self.assertEqual(self.vision.calls, [])

    def test_print_window_access_denied_is_not_a_rendering_failure(self):
        from guanyi.capture import WindowsCapture
        native = WindowsCapture.__new__(WindowsCapture)
        native.info = lambda hwnd: self.backend.window
        native.u, native.g = Mock(), Mock()
        native.u.IsIconic.return_value = False
        native.u.PrintWindow.return_value = False
        with patch("guanyi.capture.windows.C") as api:
            api.byref.side_effect = lambda rect: rect
            def size(hwnd, rect):
                rect.right, rect.bottom = 800, 600
                return True
            native.u.GetClientRect.side_effect = size
            for error, expected in [(5, "capture_access_denied"), (0, "capture_failed"), (31, "capture_failed")]:
                with self.subTest(error=error):
                    api.set_last_error.reset_mock()
                    api.get_last_error.return_value = error
                    with self.assertRaises(CaptureError) as caught:
                        native._capture(self.backend.window)
                    api.set_last_error.assert_called_once_with(0)
                    self.assertEqual(caught.exception.code, expected)
                    message = str(caught.exception)
                    self.assertEqual("普通权限" in message, error == 5)
                    self.assertEqual("窗口化" in message, error != 5)
                    self.assertEqual(f"错误 {error}" in message, bool(error))
        native.g.GetDIBits.assert_not_called()
        self.assertEqual(native.u.ReleaseDC.call_count, 3)

    def test_13_native_wait_timeout_keeps_worker_lock(self):
        from guanyi.capture import WindowsCapture
        native = WindowsCapture.__new__(WindowsCapture)
        native.u = object()
        native._lock = threading.Lock(); native.timeout_s = .02
        release = threading.Event(); done = threading.Event()
        def slow(window):
            release.wait(2); done.set()
            return self.backend.picture, window
        native._capture = slow
        try:
            with self.assertRaises(CaptureError) as first:
                native.capture(self.backend.window)
            self.assertEqual(first.exception.code, "capture_timeout")
            with self.assertRaises(CaptureError) as second:
                native.capture(self.backend.window)
            self.assertEqual(second.exception.code, "capture_busy")
        finally:
            release.set(); self.assertTrue(done.wait(2))

    def test_14_native_reused_handle_refused_before_rendering(self):
        from guanyi.capture import WindowsCapture
        native = WindowsCapture.__new__(WindowsCapture)
        native.info = lambda hwnd: WindowInfo(hwnd, 999, "other", "other.exe")
        with self.assertRaises(CaptureError) as caught:
            native._capture(self.backend.window)
        self.assertEqual(caught.exception.code, "window_changed")
