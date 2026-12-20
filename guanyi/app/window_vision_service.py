"""One serialized cycle: selected window -> pixels -> existing vision service."""

import hashlib
import json
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from ..capture import CaptureError, WindowsCapture
from ..vision.images import ImageInputError, prepare_capture
from ..vision.sts2_idle import (bars_changed, choosing_card, combat_ready, covered_by_tooltip, dealing,
                                hand_changed, normal_layout, raised_card, same_combat_view)
from .observation_service import timestamp
from .vision_service import VisionService


class WindowVisionService:
    def __init__(self, vision=None, capture=None, out_dir="data/window_capture"):
        self.vision = vision if vision is not None else VisionService()
        self.capture_backend = capture  # Lazy to keep file recognition portable.
        self.out_dir = Path(out_dir)
        self._lock = threading.Lock()
        self._reference = None

    @property
    def backend(self):
        if self.capture_backend is None:
            self.capture_backend = WindowsCapture()
        return self.capture_backend

    def list_windows(self):
        return self.backend.list_windows()

    @property
    def busy(self):
        return self._lock.locked()

    def _settle(self, window, picture, current, cancel, wait_for_turn, effect_reference):
        # After a random effect or draw, require two quiet intervals. Only the
        # last image can be saved or sent to vision.
        quiet = 0
        checks = []
        for _ in range(4):
            if cancel.wait(.16):
                break
            newer, current = self.backend.capture(window)
            if cancel.is_set():
                break
            if wait_for_turn and dealing(newer):
                checks.append("dealing")
            elif hand_changed(picture, newer):
                checks.append("hand")
            elif effect_reference is not None and bars_changed(picture, newer, effect_reference):
                checks.append("bars")
            else:
                checks.append("quiet")
            quiet = quiet + 1 if checks[-1] == "quiet" else 0
            if quiet >= (2 if effect_reference is not None else 1):
                return newer, current, checks, True
            picture = newer
        return picture, current, checks, False

    @staticmethod
    def _record_pixels(result, picture, current):
        pixels = hashlib.sha256(picture.tobytes())
        pixels.update(str(picture.size).encode("ascii"))
        digest = pixels.hexdigest()
        metadata = {**current.to_dict(), "method": "PrintWindow-client", "size": list(picture.size),
                    "pixel_sha256": digest}
        result.update(capture=metadata, capture_hash=digest, captured_at=timestamp())
        return digest

    def check_hand(self, window, digest):
        """Local-only check at publication time. Never substitute a later hand in the plan."""
        with self._lock:
            if not self._reference:
                return False
            scope, previous, reading = self._reference
            if (reading.get("capture_hash") != digest
                    or scope[:3] != (window.hwnd, window.pid, window.process)):
                return False
            if not normal_layout(previous):
                return True
            for attempt in range(2):
                if attempt:
                    time.sleep(.16)
                picture, current = self.backend.capture(window)
                if (scope[:3] != (current.hwnd, current.pid, current.process)
                        or previous.size != picture.size
                        or (reading.get("after_effect") and bars_changed(previous, picture, reading))):
                    return False
                if not (hand_changed(previous, picture) or raised_card(picture)):
                    return True
            return False

    @contextmanager
    def consume_frame(self, window, result):
        """Only the live result owns this frame. Never replay an attempt, even after a timeout."""
        if not self._lock.acquire(blocking=False):
            raise ValueError("窗口正在采集，请稍后重新获取建议。")
        try:
            if not self._reference:
                raise ValueError("没有可执行的新画面，请重新采集。")
            scope, original, reading = self._reference
            if reading is not result or scope[:3] != (window.hwnd, window.pid, window.process):
                raise ValueError("窗口或采集任务已变化，请重新采集。")
            self._reference = None
            yield original
        finally:
            self._lock.release()

    def run_once(self, window, game="auto", recognize=True, previous_hash=None, cancel=None, backend="cloud", *,
                 local_review=None, compare_combat=False, stabilize=False, waiting_for_battle=False,
                 wait_for_turn=False, wait_for_effect=False):
        if not self._lock.acquire(blocking=False):
            return {"ok": False, "status": "failed", "error": {"code": "capture_busy", "message": "采集识别仍在进行，请等待完成"}}
        started = time.monotonic()
        result = {"ok": False, "status": "failed", "error": None, "capture_path": None}
        folder = None
        cancel = cancel if cancel is not None else threading.Event()
        try:
            if cancel.is_set():
                return {**result, "status": "stopped"}
            picture, current = self.backend.capture(window)
            if cancel.is_set():
                return {**result, "status": "stopped"}
            effective = current.profile if game == "auto" and current.supported and current.profile != "generic" else game
            digest = self._record_pixels(result, picture, current)
            if previous_hash == digest:
                result.update(ok=True, status="unchanged")
                return result
            scope = (current.hwnd, current.pid, current.process, game, backend, local_review)
            if compare_combat and recognize and previous_hash and self._reference:
                previous_scope, reference, reading = self._reference
                if scope == previous_scope and reading.get("capture_hash") == previous_hash:
                    if same_combat_view(reference, picture, reading):
                        result.update(ok=True, status="unchanged", comparison="sts2_hud",
                                      reference_hash=previous_hash)
                        return result
                    if choosing_card(reference, picture):
                        result.update(ok=True, status="settling", choosing_card=True, reference_hash=previous_hash)
                        return result
                    if covered_by_tooltip(reference, picture):
                        result.update(ok=True, status="occluded", reference_hash=previous_hash)
                        return result
            if recognize and effective == "sts2" and normal_layout(picture):
                if waiting_for_battle and not combat_ready(picture):
                    result.update(ok=True, status="between")
                    return result
                if stabilize:
                    if raised_card(picture):
                        result.update(ok=True, status="occluded")
                        return result
                    effect_reference = None
                    if wait_for_effect:
                        result["after_effect"] = True
                        effect_reference = (self._reference[2] if self._reference and self._reference[0] == scope
                                            else {})
                    picture, current, checks, stable = self._settle(
                        window, picture, current, cancel, wait_for_turn, effect_reference)
                    result["stability_checks"] = len(checks)
                    if cancel.is_set():
                        result.update(status="stopped")
                        return result
                    digest = self._record_pixels(result, picture, current)
                    if not stable:
                        result.update(ok=True, status="settling", stability_signals=checks)
                        return result
                    if raised_card(picture):
                        result.update(ok=True, status="occluded")
                        return result
                    if previous_hash == digest:
                        result.update(ok=True, status="unchanged")
                        return result
            self._reference = None
            folder = self.out_dir / ("capture-" + uuid.uuid4().hex)
            folder.mkdir(parents=True, exist_ok=False)
            path = folder / "input.png"
            frame = prepare_capture(picture, path)
            result["capture_path"] = str(path)
            if cancel.is_set():
                result["status"] = "stopped"
                return result
            if not recognize:
                result.update(ok=True, status="captured")
            else:
                if isinstance(self.vision, VisionService):
                    reading = self.vision.recognize(frame, game=effective, cancel=cancel, backend=backend,
                                                    local_review=local_review)
                else:
                    reading = self.vision.recognize(path, game=effective)
                result.update(reading)
                if cancel.is_set():
                    result.update(status="stopped", stopped_after_request=True)
                elif result.get("ok") and result.get("game_profile") == "sts2":
                    self._reference = scope, picture, result
            return result
        except (CaptureError, ImageInputError, OSError) as exc:
            result["error"] = {"code": getattr(exc, "code", "invalid_capture"), "message": str(exc)}
            return result
        finally:
            result["capture_elapsed_ms"] = round((time.monotonic()-started)*1000, 1)
            if folder is not None:
                try:
                    (folder/"capture.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                except OSError:
                    result.setdefault("warnings", []).append("窗口采集日志未能保存")
            self._lock.release()
