"""Window actions shared by the battle page and the compact overlay."""

from concurrent.futures import Future
import threading
from queue import SimpleQueue
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk

from ..app.card_play import AutoTurn, first_step, play_segment, supported
from ..app.window_advice import Tip
from ..exec import bridge
from ..exec.stop_key import StopKey
from .theme import COLORS


class PlayControls(ttk.Frame):
    MAX_VISION_RETRIES = 5
    RETRY_DELAY_MS = 400

    def __init__(self, panel):
        super().__init__(panel, padding=(12, 5), style="Surface.TFrame")
        self.panel = panel
        self.offer = self.cancel = self.turn = self.hotkey = self.poll_id = None
        self.connected = False
        self.sending = False
        self.recheck_task = None
        self.full_var = tk.BooleanVar(self, False)
        self.full = self.full_switch(self)
        self.full.pack(side="right", padx=(10, 0))
        self.auto = ttk.Button(self, text="本回合自动出牌", command=self.automatic, style="Pine.TButton")
        self.auto.pack(side="right", padx=(8, 0))
        self.request = ttk.Button(self, text="看本回合", command=panel.advise_once)
        self.request.pack(side="right")
        self.label = ttk.Label(self, style="Hint.TLabel", wraplength=425)
        self.label.pack(side="left", fill="x", expand=True)

    def full_switch(self, parent):
        """Both views share one switch. It is deliberately never persisted."""
        def track(on):
            im = Image.new("RGBA", (144, 80))
            draw = ImageDraw.Draw(im)
            draw.rounded_rectangle((0, 0, 143, 79), 40, fill=COLORS["pine" if on else "disabled"])
            x = 76 if on else 12
            draw.ellipse((x, 12, x+55, 67), fill=COLORS["surface"])
            return ImageTk.PhotoImage(im.resize((36, 20), Image.Resampling.LANCZOS), master=parent)

        off, on = track(False), track(True)
        switch = tk.Checkbutton(parent, text="全自动出牌  ", variable=self.full_var, command=self.toggle_full,
                                image=off, selectimage=on, compound="right", indicatoron=False, bd=0,
                                relief="flat", offrelief="flat", overrelief="flat", padx=8, pady=6,
                                cursor="hand2", fg=COLORS["ink"], disabledforeground=COLORS["disabled"],
                                bg=COLORS["surface"], activebackground=COLORS["soft"], selectcolor=COLORS["leaf"],
                                highlightthickness=1, highlightbackground=COLORS["surface"])
        switch.images = off, on
        return switch

    @property
    def running(self):
        return self.turn is not None

    @property
    def waiting(self):
        return self.cancel is not None and not self.running

    @property
    def active(self):
        return self.cancel is not None

    @property
    def visible(self):
        p = self.panel
        return supported(p.selected_window) and not p.path and p.game_var.get() != "通用识别"

    def _idle(self):
        p = self.panel
        return not (p.busy or p.analysis_busy or p.editor.editing)

    @property
    def ready(self):
        p = self.panel
        return bool(self.visible and self.connected and not self.active and self._idle() and self.offer
                    and p.analysis_panel.analysis_id == self.offer and p.tip.kind == "suggestion")

    @property
    def mode_label(self):
        return "全自动出牌" if self.turn and self.turn.full else "本回合自动出牌"

    @property
    def can_turn(self):
        p = self.panel
        if p.tip.auto_hold and not (p.busy or p.analysis_busy):
            return False
        return self.ready or (self.visible and self.connected and not self.active and p.continuous and p._auto_loop
                              and not p.editor.editing)

    @property
    def can_toggle(self):
        if self.panel.tip.auto_hold and not self.active and self._idle():
            return False
        return self.full_var.get() or (self.visible and self.connected and not self.active
                                       and not self.panel.editor.editing)

    def refresh(self):
        if not self.visible:
            self.pack_forget()
            return
        p = self.panel
        if not self.winfo_manager():
            self.pack(side="bottom", fill="x", before=p.body, pady=(8, 0))
        if not self.active:
            self.connected = bridge.available(p.selected_window)
        self.auto.configure(state="normal" if self.can_turn else "disabled")
        self.full.configure(state="normal" if self.can_toggle else "disabled")
        request = self._idle() and not self.running and (not p.continuous or p._auto_loop)
        self.request.configure(state="normal" if request else "disabled",
                               text="重新识图" if p.continuous and p._auto_loop else "看本回合")
        cloud = p.vision_backend.get() == "云端识图" or p.analysis_panel.backend_var.get() == "云端"
        if self.running:
            progress = p.tip.title if p.tip.kind == "retry" else f"已出 {self.turn.count} 张"
            text = f"{self.mode_label}  ·  {progress}  ·  F8 停止"
        elif self.waiting:
            text = "全自动已开启，启动识图后开始出牌  ·  F8 取消"
        elif not self.connected:
            text = "需启用新版「观弈 · 后台出牌」Mod 并重启游戏"
        elif p.tip.auto_hold:
            text = p.tip.detail
        elif self.ready:
            text = "首步  " + p.tip.compact + "    ·    自动结束回合，F8 停止"
        else:
            text = "可先开启全自动，再点「看本回合」"
        if self.connected and cloud and not self.running:
            text += "  ·  自动出牌可能多次调用云端并计费"
        self.label.configure(text=text)

    def present(self, job, *, reused=False):
        p = self.panel
        self.offer = self.recheck_task = None
        reading = p._review_result()
        if p.tip.auto_hold:
            return
        if (job.get("restored") or job["state"] != "succeeded" or (job.get("check") or {}).get("ok") is not True
                or first_step(job).get("action") not in ("play_card", "end_turn")
                or not reading or reading is not p._last_window_result or not reading.get("capture")
                or not reading.get("request_id")):
            return
        if reading["request_id"] != job["input"]["source"].get("request_id"):
            # Same visible position, but the original frame was replaced. Reanalyse
            # the latest recognition before acting. Never retag a cached decision.
            if not reused or not p._last_window_task_id:
                return
            self.recheck_task = p._last_window_task_id
        self.offer = job["analysis_id"]

    def _arm(self):
        self.cancel = threading.Event()
        self.hotkey = StopKey(self.cancel)
        if not self.hotkey.start():
            self._finish("无法开启自动出牌", "F8 停止键被占用，请先释放快捷键。")
            return False
        return True

    def toggle_full(self):
        p = self.panel
        if not self.full_var.get():
            if self.running:
                p.stop_continuous()
            else:
                self.stop()
                p._controls()
            return
        has_offer = self.ready
        if not self._arm():
            return
        capturing = p.busy and p.task_id and p.tasks.snapshot(p.task_id)["kind"] == "window_recognition"
        if has_offer or p.continuous or capturing or p.analysis_busy:
            self.begin_full()
        else:
            self.poll_id = self.after(50, self._watch_switch)
            p._controls()

    def _watch_switch(self):
        self.poll_id = None
        if self.cancel.is_set():
            self.panel.stop_continuous()
        else:
            self.poll_id = self.after(50, self._watch_switch)

    def begin_full(self):
        if self.waiting:
            self._begin(full=True)

    def automatic(self):
        if self.can_turn and self._arm():
            self._begin(full=False)

    def _begin(self, *, full):
        if self.cancel.is_set():
            self.panel.stop_continuous()
            return
        if self.poll_id is not None:
            self.after_cancel(self.poll_id)
            self.poll_id = None
        p = self.panel
        self.turn = AutoTurn(full=full)
        # Transfer ownership without cancelling the live capture or its memory ticket.
        p.detach_continuous()
        if p.busy or p.analysis_busy:
            if p.busy:
                p._auto_request = True
            p._controls()
            self._watch_advice()
        elif self.offer and self.offer == p.analysis_panel.analysis_id and p.tip.kind == "suggestion":
            self._use_offer()
        else:
            self._capture()

    def _capture(self):
        if self.cancel.is_set():
            self.panel.stop_continuous()
            return
        self.panel.capture_window(True, automatic=True, refresh=True, play_cancel=self.cancel)
        self._watch_advice()

    def _retry_vision(self, reason):
        """Share one budget across unread results and pre-dispatch visual checks."""
        p = self.panel
        if self.cancel.is_set():
            p.stop_continuous()
            return
        limit = self.MAX_VISION_RETRIES if self.turn.full else 1
        if self.turn.vision_retries >= limit:
            self._finish("自动出牌已停止", f"已重新识图 {limit} 次。{reason}")
            return
        self.turn.vision_retries += 1
        self.offer = self.recheck_task = None
        p.advice.reset()
        p._reset_capture_hash()
        title = f"重新识图 {self.turn.vision_retries}/{limit}"
        p.status_var.set(f"{title}  ·  {reason}")
        p._set_tip(Tip(title, reason, kind="retry"), self.mode_label + " · F8 停止")
        p._controls()
        self.poll_id = self.after(self.RETRY_DELAY_MS, self._retry_capture, p.task_id)

    def _retry_capture(self, previous_task):
        self.poll_id = None
        p = self.panel
        if p.task_id != previous_task or not self._idle() or not self.visible:
            self._finish("自动出牌已停止", "窗口或采集任务已变化。")
            return
        self._capture()

    def _watch_advice(self):
        self.poll_id = self.after(40, self._wait_advice, self.panel.task_id)

    def _use_offer(self):
        if self.recheck_task is None:
            self._send()
            return
        task_id = self.recheck_task
        self.offer = self.recheck_task = None
        self.panel._start_automatic(task_id)
        self._watch_advice()

    def _send(self):
        p = self.panel
        analysis_id, self.offer = self.offer, None
        p.busy = self.sending = True
        future = Future()
        backend = "cloud" if p.analysis_panel.backend_var.get() == "云端" else "local"
        args = (p.window_service, p.analysis_service, analysis_id, p.selected_window,
                p._review_result(), p.context_provider(), backend, self.cancel)
        auto, updates = self.turn, SimpleQueue()
        p.status_var.set("正在核对当前画面与出牌结果…")
        p._set_tip(Tip("正在出牌", p.tip.compact), self.mode_label + " · F8 停止")
        p._controls()

        def worker():
            try:
                future.set_result(play_segment(*args, auto=auto, progress=updates.put))
            except Exception as exc:
                future.set_exception(exc)

        threading.Thread(target=worker, daemon=True).start()
        self.poll_id = self.after(40, self._poll, future, updates)

    def _poll(self, future, updates):
        p = self.panel
        while not updates.empty():
            message = updates.get_nowait()
            if not self.cancel.is_set():
                p.status_var.set(message)
                p._set_tip(Tip(message, "F8 停止"), self.mode_label)
        if not future.done():
            self.poll_id = self.after(40, self._poll, future, updates)
            return
        self.poll_id = None
        p.busy = self.sending = False
        p._reset_capture_hash()
        p.advice.reset()
        p._draft_id = None
        p.result = None
        p._source_preview = None
        p.path_var.set("出牌前画面已过期")
        p._restore_source_preview()
        p.analysis_panel.bind_observation(None)
        p._sync_record()
        p._set_text(p.json_text, "")
        if future.exception() is not None:
            self._finish("操作异常", "请检查游戏画面后重新采集。")
            return
        outcome = future.result()
        self.turn.advance(outcome)
        if outcome.finished:
            p.memory.reset()
            p.memory_status.set("战斗结束 · 已清空同场记忆" if p.memory.enabled else "")
            p.editor.refresh_memory()
        if outcome.retry_vision:
            self._retry_vision(outcome.message)
        elif self.cancel.is_set() or not outcome.verified:
            self._finish("已停止" if self.cancel.is_set() else "出牌已暂停", outcome.message)
        elif outcome.manual:
            self._finish("需要手动选牌", outcome.message)
        elif outcome.finished or (outcome.ended_turn and not self.turn.full):
            self._finish("战斗结束" if outcome.finished else "本回合完成", outcome.message)
        else:
            p._set_tip(Tip("正在识图决策", outcome.message), self.mode_label + " · F8 停止")
            self._capture()

    def _wait_advice(self, task_id):
        self.poll_id = None
        p = self.panel
        if self.cancel.is_set() or p.task_id != task_id:
            p.stop_continuous()
        elif p.busy or p.analysis_busy:
            self.poll_id = self.after(40, self._wait_advice, task_id)
        elif p.tip.kind == "between":
            self._finish("战斗结束", "自动出牌已停止。")
        elif p.tip.auto_hold:
            self._finish(p.tip.auto_hold, p.tip.detail)
        elif self.turn.full and not self.offer and p.tip.retry_vision:
            self._retry_vision(p.tip.detail or p.tip.title)
        elif not self.offer and (p.result or {}).get("status") == "unchanged" and not p._last_auto_tip:
            # Joining a recognition-only loop can give us just a duplicate hash.
            # Start one uncached pass so a decision has an actual source frame.
            self._capture()
        elif not self.offer or not self._idle() or self.offer != p.analysis_panel.analysis_id:
            self._finish("自动出牌已停止", p.tip.title + "  " + p.tip.detail)
        else:
            self._use_offer()

    def _finish(self, title, detail):
        p = self.panel
        count = f"已出 {self.turn.count} 张  ·  " if self.turn else ""
        self.stop()
        p.status_var.set(title + "  ·  " + count + detail)
        p._set_text(p.summary_text, title + "\n" + count + detail + "\n\n如需继续，请重新获取当前建议。")
        p._set_tip(Tip(title, count + detail))
        p._controls()

    def stop(self):
        self.offer = self.recheck_task = None
        self.full_var.set(False)
        if self.cancel:
            self.cancel.set()
        if self.hotkey:
            self.hotkey.close()
            self.hotkey = None
        if not self.sending:
            if self.poll_id is not None:
                self.after_cancel(self.poll_id)
                self.poll_id = None
            self.cancel = self.turn = None

    def destroy(self):
        self.stop()
        if self.poll_id is not None:
            self.after_cancel(self.poll_id)
        super().destroy()
