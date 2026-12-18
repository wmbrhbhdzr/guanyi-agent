"""Screenshot review page; network/model work never touches Tk widgets."""

import io
import json
import queue
import math
import threading
from functools import partial
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageTk

from ..app.vision_service import VisionService
from ..vision.images import ImageInputError
from ..app.window_vision_service import WindowVisionService
from .observation_editor import ObservationEditor
from ..app.observation_service import ObservationService
from ..app.analysis_service import AnalysisService
from .analysis_panel import AnalysisPanel
from .decision_record_panel import DecisionRecordPanel
from ..app.task_service import TaskService
from ..app.window_advice import WindowAdvice, Tip, between_battles, job_tip, position_label
from .advice_overlay import AdviceOverlay
from ..core.errors import GuanyiError


class VisionPanel(ttk.Frame):
    def __init__(self, parent, service=None, window_service=None, observation_service=None, context_provider=None, analysis_service=None,
                 sessions=None,on_record_saved=None,on_report=None):
        super().__init__(parent, padding=10)
        self.service = service if service is not None else VisionService()
        self.window_service = window_service if window_service is not None else WindowVisionService(vision=self.service)
        self.observation_service = observation_service if observation_service is not None else ObservationService()
        self.memory = self.observation_service.memory
        self.tasks = TaskService(self.observation_service.out_dir.parent/"tasks", memory=self.memory)
        self.task_id=None
        self.analysis_service = analysis_service if analysis_service is not None else AnalysisService(self.observation_service)
        self.advice = WindowAdvice(self.observation_service, self.analysis_service)
        self.overlay = None
        self.auto_var = tk.BooleanVar(value=False)
        self._auto_request = self._auto_loop = False
        self._decision_backend = None
        self._draft_id = None
        self._last_auto_tip = None
        self._between_battles = False
        self._advice_timing = ""
        self.tip = Tip("等待连接游戏", "连接 STS2 窗口后，点击“看本回合”直接获取建议。")
        self.tip_basis = "仅提示，不操作"
        self.context_provider = context_provider or (lambda: None)
        self._current_run = self.context_provider()
        self.windows = []
        self.selected_window = None
        self.continuous = False
        self._cycle_id = None
        self._cancel = threading.Event()
        self._last_hash = None
        self._last_window_result = None
        self._last_window_preview = None
        self.path = None
        self.result = None
        self._preview = None
        self._queue = queue.Queue()
        self._poll_id = None
        self.busy = False
        self.path_var = tk.StringVar(value="尚未选择截图")
        self.status_var = tk.StringVar(value="先自动连接游戏或手动选择窗口；导入图片用于复测固定局面")
        self.game_var = tk.StringVar(value="自动（按标题）")
        source_card = ttk.LabelFrame(self, text="01  画面来源", padding=(14, 10))
        self.source_card = source_card
        source_card.pack(fill="x", pady=(0, 12))
        connection = ttk.Frame(source_card)
        connection.pack(fill="x", pady=(0, 8))
        self.connect_button = ttk.Button(connection, text="自动连接游戏", command=lambda: self.refresh_windows(True), style="Primary.TButton")
        self.connect_button.pack(side="left")
        self.refresh_button = ttk.Button(connection, text="刷新窗口", command=self.refresh_windows)
        self.refresh_button.pack(side="left", padx=6)
        self.window_var = tk.StringVar()
        self.window_box = ttk.Combobox(connection, textvariable=self.window_var, state="readonly", width=70)
        self.window_box.pack(side="left", fill="x", expand=True)
        self.window_box.bind("<<ComboboxSelected>>", self.select_window)
        self.overlay_button = ttk.Button(connection, text="悬浮窗", command=self.show_overlay)
        self.overlay_button.pack(side="left", padx=(6, 0))
        actions = ttk.Frame(source_card)
        actions.pack(fill="x", pady=(0, 8))
        self.capture_button = ttk.Button(actions, text="采集预览", command=lambda: self.capture_window(False))
        self.capture_button.pack(side="left")
        self.capture_run_button = ttk.Button(actions, text="采集并识别", command=lambda: self.capture_window(True), style="Primary.TButton")
        self.capture_run_button.pack(side="left", padx=6)
        ttk.Label(actions, text="间隔（秒）：").pack(side="left", padx=(8, 0))
        self.interval_var = tk.StringVar(value="5")
        self.interval_entry = ttk.Entry(actions, textvariable=self.interval_var, width=5)
        self.interval_entry.pack(side="left")
        self.start_button = ttk.Button(actions, text="开始连续识别", command=self.start_continuous)
        self.start_button.pack(side="left", padx=6)
        self.stop_button = ttk.Button(actions, text="暂停 / 停止", command=self.stop_continuous, style="Stop.TButton")
        self.stop_button.pack(side="left")
        top = ttk.Frame(source_card)
        top.pack(fill="x")
        self.choose_button = ttk.Button(top, text="导入测试图片", command=self.choose_image)
        self.choose_button.pack(side="left")
        self.run_button = ttk.Button(top, text="识别导入图片", command=self.recognize, state="disabled")
        self.run_button.pack(side="left", padx=8)
        self.game_box = ttk.Combobox(top, textvariable=self.game_var, state="readonly", width=14,
                                   values=["自动（按标题）", "通用识别", "杀戮尖塔2"])
        self.game_box.pack(side="left", padx=(0, 8))
        self.game_box.bind("<<ComboboxSelected>>", lambda _event: self.reset_memory())
        self.vision_backend = tk.StringVar(value="本地识图" if service is None else "云端识图")
        self.vision_backend_box = ttk.Combobox(top, textvariable=self.vision_backend, width=9,
                                               state="readonly", values=("本地识图", "本地精读", "云端识图"))
        self.vision_backend_box.pack(side="left", padx=(0, 8))
        self.auto_switch = ttk.Checkbutton(top, text="识图后自动建议", variable=self.auto_var,
                                           command=self._auto_changed)
        self.auto_switch.pack(side="left", padx=(0, 8))
        ttk.Label(top, textvariable=self.path_var, wraplength=650).pack(side="left", fill="x", expand=True)
        self.memory_enabled = tk.BooleanVar(value=self.memory.enabled)
        self.memory_switch = ttk.Checkbutton(actions, text="同场记忆（试用）", variable=self.memory_enabled,
                                             command=self.reset_memory)
        self.memory_switch.pack(side="left", padx=(12, 0))
        self.reset_button = ttk.Button(actions, text="新战斗 / 重置", command=self.new_battle)
        self.reset_button.pack(side="left", padx=(6, 0))
        self.memory_status = tk.StringVar(value="只采集所选窗口 · 预览免费 · 最小化会停止采集")
        self.status_label = ttk.Label(self, textvariable=self.status_var, style="Badge.TLabel", wraplength=1040)
        self.status_label.pack(anchor="w", fill="x", pady=(0, 8))
        body = ttk.Panedwindow(self, orient="horizontal")
        self.body = body
        body.pack(fill="both", expand=True, pady=6)
        preview = ttk.LabelFrame(body, text="02  当前画面", padding=12, width=350)
        preview.pack_propagate(False)
        self.preview_label = ttk.Label(preview, text="尚未获取画面\n\n连接游戏窗口并采集预览\n或导入一张测试图片", anchor="center", justify="center", style="Muted.TLabel")
        self.preview_label.pack(fill="both", expand=True)
        self._preview_image = None
        self._source_preview = None
        self.preview_label.bind("<Configure>", self._fit_preview)
        body.add(preview, weight=1)
        results = ttk.Frame(body, width=675)
        results.pack_propagate(False)
        body.add(results, weight=2)
        self.tabs = ttk.Notebook(results)
        self.tabs.pack(fill="both", expand=True)
        self.summary_text = self._text_tab("局面摘要")
        self.json_text = self._text_tab("完整结果")
        self.editor = ObservationEditor(self.tabs, self.observation_service, on_state=self._review_changed,
                                        can_open=lambda: not self.busy and not self.analysis_busy)
        self.tabs.add(self.editor, text="核对 / 编辑")
        self.analysis_panel=AnalysisPanel(self.tabs,self.analysis_service,on_busy=self._analysis_changed,
                                         can_start=lambda:not self.busy and not self.editor.editing)
        if analysis_service is None:
            self.analysis_panel.backend_var.set("本地")
        self.tabs.add(self.analysis_panel,text="操作分析")
        from ..app.service import SessionService
        self.record_panel=DecisionRecordPanel(self.tabs,self.observation_service,self.analysis_service,
            sessions if sessions is not None else SessionService(),on_record_saved,on_report,
            can_save=lambda:not self.busy and not self.analysis_busy and not self.editor.editing)
        self.tabs.add(self.record_panel,text="实际操作 / 保存")
        self.tabs.bind("<<NotebookTabChanged>>",lambda _event:self._tab_changed())
        review_bar = ttk.Frame(self)
        self.review_bar = review_bar
        review_bar.pack(fill="x", pady=(4, 8), before=body)
        self.review_button = ttk.Button(review_bar, text="核对当前结果", style="Primary.TButton", command=self.begin_review)
        self.review_button.pack(side="left")
        self.manual_button = ttk.Button(review_bar, text="转手工录入", command=self.begin_manual)
        self.manual_button.pack(side="left", padx=6)
        self.analysis_backend = self.analysis_panel.backend_selector(review_bar)
        self.analyze_button=ttk.Button(review_bar,text="分析已确认局面",command=self.open_analysis)
        self.analyze_button.pack(side="left",padx=(0,6))
        self.return_button = ttk.Button(review_bar, text="返回采集", command=lambda: self.tabs.select(0))
        ttk.Label(review_bar, textvariable=self.memory_status, style="Muted.TLabel").pack(side="left")
        self.saved_var = tk.StringVar(value="识别记录会保存在 data/vision 中")
        ttk.Label(self, textvariable=self.saved_var, wraplength=980,
                  foreground="#607D8B").pack(anchor="w")
        self.vision_backend.trace_add("write", self._backend_changed)
        self.game_var.trace_add("write", self._backend_changed)
        self.analysis_panel.backend_var.trace_add("write", self._backend_changed)
        self._controls()

    def show_overlay(self):
        if not self.selected_window:
            self.refresh_windows(True)
            if not self.selected_window:
                self.tip = Tip("等待连接游戏", self.status_var.get())
        if self.overlay is None:
            self.overlay = AdviceOverlay(self)
        else:
            self.overlay.deiconify()
            self.overlay.lift()

    def advise_once(self):
        if self.busy or self.analysis_busy or self.editor.editing:
            return
        if self.continuous:
            if not self._auto_loop:
                return
            if self._cycle_id is not None:
                self.after_cancel(self._cycle_id)
                self._cycle_id = None
            # Explicit refresh bypasses both pixel and semantic reuse once.
            self._reset_capture_hash()
            self.advice.reset()
        self.capture_window(True, automatic=True, refresh=True)

    def advise_continuously(self):
        self.start_continuous(automatic=True)

    def _set_tip(self, tip, basis="仅提示，不操作"):
        self.tip, self.tip_basis = tip, basis
        if self.overlay:
            self.overlay.refresh()

    def _auto_changed(self):
        result = self._review_result()
        self._reset_capture_hash()
        self.advice.reset()
        if result and result.get("observation") and self._auto_request:
            self._show_recognition(result)
        self._set_tip(Tip("等待新画面", "点“看本回合”或“连续建议”，无需人工确认。"))

    def _backend_changed(self, *_):
        if not self.busy and not self.analysis_busy:
            self._auto_changed()

    def _controls(self):
        reviewing = hasattr(self, "editor") and self.editor.editing
        idle = not self.busy and not self.continuous and not reviewing and not self.analysis_busy
        for button in (self.connect_button, self.refresh_button, self.choose_button):
            button.configure(state="normal" if idle else "disabled")
        self.window_box.configure(state="readonly" if idle else "disabled")
        self.game_box.configure(state="readonly" if idle else "disabled")
        self.vision_backend_box.configure(state="readonly" if idle else "disabled")
        self.interval_entry.configure(state="normal" if idle else "disabled")
        for button in (self.capture_button, self.capture_run_button, self.start_button):
            button.configure(state="normal" if idle and self.selected_window else "disabled")
        self.run_button.configure(state="normal" if idle and self.path else "disabled")
        self.stop_button.configure(state="normal" if self.continuous or self.busy or self.analysis_busy else "disabled")
        self.auto_switch.configure(state="normal" if idle else "disabled")
        self.memory_switch.configure(state="normal" if idle else "disabled")
        self.reset_button.configure(state="normal" if self.can_start_battle() else "disabled")
        if hasattr(self, "review_button"):
            result = self._review_result()
            self.review_button.configure(state="normal" if not self.busy and not self.analysis_busy and not reviewing and result and result.get("ok") and result.get("observation") else "disabled")
            self.manual_button.configure(state="normal" if not self.busy and not self.analysis_busy and not reviewing else "disabled")
            confirmed=bool(self.editor.task and self.editor.task["state"]=="confirmed")
            if confirmed and result and self.tabs.index("current") < 2:
                if result.get("battle_memory"):
                    confirmed = self.editor.task["task_id"] == self.memory.review_for(result)
                elif result.get("capture"):
                    confirmed = self.editor.task["source"].get("image_path") == result.get("capture_path")
            self.analyze_button.configure(state="normal" if confirmed and not self.busy and not self.analysis_busy else "disabled")
            for box in (self.analysis_backend, self.analysis_panel.backend_box):
                box.configure(state="disabled" if self.busy or self.analysis_busy or self.continuous else "readonly")
        if self.overlay:
            self.overlay.refresh()

    def _vision_options(self):
        # Read Tk once on the UI thread. Only an explicit cloud choice may upload a frame.
        mode = self.vision_backend.get()
        if mode == "本地精读":
            return {"backend": "local", "local_review": "anchored"}
        return {"backend": "cloud" if mode == "云端识图" else "local"}

    def _reset_capture_hash(self):
        self._between_battles = False
        self._last_hash = None
        self._last_auto_tip = None
        self._last_window_result = None
        self._last_window_preview = None

    def _review_result(self):
        if self.result and self.result.get("status") == "unchanged":
            return self._last_window_result
        return self.result

    def can_start_battle(self):
        return bool(self.selected_window and self.game_var.get() != "通用识别" and not self.editor.editing
                    and (not self.busy or self._auto_request)
                    and (not self.analysis_busy or self.analysis_panel.automatic))

    def new_battle(self):
        """Invalidate the previous encounter without changing the user's capture mode."""
        if not self.can_start_battle():
            return
        resume = self.continuous
        self.reset_memory()
        if self._auto_request:
            self.result = None
            self.editor.detach_automatic()
            self.analysis_panel.bind_observation(None)
            self._sync_record()
            self._set_text(self.summary_text, "上场建议已清空。")
            self._set_text(self.json_text, "")
        self.continuous = resume
        self._between_battles = True
        self.status_var.set("已重置战斗，连续采集保持开启。" if resume else "已重置战斗，等待下次采集。")
        if resume and not self._auto_loop:
            self._set_tip(Tip("等待新战斗", "继续采集识图，暂未开启自动建议。"))
        else:
            self._set_tip(between_battles(resume))
        self._controls()
        if resume:
            self._schedule_next(150)

    def reset_memory(self):
        if self.analysis_busy or self.continuous:
            self.stop_continuous()
        if self.busy and self.task_id and self.tasks.snapshot(self.task_id)["kind"] == "window_recognition":
            self.stop_continuous()
        self.memory.reset(enabled=self.memory_enabled.get())
        self.advice.reset()
        self._draft_id = None
        self._set_tip(Tip("等待新画面" if self.selected_window else "请先连接游戏窗口",
                          "出牌前点“看本回合”，或开启连续建议。"))
        self._reset_capture_hash()
        self.memory_status.set("等待 STS2 战斗画面 · 换场未识别时请手动重置" if self.memory.enabled
                               else "同场记忆已关闭 · 窗口最小化会停止采集")
        self.editor.refresh_memory()
        if self.result and self.result.get("status") == "unchanged":
            self._set_text(self.summary_text, "已重置，请重新采集并识别。")
            self._set_text(self.json_text, "")
        elif self.result and self.result.get("observation"):
            self._show_recognition(self.result)
        self._controls()

    def run_changed(self):
        run_id = self.context_provider()
        if run_id != self._current_run:
            self._current_run = run_id
            self.reset_memory()

    @property
    def analysis_busy(self):
        return hasattr(self,"analysis_panel") and self.analysis_panel.busy

    def _analysis_changed(self):
        panel = self.analysis_panel
        if panel.restoring:
            self._set_tip(Tip("查看历史分析", "点击“看本回合”重新采集，不沿用历史建议。"))
            self._sync_record()
            self._controls()
            return
        if panel.automatic:
            self._automatic_changed()
            self._sync_source_visibility()
            self._controls()
            self._sync_record()
            return
        if self.analysis_busy:
            self.continuous=False
            if self._cycle_id is not None:self.after_cancel(self._cycle_id);self._cycle_id=None
            self.source_card.pack_forget()
            self.status_var.set("正在分析已确认的局面，采集暂停；可在操作分析页取消。")
        elif panel.analysis_id:
            self.status_var.set("操作分析已结束：%s；采集不会自动恢复。" % self.analysis_panel.status_var.get())
            self._set_tip(job_tip(self.analysis_service.snapshot(panel.analysis_id)), "玩家已确认")
        else:
            self.continuous = False
            self._set_tip(Tip("局面已变化", "请重新采集或核对后分析。"))
        self._sync_source_visibility()
        self._controls()
        self._sync_record()

    def _sync_record(self):
        if hasattr(self,"record_panel"):
            self.record_panel.bind_task(self.editor.task,self.analysis_panel.analysis_id)

    def _present_auto(self, tip, *, reused=False):
        self._between_battles = tip.kind == "between"
        if tip.kind == "between":
            self._set_tip(tip)
            self._last_auto_tip = tip
            self.memory_status.set("等待新战斗 · 上场建议已清空")
            self.editor.detach_automatic()
            self._sync_record()
            return
        if not self.memory.enabled:
            self.memory_status.set("同场记忆已关闭 · 窗口最小化会停止采集")
        basis = "同局面沿用 · 未核对" if reused else "自动建议 · 未核对"
        self._set_tip(tip, "自动建议 · 未核对")
        self._last_auto_tip = tip
        result = self._review_result()
        if result and result.get("observation"):
            self._show_recognition(result)
            line = tip.title + ("\n" + tip.detail if tip.detail else "")
            text = self.summary_text.get("1.0", "end-1c")
            timing = self._advice_timing if self.advice.analysis_id else ""
            if timing:
                line += "\n" + ("上次用时  ·  " if reused else "") + timing
            self._set_text(self.summary_text, f"{basis}\n{line}\n\n本帧识别\n{text}")

    def _start_automatic(self, task_id):
        try:
            mode, value = self.advice.prepare(self.tasks.snapshot(task_id), self._decision_backend,
                                              continuous=self.continuous)
            if mode == "skip":
                self.tasks.note_advice(task_id, mode, reason=value.detail)
                self._present_auto(value)
                self.status_var.set(value.title + " · " + value.detail)
                return
            if mode == "reuse":
                self.analysis_panel.show_live(value)
                self.tasks.note_advice(task_id, mode, analysis_id=value["analysis_id"])
                self._present_auto(job_tip(value, continuous=self.continuous), reused=True)
                self.status_var.set("可见局面未变，沿用上次自动建议，未再次分析。")
                return
            self._draft_id = value["task_id"]
            self.editor.show_task(value)
            check = None
            if isinstance(self.window_service, WindowVisionService) and self.result.get("stability_checks"):
                check = partial(self.window_service.check_hand, self.selected_window, self.result["capture_hash"])
            if not self.analysis_panel.start(automatic=True, backend=self._decision_backend, current_check=check,
                                             pending_plan=self.advice.pending_plan):
                raise ValueError(self.analysis_panel.status_var.get())
        except (GuanyiError, ValueError) as exc:
            self.continuous = False
            self.tasks.note_advice(task_id, "failed", reason=str(exc))
            self._present_auto(Tip("无法自动分析", str(exc), kind="error"))
            self.status_var.set("自动分析已停止 · " + str(exc))

    def _automatic_changed(self):
        panel = self.analysis_panel
        if not panel.analysis_id:
            self.continuous = False
            self._set_tip(Tip("局面已变化", "已撤下旧建议，请重新采集。"))
            return
        job = self.analysis_service.snapshot(panel.analysis_id)
        self.advice.analysis_id = panel.analysis_id
        task_id = job["input"]["source"]["window_task_id"]
        self.tasks.note_advice(task_id, job["state"], analysis_id=panel.analysis_id)
        self.status_var.set(panel.status_var.get())
        if panel.busy:
            return
        if job.get("hand_changed"):
            checking_effect = (self.result or {}).get("after_effect")
            self._reset_capture_hash()
            self.advice.reset()
            title = "结算画面已变化" if checking_effect else "手牌已变化"
            self._set_tip(Tip(title, "已撤下旧牌位。" if self.continuous else "请再点“看本回合”。"))
            self.status_var.set(job["summary"])
            self._schedule_next(350)
            return
        result = self._review_result() or {}
        elapsed = result.get("capture_elapsed_ms")
        self._advice_timing = ""
        if elapsed is not None:
            vision = "云端" if result.get("backend") == "cloud" else "本地"
            analysis = "云端" if job["backend"] == "cloud" else "本地"
            stage = "核对剩余步骤" if job.get("continued_from") else analysis + "决策"
            self._advice_timing = (f"采集及{vision}识图 {elapsed / 1000:.2f} 秒  ·  "
                                   f"{stage} {job['elapsed_ms'] / 1000:.2f} 秒")
            self.status_var.set(self._advice_timing + "  ·  " + panel.outcome)
        self._present_auto(job_tip(job, continuous=self.continuous))
        if job["state"] in ("failed", "timeout", "interrupted", "cancelled", "stale"):
            self.continuous = False
            self._reset_capture_hash()
        self._schedule_next()

    def _tab_changed(self):
        if hasattr(self,"record_panel") and self.editor.task and self.tabs.select() in (
                str(self.record_panel),str(self.analysis_panel),str(self.editor)):
            self._review_changed()
        elif self.tabs.index("current") < 2:
            self._restore_source_preview()
            if not self.busy and not self.editor.editing and self.return_button.winfo_manager():
                self.status_var.set("已返回画面来源，点击采集并识别或开始连续识别。")
        self._sync_record()
        self._sync_source_visibility()
        self._controls()

    def _sync_source_visibility(self):
        if not hasattr(self,"analysis_panel"):return
        compact = self.editor.editing or (self.analysis_busy and not self.analysis_panel.automatic) or self.tabs.select() in (
            str(self.editor), str(self.analysis_panel), str(self.record_panel))
        if self.editor.editing:
            self.review_bar.pack_forget()
        elif not self.review_bar.winfo_manager():
            self.review_bar.pack(fill="x", pady=(4, 8), before=self.body)
        if compact:
            self.source_card.pack_forget()
            self.return_button.pack(side="left", before=self.review_button, padx=(0, 6))
        else:
            self.return_button.pack_forget()
            if not self.source_card.winfo_manager():
                self.source_card.pack(fill="x", pady=(0, 12), before=self.status_label)

    def open_analysis(self):
        if self.editor.task:
            self.analysis_panel.bind_observation(self.editor.task)
        self.tabs.select(self.analysis_panel)
        self.analysis_panel.start()

    def _review_changed(self):
        if hasattr(self,"analysis_panel"):
            self.analysis_panel.bind_observation(self.editor.task)
        self._sync_record()
        if self.editor.editing:
            self.source_card.pack_forget()
            self.advice.reset()
            self._last_auto_tip = None
            self._last_hash = None
            if self._auto_request and self._review_result() and self._review_result().get("observation"):
                self._show_recognition(self._review_result())
            self._set_tip(Tip("正在核对", "完成编辑后再采集，旧建议已隐藏。"))
            self.status_var.set("正在核对局面，采集已暂停；保存草稿、确认或放弃后可继续采集。")
            self.continuous = False
            if self._cycle_id is not None:
                self.after_cancel(self._cycle_id)
                self._cycle_id = None
        elif self.editor.task and self.tabs.select() == str(self.editor) and not self.analysis_busy:
            if self.tip.title == "正在核对":
                self._set_tip(Tip("已退出核对", "点“看本回合”获取新画面的建议。"))
            label = {"review": "草稿已保存", "confirmed": "局面已确认", "discarded": "局面已放弃"}
            self.status_var.set(label[self.editor.task["state"]] + " · 点“返回采集”继续观察，游戏操作由你决定。")
        if self.editor.task and (self.editor.editing or self.tabs.index("current") >= 2):
            source = self.editor.task["source"]
            image_path = source.get("image_path")
            if image_path and Path(image_path).is_file():
                try:
                    self._preview_path(image_path)
                    self.path_var.set("核对任务来源：" + image_path)
                except (OSError, ValueError):
                    self.preview_label.configure(image="", text="原始图片暂不可用，已保存的局面仍可核对")
            elif source["kind"] == "manual":
                self.preview_label.configure(image="", text="手工录入局面\n本任务没有来源图片")
            else:
                self.preview_label.configure(image="", text="原始图片暂不可用\n不会显示其他任务的图片")
        if hasattr(self, "stop_button"):
            result = self._review_result()
            if result and result.get("battle_memory") and not self._auto_request:
                self._show_recognition(result)
            self._sync_source_visibility()
            self._controls()

    def begin_review(self):
        result = self._review_result()
        if self.busy or self.analysis_busy or not result or not result.get("observation"):
            return
        self.stop_continuous()
        existing = self._draft_id or self.memory.review_for(result)
        if existing and self.observation_service.snapshot(existing)["state"] != "discarded":
            self.editor.saved_var.set(existing)
            self.editor.load()
            self.tabs.select(self.editor)
            return
        if self.editor.begin(result, run_id=result.get("review_run_id")):
            self.tabs.select(self.editor)
        self._controls()

    def begin_manual(self):
        if self.busy or self.analysis_busy: return
        self.stop_continuous()
        game = "sts2" if self.game_var.get() == "杀戮尖塔2" else "generic"
        if self.editor.begin(run_id=self.context_provider(), game=game):
            self.tabs.select(self.editor)
        self._controls()

    def refresh_windows(self, auto=False):
        if self.busy or self.analysis_busy or self.continuous or self.editor.editing:
            return
        previous = self.selected_window
        self.selected_window = None
        self._reset_capture_hash()
        try:
            self.windows = self.window_service.list_windows()
            self.window_box["values"] = [w.label for w in self.windows]
            supported = [w for w in self.windows if w.supported]
            self.window_var.set("")
            if auto and len(supported) == 1:
                self.window_var.set(supported[0].label)
                self.selected_window = supported[0]
                self.status_var.set("已连接：%s。可先采集预览，确认后识别。" % supported[0].title)
            elif auto:
                self.status_var.set("检测到多个游戏窗口，请手动选择" if supported else "未检测到已支持的游戏进程，请启动游戏或在列表中手动选择窗口")
            else:
                self.status_var.set("窗口列表已刷新，请选择游戏窗口")
        except Exception as exc:
            self.windows = []
            self.status_var.set("窗口检测失败：%s" % exc)
        if previous != self.selected_window:
            self.reset_memory()
        self._controls()

    def select_window(self, _event=None):
        if self.busy or self.analysis_busy or self.continuous or self.editor.editing:
            return
        self.selected_window = next((w for w in self.windows if w.label == self.window_var.get()), None)
        self.reset_memory()
        if self.selected_window:
            self.status_var.set("已选择：%s。只采集该窗口，不会读取游戏内存。" % self.selected_window.title)
        self._controls()

    def capture_window(self, recognize=True, *, automatic=None, refresh=False):
        if self.busy or self.analysis_busy or self.selected_window is None or self.editor.editing:
            return
        self._cancel = threading.Event()
        self._auto_request = recognize and (self.auto_var.get() if automatic is None else automatic)
        self._decision_backend = "cloud" if self.analysis_panel.backend_var.get() == "云端" else "local"
        if self.analysis_panel.automatic and not self._auto_request:
            self.analysis_panel.bind_observation(None)
        self.path = None
        if self.tabs.select() == str(self.editor) or (self._auto_request and not self.continuous):
            self.tabs.select(0)
        cancel = self._cancel
        window = self.selected_window
        game = {"杀戮尖塔2": "sts2", "通用识别": "generic"}.get(self.game_var.get(), "auto")
        previous = self._last_hash if self.continuous and recognize else None
        vision_options = self._vision_options()
        if self._auto_request:
            vision_options["stabilize"] = True
            vision_options["wait_for_turn"] = self.continuous and not refresh
            vision_options["wait_for_effect"] = bool(self.tip.wait_for)
            vision_options["waiting_for_battle"] = self.continuous and not refresh and self._between_battles
        if previous and self._auto_request and self._last_auto_tip and self.advice.analysis_id:
            vision_options["compare_combat"] = True
        run_id = self.context_provider()  # Snapshot context before async work.
        task_id=self.tasks.start("window_recognition" if recognize else "window_preview",
                                 {"run_id":run_id,"window":window.to_dict(),"game":game,
                                  "auto_backend":self._decision_backend if self._auto_request else None})["task_id"]
        self.task_id=task_id
        self.result=None
        self._set_text(self.summary_text,"");self._set_text(self.json_text,"")
        self.busy = True
        self._controls()
        self.status_var.set("正在采集%s……" % window.title)
        def worker():
            if not self.tasks.running(task_id):return
            try:
                options = vision_options if isinstance(self.window_service, WindowVisionService) else {}
                result = self.window_service.run_once(window, game=game, recognize=recognize,
                                                     previous_hash=previous, cancel=cancel, **options)
            except Exception:
                result = {"ok": False, "error": {"code": "capture_failed", "message": "采集未完成，请重新选择窗口"}}
            result["review_run_id"] = run_id
            self.tasks.finish(task_id,result)
            self._queue.put((task_id,result))
        threading.Thread(target=worker, daemon=True).start()
        self._poll_id = self.after(50, self._poll)

    def start_continuous(self, *, automatic=None):
        if self.busy or self.analysis_busy or self.continuous or not self.selected_window or self.editor.editing:
            return
        try:
            interval = float(self.interval_var.get())
            if not math.isfinite(interval) or not 1 <= interval <= 300:
                raise ValueError()
        except ValueError:
            self.status_var.set("连续采集间隔应为1到300秒")
            self._set_tip(Tip("请检查间隔", self.status_var.get(), kind="error"))
            return
        self._interval_ms = int(interval*1000)
        self._auto_loop = self.auto_var.get() if automatic is None else automatic
        if self._auto_loop and (not self._auto_request or not self._last_auto_tip):
            self._reset_capture_hash()
        self.continuous = True
        self.capture_window(True, automatic=self._auto_loop)

    def stop_continuous(self):
        self.continuous = False
        if self.analysis_busy:
            self.analysis_panel.cancel()
        self._cancel.set()
        self.memory.pause()
        was_busy=self.busy
        if was_busy and self.task_id:
            self.tasks.cancel(self.task_id)
            self.task_id=None;self.busy=False;self.result=None
            if self._poll_id is not None:self.after_cancel(self._poll_id);self._poll_id=None
            self._set_text(self.summary_text,"本次任务已取消，未采用结果。可重新识别或转手工录入；远端请求仍可能产生用量。")
            self._set_text(self.json_text,"")
        if self._cycle_id is not None:
            self.after_cancel(self._cycle_id)
            self._cycle_id = None
        if self._auto_request:
            self._last_auto_tip = None
            self.advice.reset()
            result = self._review_result()
            if result and result.get("observation"):
                self._show_recognition(result)
        self.status_var.set("已停止采用结果；已发出的模型请求无法保证取消" if was_busy else "连续采集已停止，可重新开始")
        self._set_tip(Tip("已停止", "点击“看本回合”重新采集。"))
        self._controls()

    def _schedule_next(self, delay=None):
        if self.continuous and not self.analysis_busy and self._cycle_id is None:
            self._cycle_id = self.after(self._interval_ms if delay is None else delay, self._next_cycle)

    def _next_cycle(self):
        self._cycle_id = None
        if self.continuous and not self.editor.editing and not self.analysis_busy:
            if isinstance(self.window_service, WindowVisionService) and self.window_service.busy:
                # A cancelled recognition may still be releasing the selected window.
                self._schedule_next(150)
                return
            self.capture_window(True, automatic=self._auto_loop)

    def _preview_path(self, path):
        with Image.open(path) as source:
            self._preview_image = source.convert("RGB")
            self._preview_image.thumbnail((1024, 768), Image.Resampling.LANCZOS)
        self._fit_preview()

    def _restore_source_preview(self):
        if self._source_preview:
            self._preview_image, label = self._source_preview
            self._fit_preview()
            self.path_var.set(label)

    def _fit_preview(self, event=None):
        if self._preview_image is None or (event and not self.preview_label.cget("image")):
            return
        picture = self._preview_image.copy()
        bounds = self.preview_label.winfo_width(), self.preview_label.winfo_height()
        picture.thumbnail(bounds if min(bounds) > 1 else (380, 400), Image.Resampling.LANCZOS)
        self._preview = ImageTk.PhotoImage(picture, master=self)
        self.preview_label.configure(image=self._preview, text="")

    def _text_tab(self, label):
        frame = ttk.Frame(self.tabs)
        self.tabs.add(frame, text=label)
        widget = tk.Text(frame, wrap="word", width=46, height=22, state="disabled")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=widget.yview)
        widget.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        widget.pack(fill="both", expand=True)
        return widget

    @staticmethod
    def _set_text(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def choose_image(self):
        path = filedialog.askopenfilename(parent=self, title="选择游戏截图",
                    filetypes=[("游戏截图", "*.png *.jpg *.jpeg *.webp *.bmp"), ("所有文件", "*.*")])
        if path:
            self.set_image(path)

    def set_image(self, path):
        """Load/preview locally; this operation does not call a model."""
        if self.busy or self.analysis_busy or self.editor.editing:
            return False
        self.stop_continuous()
        self.advice.reset()
        self._draft_id = None
        self._auto_request = False
        self.path = None
        self._source_preview = None
        self.result = None
        self.run_button.configure(state="disabled")
        self._set_text(self.summary_text, "")
        self._set_text(self.json_text, "")
        self.saved_var.set("识别记录会保存在 data/vision 中")
        try:
            frame = self.service.prepare_image(path)
            with Image.open(io.BytesIO(frame.png)) as picture:
                self._preview_image = picture.convert("RGB")
                self._preview_image.thumbnail((1024, 768), Image.Resampling.LANCZOS)
            self._fit_preview()
            self.path = str(path)
            self.path_var.set(str(path))
            self._source_preview = self._preview_image, self.path_var.get()
            self.status_var.set("图片已就绪（%d×%d），点击“识别导入图片”会请求模型" % frame.size)
            self.run_button.configure(state="normal")
            return True
        except (ImageInputError, OSError, ValueError) as exc:
            self._preview = None
            self.preview_label.configure(image="", text="无法读取图片")
            self.path_var.set("尚未选择有效截图")
            self.status_var.set(str(exc))
            return False

    def recognize(self):
        if self.busy or self.analysis_busy or self.path is None or self.editor.editing:
            return
        self.busy = True
        self._draft_id = None
        self._auto_request = False
        self.advice.reset()
        self._cancel = threading.Event()
        cancel=self._cancel
        self.result = None
        self.game_box.configure(state="disabled")
        self.choose_button.configure(state="disabled")
        self.run_button.configure(state="disabled")
        self._controls()
        self.status_var.set("正在识别……请稍候，界面可以正常切换")
        self._set_text(self.summary_text, "")
        self._set_text(self.json_text, "")
        path = self.path
        vision_options = self._vision_options()
        run_id = self.context_provider()
        game = {"杀戮尖塔2": "sts2", "通用识别": "generic"}.get(self.game_var.get(), "auto")
        task_id=self.tasks.start("image_recognition",{"run_id":run_id,"image_path":path,"game":game})["task_id"]
        self.task_id=task_id

        def worker():
            if not self.tasks.running(task_id):return
            try:
                options={"game":game}
                if isinstance(self.service,VisionService):options.update(cancel=cancel, **vision_options)
                result = self.service.recognize(path, **options)
            except Exception:
                result = {"ok": False, "error": {"code": "internal_error", "message": "识别未能完成，请检查图片或服务配置"}}
            result["review_run_id"] = run_id
            self.tasks.finish(task_id,result)
            self._queue.put((task_id,result))

        threading.Thread(target=worker, daemon=True).start()
        self._poll_id = self.after(50, self._poll)

    def _poll(self):
        self._poll_id = None
        try:
            task_id,result = self._queue.get_nowait()
        except queue.Empty:
            self._poll_id = self.after(50, self._poll)
            return
        if task_id!=self.task_id:
            if self.busy:self._poll_id=self.after(50,self._poll)
            return
        if self.tasks.snapshot(task_id)["state"]=="cancelled":
            self.result=None;self.busy=False;self.continuous=False
            self._controls()
            return
        self.result = result
        self.busy = False
        if self._cancel.is_set() or result.get("status") == "stopped":
            self.result=None
            self.continuous = False
            self.status_var.set("已停止，未采用停止后返回的结果；可重新开始")
            self._controls()
            return
        memory = self.tasks.adopted(task_id)
        if memory:
            result["battle_memory"] = memory
        elif self.memory.enabled and not self.memory.battle_id:
            self.memory_status.set("等待 STS2 战斗画面 · 单图和历史任务不参与追踪")
        if result.get("capture_path"):
            self._preview_path(result["capture_path"])
            self.path_var.set("窗口客户区：" + result.get("capture", {}).get("title", ""))
            self._source_preview = self._preview_image, self.path_var.get()
        if result.get("status") in ("settling", "between"):
            waiting = result["status"] == "between"
            reason = ("等待下一场战斗" if waiting else
                      "等待选牌完成" if result.get("choosing_card") else
                      "等待手牌和血条稳定" if result.get("after_effect") else "手牌或回合尚未就绪")
            self.tasks.note_advice(task_id, "skip", reason=reason)
            self.status_var.set(reason + "，本次未请求模型。")
            self._set_text(self.summary_text, self.status_var.get())
            if not self.continuous:
                self._set_tip(Tip(reason, "请等手牌就位后再点“看本回合”。"))
            self._controls()
            self._schedule_next(None if waiting else 350)
            return
        if result.get("status") == "occluded":
            self.tasks.note_advice(task_id, "skip", reason="悬停卡牌或提示遮挡战斗画面")
            self.status_var.set("悬停遮挡战斗画面，本次未请求模型。请移开鼠标。")
            self._set_text(self.summary_text, self.status_var.get())
            if not self.continuous or not self._last_auto_tip:
                self._set_tip(Tip("请移开鼠标", "悬停的手牌或提示挡住了局面。"))
            self._controls()
            self._schedule_next()
            return
        if result.get("status") in ("captured", "unchanged"):
            self.status_var.set("采集预览完成，尚未请求模型" if result["status"] == "captured" else
                                "战斗读数区域无明显变化，沿用上次建议，未请求模型" if result.get("comparison")
                                else "窗口画面未变，已跳过本次模型调用")
            if result["status"] == "captured":
                self._draft_id = None
                self._set_tip(Tip("采集预览完成", "点击“看本回合”获取建议。"))
                self._set_text(self.summary_text, "这是当前窗口画面的本地预览，点击“采集并识别”读取局面。")
                self._set_text(self.json_text, "")
                self.saved_var.set("采集文件：" + result["capture_path"])
            elif self._last_window_result:
                self._source_preview = self._last_window_preview
                self._restore_source_preview()
                if self._auto_request and self._last_auto_tip:
                    if self.advice.analysis_id:
                        job = self.analysis_service.snapshot(self.advice.analysis_id)
                        self.tasks.note_advice(task_id, "reuse", analysis_id=job["analysis_id"])
                        self.analysis_panel.show_live(job)
                        self._present_auto(job_tip(job, continuous=self.continuous), reused=True)
                    else:
                        self._present_auto(self._last_auto_tip)
                else:
                    self._show_recognition(self._last_window_result)
                    self._set_tip(Tip("画面未变化", "已跳过重复识别。"))
            self._controls()
            self._schedule_next()
            return
        self._draft_id = None
        self._last_auto_tip = None
        if self.analysis_panel.automatic:
            self.analysis_panel.bind_observation(None)
        if (result.get("capture_hash") and result.get("ok")
                and result.get("review_run_id") == self.context_provider()):
            self._last_hash = result["capture_hash"]
            self._last_window_result = result
            self._last_window_preview = self._source_preview
        if not result.get("ok"):
            self.continuous = False  # Do not repeatedly upload a failing frame.
            self._reset_capture_hash()
            self.advice.reset()
        if result.get("ok"):
            self._show_recognition(result)
            label = {"recognized": "识别完成", "partial": "已提取部分内容，仍有信息待核对", "unrecognized": "未确认画面类型，请检查截图"}
            cost = (result.get("cost") or {}).get("cost_total_yuan", 0)
            profile = "杀戮尖塔2" if result.get("game_profile") == "sts2" else "通用识别"
            local_label = "本地精读 " if result.get("request_settings", {}).get("local_review") == "anchored" else "本地 "
            provider = local_label + result.get("model", "") if result.get("backend") == "local" else "云端 · 估算费用 %.4f 元" % cost
            self.status_var.set("%s　%s　适配：%s　耗时 %.0f ms；请对照图片核对" % (
                label.get(result.get("status"), "识别完成"), provider, profile,
                result.get("capture_elapsed_ms", result.get("elapsed_ms", 0))))
            if result.get("requested_profile") == "auto" and result.get("game_profile") == "generic":
                self.status_var.set(self.status_var.get() + "；标题未确认，可手动选择游戏")
        else:
            error = result.get("error") or {}
            text = error.get("message", "未能识别，请稍后重试")
            info = text + ("\n\n建议：" + error["action"] if error.get("action") else "")
            code = error.get("code", "unknown")
            info += f"\n\n错误类型：{code}"
            capture_failed = "capture_elapsed_ms" in result and not result.get("capture_path")
            if capture_failed:
                info += "\n采集耗时：%.1f ms；未请求模型" % result["capture_elapsed_ms"]
            else:
                info += "\n耗时：%.0f ms；尝试：%s；结束原因：%s" % (
                    result.get("elapsed_ms", 0), result.get("attempts", "未知"), result.get("finish_reason", "未知"))
            self._set_text(self.summary_text, info)
            self._set_text(self.json_text, json.dumps({"error": error, "usage": result.get("usage"),
                "raw_response": result.get("raw_response"), "request_settings": result.get("request_settings")}, ensure_ascii=False, indent=2))
            stage = "采集" if capture_failed else "识别"
            self.status_var.set(f"{stage}未完成：{text}（{code}）")
            self._set_tip(Tip(stage + "未完成", text, kind="error"))
        self.saved_var.set("运行记录：%s" % result["saved_path"] if result.get("saved_path")
                           else "本次结果未保存到文件")
        if result.get("ok"):
            if self._auto_request and result.get("review_run_id") == self.context_provider():
                self._start_automatic(task_id)
            else:
                self._set_tip(Tip("识别完成", "请手动核对，或点“看本回合”直接获取建议。",
                                  position_label(result["observation"])))
        self._controls()
        self._schedule_next()

    def _show_recognition(self, result):
        summary = result.get("summary") or "本次识别没有摘要，可在完整结果中查看局面。"
        memory = result.get("battle_memory")
        if memory and memory["battle_id"] == self.memory.battle_id:
            lines = []
            count = 0
            for row in memory["rows"]:
                name = row["candidate"]
                if self.memory.current_source(memory, row):
                    text = f'{name}（第 {row["source_turn"]} 回合确认，待核对）'
                    count += 1
                else:
                    text = "来源已失效" if name else row["reason"]
                lines.append(f'敌人 {row["enemy_index"]+1} · {text}')
            self.memory_status.set("本场第 %d 帧 · %d 个同场候选 · 换场未识别时请重置" %
                                   (memory["frame_seq"], count))
            summary += "\n\n同场记忆 · 未写入本帧识别结果\n" + "\n".join(lines)
        self._set_text(self.summary_text, summary)
        self._set_text(self.json_text, json.dumps(result["observation"], ensure_ascii=False, indent=2))

    def destroy(self):
        if self.busy and self.task_id:self.tasks.cancel(self.task_id)
        self.continuous = False
        if self.overlay:
            self.overlay.destroy()
            self.overlay = None
        self.memory.reset()
        self.analysis_panel.cancel()
        self.continuous = False
        self._cancel.set()
        if self._cycle_id is not None:
            self.after_cancel(self._cycle_id)
            self._cycle_id = None
        if self._poll_id is not None:
            self.after_cancel(self._poll_id)
            self._poll_id = None
        super().destroy()
