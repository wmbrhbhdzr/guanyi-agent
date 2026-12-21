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

from PIL import Image, ImageOps, ImageTk

from .theme import COLORS, artwork, icon_button, picture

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
from .play_controls import PlayControls
from ..core.errors import GuanyiError


class VisionPanel(ttk.Frame):
    def __init__(self, parent, service=None, window_service=None, observation_service=None, context_provider=None, analysis_service=None,
                 sessions=None,on_record_saved=None,on_report=None, settings_store=None):
        super().__init__(parent)
        self.service = service if service is not None else VisionService()
        self.window_service = window_service if window_service is not None else WindowVisionService(vision=self.service)
        self.observation_service = observation_service if observation_service is not None else ObservationService()
        self.memory = self.observation_service.memory
        self.tasks = TaskService(self.observation_service.out_dir.parent/"tasks", memory=self.memory)
        self.task_id=None
        self.analysis_service = analysis_service if analysis_service is not None else AnalysisService(self.observation_service)
        self.advice = WindowAdvice(self.observation_service, self.analysis_service)
        self.overlay = None
        self.settings_store = settings_store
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
        self._last_window_task_id = None
        self._last_window_preview = None
        self.path = None
        self.result = None
        self._preview = None
        self._queue = queue.Queue()
        self._poll_id = None
        self.busy = False
        self.path_var = tk.StringVar()
        self.status_var = tk.StringVar(value="游戏窗口最小化会停止采集。")
        self.game_var = tk.StringVar(value="自动（按标题）")
        self.memory_enabled = tk.BooleanVar(value=self.memory.enabled)
        self.memory_status = tk.StringVar()
        self.saved_var = tk.StringVar()
        self.window_var = tk.StringVar(value="选择游戏窗口")
        self.interval_var = tk.StringVar(value="5")
        self.vision_backend = tk.StringVar(value="本地识图" if service is None else "云端识图")
        self._preview_image = self._source_preview = None
        self._compact = False
        self._capture_width = None
        self._build_source()
        self.status_label = ttk.Label(self, textvariable=self.status_var, style="Muted.TLabel", wraplength=970)
        self.status_label.pack(side="bottom", fill="x", pady=(10, 0))
        self.body = ttk.Panedwindow(self, orient="horizontal")
        self.body.pack(fill="both", expand=True)
        left = ttk.Frame(self.body, width=540, padding=(0, 0, 9, 0))
        results = ttk.Frame(self.body, width=462, padding=(9, 0, 0, 0))
        for pane, weight in ((left, 3), (results, 2)):
            pane.pack_propagate(False)
            self.body.add(pane, weight=weight)
        self.body.bind("<Configure>", self._fit_panes)
        self.body.bind("<ButtonRelease-1>", self._fit_panes)
        self.tab_bar = tk.Frame(results, height=50, bg=COLORS["surface"])
        self.tab_bar.pack(fill="x")
        self.tab_bar.pack_propagate(False)
        self.tabs = ttk.Notebook(results, style="Shell.TNotebook")
        self.tabs.pack(fill="both", expand=True)
        self.summary_text = self._text_tab("局面概览")
        self.play = PlayControls(self)
        self.editor = ObservationEditor(self.tabs, self.observation_service, on_state=self._review_changed,
                                        can_open=lambda: not (self.busy or self.analysis_busy or self.play.running))
        self.tabs.add(self.editor, text="核对编辑")
        self.analysis_panel = AnalysisPanel(self.tabs, self.analysis_service, on_busy=self._analysis_changed,
                                            can_start=lambda: not self.busy and not self.editor.editing)
        if analysis_service is None:
            self.analysis_panel.backend_var.set("本地")
        self.tabs.add(self.analysis_panel, text="操作分析")
        from ..app.service import SessionService
        self.record_panel = DecisionRecordPanel(
            self.tabs, self.observation_service, self.analysis_service, sessions or SessionService(),
            on_record_saved, on_report, can_save=lambda: not self.busy and not self.analysis_busy and not self.editor.editing)
        self.tabs.add(self.record_panel, text="记录操作")
        self.json_text = self._text_tab("完整结果")
        self.json_text.configure(font=("Consolas", -13))
        ttk.Label(self.json_text.master, textvariable=self.saved_var, wraplength=410,
                  style="Hint.TLabel").pack(side="bottom", fill="x", before=self.json_text, pady=6)
        self._build_preview(left)
        self._build_overview()
        self.tab_buttons = {}
        for page in self.tabs.tabs():
            slot = tk.Frame(self.tab_bar, bg=COLORS["surface"])
            slot.pack(side="left", fill="both", expand=True)
            line = tk.Frame(slot, height=3)
            line.pack(side="bottom", fill="x")
            button = tk.Button(slot, text=self.tabs.tab(page, "text"), font=("Microsoft YaHei UI", -14, "bold"),
                               bd=0, relief="flat", highlightthickness=0, cursor="hand2",
                               bg=COLORS["surface"], activebackground=COLORS["soft"],
                               command=lambda target=page: self._select_result(target))
            button.pack(fill="both", expand=True)
            self.tab_buttons[page] = button, line
        self.tabs.bind("<<NotebookTabChanged>>", lambda _: self._tab_changed())
        self.vision_backend.trace_add("write", self._backend_changed)
        self.game_var.trace_add("write", self._backend_changed)
        self.analysis_panel.backend_var.trace_add("write", self._backend_changed)
        self._controls()

    def _select_result(self, target):
        # 从概览直接进入本帧核对，避免把上一帧的编辑表当作这次识别。
        if target == str(self.editor) and self._in_capture() and self.review_button.instate(["!disabled"]):
            result = self._review_result()
            task = self.editor.task
            if (not task or not result.get("request_id") or task["state"] == "discarded"
                    or task["source"]["request_id"] != result["request_id"]):
                self.begin_review()
                return
        self.tabs.select(target)

    def _build_source(self):
        bar = self.source_card = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 16))
        self.connect_button = ttk.Button(bar, text="自动连接游戏", command=lambda: self.refresh_windows(True),
                                         style="Primary.TButton")
        self.connect_button.pack(side="left")
        self.window_box = ttk.Combobox(bar, textvariable=self.window_var, state="readonly", width=25)
        self.window_box.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self.window_box.configure(postcommand=lambda: self.refresh_windows() if not self.windows else None)
        self.window_box.bind("<<ComboboxSelected>>", self.select_window)
        self.refresh_button = icon_button(bar, "refresh", "刷新窗口", self.refresh_windows)
        self.refresh_button.pack(side="left", padx=(6, 16))
        self.game_box = ttk.Combobox(bar, textvariable=self.game_var, state="readonly", width=14,
                                     values=["自动（按标题）", "通用识别", "杀戮尖塔2"])
        self.game_box.pack(side="left")
        self.game_box.bind("<<ComboboxSelected>>", lambda _: self.reset_memory())
        self.choose_button = icon_button(bar, "image", "导入图片", self.choose_image)
        self.choose_button.pack(side="left", padx=(16, 8))
        self.overlay_button = icon_button(bar, "overlay", "悬浮窗", self.show_overlay, "Pine.TButton", "#FFFFFF")
        self.overlay_button.pack(side="right")

    def _build_preview(self, left):
        self.controls_bar = ttk.Frame(left, padding=14, style="Surface.TFrame")
        self.controls_bar.pack(side="bottom", fill="x")
        actions = self.window_actions = ttk.Frame(self.controls_bar, style="Surface.TFrame")
        actions.pack(fill="x")
        self.capture_run_button = ttk.Button(actions, text="采集并识别", command=self.capture_window,
                                              style="Primary.TButton")
        self.capture_run_button.pack(side="left")
        self.capture_button = ttk.Button(actions, text="采集预览", command=lambda: self.capture_window(False))
        self.capture_button.pack(side="left", padx=6)
        self.start_button = ttk.Button(actions, text="连续识别", command=self.start_continuous)
        self.start_button.pack(side="left")
        ttk.Label(actions, text="间隔", style="Hint.TLabel").pack(side="left", padx=(10, 5))
        self.interval_entry = ttk.Entry(actions, textvariable=self.interval_var, width=4, justify="center")
        self.interval_entry.pack(side="left")
        ttk.Label(actions, text="秒", style="Hint.TLabel").pack(side="left", padx=4)
        self.stop_button = ttk.Button(actions, text="停止", command=self.stop_continuous, style="Stop.TButton")
        self.stop_button.pack(side="right")
        self.action_divider = ttk.Separator(self.controls_bar)
        self.action_divider.pack(fill="x", pady=12)
        modes = self.model_bar = ttk.Frame(self.controls_bar, style="Surface.TFrame")
        modes.pack(fill="x")
        ttk.Label(modes, text="识图", style="Surface.TLabel").pack(side="left", padx=(0, 8))
        self.vision_backend_box = ttk.Combobox(modes, textvariable=self.vision_backend, width=9,
                                               state="readonly", values=("本地识图", "本地精读", "云端识图"))
        self.vision_backend_box.pack(side="left", padx=(0, 16))
        ttk.Label(modes, text="分析", style="Surface.TLabel").pack(side="left", padx=(0, 8))
        self.analysis_backend = self.analysis_panel.backend_selector(modes)
        self.auto_switch = ttk.Checkbutton(modes, text="识图后自动建议", variable=self.auto_var,
                                           style="Surface.TCheckbutton", command=self._auto_changed)
        self.auto_switch.pack(side="right")
        self.cloud_notice = ttk.Label(self.controls_bar, style="Hint.TLabel", foreground=COLORS["clay"],
                                      wraplength=450)
        self.battle_bar = ttk.Frame(left, padding=(12, 6), style="Surface.TFrame")
        self.battle_bar.pack(fill="x")
        self.source_title = tk.StringVar(value="游戏画面")
        ttk.Label(self.battle_bar, textvariable=self.source_title, style="Section.TLabel").pack(side="left")
        self.reset_button = ttk.Button(self.battle_bar, text="新战斗", command=self.new_battle, style="Link.TButton")
        self.reset_button.pack(side="right")
        self.memory_switch = ttk.Checkbutton(self.battle_bar, text="同场记忆", variable=self.memory_enabled,
                                             command=self.reset_memory, style="Surface.TCheckbutton")
        self.memory_switch.pack(side="right", padx=8)
        self.memory_note = ttk.Label(left, textvariable=self.memory_status, style="Badge.TLabel", wraplength=400)
        self.run_button = ttk.Button(self.battle_bar, text="识别导入图片", command=self.recognize,
                                     style="Primary.TButton", state="disabled")
        self.leave_image_button = ttk.Button(self.battle_bar, text="返回窗口", command=self._leave_image)
        self.image_stop = ttk.Button(self.battle_bar, text="停止", command=self.stop_continuous,
                                     style="Stop.TButton")
        self.review_bar = ttk.Frame(left, padding=12, style="Surface.TFrame")
        self.return_button = ttk.Button(self.review_bar, text="返回采集", command=lambda: self.tabs.select(0))
        self.return_button.pack(side="left")
        self.analyze_button = ttk.Button(self.review_bar, text="分析已确认局面", command=self.open_analysis,
                                         style="Primary.TButton")
        self.analyze_button.pack(side="right")
        self.review_stop = ttk.Button(self.review_bar, text="停止", command=self.stop_continuous,
                                      style="Stop.TButton")
        self.analysis_notice = ttk.Label(left, text="云端分析会发送局面，可能附图并产生费用。",
                                         style="Hint.TLabel", foreground=COLORS["clay"], padding=8)
        self.stage = tk.Frame(left, bg=COLORS["nav"])
        self.stage.pack(fill="both", expand=True)
        self.preview_label = tk.Label(self.stage, bd=0, bg=COLORS["nav"], fg="#FFEDD1",
                                      anchor="center", justify="center")
        self.preview_label.place(relwidth=1, relheight=1)
        self.preview_label.bind("<Configure>", self._fit_preview)

    def _build_overview(self):
        page = self.summary_text.master
        self.overview_actions = ttk.Frame(page, style="Surface.TFrame", padding=12)
        self.overview_actions.pack(side="bottom", fill="x", before=self.summary_text)
        self.review_button = ttk.Button(self.overview_actions, text="核对当前结果", style="Primary.TButton",
                                        command=self.begin_review)
        self.review_button.pack(side="left")
        self.manual_button = ttk.Button(self.overview_actions, text="手工录入", command=self.begin_manual)
        self.manual_button.pack(side="right")
        for tag, size, color in (("title", 18, "ink"), ("player", 16, "pine"), ("warning", 15, "accent")):
            self.summary_text.tag_configure(tag, font=("Microsoft YaHei UI", -size, "bold"),
                                            foreground=COLORS[color], spacing1=9, spacing3=8)
        self.summary_text.tag_configure("sub", foreground=COLORS["muted"])
        self.summary_text.tag_configure("label", foreground=COLORS["accent"],
                                       font=("Microsoft YaHei UI", -14, "bold"))
        self.empty = ttk.Frame(page, style="Surface.TFrame")
        self.empty.place(relwidth=1, relheight=1)
        inner = ttk.Frame(self.empty, style="Surface.TFrame")
        inner.place(relx=.5, rely=.48, anchor="center")
        self.cards = picture(self, "cards.png", (165, 110))
        ttk.Label(inner, image=self.cards, style="Surface.TLabel").pack(pady=(0, 16))
        self.empty_heading = tk.StringVar(value="等待识别局面")
        self.empty_detail = tk.StringVar(value="连接游戏后点「采集并识别」，或导入一张截图。")
        ttk.Label(inner, textvariable=self.empty_heading, style="Section.TLabel").pack()
        ttk.Label(inner, textvariable=self.empty_detail, style="Hint.TLabel", justify="center",
                  wraplength=330).pack(pady=(8, 18))
        self.empty_manual = ttk.Button(inner, text="手工录入", style="Pine.TButton", command=self.begin_manual)
        self.empty_manual.pack()

    def models_changed(self):
        self._auto_changed()
        self.analysis_panel.analysis_id = None
        self.analysis_panel.automatic = False
        self.analysis_panel.set_text("")
        self.analysis_panel.status_var.set("模型设置已更新，请重新分析。")
        self._sync_record()
        self._controls()

    def _in_capture(self):
        return self.tabs.select() in (str(self.summary_text.master), str(self.json_text.master))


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
        self.play.stop()
        result = self._review_result()
        self._reset_capture_hash()
        self.advice.reset()
        if result and result.get("observation") and self._auto_request:
            self._show_recognition(result)
        self._set_tip(Tip("等待新画面", "点“看本回合”或“连续建议”，无需人工确认。"))
        self.play.refresh()

    def _backend_changed(self, *_):
        self._cloud_warning()
        if self.play.running:
            self.stop_continuous()
        if not self.busy and not self.analysis_busy:
            self._auto_changed()

    def _cloud_warning(self):
        use_image = self.vision_backend.get() == "云端识图"
        use_text = self.analysis_panel.backend_var.get() == "云端"
        analysis_data = "局面文字及可用截图" if self.analysis_service.attach_image else "局面文字"
        if self._compact and use_text and not self.editor.editing:
            self.analysis_notice.configure(text=f"云端分析将发送{analysis_data}，可能产生费用。")
            self.analysis_notice.pack(side="bottom", fill="x", before=self.stage)
        else:
            self.analysis_notice.pack_forget()
        if not (use_image or use_text):
            self.cloud_notice.pack_forget()
            return
        sent = []
        if use_image:
            sent.append("识图发送游戏画面")
        if use_text:
            sent.append("分析发送局面文字" + ("，确认后可附图" if self.analysis_service.attach_image else ""))
        self.cloud_notice.configure(text="，".join(sent) + "。云端调用可能产生费用。")
        self.cloud_notice.pack(anchor="w", pady=(8, 0))

    def _source_controls(self):
        if self.path:
            self.source_title.set("导入图片")
            for control in (self.window_actions, self.action_divider, self.auto_switch,
                            self.memory_switch, self.reset_button):
                control.pack_forget()
            self.leave_image_button.pack(side="right")
            self.leave_image_button.configure(state="disabled" if self.busy or self.analysis_busy else "normal")
            if self.busy:
                self.run_button.pack_forget()
                self.image_stop.pack(side="right", padx=6)
            else:
                self.image_stop.pack_forget()
                self.run_button.pack(side="right", padx=6)
        else:
            self.source_title.set("游戏画面")
            if not self.window_actions.winfo_manager():
                for control in (self.leave_image_button, self.image_stop, self.run_button):
                    control.pack_forget()
                self.window_actions.pack(fill="x", before=self.model_bar)
                self.action_divider.pack(fill="x", before=self.model_bar, pady=12)
                self.auto_switch.pack(side="right")
                self.reset_button.pack(side="right")
                self.memory_switch.pack(side="right", padx=8)

    def _leave_image(self):
        if self.busy or self.analysis_busy or self.editor.editing or not self.path:
            return
        self.path = self.result = self._draft_id = None
        self._source_preview = self._preview_image = self._preview = None
        self._reset_capture_hash()
        self._set_text(self.summary_text, "")
        self._set_text(self.json_text, "")
        self.saved_var.set("")
        self.path_var.set("")
        self._restore_source_preview()
        self.status_var.set("游戏窗口最小化会停止采集。")
        self._controls()

    def _controls(self):
        reviewing = self.editor.editing
        self._cloud_warning()
        if self._compact and (self.continuous or self.busy or self.play.active):
            self.review_stop.pack(side="left", padx=6)
        else:
            self.review_stop.pack_forget()
        if self.memory_enabled.get() and self.memory_status.get() and not self._compact and not self.path:
            self.memory_note.pack(fill="x", before=self.stage)
        else:
            self.memory_note.pack_forget()
        self._source_controls()
        if self.busy or self.analysis_busy:
            self.empty_heading.set("正在分析" if self.analysis_busy else "正在读取画面")
            self.empty_detail.set("可以随时停止本次任务。")
        else:
            self.empty_heading.set("等待识别局面")
            self.empty_detail.set("点「识别导入图片」读取这张截图。" if self.path else
                                  "点「采集并识别」读取手牌、能量和敌人意图。" if self.selected_window else
                                  "连接游戏后点「采集并识别」，或导入一张截图。")
        idle = not (self.busy or self.continuous or reviewing or self.analysis_busy or self.play.running)
        for button in (self.connect_button, self.refresh_button, self.choose_button):
            button.configure(state="normal" if idle else "disabled")
        self.empty_manual.configure(state="normal" if idle else "disabled")
        self.window_box.configure(state="readonly" if idle else "disabled")
        self.game_box.configure(state="readonly" if idle else "disabled")
        self.vision_backend_box.configure(state="readonly" if idle else "disabled")
        self.interval_entry.configure(state="normal" if idle else "disabled")
        for button in (self.capture_button, self.capture_run_button, self.start_button):
            button.configure(state="normal" if idle and self.selected_window else "disabled")
        self.run_button.configure(state="normal" if idle and self.path else "disabled")
        active = self.continuous or self.busy or self.analysis_busy or self.play.running
        self.stop_button.configure(state="normal" if active or self.play.waiting else "disabled")
        self.auto_switch.configure(state="normal" if idle and not self.path else "disabled")
        self.memory_switch.configure(state="normal" if idle else "disabled")
        self.reset_button.configure(state="normal" if self.can_start_battle() else "disabled")
        if hasattr(self, "review_button"):
            result = self._review_result()
            can_edit = not (self.busy or self.analysis_busy or reviewing or self.play.running)
            self.review_button.configure(state="normal" if can_edit and result and result.get("ok") and result.get("observation") else "disabled")
            self.manual_button.configure(state="normal" if can_edit else "disabled")
            confirmed=bool(self.editor.task and self.editor.task["state"]=="confirmed")
            if confirmed and result and self._in_capture():
                if result.get("battle_memory"):
                    confirmed = self.editor.task["task_id"] == self.memory.review_for(result)
                elif result.get("capture"):
                    confirmed = self.editor.task["source"].get("image_path") == result.get("capture_path")
            self.analyze_button.configure(state="normal" if confirmed and can_edit else "disabled")
            for box in (self.analysis_backend, self.analysis_panel.backend_box):
                box.configure(state="disabled" if active else "readonly")
        self.play.refresh()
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
        self._last_window_task_id = None
        self._last_window_preview = None

    def _review_result(self):
        if self.result and self.result.get("status") == "unchanged":
            return self._last_window_result
        return self.result

    def can_start_battle(self):
        return bool(not self.play.running and self.selected_window and self.game_var.get() != "通用识别" and not self.editor.editing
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
        self.play.stop()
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
        self.memory_status.set("等待战斗画面，换场未识别时请点「新战斗」。" if self.memory.enabled else "")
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
        self.play.offer = None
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
            self.status_var.set("正在分析已确认的局面，采集暂停；可在操作分析页取消。")
        elif panel.analysis_id:
            self.status_var.set("操作分析已结束：%s；采集不会自动恢复。" % self.analysis_panel.status_var.get())
            job = self.analysis_service.snapshot(panel.analysis_id)
            self._set_tip(job_tip(job), "玩家已确认")
            self.play.present(job)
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
            self.memory_status.set("")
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
                                              continuous=self.continuous,
                                              allow_empty=self.play.connected and not self.continuous)
            if mode == "skip":
                self.tasks.note_advice(task_id, mode, reason=value.detail)
                self._present_auto(value)
                self.status_var.set(value.title + " · " + value.detail)
                return
            if mode == "reuse":
                self.analysis_panel.show_live(value)
                self.tasks.note_advice(task_id, mode, analysis_id=value["analysis_id"])
                self._present_auto(job_tip(value, continuous=self.continuous), reused=True)
                self.play.present(value, reused=True)
                self.status_var.set("可见局面未变，沿用上次自动建议，未再次分析。")
                return
            self._draft_id = value["task_id"]
            self.editor.show_task(value)
            check = None
            reading = self._review_result()
            if isinstance(self.window_service, WindowVisionService) and reading.get("stability_checks"):
                check = partial(self.window_service.check_hand, self.selected_window, reading["capture_hash"])
            pending = self.advice.pending_plan
            if self.play.turn and self.play.turn.pending_upgrade:
                pending, self.play.turn.pending_upgrade = self.play.turn.pending_upgrade, None
            if not self.analysis_panel.start(automatic=True, backend=self._decision_backend, current_check=check,
                                             pending_plan=pending):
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
            self._set_tip(Tip(title, "已撤下旧牌位。" if self.continuous or self.play.running else "请再点“看本回合”。",
                              retry_vision=bool(self.play.turn and self.play.turn.full and self.play.turn.scope)))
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
            if (job.get("check") or {}).get("scope") in ("empty_hand", "no_payable_cards"):
                stage = "本机核对手牌"
            self._advice_timing = (f"采集及{vision}识图 {elapsed / 1000:.2f} 秒  ·  "
                                   f"{stage} {job['elapsed_ms'] / 1000:.2f} 秒")
            self.status_var.set(self._advice_timing + "  ·  " + panel.outcome)
        self._present_auto(job_tip(job, continuous=self.continuous))
        self.play.present(job)
        if job["state"] in ("failed", "timeout", "interrupted", "cancelled", "stale"):
            self.continuous = False
            self._reset_capture_hash()
        self._schedule_next()

    def _fit_panes(self, event):
        width = self.body.winfo_width()
        if width >= 1000:
            lower, upper = (340, width - 588) if self._compact else (500, width - 410)
            split = self.body.sashpos(0)
            if not lower <= split <= upper:
                self.body.sashpos(0, max(lower, min(split, upper)))

    def _tab_changed(self):
        for page, (button, line) in self.tab_buttons.items():
            selected = self.tabs.select() == page
            button.configure(fg=COLORS["accent" if selected else "muted"])
            line.configure(bg=COLORS["accent" if selected else "border"])
        if hasattr(self,"record_panel") and self.editor.task and self.tabs.select() in (
                str(self.record_panel),str(self.analysis_panel),str(self.editor)):
            self._review_changed()
        elif self._in_capture():
            self._restore_source_preview()
            if not self.busy and not self.editor.editing and self._compact:
                self.status_var.set("游戏窗口最小化会停止采集。")
        self._sync_record()
        self._sync_source_visibility()
        self._controls()

    def _sync_source_visibility(self):
        compact = not self._in_capture() or self.editor.editing
        if compact != self._compact:
            self._compact = compact
            width = self.body.winfo_width()
            if width > 1:
                if compact:
                    self._capture_width = self.body.sashpos(0)
                    self.body.sashpos(0, min(width - 588, int(width * .44)))
                else:
                    self.body.sashpos(0, max(500, min(width - 445, self._capture_width or int(width * .54))))
        if compact:
            self.source_card.pack_forget()
            self.controls_bar.pack_forget()
            self.battle_bar.pack_forget()
            self.review_bar.pack(side="bottom", fill="x", before=self.stage)
            self.return_button.configure(text="继续核对" if self.editor.editing else "返回采集",
                                         command=lambda: self.tabs.select(self.editor if self.editor.editing else 0))
            if self.editor.editing and self.tabs.select() == str(self.editor):
                self.review_bar.pack_forget()
        else:
            self.review_bar.pack_forget()
            self.battle_bar.pack(fill="x", before=self.stage)
            self.controls_bar.pack(side="bottom", fill="x", before=self.stage)
            self.source_card.pack(fill="x", pady=(0, 16), before=self.status_label)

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
            self.advice.reset()
            self._last_auto_tip = None
            self._last_hash = None
            if self._auto_request and self._review_result() and self._review_result().get("observation"):
                self._show_recognition(self._review_result())
            self._set_tip(Tip("正在核对", "完成编辑后再采集，旧建议已隐藏。"))
            self.status_var.set("正在核对，采集已暂停。保存草稿、确认或放弃后可继续。")
            self.continuous = False
            if self._cycle_id is not None:
                self.after_cancel(self._cycle_id)
                self._cycle_id = None
        elif self.editor.task and self.tabs.select() == str(self.editor) and not self.analysis_busy:
            if self.tip.title == "正在核对":
                self._set_tip(Tip("已退出核对", "点“看本回合”获取新画面的建议。"))
            label = {"review": "草稿已保存", "confirmed": "局面已确认", "discarded": "局面已放弃"}
            self.status_var.set(label[self.editor.task["state"]] + "  ·  保存记录不会操作游戏。")
        if self.editor.task and (self.editor.editing or not self._in_capture()):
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
        game = "generic" if self.game_var.get() == "通用识别" else "sts2"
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
            self.window_var.set("选择游戏窗口")
            if auto and len(supported) == 1:
                self.window_var.set(supported[0].label)
                self.selected_window = supported[0]
                self._leave_image()
                self.status_var.set("已连接 %s  ·  窗口最小化会停止采集。" % supported[0].title)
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
            self._leave_image()
            self.status_var.set("已选择 %s  ·  窗口最小化会停止采集。" % self.selected_window.title)
        self._controls()

    def capture_window(self, recognize=True, *, automatic=None, refresh=False, play_cancel=None):
        if self.busy or self.analysis_busy or self.selected_window is None or self.editor.editing:
            return
        if self.play.running and play_cancel is not self.play.cancel:
            return
        if recognize and self.play.waiting:
            self.play.begin_full()
            return
        self.play.offer = None
        self._cancel = play_cancel if play_cancel is not None else threading.Event()
        self._auto_request = recognize and (self.auto_var.get() if automatic is None else automatic)
        self._decision_backend = "cloud" if self.analysis_panel.backend_var.get() == "云端" else "local"
        if self.analysis_panel.automatic and not self._auto_request:
            self.analysis_panel.bind_observation(None)
        self.path = None
        if not self._in_capture() or (self._auto_request and not self.continuous):
            self.tabs.select(0)
        cancel = self._cancel
        window = self.selected_window
        game = {"杀戮尖塔2": "sts2", "通用识别": "generic"}.get(self.game_var.get(), "auto")
        previous = self._last_hash if self.continuous and recognize else None
        if previous and self._auto_request and not self.advice.version_matches(self._decision_backend):
            previous = None  # Neither an unchanged frame nor a matching hand may reuse old guidance.
        vision_options = self._vision_options()
        if self._auto_request:
            vision_options["stabilize"] = True
            vision_options["wait_for_turn"] = self.continuous and not refresh
            vision_options["wait_for_effect"] = bool(self.tip.wait_for)
            vision_options["waiting_for_battle"] = self.continuous and not refresh and self._between_battles
        if previous and self._auto_request and self._last_auto_tip and self.advice.analysis_id:
            vision_options["compare_combat"] = True
        run_id = self.context_provider()  # Snapshot context before async work.
        context = {"run_id": run_id, "window": window.to_dict(), "game": game,
                   "auto_backend": self._decision_backend if self._auto_request else None}
        if self.play.turn and self.play.turn.vision_retries:
            context["vision_retry"] = self.play.turn.vision_retries
        task_id = self.tasks.start("window_recognition" if recognize else "window_preview", context)["task_id"]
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
        if self.play.waiting:
            self.play.begin_full()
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

    def detach_continuous(self):
        """Stop timer-driven captures, preserving the latest frame and current analysis."""
        # A manual new-battle reset can resume the same kind of loop afterwards.
        self.continuous = False
        if self._cycle_id is not None:
            self.after_cancel(self._cycle_id)
            self._cycle_id = None

    def stop_continuous(self):
        was_playing = self.play.active
        self.play.stop()
        if self.play.running:
            self.status_var.set("正在停止出牌，请核对已发出的操作。")
            self._controls()
            return
        self.detach_continuous()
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
        if self._auto_request:
            self._last_auto_tip = None
            self.advice.reset()
            result = self._review_result()
            if result and result.get("observation"):
                self._show_recognition(result)
        self.status_var.set("已停止采用结果；已发出的模型请求无法保证取消" if was_busy else "连续采集已停止，可重新开始")
        if was_playing:
            self.status_var.set("已停止自动出牌。已发出的操作无法撤回，模型请求可能仍在处理。")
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
        if not self._source_preview and self._in_capture() and not self.editor.editing:
            self._preview_image = None
            self.preview_label.configure(image="", text="")
            self._fit_preview()
        elif self._source_preview:
            self._preview_image, label = self._source_preview
            self._fit_preview()
            self.path_var.set(label)

    def _fit_preview(self, event=None):
        if self._preview_image is None and not self.preview_label.cget("text"):
            w, h = self.preview_label.winfo_width(), self.preview_label.winfo_height()
            if min(w, h) > 1:
                placeholder = ImageOps.fit(artwork("dusk.jpg"), (w, h), method=Image.Resampling.BILINEAR)
                self._landscape = ImageTk.PhotoImage(placeholder, master=self)
                self.preview_label.configure(image=self._landscape)
            return
        if self._preview_image is None or (event and not self.preview_label.cget("image")):
            return
        picture = self._preview_image.copy()
        bounds = self.preview_label.winfo_width(), self.preview_label.winfo_height()
        picture.thumbnail(bounds if min(bounds) > 1 else (380, 400), Image.Resampling.LANCZOS)
        self._preview = ImageTk.PhotoImage(picture, master=self)
        self.preview_label.configure(image=self._preview, text="")

    def _text_tab(self, label):
        frame = ttk.Frame(self.tabs, style="Surface.TFrame")
        self.tabs.add(frame, text=label)
        widget = tk.Text(frame, wrap="word", width=46, height=22, state="disabled")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=widget.yview)
        widget.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        widget.pack(fill="both", expand=True)
        return widget

    def _set_text(self, widget, text):
        if widget is self.summary_text:
            if text:
                self.empty.place_forget()
            else:
                self.empty.place(relwidth=1, relheight=1)
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        if widget is self.summary_text:
            for index, line in enumerate(text.splitlines(), 1):
                if line.startswith(("画面：", "自动建议", "同局面沿用", "本帧识别")):
                    tag = "title"
                elif line.startswith("玩家血量"):
                    tag = "player"
                elif line.startswith(("待核对", "同场记忆", "敌人")):
                    tag = "warning"
                elif line.startswith(("上次用时", "玩家增减益", "    增减益", "消耗牌堆")):
                    tag = "sub"
                else:
                    if line.startswith("手牌："):
                        widget.tag_add("label", f"{index}.0", f"{index}.3")
                    continue
                widget.tag_add(tag, f"{index}.0", f"{index}.end")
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
        self._preview_image = None
        self._reset_capture_hash()
        self.result = None
        self.run_button.configure(state="disabled")
        self._set_text(self.summary_text, "")
        self._set_text(self.json_text, "")
        self.saved_var.set("")
        try:
            frame = self.service.prepare_image(path)
            with Image.open(io.BytesIO(frame.png)) as picture:
                self._preview_image = picture.convert("RGB")
                self._preview_image.thumbnail((1024, 768), Image.Resampling.LANCZOS)
            self._fit_preview()
            self.path = str(path)
            self.path_var.set(str(path))
            self._source_preview = self._preview_image, self.path_var.get()
            self.status_var.set(f"{Path(path).name}   {frame.size[0]} × {frame.size[1]}   本地预览，尚未发送图片。")
            self.tabs.select(0)
            self._controls()
            return True
        except (ImageInputError, OSError, ValueError) as exc:
            self._preview = None
            self.preview_label.configure(image="", text="无法读取图片")
            self.path_var.set("尚未选择有效截图")
            self.status_var.set(str(exc))
            self._controls()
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
        self.status_var.set("正在识别图片…")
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
        # A partial retry must not replace the last reliable turn in battle memory.
        obs = result.get("observation")
        if (self.play.turn and self.play.turn.full and self.memory.enabled and result.get("ok")
                and result.get("game_profile") == "sts2" and obs and obs.get("scene") in ("unknown", "combat")
                and self.advice.reading_hold(result, obs, allow_empty=True)):
            self.memory.skip(task_id)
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
            signal = next((item for item in reversed(result.get("stability_signals", []))
                           if item != "quiet"), None)
            reason = ("等待下一场战斗" if waiting else
                      "等待选牌完成" if result.get("choosing_card") else
                      "手牌或能量区仍在变化" if signal == "hand" else
                      "等待玩家回合按钮出现" if signal == "dealing" else
                      "等待血条稳定" if signal == "bars" else
                      "等待手牌和血条稳定" if result.get("after_effect") else "手牌或回合尚未就绪")
            self.tasks.note_advice(task_id, "skip", reason=reason)
            self.status_var.set(reason + "，本次未请求模型。")
            self._set_text(self.summary_text, self.status_var.get())
            if not self.continuous:
                self._set_tip(Tip(reason, "请等画面稳定后再点“看本回合”。",
                                  retry_vision=not waiting and not result.get("choosing_card")))
            self._controls()
            self._schedule_next(None if waiting else 350)
            return
        if result.get("status") == "occluded":
            self.tasks.note_advice(task_id, "skip", reason="悬停卡牌或提示遮挡战斗画面")
            self.status_var.set("悬停遮挡战斗画面，本次未请求模型。请移开鼠标。")
            self._set_text(self.summary_text, self.status_var.get())
            if not self.continuous or not self._last_auto_tip:
                self._set_tip(Tip("请移开鼠标", "悬停的手牌或提示挡住了局面。", retry_vision=True))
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
                        self.play.present(job, reused=True)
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
            self._last_window_task_id = task_id
            self._last_window_preview = self._source_preview
        if not result.get("ok"):
            self.continuous = False  # Do not repeatedly upload a failing frame.
            self._reset_capture_hash()
            self.advice.reset()
        if result.get("ok"):
            self._show_recognition(result)
            label = {"recognized": "识别完成", "partial": "已提取部分内容，仍有信息待核对", "unrecognized": "未确认画面类型，请检查截图"}
            cost = (result.get("cost") or {}).get("cost_total_yuan")
            profile = "杀戮尖塔2" if result.get("game_profile") == "sts2" else "通用识别"
            local_label = "本地精读 " if result.get("request_settings", {}).get("local_review") == "anchored" else "本地 "
            provider = local_label + result.get("model", "") if result.get("backend") == "local" else "云端 " + result.get("model", "")
            if result.get("backend") == "cloud" and cost is not None:
                provider += " · 估算费用 %.4f 元" % cost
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
            self._set_tip(Tip(stage + "未完成", text, kind="error",
                              retry_vision=not capture_failed and code == "invalid_observation"))
        self.saved_var.set("运行记录：%s" % result["saved_path"] if result.get("saved_path")
                           else "本次结果未保存到文件")
        if result.get("ok"):
            if self._auto_request and not self._cancel.is_set() and result.get("review_run_id") == self.context_provider():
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
        self.play.stop()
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
