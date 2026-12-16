"""Screenshot review page; network/model work never touches Tk widgets."""

import io
import json
import queue
import math
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageTk

from ..app.vision_service import VisionService
from ..vision.images import ImageInputError
from ..app.window_vision_service import WindowVisionService
from .theme import page_heading
from .observation_editor import ObservationEditor
from ..app.observation_service import ObservationService
from ..app.analysis_service import AnalysisService
from .analysis_panel import AnalysisPanel
from .decision_record_panel import DecisionRecordPanel
from ..app.task_service import TaskService


class VisionPanel(ttk.Frame):
    def __init__(self, parent, service=None, window_service=None, observation_service=None, context_provider=None, analysis_service=None,
                 sessions=None,on_record_saved=None,on_report=None):
        super().__init__(parent, padding=10)
        self.service = service if service is not None else VisionService()
        self.window_service = window_service if window_service is not None else WindowVisionService(vision=self.service)
        self.observation_service = observation_service if observation_service is not None else ObservationService()
        self.tasks=TaskService(self.observation_service.out_dir.parent/"tasks")
        self.task_id=None
        self.analysis_service = analysis_service if analysis_service is not None else AnalysisService(self.observation_service)
        self.context_provider = context_provider or (lambda: None)
        self.windows = []
        self.selected_window = None
        self.continuous = False
        self._cycle_id = None
        self._cancel = threading.Event()
        self._last_hash = None
        self.path = None
        self.result = None
        self._preview = None
        self._queue = queue.Queue()
        self._poll_id = None
        self.busy = False
        self.path_var = tk.StringVar(value="尚未选择截图")
        self.status_var = tk.StringVar(value="先自动连接游戏或手动选择窗口；导入图片用于复测固定局面")
        self.game_var = tk.StringVar(value="自动（按标题）")
        page_heading(self, "观察当前游戏", "连接窗口后先预览画面，再识别局面。你的游戏操作始终由你决定。")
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
        self.game_box.bind("<<ComboboxSelected>>", lambda _event: self._reset_capture_hash())
        self.vision_backend = tk.StringVar(value="本地识图" if service is None else "云端识图")
        self.vision_backend_box = ttk.Combobox(top, textvariable=self.vision_backend, width=9,
                                               state="readonly", values=("本地识图", "本地精读", "云端识图"))
        self.vision_backend_box.pack(side="left", padx=(0, 8))
        self.vision_backend_box.bind("<<ComboboxSelected>>", lambda _event: self._reset_capture_hash())
        ttk.Label(top, textvariable=self.path_var, wraplength=650).pack(side="left", fill="x", expand=True)
        ttk.Label(source_card, text="只采集所选窗口 · 预览免费 · 连续识别跳过未变化的画面",
                  style="Muted.TLabel").pack(anchor="w", pady=(10, 0))
        self.status_label = ttk.Label(self, textvariable=self.status_var, style="Badge.TLabel", wraplength=1040)
        self.status_label.pack(anchor="w", fill="x", pady=(0, 8))
        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, pady=6)
        preview = ttk.LabelFrame(body, text="02  当前画面", padding=12)
        self.preview_label = ttk.Label(preview, text="尚未获取画面\n\n连接游戏窗口并采集预览\n或导入一张测试图片", anchor="center", justify="center", style="Muted.TLabel")
        self.preview_label.pack(fill="both", expand=True)
        body.add(preview, weight=1)
        results = ttk.Frame(body)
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
        review_bar.pack(fill="x", pady=(4, 8), before=body)
        self.review_button = ttk.Button(review_bar, text="核对当前结果", style="Primary.TButton", command=self.begin_review)
        self.review_button.pack(side="left")
        self.manual_button = ttk.Button(review_bar, text="转手工录入", command=self.begin_manual)
        self.manual_button.pack(side="left", padx=6)
        self.analysis_backend = self.analysis_panel.backend_selector(review_bar)
        self.analyze_button=ttk.Button(review_bar,text="分析已确认局面",command=self.open_analysis)
        self.analyze_button.pack(side="left",padx=(0,6))
        ttk.Label(review_bar, text="核对时暂停连续识别；草稿保留原始值和修改记录。", style="Muted.TLabel").pack(side="left")
        self.saved_var = tk.StringVar(value="识别记录会保存在 data/vision 中")
        ttk.Label(self, textvariable=self.saved_var, wraplength=980,
                  foreground="#607D8B").pack(anchor="w")
        self._controls()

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
        self.stop_button.configure(state="normal" if self.continuous or self.busy else "disabled")
        if hasattr(self, "review_button"):
            self.review_button.configure(state="normal" if not self.busy and not self.analysis_busy and not reviewing and self.result and self.result.get("ok") and self.result.get("observation") else "disabled")
            self.manual_button.configure(state="normal" if not self.busy and not self.analysis_busy and not reviewing else "disabled")
            confirmed=bool(self.editor.task and self.editor.task["state"]=="confirmed")
            self.analyze_button.configure(state="normal" if confirmed and not self.busy and not self.analysis_busy else "disabled")
            self.analysis_backend.configure(state="disabled" if self.analysis_busy else "readonly")

    def _vision_options(self):
        # Read Tk once on the UI thread. Only an explicit cloud choice may upload a frame.
        mode = self.vision_backend.get()
        if mode == "本地精读":
            return {"backend": "local", "local_review": "anchored"}
        return {"backend": "cloud" if mode == "云端识图" else "local"}

    def _reset_capture_hash(self):
        self._last_hash = None

    @property
    def analysis_busy(self):
        return hasattr(self,"analysis_panel") and self.analysis_panel.busy

    def _analysis_changed(self):
        if self.analysis_busy:
            self.continuous=False
            if self._cycle_id is not None:self.after_cancel(self._cycle_id);self._cycle_id=None
            self.source_card.pack_forget()
            self.status_var.set("正在分析已确认的局面，采集暂停；可在操作分析页取消。")
        elif hasattr(self,"analysis_panel") and self.analysis_panel.analysis_id:
            self.status_var.set("操作分析已结束：%s；采集不会自动恢复。" % self.analysis_panel.status_var.get())
        self._sync_source_visibility()
        self._controls()
        self._sync_record()

    def _sync_record(self):
        if hasattr(self,"record_panel"):
            self.record_panel.bind_task(self.editor.task,self.analysis_panel.analysis_id)

    def _tab_changed(self):
        if hasattr(self,"record_panel") and self.editor.task and self.tabs.select() in (
                str(self.record_panel),str(self.analysis_panel),str(self.editor)):
            self._review_changed()
        self._sync_record()
        self._sync_source_visibility()

    def _sync_source_visibility(self):
        if not hasattr(self,"analysis_panel"):return
        compact=self.editor.editing or self.analysis_busy or self.tabs.select() in (str(self.analysis_panel),str(self.record_panel))
        if compact:self.source_card.pack_forget()
        elif not self.source_card.winfo_manager():self.source_card.pack(fill="x",pady=(0,12),before=self.status_label)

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
            self.status_var.set("正在核对局面，采集已暂停；保存草稿、确认或放弃后可继续采集。")
            self.continuous = False
            if self._cycle_id is not None:
                self.after_cancel(self._cycle_id)
                self._cycle_id = None
        elif not self.source_card.winfo_manager():
            self.source_card.pack(fill="x", pady=(0, 12), before=self.status_label)
        if self.editor.task:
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
            self._sync_source_visibility()
            self._controls()

    def begin_review(self):
        if self.busy or self.analysis_busy or not self.result or not self.result.get("observation"):
            return
        self.stop_continuous()
        if self.editor.begin(self.result, run_id=self.result.get("review_run_id")):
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
        self.selected_window = None
        self._last_hash = None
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
        self._controls()

    def select_window(self, _event=None):
        if self.busy or self.analysis_busy or self.continuous or self.editor.editing:
            return
        self.selected_window = next((w for w in self.windows if w.label == self.window_var.get()), None)
        self._last_hash = None
        if self.selected_window:
            self.status_var.set("已选择：%s。只采集该窗口，不会读取游戏内存。" % self.selected_window.title)
        self._controls()

    def capture_window(self, recognize=True):
        if self.busy or self.analysis_busy or self.selected_window is None or self.editor.editing:
            return
        self._cancel = threading.Event()
        cancel = self._cancel
        window = self.selected_window
        game = {"杀戮尖塔2": "sts2", "通用识别": "generic"}.get(self.game_var.get(), "auto")
        previous = self._last_hash if self.continuous and recognize else None
        vision_options = self._vision_options()
        run_id = self.context_provider()  # Snapshot context before async work.
        task_id=self.tasks.start("window_recognition" if recognize else "window_preview",{"run_id":run_id,"window":window.to_dict()})["task_id"]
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

    def start_continuous(self):
        if self.busy or self.analysis_busy or self.continuous or not self.selected_window or self.editor.editing:
            return
        try:
            interval = float(self.interval_var.get())
            if not math.isfinite(interval) or not 1 <= interval <= 300:
                raise ValueError()
        except ValueError:
            self.status_var.set("连续采集间隔应为1到300秒")
            return
        self._interval_ms = int(interval*1000)
        self.continuous = True
        self.capture_window(True)

    def stop_continuous(self):
        self.continuous = False
        self._cancel.set()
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
        self.status_var.set("已停止采用结果；已发出的模型请求无法保证取消" if was_busy else "连续采集已停止，可重新开始")
        self._controls()

    def _schedule_next(self):
        if self.continuous:
            self._cycle_id = self.after(self._interval_ms, self._next_cycle)

    def _next_cycle(self):
        self._cycle_id = None
        if self.continuous and not self.editor.editing and not self.analysis_busy:
            self.capture_window(True)

    def _preview_path(self, path):
        with Image.open(path) as source:
            picture = source.convert("RGB")
            picture.thumbnail((380, 400), Image.Resampling.LANCZOS)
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
        self.path = None
        self.result = None
        self.run_button.configure(state="disabled")
        self._set_text(self.summary_text, "")
        self._set_text(self.json_text, "")
        self.saved_var.set("识别记录会保存在 data/vision 中")
        try:
            frame = self.service.prepare_image(path)
            with Image.open(io.BytesIO(frame.png)) as picture:
                picture.thumbnail((380, 460), Image.Resampling.LANCZOS)
                self._preview = ImageTk.PhotoImage(picture, master=self)
            self.preview_label.configure(image=self._preview, text="")
            self.path = str(path)
            self.path_var.set(str(path))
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
        self.tasks.adopted(task_id)
        if result.get("capture_path"):
            self._preview_path(result["capture_path"])
            self.path_var.set("窗口客户区：" + result.get("capture", {}).get("title", ""))
        if result.get("status") in ("captured", "unchanged"):
            self.status_var.set("采集预览完成，尚未请求模型" if result["status"] == "captured" else "窗口画面未变，已跳过本次模型调用")
            if result["status"] == "captured":
                self._set_text(self.summary_text, "这是当前窗口画面的本地预览，点击“采集并识别”读取局面。")
                self._set_text(self.json_text, "")
                self.saved_var.set("采集文件：" + result["capture_path"])
            self._controls()
            self._schedule_next()
            return
        if result.get("capture_hash") and result.get("ok"):
            self._last_hash = result["capture_hash"]
        if not result.get("ok"):
            self.continuous = False  # Do not repeatedly upload a failing frame.
        if result.get("ok"):
            self._set_text(self.summary_text, result["summary"])
            self._set_text(self.json_text, json.dumps(result["observation"], ensure_ascii=False, indent=2))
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
        self.saved_var.set("运行记录：%s" % result["saved_path"] if result.get("saved_path")
                           else "本次结果未保存到文件")
        self._controls()
        self._schedule_next()

    def destroy(self):
        if self.busy and self.task_id:self.tasks.cancel(self.task_id)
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
