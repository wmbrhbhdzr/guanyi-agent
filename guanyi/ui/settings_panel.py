"""桌面模型配置。只有保存后才切换服务，编辑和保存均不调用模型。"""
import tkinter as tk
from tkinter import ttk

from ..ai.llm_client import DEFAULT_BASE_URL
from ..app.model_settings import CloudSettings, ModelSettings, base_address, installed_models
from ..vision import config as vision
from ..analysis import config as analysis
from .theme import COLORS, icon


def _column(parent, index, name, label, color):
    col = ttk.Frame(parent, style="Surface.TFrame", padding=(18, 18))
    col.grid(row=0, column=index, sticky="nsew", padx=(0 if index == 0 else 7, 0 if index == 2 else 7))
    img = icon(col, name, color, 24)
    heading = ttk.Label(col, text="  " + label, image=img, compound="left", foreground=color,
                        style="Section.TLabel")
    heading.icon = img
    heading.pack(anchor="w")
    return col


def _label(parent, text):
    ttk.Label(parent, text=text, style="Surface.TLabel").pack(anchor="w", pady=(16, 5))


def _hint(parent, text):
    label = ttk.Label(parent, text=text, style="Hint.TLabel", wraplength=282)
    label.pack(anchor="w", pady=(7, 0))
    return label


class CloudForm:
    def __init__(self, parent, store, title, description):
        self.store, self.title = store, title
        self.base_url = tk.StringVar()
        self.model = tk.StringVar()
        self.key = tk.StringVar()
        self.clear = tk.BooleanVar()
        _hint(parent, description)
        _label(parent, "服务地址")
        self.url_entry = ttk.Entry(parent, textvariable=self.base_url)
        self.url_entry.pack(fill="x")
        _label(parent, "模型名称")
        self.model_entry = ttk.Entry(parent, textvariable=self.model)
        self.model_entry.pack(fill="x")
        row = ttk.Frame(parent, style="Surface.TFrame")
        row.pack(fill="x", pady=(14, 4))
        ttk.Label(row, text="API 密钥", style="Surface.TLabel").pack(side="left")
        ttk.Checkbutton(row, text="清除密钥", variable=self.clear,
                        style="Surface.TCheckbutton").pack(side="right")
        self.key_entry = ttk.Entry(parent, textvariable=self.key, show="●", exportselection=False)
        self.key_entry.pack(fill="x")
        self.key_state = _hint(parent, "")
        self.base_url.trace_add("write", self._key_state)
        self.clear.trace_add("write", self._key_state)

    def _key_state(self, *_):
        changed = self.base_url.get().strip().rstrip("/") != self.saved.base_url
        key = self.store.key_for(self.saved)
        if self.clear.get():
            self.key.set("")
            label = "保存后仅清除此项密钥。"
        elif changed:
            label = "服务地址已变更，请填写对应的密钥。"
        elif key and not key.startswith("your_"):
            label = "沿用环境密钥，留空保留。" if self.saved.api_key is None else "已配置，留空保留。"
        else:
            label = "尚未配置密钥。"
        self.key_entry.configure(state="disabled" if self.clear.get() else "normal")
        self.key_state.configure(text=label)

    def revert(self, saved):
        self.saved = saved
        self.base_url.set(saved.base_url)
        self.model.set(saved.model)
        self.clear.set(False)
        self.key.set("")

    def read(self):
        try:
            address = base_address(self.base_url.get())
            key = self.key.get().strip()
            if self.clear.get():
                key = ""
            elif not key:
                if address != self.saved.base_url:
                    raise ValueError("服务地址已改变，请填写新密钥或勾选清除密钥。")
                key = self.saved.api_key
            return CloudSettings(address, self.model.get(), key).validated()
        except ValueError as exc:
            raise ValueError(f"{self.title} · {exc}") from exc


class SettingsPanel(ttk.Frame):
    def __init__(self, parent, store, panel):
        super().__init__(parent)
        self.store, self.panel = store, panel
        self.status = tk.StringVar()
        self.local_model = tk.StringVar()
        self.analysis_image = tk.BooleanVar()
        self.models = installed_models()
        title = ttk.Frame(self)
        title.pack(fill="x", pady=(0, 16))
        ttk.Label(title, text="模型设置", style="PageTitle.TLabel").pack(side="left")
        self.save_button = ttk.Button(title, text="保存设置", style="Primary.TButton", command=self.save)
        self.save_button.pack(side="right")
        ttk.Button(title, text="撤销更改", command=self.revert).pack(side="right", padx=10)
        self.message = ttk.Label(title, textvariable=self.status, wraplength=530)
        self.message.pack(side="left", padx=18)
        columns = ttk.Frame(self)
        columns.pack(fill="both", expand=True)
        columns.columnconfigure((0, 1, 2), weight=1, uniform="model")
        columns.rowconfigure(0, weight=1)
        local = _column(columns, 0, "local", "本地模型", COLORS["pine"])
        reader = _column(columns, 1, "image", "云端识图", COLORS["accent"])
        analyst = _column(columns, 2, "cloud", "云端分析", "#75405D")
        _hint(local, "识图与分析共用本机的 llama.cpp 服务。")
        _label(local, "模型别名")
        row = ttk.Frame(local, style="Surface.TFrame")
        row.pack(fill="x")
        self.local_box = ttk.Combobox(row, width=12, textvariable=self.local_model, values=list(self.models))
        self.local_box.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="重新扫描", command=self.scan).pack(side="right", padx=(8, 0))
        self.description = _hint(local, "")
        self.local_model.trace_add("write", self._describe)
        _label(local, "切换模型")
        _hint(local, "保存后手动停止原服务，再双击「启动本地模型.bat」。如自行启动服务，可直接输入模型别名。")
        _label(local, "本机地址")
        _hint(local, "127.0.0.1:18080")
        self.vision = CloudForm(reader, store, "云端识图", "接收游戏画面和裁图，需支持多图输入。")
        self.analysis = CloudForm(analyst, store, "云端分析", "根据局面给出建议，需支持 JSON 输出。")
        self.attach_box = ttk.Checkbutton(analyst, text="确认局面后附上当前截图", variable=self.analysis_image,
                                         style="Surface.TCheckbutton")
        self.attach_box.pack(anchor="w", pady=(14, 0))
        _hint(analyst, "纯文字模型请取消勾选。自动建议只发文字。")
        ttk.Label(self, text="云端服务需兼容 Chat Completions。填写 HTTPS 地址，省略末尾的 /chat/completions。"
                  "新密钥明文保存在本机 secrets/desktop.json，请勿分享。", style="Muted.TLabel",
                  wraplength=990).pack(anchor="w", pady=(12, 0))
        try:
            self.saved = self.store.load()
        except (OSError, ValueError):
            self.saved = ModelSettings(CloudSettings(DEFAULT_BASE_URL, vision.MODEL, ""),
                                       CloudSettings(DEFAULT_BASE_URL, analysis.MODEL, ""))
            self.revert()
            self._status("读取配置失败，云端密钥已停用。请检查设置后重新保存。", True)
        else:
            self.revert()
        self.analysis.base_url.trace_add("write", self._analysis_address_changed)
        for form in (self.vision, self.analysis):
            for variable in (form.base_url, form.model, form.key, form.clear):
                variable.trace_add("write", self._changed)
        self.local_model.trace_add("write", self._changed)
        self.analysis_image.trace_add("write", self._changed)

    def _analysis_address_changed(self, *_):
        # 新服务商接收截图需要单独选择，避免沿用上家服务的附图偏好。
        if self.analysis.base_url.get().strip().rstrip("/") != self.saved.analysis.base_url:
            self.analysis_image.set(False)

    def _changed(self, *_):
        self._status("有未保存的更改")

    def scan(self):
        self.models = installed_models()
        self.local_box.configure(values=list(self.models))
        self._describe()
        self._status(f"在 models 目录中找到 {len(self.models)} 个模型")

    def _describe(self, *_):
        model = self.models.get(self.local_model.get().strip())
        if not model:
            self.description.configure(text="未找到对应权重。请自行启动同名服务，或把模型放入 models 后重新扫描。")
        else:
            use = "支持识图和文字分析" if model.projector else "仅文字分析 · 未找到唯一的视觉投影"
            self.description.configure(text=f"{model.file.name}\n{use}")

    def _status(self, text, error=False):
        self.status.set(text)
        self.message.configure(foreground=COLORS["clay" if error else "pine"])

    def revert(self):
        self.vision.revert(self.saved.vision)
        self.analysis.revert(self.saved.analysis)
        self.analysis_image.set(self.saved.analysis_image)
        self.local_model.set(self.saved.local_model)
        self._status("")

    def save(self):
        if self.panel.busy or self.panel.analysis_busy or self.panel.continuous or self.panel.play.running:
            self._status("请先停止连续采集，等当前任务结束后再保存。", True)
            return
        try:
            settings = ModelSettings(self.vision.read(), self.analysis.read(), self.local_model.get(),
                                     self.analysis_image.get()).validated()
            self.store.save(settings)
        except ValueError as exc:
            self._status(str(exc), True)
            return
        except OSError:
            self._status("无法写入 secrets/desktop.json，请检查文件权限。", True)
            return
        changed = settings.local_model != self.saved.local_model
        if settings != self.saved:
            self.store.apply(settings, self.panel.service, self.panel.analysis_service)
            self.panel.models_changed()
        self.saved = settings
        self.revert()
        self._status("已保存，切换权重请手动重启本地服务。" if changed else "已保存，下次请求生效。")
