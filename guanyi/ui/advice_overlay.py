"""Small, non-modal companion window. All actions use the main panel's task lifecycle."""

import sys
import tkinter as tk

from ..app.model_settings import DEFAULT_TRANSPARENCY, MAX_TRANSPARENCY
from .theme import COLORS


class AdviceOverlay(tk.Toplevel):
    WIDTH = 374

    def __init__(self, panel):
        super().__init__(panel)
        self.withdraw()
        self.panel = panel
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.store = panel.settings_store
        self._saved_transparency = self.store.load_transparency() if self.store else DEFAULT_TRANSPARENCY
        self.transparency = tk.IntVar(self, value=self._saved_transparency)
        self.attributes("-alpha", 1 - self.transparency.get() / 100)
        self.title("观弈 · 战斗建议")
        self.configure(bg=COLORS["border"], padx=1, pady=1)
        self.folded = False
        self._drag = None
        self.header = tk.Frame(self, bg=COLORS["nav"], padx=10, pady=5)
        self.header.pack(fill="x")
        self.brand = tk.Label(self.header, text="观弈", font=("Microsoft YaHei UI", -15, "bold"),
                              fg=COLORS["gold"], bg=COLORS["nav"])
        self.brand.pack(side="left")
        self.phase = tk.Label(self.header, font=("Microsoft YaHei UI", -13), fg="#EADCCD", bg=COLORS["nav"])
        for widget in (self.header, self.brand, self.phase):
            widget.configure(cursor="fleur")
            widget.bind("<Button-1>", self._grab)
            widget.bind("<B1-Motion>", self._move)
        self.close_button = self._header_button("关闭", self.close)
        self.fold_button = self._header_button("收起", self.toggle)
        self.main_button = self._header_button("主窗", self.restore)
        self.transparency_button = self._header_button("透明度", self.toggle_transparency)
        # Reserve the controls first so a long card name cannot push them off screen.
        self.phase.pack(side="left", padx=8)
        self._build_transparency()
        self.content = tk.Frame(self, bg=COLORS["surface"], padx=14, pady=10)
        self.content.pack(fill="x")
        self.meta = self._label(13, "muted")
        self.headline = self._label(18, "accent", bold=True)
        self.reason = self._label(14, "ink")
        self.route = self._label(13, "clay")
        self.bar = tk.Frame(self, bg=COLORS["background"], padx=8, pady=8)
        self.bar.pack(fill="x")
        self.once = self._action("看本回合", panel.advise_once, primary=True)
        self.loop = self._action("连续建议", panel.advise_continuously)
        self.new_battle = self._action("新战斗", panel.new_battle)
        self.stop = self._action("停止", panel.stop_continuous)
        self.play_bar = tk.Frame(self, bg=COLORS["background"], padx=8, pady=5)
        self.auto = self._action("本回合自动出牌", panel.play.automatic, parent=self.play_bar)
        self.full = panel.play.full_switch(self.play_bar)
        self.full.pack(side="left", expand=True, fill="x", padx=3)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda _: self.close())
        self.geometry("+%d+64" % max(0, self.winfo_screenwidth()-self.WIDTH-32))
        self.refresh()
        self.deiconify()
        if sys.platform == "win32":
            # Only change our own top-level window. Clicking an overlay action
            # should not take the foreground away from the game.
            import ctypes
            from ctypes import wintypes
            user = ctypes.WinDLL("user32", use_last_error=True)
            user.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
            user.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.LONG]
            hwnd = int(self.wm_frame(), 16)
            extended_style, no_activate = -20, 0x08000000
            style = user.GetWindowLongW(hwnd, extended_style)
            user.SetWindowLongW(hwnd, extended_style, style | no_activate)

    def _header_button(self, text, command):
        button = tk.Button(self.header, text=text, command=command, relief="flat", bd=0, padx=4,
                           bg=COLORS["nav"], fg=COLORS["gold"], activebackground="#65405A", activeforeground="white",
                           font=("Microsoft YaHei UI", -13), cursor="hand2")
        button.pack(side="right")
        return button

    def _build_transparency(self):
        bg = COLORS["nav"]
        self.transparency_bar = tk.Frame(self, bg=bg, padx=10, pady=5)
        self.percent = tk.Label(self.transparency_bar, bg=bg, fg=COLORS["gold"],
                                text=f"透明 {self.transparency.get()}%", width=9, anchor="w")
        self.percent.pack(side="left")
        self.slider = tk.Scale(self.transparency_bar, from_=0, to=MAX_TRANSPARENCY, showvalue=False,
                               orient="horizontal", variable=self.transparency, sliderlength=16, width=12,
                               bg=COLORS["gold"], fg=COLORS["gold"], activebackground="#FFE0AA",
                               troughcolor="#785467", highlightthickness=0, sliderrelief="flat", bd=0, cursor="hand2")
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.transparency.trace_add("write", self._preview_transparency)
        self.slider.bind("<ButtonRelease-1>", self._save_transparency)
        self.slider.bind("<KeyRelease>", self._save_transparency)
        self.reset_button = tk.Button(self.transparency_bar, text="恢复默认", command=self.reset_transparency,
                                      bg=bg, fg=COLORS["gold"], activebackground="#65405A",
                                      activeforeground="white", bd=0, cursor="hand2")
        self.reset_button.pack(side="right")

    def _preview_transparency(self, *_):
        value = self.transparency.get()
        self.attributes("-alpha", 1 - value / 100)
        self.percent.configure(text=f"透明 {value}%")

    def _save_transparency(self, event=None):
        value = self.transparency.get()
        if self.store and value != self._saved_transparency:
            try:
                self.store.save_transparency(value)
            except OSError:
                self.percent.configure(text="未保存")
                self.panel.status_var.set("悬浮窗透明度仅本次生效，请检查 secrets 目录的写入权限。")
            else:
                self._saved_transparency = value

    def reset_transparency(self):
        self.transparency.set(DEFAULT_TRANSPARENCY)
        self._save_transparency()

    def toggle_transparency(self):
        if self.transparency_bar.winfo_manager():
            self._save_transparency()
            self.transparency_bar.pack_forget()
        else:
            self.transparency_bar.pack(fill="x", after=self.header)
        self._resize()

    def _label(self, size, color, bold=False):
        label = tk.Label(self.content, anchor="w", justify="left", wraplength=self.WIDTH-36,
                         fg=COLORS[color], bg=COLORS["surface"],
                         font=("Microsoft YaHei UI", -size, "bold" if bold else "normal"))
        label.pack(fill="x", pady=2)
        return label

    def _action(self, text, command, primary=False, parent=None):
        button = tk.Button(parent or self.bar, text=text, command=command, font=("Microsoft YaHei UI", -14),
                           relief="flat", bd=0, padx=4, pady=6,
                           bg=COLORS["accent" if primary else "surface"],
                           fg=COLORS["surface" if primary else "ink"], activebackground=COLORS["soft"],
                           disabledforeground=COLORS["disabled"], cursor="hand2")
        button.pack(side="left", expand=True, fill="x", padx=3)
        return button

    def _grab(self, event):
        self._drag = event.x_root - self.winfo_x(), event.y_root - self.winfo_y()

    def _move(self, event):
        if self._drag:
            x, y = event.x_root - self._drag[0], event.y_root - self._drag[1]
            self.geometry(f"+{x}+{y}")

    def toggle(self):
        self.folded = not self.folded
        self._save_transparency()
        self.transparency_bar.pack_forget()
        if self.folded:
            self.transparency_button.pack_forget()
            self.content.pack_forget()
            self.bar.pack_forget()
        else:
            self.transparency_button.pack(side="right", before=self.phase)
            self.content.pack(fill="x")
            self.bar.pack(fill="x")
        self.fold_button.configure(text="展开" if self.folded else "收起")
        self.refresh()

    def _resize(self):
        self.update_idletasks()
        self.geometry(f"{self.WIDTH}x{self.winfo_reqheight()}")

    def refresh(self):
        panel = self.panel
        tip = panel.tip
        active = panel.continuous or panel.busy or panel.analysis_busy or panel.play.running
        enabled = bool(panel.selected_window and not active and not panel.editor.editing)
        continuous_advice = panel.continuous and panel._auto_loop
        refresh = continuous_advice and not (panel.busy or panel.analysis_busy or panel.editor.editing)
        self.once.configure(text="重新识图" if continuous_advice else "看本回合",
                            state="normal" if enabled or refresh else "disabled")
        self.loop.configure(state="normal" if enabled else "disabled")
        self.new_battle.configure(state="normal" if panel.can_start_battle() else "disabled")
        self.stop.configure(state="normal" if active or panel.play.waiting else "disabled")
        if not self.folded and panel.play.visible and panel.play.connected:
            self.play_bar.pack(fill="x")
            self.auto.configure(state="normal" if panel.play.can_turn else "disabled")
            self.full.configure(state="normal" if panel.play.can_toggle else "disabled")
        else:
            self.play_bar.pack_forget()
        phase = "连续" if panel.continuous else "单次"
        if self.folded and tip.kind == "between":
            phase = tip.title
        if tip.kind == "suggestion":
            phase += " · 采集 " + tip.captured_at if tip.captured_at else " · 建议就绪"
            if self.folded:
                phase = "未核对 " + tip.compact if "未核对" in panel.tip_basis else tip.compact
        if panel.play.waiting:
            phase = "全自动 · 等待识图"
        elif panel.play.turn:
            phase = ("全自动" if panel.play.turn.full else "本回合") + " · F8 停止"
        self.phase.configure(text=phase)
        self.meta.configure(text=tip.context or "请在出牌前采集，最小化会停止采集")
        self.headline.configure(text=tip.title, fg=COLORS["clay" if tip.kind == "error" else "accent"])
        self.reason.configure(text=tip.detail[:105] + ("…" if len(tip.detail) > 105 else ""))
        backend = panel.vision_backend.get() + " → " + panel.analysis_panel.backend_var.get() + "分析"
        cost = "  ·  自动出牌可能多次计费" if panel.play.visible and panel.play.connected and "云端" in backend else ""
        basis = ("启动识图后自动出牌" if panel.play.waiting else
                 panel.play.mode_label if panel.play.running else panel.tip_basis)
        self.route.configure(text=backend + "   ·   " + basis + cost)
        self._resize()

    def restore(self):
        root = self.panel.winfo_toplevel()
        root.deiconify()
        root.lift()
        self.panel.master.select(self.panel)
        if self.panel.editor.editing:
            self.panel.tabs.select(self.panel.editor)
        elif self.panel.analysis_panel.analysis_id:
            self.panel.tabs.select(self.panel.analysis_panel)

    def close(self):
        self._save_transparency()
        if self.panel.continuous or self.panel.busy or self.panel.analysis_busy or self.panel.play.active:
            self.panel.stop_continuous()
        self.panel.overlay = None
        self.destroy()
