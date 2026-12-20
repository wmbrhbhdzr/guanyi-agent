"""Small, non-modal companion window. All actions use the main panel's task lifecycle."""

import sys
import tkinter as tk
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageTk

from ..app.model_settings import DEFAULT_TRANSPARENCY, MAX_TRANSPARENCY
from .theme import COLORS


@lru_cache(maxsize=8)
def _font(size, bold):
    try:
        return ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc", size,
                                  layout_engine=ImageFont.Layout.BASIC)
    except OSError:
        return None  # Use Tk's native fallback if the Windows font is missing.


class _OverlayLabel(tk.Label):
    """Draw the text and its one-pixel contrast edge on the opaque layer."""

    def __init__(self, parent, size, fg, *, bold=False, dark=False, wrap=0, text=""):
        super().__init__(parent, anchor="w", justify="left", wraplength=wrap, fg=fg, bg=parent.cget("bg"),
                         font=("Microsoft YaHei UI", -size, "bold" if bold else "normal"))
        self._font = _font(size, bold) if sys.platform == "win32" else None
        self._paper = COLORS["nav" if dark else "surface"]
        self._wrap = wrap
        self.configure(text=text)

    def configure(self, cnf=None, **kw):
        result = super().configure(cnf, **kw)
        if self._font and ("text" in kw or "fg" in kw):
            self._render(self.cget("text"), self.cget("fg"))
        return result

    def _render(self, text, fg):
        if getattr(self, "_last", None) == (text, fg):
            return
        self._last = text, fg
        # A colour key alone leaves the subpixels of ClearType visible as
        # coloured fringes. Use a grayscale mask against the original paper.
        font = self._font
        lines = [""]
        width = 0
        for char in text:
            advance = font.getlength(char)
            if char == "\n" or (self._wrap and width + advance > self._wrap - 4):
                lines.append("")
                width = 0
                if char == "\n":
                    continue
            lines[-1] += char
            width += advance
        pitch = sum(font.getmetrics()) + 1
        size = (4 + max(round(font.getlength(line)) for line in lines), pitch * len(lines) + 2)
        ink = Image.new("L", size)
        draw = ImageDraw.Draw(ink)
        for i, line in enumerate(lines):
            draw.text((2, i * pitch + 1), line, fill=255, font=font)
        image = Image.new("RGB", size, self._paper)
        image.paste(fg, (0, 0, *size), ink)
        image.putalpha(ink.filter(ImageFilter.MaxFilter(3)).point(lambda n: 255 if n > 55 else 0))
        self._image = ImageTk.PhotoImage(image, master=self)
        super().configure(image=self._image)


class AdviceOverlay(tk.Toplevel):
    WIDTH = 374
    # Close to the paper colour for antialiased glyphs, distinct from any control.
    CLEAR = "#FAF1EA"

    def __init__(self, panel):
        super().__init__(panel)
        self.withdraw()
        self.panel = panel
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.store = panel.settings_store
        self._saved_transparency = self.store.load_transparency() if self.store else DEFAULT_TRANSPARENCY
        self.transparency = tk.IntVar(self, value=self._saved_transparency)
        self.backdrop = None
        if sys.platform == "win32":
            # Keep both wrappers as popups. Tk's transient + overrideredirect
            # creates a WS_CHILD wrapper on Windows, without a native owner.
            self.backdrop = tk.Toplevel(panel, bg=COLORS["background"])
            self.backdrop.withdraw()
            self.backdrop.overrideredirect(True)
            self.backdrop.attributes("-topmost", True, "-alpha", 1 - self.transparency.get() / 100)
            self.attributes("-transparentcolor", self.CLEAR)
            self._header_bg = tk.Frame(self.backdrop, bg=COLORS["nav"])
            self._content_bg = tk.Frame(self.backdrop, bg=COLORS["surface"])
        self.title("观弈 · 战斗建议")
        self.configure(bg=COLORS["border"], padx=1, pady=1)
        self.folded = False
        self._drag = None
        header = self.CLEAR if self.backdrop else COLORS["nav"]
        paper = self.CLEAR if self.backdrop else COLORS["surface"]
        footer = self.CLEAR if self.backdrop else COLORS["background"]
        self.header = tk.Frame(self, bg=header, padx=10, pady=5)
        self.header.pack(fill="x")
        self.brand = _OverlayLabel(self.header, 15, COLORS["gold"], bold=True, dark=True, text="观弈")
        self.brand.pack(side="left")
        self.phase = _OverlayLabel(self.header, 13, "#EADCCD", dark=True)
        handles = [self.header, self.brand, self.phase]
        if self.backdrop:
            # Colour-keyed gaps receive mouse events on the layer underneath.
            handles.append(self._header_bg)
        for widget in handles:
            widget.configure(cursor="fleur")
            widget.bind("<Button-1>", self._grab)
            widget.bind("<B1-Motion>", self._move)
        self.close_button = self._header_button("关闭", self.close)
        self.fold_button = self._header_button("收起", self.toggle)
        self.main_button = self._header_button("主窗", self.restore)
        self.transparency_button = self._header_button("透明度", self.toggle_transparency)
        # Reserve the controls first so a long card name cannot push them off screen.
        self.phase.pack(side="left", padx=(7, 3))
        self._build_transparency()
        self.content = tk.Frame(self, bg=paper, padx=14, pady=10)
        self.content.pack(fill="x")
        self.meta = self._label(13, "muted")
        self.headline = self._label(18, "accent", bold=True)
        self.reason = self._label(14, "ink")
        self.route = self._label(13, "clay")
        self.bar = tk.Frame(self, bg=footer, padx=8, pady=8)
        self.bar.pack(fill="x")
        self.once = self._action("看本回合", panel.advise_once, primary=True)
        self.loop = self._action("连续建议", panel.advise_continuously)
        self.new_battle = self._action("新战斗", panel.new_battle)
        self.stop = self._action("停止", panel.stop_continuous)
        self.play_bar = tk.Frame(self, bg=footer, padx=8, pady=5)
        self.auto = self._action("本回合自动出牌", panel.play.automatic, parent=self.play_bar)
        self.full = panel.play.full_switch(self.play_bar)
        self.full.pack(side="left", expand=True, fill="x", padx=3)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda _: self.close())
        origin = "+%d+64" % max(0, self.winfo_screenwidth()-self.WIDTH-32)
        self.geometry(origin)
        self.refresh()
        if self.backdrop:
            self.bind("<Configure>", self._sync_backdrop)
            self.backdrop.geometry(f"{self.WIDTH}x{self.winfo_reqheight()}{origin}")
            self._prepare_layers()
            self.backdrop.deiconify()
        self.deiconify()

    def _prepare_layers(self):
        """Set the native owner before showing either layer, without taking focus."""
        import ctypes
        from ctypes import wintypes
        user = ctypes.WinDLL("user32", use_last_error=True)
        user.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        set_long = user.SetWindowLongPtrW if ctypes.sizeof(ctypes.c_void_p) == 8 else user.SetWindowLongW
        set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        set_long.restype = ctypes.c_ssize_t
        extended_style, no_activate, owner = -20, 0x08000000, -8
        # _resize has already run Tk's idle layout, so both withdrawn
        # windows have their final native wrappers. Only the paper may fade.
        paper, controls = (int(layer.wm_frame(), 16) for layer in (self.backdrop, self))
        for hwnd in (paper, controls):
            style = user.GetWindowLongW(hwnd, extended_style)
            set_long(hwnd, extended_style, style | no_activate)
        # GWLP_HWNDPARENT on a popup keeps the controls above the paper
        # even when a drag starts in a transparent gap and raises the paper.
        ctypes.set_last_error(0)
        if not set_long(controls, owner, paper) and ctypes.get_last_error():
            raise ctypes.WinError(ctypes.get_last_error())

    def _sync_backdrop(self, event):
        if event.widget is not self:
            return
        self.backdrop.geometry(f"{event.width}x{event.height}+{event.x}+{event.y}")
        height = self.header.winfo_reqheight()
        if self.transparency_bar.winfo_manager():
            height += self.transparency_bar.winfo_reqheight()
        self._header_bg.place(x=0, y=0, relwidth=1, height=height + 1)
        if self.folded:
            self._content_bg.place_forget()
        else:
            self._content_bg.place(x=0, y=height + 1, relwidth=1, height=self.content.winfo_reqheight())

    def destroy(self):
        super().destroy()
        if self.backdrop and self.backdrop.winfo_exists():
            self.backdrop.destroy()

    def _header_button(self, text, command):
        button = tk.Button(self.header, text=text, command=command, relief="flat", bd=0, padx=4,
                           bg=COLORS["nav"], fg=COLORS["gold"], activebackground="#65405A", activeforeground="white",
                           font=("Microsoft YaHei UI", -13), cursor="hand2")
        button.pack(side="right")
        return button

    def _build_transparency(self):
        bg = self.header.cget("bg")
        self.transparency_bar = tk.Frame(self, bg=bg, padx=10, pady=5)
        self.percent = _OverlayLabel(self.transparency_bar, 13, COLORS["gold"], dark=True,
                                     text=f"背景 {self.transparency.get()}%")
        self.percent.configure(width=74 if self.percent.cget("image") else 9)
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
                                      bg=COLORS["nav"], fg=COLORS["gold"], activebackground="#65405A",
                                      activeforeground="white", bd=0, cursor="hand2")
        self.reset_button.pack(side="right")

    def _preview_transparency(self, *_):
        value = self.transparency.get()
        if self.backdrop:
            self.backdrop.attributes("-alpha", 1 - value / 100)
        self.percent.configure(text=f"背景 {value}%")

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
        label = _OverlayLabel(self.content, size, COLORS[color], bold=bold, wrap=self.WIDTH-36)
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
            if self.folded and tip.kind == "retry":
                phase = tip.title + " · F8 停止"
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
