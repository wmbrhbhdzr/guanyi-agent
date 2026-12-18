# -*- coding: utf-8 -*-
"""观弈主窗口。管理战斗、历史记录、报告与模型设置。"""

import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk


def _ensure_tcl_env():
    """Windows 上从虚拟环境启动 Tk 时，Tcl/Tk 的库目录可能找不到。

    现象是 `_tkinter.TclError: Can't find a usable init.tcl`——因为 venv 的
    `sys.prefix` 指向虚拟环境，而 Tcl 库在基础解释器的 `tcl/` 目录下。
    这里按需把 `TCL_LIBRARY`／`TK_LIBRARY` 补成基础解释器的路径，
    让「双击就能跑」成立（否则每次都要手动设环境变量）。
    """
    if sys.platform != "win32" or os.environ.get("TCL_LIBRARY"):
        return
    base = getattr(sys, "base_prefix", sys.prefix)
    for name, sub in (("TCL_LIBRARY", "tcl8.6"), ("TK_LIBRARY", "tk8.6")):
        path = os.path.join(base, "tcl", sub)
        if os.path.isdir(path):
            os.environ[name] = path


_ensure_tcl_env()

from ..app.model_settings import SettingsStore
from ..app.observation_service import ObservationService
from ..app.service import SessionService
from ..core.actions import action_display
from ..core.errors import GuanyiError, zh_message
from ..data.store import JsonlStore
from ..data.reporter import result_text
from .settings_panel import SettingsPanel
from .theme import COLORS, icon, install_theme, picture, polish_classic_widgets
from .vision_tab import VisionPanel


class GuanyiApp(tk.Tk):
    def __init__(self, service=None, vision=None, observations=None, analysis=None, settings_store=None):
        super().__init__()
        self.ui_style = install_theme(self)
        self.title("观弈")
        self.geometry(f"{min(1240, max(1060, self.winfo_screenwidth()-60))}x{min(830, max(660, self.winfo_screenheight()-100))}")
        self.minsize(1060, 660)
        self.service = service or SessionService(JsonlStore())
        self.observations = observations or ObservationService()
        self.run_var = tk.StringVar()
        self.report_path_var = tk.StringVar()
        self.problems_var = tk.StringVar()
        self._report_run = None
        self.store = settings_store or SettingsStore()
        self._brand = picture(self, "eye.png", (38, 38))
        self.iconphoto(True, self._brand)
        self.header = tk.Frame(self, bg=COLORS["nav"], height=68, padx=22)
        self.header.pack(fill="x")
        self.header.pack_propagate(False)
        self.nb = ttk.Notebook(self, style="Shell.TNotebook")
        self.nb.pack(fill="both", expand=True, padx=22, pady=(18, 16))
        self.vision_panel = VisionPanel(
            self.nb, service=vision, observation_service=self.observations,
            context_provider=lambda: self.run_var.get() or None, analysis_service=analysis,
            sessions=self.service, on_record_saved=self.on_integrated_record,
            on_report=self.on_integrated_report, settings_store=self.store)
        self.tab_list = ttk.Frame(self.nb)
        self.tab_report = ttk.Frame(self.nb)
        self.tab_settings = SettingsPanel(self.nb, self.store, self.vision_panel)
        if vision is None and analysis is None:
            self.store.apply(self.tab_settings.saved, self.vision_panel.service,
                             self.vision_panel.analysis_service)
        self._build_header()
        self._build_list_tab()
        self._build_report_tab()
        self.run_var.trace_add("write", self._run_changed)
        self.nb.bind("<<NotebookTabChanged>>", self._page_changed)
        polish_classic_widgets(self)
        self.refresh_runs()
        self._page_changed()
        self.protocol("WM_DELETE_WINDOW", self.destroy)

    def _build_header(self):
        c = COLORS
        tk.Label(self.header, image=self._brand, text="  观弈", compound="left", fg="#FFF3DC",
                 bg=c["nav"], font=("Microsoft YaHei UI", -24, "bold")).pack(side="left", padx=(0, 24))
        self.navigation = {}
        for page, name, title in [(self.vision_panel, "battle", "战斗助手"),
                                  (self.tab_list, "book", "对局记录"),
                                  (self.tab_report, "report", "复盘报告"),
                                  (self.tab_settings, "settings", "设置")]:
            self.nb.add(page, text=title)
            slot = tk.Frame(self.header, bg=c["nav"])
            slot.pack(side="right" if page is self.tab_settings else "left", fill="y", padx=3)
            line = tk.Frame(slot, height=3)
            line.pack(fill="x", side="bottom")
            button = tk.Button(slot, text="  "+title, bd=0, relief="flat", compound="left",
                               font=("Microsoft YaHei UI", -15, "bold"), cursor="hand2",
                               highlightthickness=0, activebackground="#523547", activeforeground=c["gold"],
                               padx=12, command=lambda p=page: self.nb.select(p))
            button.pack(fill="both", expand=True)
            self.navigation[str(page)] = (button, line, icon(self, name, "#EADCCD"), icon(self, name, c["gold"]))
        ttk.Button(self.header, text="＋ 新建对局", command=self.on_new_run, style="Nav.TButton").pack(
            side="right", padx=(8, 16))
        self.run_box = ttk.Combobox(self.header, textvariable=self.run_var, width=14, state="readonly",
                                    postcommand=self._reload_choices)
        self.run_box.pack(side="right")
        self.run_box.bind("<<ComboboxSelected>>", lambda _: self.on_select_run())
        tk.Label(self.header, text="当前对局", bg=c["nav"], fg="#EADCCD").pack(side="right", padx=10)

    def _page_changed(self, event=None):
        current = self.nb.select()
        for page, (button, line, normal, active) in self.navigation.items():
            selected = current == page
            button.configure(fg=COLORS["gold"] if selected else "#EADCCD",
                             bg="#412B3D" if selected else COLORS["nav"], image=active if selected else normal)
            line.configure(bg=COLORS["gold" if selected else "nav"])
        if current == str(self.tab_list):
            self.refresh_list()

    def _run_changed(self, *_):
        self.vision_panel.run_changed()
        if self.run_var.get() != self._report_run:
            self._report_run = None
            self.report_path_var.set("报告在本机生成，不会请求模型。")
            self.report_text.configure(state="normal")
            self.report_text.delete("1.0", "end")
            self.report_text.insert("1.0", "选择对局后，点击右上角的「生成复盘报告」。" if self.run_var.get()
                                    else "新建对局并保存操作后，即可生成报告。", "note")
            self.report_text.configure(state="disabled")

    def _build_list_tab(self):
        bar = ttk.Frame(self.tab_list)
        bar.pack(fill="x", pady=(0, 15))
        ttk.Label(bar, text="对局记录", style="PageTitle.TLabel").pack(side="left")
        ttk.Label(bar, textvariable=self.problems_var, foreground=COLORS["clay"]).pack(side="left", padx=12)
        ttk.Button(bar, text="生成复盘报告", command=self.on_report, style="Primary.TButton").pack(side="right")
        ttk.Button(bar, text="刷新记录", command=self.refresh_runs).pack(side="right", padx=8)
        columns = ("turn", "state", "suggest", "play", "consistent", "guardrail", "result")
        self.tree = ttk.Treeview(self.tab_list, columns=columns, show="headings", height=8, selectmode="browse")
        for col, title, width in zip(columns, ("回合", "局面", "建议", "我的操作", "一致", "检查", "结果"),
                                     (82, 245, 155, 155, 64, 85, 160)):
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, anchor="w")
        self.tree.tag_configure("alternate", background="#FAF1E6")
        self.tree.bind("<<TreeviewSelect>>", self._show_point)
        self._rows = {}
        self.detail = tk.Text(self.tab_list, wrap="char", height=5, state="disabled")
        self.detail.pack(side="bottom", fill="x", pady=(12, 0))
        scroll = ttk.Scrollbar(self.tab_list, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)

    def _show_point(self, event=None):
        selected = self.tree.selection()
        text = ""
        if selected and selected[0] in self._rows:
            values = self._rows[selected[0]]
            text = f"{values[1]}\n建议　{values[2]}　　 我的操作　{values[3]}\n结果　{values[6]}"
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", text)
        self.detail.configure(state="disabled")

    def _build_report_tab(self):
        bar = ttk.Frame(self.tab_report)
        bar.pack(fill="x", pady=(0, 15))
        ttk.Label(bar, text="复盘报告", style="PageTitle.TLabel").pack(side="left")
        ttk.Button(bar, text="生成复盘报告", command=self.on_report, style="Primary.TButton").pack(side="right")
        ttk.Label(bar, textvariable=self.report_path_var, style="Muted.TLabel", wraplength=720).pack(side="left", padx=16)
        self.report_text = tk.Text(self.tab_report, wrap="char", state="disabled")
        scroll = ttk.Scrollbar(self.tab_report, command=self.report_text.yview)
        self.report_text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.report_text.pack(fill="both", expand=True)
        for tag, size, color in (("title", 22, "ink"), ("section", 18, "accent"), ("turn", 15, "pine")):
            self.report_text.tag_configure(tag, font=("Microsoft YaHei UI", -size, "bold"),
                                           foreground=COLORS[color], spacing1=14, spacing3=8)
        self.report_text.tag_configure("note", foreground=COLORS["muted"])
        self.report_text.tag_configure("stats", foreground=COLORS["pine"], background=COLORS["leaf"],
                                       font=("Microsoft YaHei UI", -16, "bold"), spacing1=12, spacing3=12)

    def _display_report(self, markdown):
        """将本地报告的两张表按回合排版，保留磁盘上的 Markdown 原文。"""
        self.report_text.configure(state="normal")
        self.report_text.delete("1.0", "end")
        for line in markdown.splitlines():
            if not line or line == "---":
                continue
            tag = ""
            if line.startswith("| "):
                cells = [item.strip() for item in line.strip("|").split("|")]
                if cells[0] in ("---", "回合", "决策点数"):
                    continue
                if len(cells) == 4:
                    line = "   记录 {} 次　　 选择一致 {} 次　　 一致率 {}　　 标记 {} 次".format(*cells)
                    tag = "stats"
                elif len(cells) == 6:
                    turn, state, advice, actual, consistent, result = cells
                    self.report_text.insert("end", f"第 {turn} 回合\n", "turn")
                    line = f"{state}\n建议　{advice}　　 我的操作　{actual}　　 一致　{consistent}\n结果　{result}"
            elif line.startswith("> "):
                tag, line = "note", line[2:]
            elif line.startswith("#"):
                level, _, line = line.partition(" ")
                tag = {"#": "title", "##": "section", "###": "turn"}.get(level, "")
            else:
                line = line.removeprefix("- ").replace("**", "")
            self.report_text.insert("end", line.replace("play_card【", "打出【") + "\n", tag)
        self.report_text.configure(state="disabled")
        self.report_text.yview_moveto(0)

    def _fail(self, exc):
        """统一的错误提示：中文说明 + 错误码，绝不让程序崩掉。"""
        if isinstance(exc, GuanyiError):
            text = "%s（%s）\n%s" % (exc.message, exc.code, zh_message(exc.code))
        else:
            text = "程序内部错误：%s" % exc
        messagebox.showwarning("观弈：操作未完成", text)

    def _reload_choices(self):
        runs = self.service.list_runs()
        ids = [r["run_id"] for r in runs]
        self.run_box["values"] = ids
        return ids

    def refresh_runs(self):
        ids = self._reload_choices()
        if ids and self.run_var.get() not in ids:
            self.run_var.set(ids[-1])
        if not ids:
            self.run_var.set("")
        self.refresh_list()

    def on_new_run(self):
        try:
            run = self.service.start_run(seed="UI")
        except Exception as exc:                     # noqa: BLE001 — 界面兜底
            return self._fail(exc)
        self.refresh_runs()
        self.run_var.set(run.run_id)
        self.refresh_list()

    def on_select_run(self):
        self.refresh_list()

    def on_integrated_record(self, run_id):
        self._report_run = None
        self.refresh_runs()
        self.run_var.set(run_id)
        self.refresh_list()

    def on_integrated_report(self, run_id):
        self.run_var.set(run_id)
        self.on_report()

    def current_run(self):
        run_id = self.run_var.get()
        if not run_id:
            raise GuanyiError("请先新建或选择一局对局")
        return run_id

    def refresh_list(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._rows.clear()
        self._show_point()
        run_id = self.run_var.get()
        if not run_id:
            self.problems_var.set("请先新建对局。")
            return
        try:
            points, problems = self.service.scan_decisions(run_id)
        except Exception as exc:                       # noqa: BLE001
            self.problems_var.set("读取失败：%s" % getattr(exc, "message", exc))
            return
        if not points:
            self.tree.insert("", "end", values=("—", "本局还没有操作记录", "—", "—",
                                                "—", "—", "—"))
        for i, p in enumerate(points):
            values = (
                "%s / #%s" % (p.turn,p.seq) if p.integration else p.turn,
                p.state_summary.replace("\n","；"), action_display(p.suggestion_action).removeprefix("play_card:"),
                action_display(p.player_action).removeprefix("play_card:"), "—" if not p.is_comparable() else "✓" if p.is_consistent else "✗",
                {"allow": "通过", "deny": "拦截"}.get(p.guardrail.get("verdict"), "—"),
                result_text(p.result))
            short = tuple(t if len(str(t)) <= n else str(t)[:n-1] + "…"
                          for t, n in zip(values, (11, 16, 10, 10, 3, 4, 10)))
            row = self.tree.insert("", "end", tags=("alternate",) if i % 2 else (), values=short)
            self._rows[row] = values
        if self._rows:
            self.tree.selection_set(next(iter(self._rows)))
            self._show_point()
        self.problems_var.set("⚠ %d 行记录损坏已跳过（行号：%s）"
                              % (len(problems), "、".join(str(x["line"]) for x in problems))
                              if problems else "")

    def on_report(self):
        try:
            run_id = self.current_run()
            result = self.service.build_report(run_id)
            text = Path(result["path"]).read_text(encoding="utf-8")   # 用上下文管理，避免句柄泄漏
        except OSError as exc:
            return self._fail(GuanyiError("读取报告文件失败：%s" % exc))
        except Exception as exc:                       # noqa: BLE001
            return self._fail(exc)
        self._report_run = run_id
        self._display_report(text)
        self.report_path_var.set("已生成：%s（决策点 %d 个）"
                                 % (result["path"], result["summary"]["decision_count"]))
        self.nb.select(self.tab_report)


def main():
    app = GuanyiApp()
    app.mainloop()


if __name__ == "__main__":
    main()
