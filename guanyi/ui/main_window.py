# -*- coding: utf-8 -*-
"""界面层：Tkinter 六个页面，沿用实验3的分层与导航设计。

    · 核心任务页：录入局面与操作 → 规则基线建议 → 护栏结论 → 落盘
    · 记录列表页：对局选择 + 决策点表格（含空数据与损坏行提示）
    · 复盘报告页：生成并展示逐回合复盘报告
    · 知识问答、复盘 Agent、截图识别：分别接入对应应用服务

设计要点（沿用实验3 的约束）：

1. 界面层只调用应用层服务，不直接读写文件；
2. 所有异常都转成中文提示（`zh_message`），程序不崩、不打印堆栈；
3. “仅复盘”档不介入游玩：这里只做记录与复盘，玩家操作由自己填。

启动：`python -m guanyi.ui`
"""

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

from ..app.service import SessionService
from ..core.actions import action_key, action_display
from ..core.errors import GuanyiError, zh_message
from ..data.store import JsonlStore
from .theme import install_theme, polish_classic_widgets, page_heading

#: 实验4 只用最基础的几张牌，后续实验会改为从截图识别
CARDS = ["防御", "打击", "重击", "痛击", "铁斩波"]


class GuanyiApp(tk.Tk):
    """观弈主窗口。"""

    def __init__(self, service=None, qa=None, agent_client=None, vision=None, observations=None, analysis=None):
        super().__init__()
        self.ui_style = install_theme(self)
        self.service = service or SessionService(JsonlStore())
        self._qa = qa                      # 答疑服务（实验5）；None 时首次使用再创建
        self._agent_client = agent_client  # Agent 用的模型客户端（实验6）；None 时用真实客户端
        self._vision = vision             # 可注入截图识别服务，方便不联网验证界面。
        from ..app.observation_service import ObservationService
        self.observations = observations if observations is not None else ObservationService()
        self._analysis=analysis
        self.title("观弈 GuanYi · 游戏观察与复盘")
        self.geometry("1280x900")
        self.minsize(1100, 800)

        self.run_var = tk.StringVar()
        self.status_var = tk.StringVar(value="就绪：请先新建或选择一局对局")
        self.suggestion_text = tk.StringVar(value="（还没给出建议）")
        self.guardrail_text = tk.StringVar(value="（还没有护栏结论）")
        self.report_path_var = tk.StringVar(value="")
        self.problems_var = tk.StringVar(value="")
        self.qa_meta_var = tk.StringVar(value="")
        self.qa_mode = tk.StringVar(value="rag")
        self.agent_task_var = tk.StringVar(value=(
            "分析 run-0001 这一局：先查决策点数、建议与实际的一致率和哪些回合不一致，"
            "需要时查知识库解释原因，最后写复盘报告并给出结论。"))
        self.agent_status_var = tk.StringVar(value="（还没运行）")

        self._build_header()
        self._build_toolbar()
        self._build_pages()
        self._build_statusbar()
        polish_classic_widgets(self)
        self.refresh_runs()
        self.refresh_summary()          # 打开就有摘要，不用先点按钮
        self.protocol("WM_DELETE_WINDOW", self.destroy)

    # ---------------- 顶部工具条 ----------------
    def _build_header(self):
        header = ttk.Frame(self, padding=(24, 17, 24, 12))
        header.pack(fill="x")
        brand = ttk.Frame(header)
        brand.pack(side="left")
        ttk.Label(brand, text="GUANYI  /  GAME OBSERVER", style="Eyebrow.TLabel").pack(anchor="w")
        ttk.Label(brand, text="观弈", style="Brand.TLabel").pack(anchor="w", pady=(0, 2))
        ttk.Label(header, text="观察局面 · 理解决策 · 回看每一步", style="Muted.TLabel").pack(side="left", padx=22)
        ttk.Label(header, text="仅复盘模式", style="Badge.TLabel").pack(side="right")

    def _build_toolbar(self):
        bar = ttk.Frame(self, padding=(24, 4, 24, 12))
        bar.pack(fill="x")
        ttk.Label(bar, text="当前对局：").pack(side="left")
        self.run_box = ttk.Combobox(bar, textvariable=self.run_var, width=24, state="readonly")
        self.run_box.pack(side="left", padx=(0, 8))
        self.run_box.bind("<<ComboboxSelected>>", lambda _e: self.on_select_run())
        ttk.Button(bar, text="新建对局", command=self.on_new_run).pack(side="left", padx=2)
        ttk.Button(bar, text="刷新", command=self.refresh_runs).pack(side="left", padx=2)
        ttk.Label(bar, text="手工记录使用规则基线建议", style="Muted.TLabel").pack(side="right")

    # ---------------- 四个页面 ----------------
    def _build_pages(self):
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=24, pady=(0, 8))
        self.tab_task = ttk.Frame(self.nb, padding=10)
        self.tab_list = ttk.Frame(self.nb, padding=10)
        self.tab_report = ttk.Frame(self.nb, padding=10)
        self.tab_qa = ttk.Frame(self.nb, padding=10)
        self.tab_agent = ttk.Frame(self.nb, padding=10)
        self.nb.add(self.tab_task, text="决策记录")
        self.nb.add(self.tab_list, text="对局记录")
        self.nb.add(self.tab_report, text="复盘报告")
        self.nb.add(self.tab_qa, text="答疑（知识库）")
        self.nb.add(self.tab_agent, text="复盘 Agent")
        from .vision_tab import VisionPanel
        self.vision_panel = VisionPanel(self.nb, service=self._vision, observation_service=self.observations,
                                       context_provider=lambda: self.run_var.get() or None,analysis_service=self._analysis,
                                       sessions=self.service,on_record_saved=self.on_integrated_record,
                                       on_report=lambda run_id:self.on_integrated_report(run_id))
        self.nb.add(self.vision_panel, text="游戏画面识别")
        self.run_var.trace_add("write", lambda *_: self.vision_panel.run_changed())
        for parent, title, description in [
            (self.tab_task, "记录一次决策", "填写局面，查看规则建议，再记录你实际采取的操作。"),
            (self.tab_list, "回看对局记录", "逐回合查看建议、实际操作与结果。"),
            (self.tab_report, "复盘这场对局", "从已有记录生成报告，定位建议与操作不一致的回合。"),
            (self.tab_qa, "查一条游戏知识", "带着问题检索资料，查看回答和对应出处。"),
            (self.tab_agent, "让助手分析记录", "给出复盘目标，查看工具调用过程和最终结论。"),
        ]:
            page_heading(parent, title, description)
        self._build_task_tab()
        self._build_list_tab()
        self._build_report_tab()
        self._build_qa_tab()
        self._build_agent_tab()
        self.nb.select(self.vision_panel)

    def _build_task_tab(self):
        left = ttk.LabelFrame(self.tab_task, text="01  局面信息", padding=10)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))

        self.entries = {}
        for row, (key, label, default) in enumerate([
            ("hp", "当前血量", "42"), ("max_hp", "最大血量", "80"), ("energy", "本回合能量", "3"),
            ("enemy_hp", "敌人血量", "23"), ("enemy_intent", "敌人意图伤害", "11"),
        ]):
            ttk.Label(left, text=label).grid(row=row, column=0, sticky="w", pady=3)
            entry = ttk.Entry(left, width=10)
            entry.insert(0, default)
            entry.grid(row=row, column=1, sticky="w", pady=3)
            self.entries[key] = entry

        ttk.Label(left, text="回合数").grid(row=5, column=0, sticky="w", pady=3)
        self.entries["turn"] = ttk.Entry(left, width=10)
        self.entries["turn"].insert(0, "1")
        self.entries["turn"].grid(row=5, column=1, sticky="w", pady=3)

        ttk.Label(left, text="手牌（可多选）").grid(row=6, column=0, sticky="nw", pady=(8, 3))
        self.hand_box = tk.Listbox(left, selectmode="extended", height=5, exportselection=False)
        for card in CARDS:
            self.hand_box.insert("end", card)
        self.hand_box.grid(row=6, column=1, sticky="w", pady=(8, 3))
        self.hand_box.selection_set(0, 1)

        # 输入一改就刷新摘要：避免“摘要”与真实输入自相矛盾（测试发现的缺陷）
        for entry in self.entries.values():
            entry.bind("<KeyRelease>", lambda _e: self.refresh_summary())
            entry.bind("<FocusOut>", lambda _e: self.refresh_summary())
        self.hand_box.bind("<<ListboxSelect>>", lambda _e: self.refresh_summary())

        ttk.Label(left, text="局面摘要（根据当前输入生成）").grid(
            row=7, column=0, columnspan=2, sticky="w", pady=(10, 3))
        self.state_entry = ttk.Entry(left, width=46, state="readonly")
        self.state_entry.grid(row=8, column=0, columnspan=2, sticky="we")
        ttk.Button(left, text="更新局面摘要",
                   command=self.on_fill_summary).grid(row=9, column=0, columnspan=2,
                                                      sticky="w", pady=(6, 0))

        mid = ttk.LabelFrame(self.tab_task, text="02  规则建议", padding=10)
        mid.pack(side="left", fill="both", expand=True, padx=(0, 12))
        ttk.Button(mid, text="查看规则建议", command=self.on_suggest, style="Primary.TButton").pack(anchor="w")
        ttk.Label(mid, textvariable=self.suggestion_text, wraplength=260,
                  justify="left", foreground="#49634C").pack(anchor="w", pady=(8, 12))
        ttk.Separator(mid).pack(fill="x")
        ttk.Label(mid, text="③ 护栏结论", padding=(0, 8, 0, 4)).pack(anchor="w")
        ttk.Label(mid, textvariable=self.guardrail_text, wraplength=260,
                  justify="left", foreground="#A45E42").pack(anchor="w")

        right = ttk.LabelFrame(self.tab_task, text="03  实际操作", padding=10)
        right.pack(side="left", fill="both", expand=True)
        ttk.Label(right, text="打出的牌").pack(anchor="w")
        self.play_card = ttk.Combobox(right, values=CARDS, width=16, state="readonly")
        self.play_card.set("打击")
        self.play_card.pack(anchor="w", pady=(0, 8))
        self.end_turn_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(right, text="这一手我结束回合", variable=self.end_turn_var).pack(anchor="w")
        ttk.Label(right, text="本回合结果（可留空）").pack(anchor="w", pady=(12, 2))
        ttk.Label(right, text="血量变化").pack(anchor="w")
        self.hp_delta = ttk.Entry(right, width=10)
        self.hp_delta.insert(0, "-11")
        self.hp_delta.pack(anchor="w")
        ttk.Label(right, text="敌方血量变化").pack(anchor="w", pady=(6, 2))
        self.enemy_delta = ttk.Entry(right, width=10)
        self.enemy_delta.insert(0, "-6")
        self.enemy_delta.pack(anchor="w")
        ttk.Separator(right).pack(fill="x", pady=10)
        ttk.Button(right, text="采用建议并记录", style="Primary.TButton", command=lambda: self.on_record(use_suggestion=True)
                   ).pack(fill="x", pady=3)
        ttk.Button(right, text="按我的操作记录", command=lambda: self.on_record(use_suggestion=False)
                   ).pack(fill="x", pady=3)
        ttk.Label(right, text="决策权在你：两个按钮都会如实记录，\n只有“采用建议”才把建议当成你的操作。",
                  foreground="#767368", justify="left").pack(anchor="w", pady=(8, 0))

    def _build_list_tab(self):
        top = ttk.Frame(self.tab_list)
        top.pack(fill="x")
        ttk.Button(top, text="刷新记录", command=self.refresh_list).pack(side="left")
        ttk.Label(top, textvariable=self.problems_var, foreground="#A44935").pack(side="left", padx=12)
        columns = ("turn", "state", "suggest", "play", "consistent", "guardrail", "result")
        self.tree = ttk.Treeview(self.tab_list, columns=columns, show="headings", height=16)
        for col, text, width in [
            ("turn", "回合", 50), ("state", "局面摘要", 300), ("suggest", "建议", 110),
            ("play", "你的操作", 110), ("consistent", "是否一致", 70),
            ("guardrail", "护栏", 90), ("result", "结果", 160),
        ]:
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor="w")
        self.tree.pack(fill="both", expand=True, pady=8)

    def _build_report_tab(self):
        top = ttk.Frame(self.tab_report)
        top.pack(fill="x")
        ttk.Button(top, text="生成复盘报告", command=self.on_report).pack(side="left")
        ttk.Label(top, textvariable=self.report_path_var, foreground="#49634C").pack(side="left", padx=12)
        self.report_text = tk.Text(self.tab_report, wrap="word", height=26)
        self.report_text.pack(fill="both", expand=True, pady=8)

    def _build_statusbar(self):
        bar = ttk.Frame(self, padding=(24, 8))
        bar.pack(fill="x")
        ttk.Label(bar, textvariable=self.status_var, foreground="#767368").pack(side="left")

    # ---------------- 数据与动作 ----------------
    def _fail(self, exc):
        """统一的错误提示：中文说明 + 错误码，绝不让程序崩掉。"""
        if isinstance(exc, GuanyiError):
            text = "%s（%s）\n%s" % (exc.message, exc.code, zh_message(exc.code))
        else:
            text = "程序内部错误：%s" % exc
        self.status_var.set("✗ " + text.splitlines()[0])
        messagebox.showwarning("观弈：操作未完成", text)

    def refresh_runs(self):
        runs = self.service.list_runs()
        ids = [r["run_id"] for r in runs]
        self.run_box["values"] = ids
        if ids and self.run_var.get() not in ids:
            self.run_var.set(ids[-1])
        self.status_var.set("共 %d 局记录%s" % (len(ids), "" if ids else "：还没有对局，点“新建对局”开始"))
        if self.run_var.get():
            self.refresh_list()

    def on_new_run(self):
        try:
            run = self.service.start_run(seed="UI")
        except Exception as exc:                     # noqa: BLE001 — 界面兜底
            return self._fail(exc)
        self.refresh_runs()
        self.run_var.set(run.run_id)
        self.status_var.set("已新建对局 %s（还没有决策点）" % run.run_id)
        self.refresh_list()

    def on_select_run(self):
        self.refresh_summary()
        self.refresh_list()
        self.status_var.set("切换到对局 %s" % self.run_var.get())

    def on_integrated_record(self, run_id):
        self.refresh_runs();self.run_var.set(run_id);self.refresh_list()
        self.status_var.set("画面决策已保存到%s，可在对局记录中查看" % run_id)

    def on_integrated_report(self, run_id):
        self.run_var.set(run_id)
        self.on_report()

    def current_run(self):
        run_id = self.run_var.get()
        if not run_id:
            raise GuanyiError("请先新建或选择一局对局")
        return run_id

    def read_int(self, key, default=0):
        raw = self.entries[key].get().strip()
        if raw == "":
            return default
        return int(raw)                                # 非法输入 → ValueError，由 _fail 兜底

    def read_state(self):
        hand = [self.hand_box.get(i) for i in self.hand_box.curselection()]
        return {
            "hp": self.read_int("hp"), "max_hp": self.read_int("max_hp", 80),
            "energy": self.read_int("energy", 3),
            "enemy_hp": self.read_int("enemy_hp"), "enemy_intent": self.read_int("enemy_intent"),
            "hand": hand,
        }

    def build_summary(self, state):
        """由结构化局面生成人类可读的摘要（保证摘要与实际输入永远一致）。"""
        return ("HP %d/%d，能量 %d，敌人 HP %d 意图攻击 %d，手牌 %s"
                % (state["hp"], state["max_hp"], state["energy"], state["enemy_hp"],
                   state["enemy_intent"], "／".join(state["hand"]) or "空"))

    def refresh_summary(self, silent=True):
        """把摘要刷成与当前输入一致。

        `silent=True` 用于输入过程中的自动刷新：数字还没填完时静默跳过，
        不弹提示框（否则每按一个键都可能弹窗）。
        """
        try:
            state = self.read_state()
        except ValueError as exc:
            if silent:
                return
            return self._fail(GuanyiError("血量、能量、意图等必须是整数：%s" % exc))
        self.state_entry.configure(state="normal")
        self.state_entry.delete(0, "end")
        self.state_entry.insert(0, self.build_summary(state))
        self.state_entry.configure(state="readonly")

    def on_fill_summary(self):
        self.refresh_summary(silent=False)

    def on_suggest(self):
        try:
            state = self.read_state()
            legal = ["play_card:%s" % c for c in state["hand"]] + ["end_turn"]
            result = self.service.suggest(state, legal)
        except Exception as exc:                       # noqa: BLE001
            return self._fail(exc)
        action = result["action"]
        self.suggestion_text.set("建议：%s\n依据：%s\n置信度：%.2f"
                                 % (action_key(action) or "无法给出建议",
                                    result["reason"], result["confidence"]))
        self.guardrail_text.set("（护栏结论会在记录时给出）")
        self.status_var.set("规则基线已给出建议")

    def on_record(self, use_suggestion):
        try:
            run_id = self.current_run()
            state = self.read_state()
            legal = ["play_card:%s" % c for c in state["hand"]] + ["end_turn"]
            summary = self.build_summary(state)     # 摘要一律由输入生成，避免自相矛盾
            if self.end_turn_var.get():
                player_action = {"action_type": "end_turn"}
            else:
                player_action = {"action_type": "play_card", "card_name": self.play_card.get(),
                                 "energy_cost": 1}
            result = {}
            if self.hp_delta.get().strip():
                result["hp_delta"] = int(self.hp_delta.get().strip())
            if self.enemy_delta.get().strip():
                result["enemy_delta"] = int(self.enemy_delta.get().strip())

            suggestion = None
            if use_suggestion:
                suggestion = self.service.suggest(state, legal)["action"]

            point = self.service.record_decision(
                run_id=run_id, turn=self.read_int("turn", 1), state_summary=summary,
                suggestion_action=suggestion, player_action=player_action, state=state,
                result=result, legal_actions=legal)
        except Exception as exc:                       # noqa: BLE001
            return self._fail(exc)

        verdict = point.guardrail
        self.guardrail_text.set("%s：%s" % (verdict.get("verdict"), verdict.get("reason")))
        warn = "" if verdict.get("verdict") == "allow" else "　⚠ 护栏已拦截（以规则为准）"
        self.status_var.set("已记录第 %d 回合：建议 %s ／ 实际 %s　一致=%s%s"
                            % (point.turn, action_key(point.suggestion_action),
                               action_key(point.player_action), "是" if point.is_consistent else "否", warn))
        self.entries["turn"].delete(0, "end")
        self.entries["turn"].insert(0, str(point.turn + 1))
        self.refresh_summary()
        self.refresh_list()

    def refresh_list(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        run_id = self.run_var.get()
        if not run_id:
            self.problems_var.set("")
            return
        try:
            points, problems = self.service.scan_decisions(run_id)
        except Exception as exc:                       # noqa: BLE001
            self.problems_var.set("读取失败：%s" % getattr(exc, "message", exc))
            return
        if not points:
            self.tree.insert("", "end", values=("—", "本局还没有决策点（空数据）", "—", "—",
                                                "—", "—", "—"))
        for p in points:
            self.tree.insert("", "end", values=(
                "%s / #%s" % (p.turn,p.seq) if p.integration else p.turn,
                p.state_summary.replace("\n","；"), action_display(p.suggestion_action),
                action_display(p.player_action), "—" if not p.is_comparable() else "✓" if p.is_consistent else "✗",
                p.guardrail.get("verdict", "—"),
                "；".join("%s=%s" % kv for kv in p.result.items()) or "—"))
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
        self.report_text.delete("1.0", "end")
        self.report_text.insert("1.0", text)
        self.report_path_var.set("已生成：%s（决策点 %d 个）"
                                 % (result["path"], result["summary"]["decision_count"]))
        self.status_var.set("复盘报告已生成，可在“复盘报告”页阅读或导出")
        self.nb.select(self.tab_report)


    # ---------------- 实验5：答疑页 ----------------
    def _build_qa_tab(self):
        top = ttk.Frame(self.tab_qa)
        top.pack(fill="x")
        ttk.Label(top, text="问一句（卡牌 / 状态 / 敌人 / 打法）").pack(side="left")
        ttk.Radiobutton(top, text="用知识库（RAG）", variable=self.qa_mode,
                        value="rag").pack(side="left", padx=(12, 4))
        ttk.Radiobutton(top, text="直接问模型（不给资料）", variable=self.qa_mode,
                        value="direct").pack(side="left")
        self.qa_entry = ttk.Entry(self.tab_qa)
        self.qa_entry.pack(fill="x", pady=6)
        self.qa_entry.insert(0, "痛击升级之后有什么变化？")
        self.qa_entry.bind("<Return>", lambda _e: self.on_ask())
        row = ttk.Frame(self.tab_qa)
        row.pack(fill="x")
        ttk.Button(row, text="提问", command=self.on_ask, style="Primary.TButton").pack(side="left")
        ttk.Label(row, textvariable=self.qa_meta_var, foreground="#49634C").pack(side="left", padx=12)
        ttk.Label(row, text="回答只依据知识库，句末 [来源N] 可对照下方出处",
                  foreground="#767368").pack(side="right")

        body = ttk.Panedwindow(self.tab_qa, orient="vertical")
        body.pack(fill="both", expand=True, pady=(8, 0))
        answer_box = ttk.LabelFrame(body, text="回答", padding=6)
        self.qa_answer = tk.Text(answer_box, wrap="word", height=9)
        self.qa_answer.pack(fill="both", expand=True)
        body.add(answer_box, weight=3)
        source_box = ttk.LabelFrame(body, text="出处（检索到的知识片段）", padding=6)
        self.qa_sources = tk.Text(source_box, wrap="word", height=6)
        self.qa_sources.pack(fill="both", expand=True)
        body.add(source_box, weight=2)

    def on_ask(self):
        """提问：默认走 RAG，可切换到“直接问模型”做对照。"""
        question = self.qa_entry.get().strip()
        if not question:
            self.status_var.set("请先输入问题")
            return
        if self._qa is None:
            try:
                from ..app.qa_service import QaService
                self._qa = QaService()
            except Exception as exc:                   # noqa: BLE001
                return self._fail(exc)
        use_rag = self.qa_mode.get() == "rag"
        self.status_var.set("正在检索并请求模型……")
        self.update()
        try:
            result = self._qa.ask(question, use_rag=use_rag)
        except Exception as exc:                       # noqa: BLE001
            self.status_var.set("提问失败")
            return self._fail(exc)

        self.qa_answer.delete("1.0", "end")
        self.qa_answer.insert("1.0", result.get("answer") or "（没有回答）")
        lines = []
        for hit in result.get("hits", []):
            lines.append("[来源%d] %s（相关度 %.2f）\n    %s"
                         % (hit["rank"], hit["title"], hit["score"], hit.get("source") or ""))
        if not lines:
            lines = ["（本次没有检索到资料）" if use_rag else "（直接模型组：未使用知识库）"]
        self.qa_sources.delete("1.0", "end")
        self.qa_sources.insert("1.0", "\n".join(lines))
        cost = (result.get("cost") or {}).get("cost_total_yuan", 0) or 0
        suffix = "　（资料不足，未调用模型）" if result.get("insufficient") else ""
        self.qa_meta_var.set("模式：%s　耗时 %.0f ms　费用 %.4f 元%s"
                             % ("RAG" if use_rag else "直接模型",
                                result.get("latency_ms") or 0, cost, suffix))
        self.status_var.set("已回答：%s" % question)


    # ---------------- 实验6：复盘 Agent 页 ----------------
    def _build_agent_tab(self):
        top = ttk.Frame(self.tab_agent)
        top.pack(fill="x")
        ttk.Label(top, text="任务目标：").pack(side="left")
        ttk.Entry(top, textvariable=self.agent_task_var).pack(side="left", fill="x",
                                                             expand=True, padx=6)
        ttk.Button(top, text="运行 Agent", command=self.on_run_agent, style="Primary.TButton").pack(side="left")
        ttk.Button(top, text="查看工具白名单", command=self.on_show_tools).pack(side="left", padx=4)

        info = ttk.Frame(self.tab_agent)
        info.pack(fill="x", pady=4)
        ttk.Label(info, textvariable=self.agent_status_var, foreground="#49634C").pack(side="left")
        ttk.Label(info, text="写操作（写入复盘报告）执行前会弹窗确认，拒绝或超时则不执行",
                  foreground="#767368").pack(side="right")

        body = ttk.Panedwindow(self.tab_agent, orient="vertical")
        body.pack(fill="both", expand=True, pady=(6, 0))
        log_box = ttk.LabelFrame(body, text="运行日志（模型请求、工具调用、确认与校验）", padding=6)
        self.agent_log = tk.Text(log_box, wrap="word", height=14, font=("Consolas", 9))
        self.agent_log.pack(fill="both", expand=True)
        body.add(log_box, weight=3)
        answer_box = ttk.LabelFrame(body, text="最终结论", padding=6)
        self.agent_answer = tk.Text(answer_box, wrap="word", height=8)
        self.agent_answer.pack(fill="both", expand=True)
        body.add(answer_box, weight=2)

    def on_show_tools(self):
        """把工具白名单与参数 Schema 显示在日志区（讲义 2.2 要求说明约束）。"""
        try:
            from ..agent import build_registry
            registry = build_registry(service=self.service)
            lines = ["工具白名单（共 %d 个；写操作需人工确认）：" % len(registry.names())]
            for tool in registry.describe():
                params = "、".join(
                    "%s:%s%s" % (p["name"], p["type"], "（必填）" if p["required"] else "")
                    for p in tool["params"]) or "无"
                lines.append("· %s（%s%s）　参数：%s"
                             % (tool["name"], "只读" if tool["read_only"] else "写操作",
                                "，需确认" if tool["requires_confirm"] else "", params))
            self.agent_log.delete("1.0", "end")
            self.agent_log.insert("1.0", "\n".join(lines))
        except Exception as exc:                       # noqa: BLE001
            self._fail(exc)

    def on_run_agent(self):
        """运行复盘 Agent：同步执行、日志实时刷新；写操作弹窗确认。"""
        from ..agent import AgentConfig, AgentHarness, GuiConfirm, Trace, build_registry
        task = self.agent_task_var.get().strip()
        if not task:
            self.status_var.set("请先填写任务目标")
            return
        try:
            registry = build_registry(service=self.service)
        except Exception as exc:                       # noqa: BLE001
            return self._fail(exc)
        self.agent_log.delete("1.0", "end")
        self.agent_answer.delete("1.0", "end")
        self.agent_status_var.set("运行中……（写操作会弹窗请求确认）")

        def echo(line):
            try:
                self.agent_log.insert("end", line + "\n")
                self.agent_log.see("end")
                self.update()
            except Exception:                          # noqa: BLE001
                pass

        tracer = Trace(out_dir="data/agent", echo=echo)
        harness = AgentHarness(
            client=self._agent_client, registry=registry, confirm=GuiConfirm(self),
            config=AgentConfig(max_steps=8, total_timeout_s=120.0), trace=tracer)
        try:
            result = harness.run(task)
        except Exception as exc:                       # noqa: BLE001
            self.agent_status_var.set("运行失败")
            return self._fail(exc)
        self.agent_answer.insert("1.0", result.final_answer or "（没有最终结论）")
        self.agent_status_var.set(
            "状态：%s　步数：%d　耗时：%.1f ms　程序校验：%s"
            % (result.status, result.steps, result.elapsed_ms,
               "通过" if result.validation.get("ok")
               else "未通过（%s）" % result.validation.get("detail")))
        self.status_var.set("Agent 任务结束：%s（运行记录 %s）"
                            % (result.status, result.trace_path))


def main():
    app = GuanyiApp()
    app.mainloop()


if __name__ == "__main__":
    main()
