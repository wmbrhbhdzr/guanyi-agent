"""A view of a review task, not the owner of model/game state."""

import json
import tkinter as tk
from tkinter import ttk

from ..core.errors import GuanyiError
from ..vision.sts2_intents import intent_label, intent_parts

LABELS = {"scene": "画面类型", "turn": "回合", "player": "玩家", "hp": "当前血量", "max_hp": "最大血量",
          "energy": "当前能量", "max_energy": "最大能量", "block": "格挡", "hand": "手牌", "enemies": "敌人",
          "name": "名称", "cost": "费用", "upgraded": "是否升级", "statuses": "增减益", "amount": "数值",
          "intent": "意图", "intent_damage": "单次伤害", "intent_hits": "攻击次数", "uncertainties": "识别疑问",
          "tooltips": "悬停说明", "owner": "所属对象", "owner_index": "敌人序号（从0开始）", "title": "标题",
          "text": "可见原文", "source": "识别依据", "description": "说明", "playable": "是否可打出",
          "card_type": "卡牌类型", "keywords": "关键词", "exhaust_count": "消耗牌堆张数"}
NUMBERS = {"turn", "hp", "max_hp", "energy", "max_energy", "block", "amount", "intent_damage", "intent_hits",
           "owner_index", "exhaust_count"}
SCENES = {"combat": "战斗", "map": "地图", "menu": "菜单", "reward": "奖励", "unknown": "未知"}


def display(value):
    if value is None: return "未知（未填）"
    if value is True: return "是"
    if value is False: return "否"
    if isinstance(value, list): return "共%d项" % len(value)
    if isinstance(value, dict): return ""
    return str(value)


class ObservationEditor(ttk.Frame):
    def __init__(self, parent, service, on_state=None, can_open=None):
        super().__init__(parent, padding=6)
        self.service = service
        self.on_state = on_state or (lambda: None)
        self.can_open = can_open or (lambda: True)
        self.task = None
        self.paths = {}
        self.values = {}
        self.dirty = False
        self._editing = False
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.info_var = tk.StringVar(value="识别后点击“核对当前结果”，或选择手工录入")
        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(header, textvariable=self.info_var, style="Muted.TLabel", wraplength=650).pack(anchor="w")
        self.memory_bar = ttk.Frame(header)
        self.memory_label = tk.StringVar()
        ttk.Label(self.memory_bar, textvariable=self.memory_label, foreground="#92502B").pack(side="left")
        self.memory_button = ttk.Button(self.memory_bar, text="采纳名称", command=self.apply_memory)
        self.memory_button.pack(side="right", padx=(4, 0))
        self.memory_box = ttk.Combobox(self.memory_bar, state="readonly", width=30)
        self.memory_box.pack(side="left", fill="x", expand=True, padx=(4, 0))
        self.memory_box.bind("<<ComboboxSelected>>", lambda _: self.refresh_memory())
        tree_frame = ttk.Frame(self); tree_frame.grid(row=1, column=0, sticky="nsew")
        self.tree = ttk.Treeview(tree_frame, columns=("value", "origin"), show="tree headings", height=6)
        self.tree.heading("#0", text="局面字段"); self.tree.heading("value", text="当前值"); self.tree.heading("origin", text="修改")
        self.tree.column("#0", width=160); self.tree.column("value", width=170); self.tree.column("origin", width=65)
        scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y"); self.tree.pack(fill="both", expand=True)
        self.tree.tag_configure("unknown", foreground="#A45E42")
        self.tree.tag_configure("edited", foreground="#49634C")
        self.tree.bind("<<TreeviewSelect>>", self.select_field)
        self.tree.bind("<Double-1>", lambda event: self.value_entry.focus_set())
        edit = ttk.Frame(self); edit.grid(row=2, column=0, sticky="ew", pady=6)
        self.field_var = tk.StringVar(value="选择字段后修改")
        ttk.Label(edit, textvariable=self.field_var, width=14).pack(side="left")
        self.value_var = tk.StringVar()
        self.value_entry = ttk.Entry(edit, textvariable=self.value_var)
        self.value_entry.pack(side="left", fill="x", expand=True)
        self.value_entry.bind("<Return>", lambda event: self.apply_field())
        self.apply_button = ttk.Button(edit, text="应用", command=self.apply_field)
        self.apply_button.pack(side="left", padx=4)
        self.unknown_button = ttk.Button(edit, text="设为未知", command=lambda: self.apply_field(unknown=True))
        self.unknown_button.pack(side="left")
        self.hint_var = tk.StringVar(value="整数直接填写；布尔值填是/否；留空为未知。列表整体编辑使用JSON，也可用下方按钮增删。")
        ttk.Label(self, textvariable=self.hint_var, style="Muted.TLabel", wraplength=650).grid(row=3, column=0, sticky="ew", pady=(0, 4))
        items = ttk.Frame(self); items.grid(row=4, column=0, sticky="ew")
        self.add_card = ttk.Button(items, text="＋手牌", command=lambda: self.add("hand")); self.add_card.pack(side="left")
        self.add_enemy = ttk.Button(items, text="＋敌人", command=lambda: self.add("enemies")); self.add_enemy.pack(side="left", padx=4)
        self.remove_button = ttk.Button(items, text="删除所选项", command=self.remove); self.remove_button.pack(side="left")
        self.note_var = tk.StringVar()
        ttk.Label(items, text="备注：").pack(side="left", padx=(8, 0))
        self.note_entry = ttk.Entry(items, textvariable=self.note_var); self.note_entry.pack(side="left", fill="x", expand=True)
        actions = ttk.Frame(self); actions.grid(row=5, column=0, sticky="ew", pady=(6, 0))
        self.save_button = ttk.Button(actions, text="保存草稿", command=self.save); self.save_button.pack(side="left")
        self.confirm_button = ttk.Button(actions, text="确认局面", style="Primary.TButton", command=lambda: self.save(True))
        self.confirm_button.pack(side="left", padx=4)
        self.discard_button = ttk.Button(actions, text="放弃", command=lambda: self.transition("discarded")); self.discard_button.pack(side="left")
        self.reopen_button = ttk.Button(actions, text="重新编辑", command=lambda: self.transition("review")); self.reopen_button.pack(side="left", padx=4)
        self.saved_var = tk.StringVar()
        self.saved_box = ttk.Combobox(actions, textvariable=self.saved_var, state="readonly", width=13)
        self.saved_box.pack(side="left", fill="x", expand=True)
        self.load_button = ttk.Button(actions, text="加载", width=5, command=self.load)
        self.load_button.pack(side="left")
        for button in (self.save_button, self.confirm_button, self.discard_button, self.reopen_button):
            button.configure(width=8)
        self.note_var.trace_add("write", self._note_changed)
        self.refresh_saved()
        self.controls()

    @property
    def editing(self):
        return bool(self._editing and self.task and self.task["state"] == "review")

    def _note_changed(self, *_):
        if self.editing and self.note_var.get() != self.task.get("review_note", ""):
            self.dirty = True

    def controls(self):
        state = "normal" if self.editing else "disabled"
        for widget in (self.value_entry, self.apply_button, self.unknown_button, self.add_card, self.add_enemy,
                       self.remove_button, self.note_entry, self.save_button, self.confirm_button, self.discard_button):
            widget.configure(state=state)
        self.reopen_button.configure(state="normal" if self.task and not self.editing and self.task["state"] in ("review", "confirmed") else "disabled")

    def refresh_saved(self):
        self.saved_box["values"] = self.service.list_saved()

    def detach_automatic(self):
        """Remove the prior battle's unedited draft from live views, retaining its saved history."""
        if (self.editing or not self.task or self.task["state"] != "review" or self.task["revision"]
                or not self.task["source"].get("automatic")):
            return
        self.task = None
        self.tree.delete(*self.tree.get_children())
        self.paths.clear()
        self.values.clear()
        self.value_var.set("")
        self.note_var.set("")
        self.field_var.set("选择字段后修改")
        self.info_var.set("等待新战斗。上场草稿仍可从历史列表加载。")
        self.refresh_memory()
        self.refresh_saved()
        self.controls()

    def show_task(self, task):
        self.task = task; self.note_var.set(task.get("review_note", ""))
        self.tree.delete(*self.tree.get_children()); self.paths = {}; self.values = {}
        def visit(parent, value, path, original):
            for key, item in (enumerate(value) if isinstance(value, list) else value.items()):
                if key == "cost_marked":  # represented by the editable cost, not a second switch
                    continue
                field = path+[key]
                try: old = original[key]
                except (TypeError, KeyError, IndexError): old = object()
                unmarked = key in ("cost", "upgraded") and value.get("cost_marked") is False
                if key == "cost":
                    if unmarked:
                        item = "无"
                    if isinstance(original, dict) and original.get("cost_marked") is False:
                        old = "无"
                edited = item != old
                name = "%d. %s" % (key+1, item.get("name") or "名称未知") if isinstance(key, int) and isinstance(item, dict) and "name" in item else (
                    "第%d项" % (key+1) if isinstance(key, int) else LABELS.get(key, key))
                text = SCENES.get(item, item) if key == "scene" else display(item)
                if key == "intent" and task["game"] == "sts2":
                    text = display(intent_label(intent_parts(value)))
                elif unmarked:
                    text = "无费用标记" if key == "cost" else "不适用"
                iid = self.tree.insert(parent, "end", text=name, values=(text, "已修改" if edited else ""), open=len(field)<2,
                                       tags=("edited",) if edited else ("unknown",) if item is None and not unmarked else ())
                self.paths[iid] = field; self.values[iid] = item
                if isinstance(item, (dict, list)): visit(iid, item, field, old)
        visit("", task["payload"], [], task["original"])
        label = {"review": "待核对", "confirmed": "已确认", "discarded": "已放弃"}[task["state"]]
        count = len(task["check"]["unknown_fields"])
        self.info_var.set("%s · %s · %s\n对局：%s；未知字段%d项；确认不会自动补齐，也不会执行游戏操作。" % (
            task["task_id"][:16], task["game"], label, task["run_id"] or "未关联", count))
        self.refresh_memory()
        self.controls(); self.on_state()

    def refresh_memory(self):
        memory = (self.task or {}).get("battle_memory") or {}
        self.candidates = [r for r in memory.get("rows", []) if r["candidate"] and not memory.get("detached")]
        if not self.candidates:
            self.memory_bar.pack_forget()
            return
        selected = max(0, self.memory_box.current())
        self.memory_box["values"] = [
            f'敌人{r["enemy_index"]+1} · {r["candidate"]} · 第{r["source_turn"]}回合 '
            f'#{r["verified_frame_seq"]} · {r["source_task_id"][:12]} v{r["source_revision"]}'
            for r in self.candidates]
        self.memory_box.current(min(selected, len(self.candidates)-1))
        row = self.candidates[self.memory_box.current()]
        name = self.task["payload"]["enemies"][row["enemy_index"]]["name"]
        chosen = name == row["candidate"]
        available = self.service.candidate_available(self.task, row)
        if self.task["state"] == "confirmed":
            label = "玩家已确认" if chosen else "未采纳"
        elif not available:
            label = "同场候选已失效"
        elif chosen:
            label = "已采纳，待确认"
        else:
            label = "同场记忆待核对" if not name else "已手动改名"
        self.memory_label.set(label)
        enabled = self.editing and (chosen or (available and name is None))
        self.memory_button.configure(text="撤销采纳" if chosen else "采纳名称",
                                     state="normal" if enabled else "disabled")
        self.memory_bar.pack(fill="x", pady=(4, 0))

    def apply_memory(self):
        if not self.editing or not self.candidates:
            return
        row = self.candidates[self.memory_box.current()]
        index = row["enemy_index"]
        path = ["enemies", index, "name"]
        if self._field_pending():
            if not self.apply_field() or not self.candidates:
                return
            if self.task["edits"][-1]["path"] == path:
                return
        identity = self.task["task_id"], self.task["revision"]
        try:
            note = self.note_var.get()
            if self.task["payload"]["enemies"][index]["name"] == row["candidate"]:
                task = self.service.set_value(*identity, path, None)
            else:
                task = self.service.adopt_candidate(*identity, index)
            self.show_task(task)
            self.note_var.set(note)
            self.dirty = True
            iid = next(i for i, p in self.paths.items() if p == path)
            self.tree.selection_set(iid)
            self.tree.see(iid)
            self.select_field()
        except GuanyiError as exc:
            self.refresh_memory()
            self.info_var.set(exc.message)

    def begin(self, result=None, run_id=None, game="generic"):
        if self.editing:
            self.info_var.set("当前局面正在编辑，请先保存草稿、确认或放弃。")
            return False
        if not self.can_open():
            self.info_var.set("请等待本次识别结束后再核对或加载局面")
            return False
        try:
            task = self.service.create(result, run_id, game)
            self._editing = True
            self.show_task(task)
            self.dirty = False; self.refresh_saved()
            return True
        except GuanyiError as exc:
            self.info_var.set(exc.message); return False

    def select_field(self, _event=None):
        selected = self.tree.selection()
        if not selected: return
        path = self.paths[selected[0]]; value = self.values[selected[0]]
        self.field_var.set(LABELS.get(path[-1], "第%d项" % (path[-1]+1) if isinstance(path[-1], int) else path[-1]))
        self.value_var.set("" if value is None else json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else display(value))
        original = self.task["original"]
        try:
            for key in path[:-1]: original = original[key]
            if path[-1] in ("cost", "upgraded") and original.get("cost_marked") is False:
                original = "无费用标记" if path[-1] == "cost" else "不适用"
            else:
                original = original[path[-1]]
            origin = "原始值：%s。" % display(original)
        except (TypeError, KeyError, IndexError):
            origin = "这是新增字段；尚无原始值。"
        hint = "整数直接填；是/否；留空为未知。列表整体编辑使用JSON。"
        if self.task["game"] == "sts2":
            if path[-1] == "intent":
                hint = "复合意图用 + 或 、分开；状态牌写“添加状态牌×3”，攻击数字另填。"
            elif path[-1] == "cost":
                hint = "填数字或 X。确实没有费用标记填“无”（升级不适用），被挡或看不清留空。"
            elif path[-1] == "upgraded" and self.task["payload"]["hand"][path[1]].get("cost_marked") is False:
                hint = "无费用标记，升级不适用。如有误，请先修改费用。"
        self.hint_var.set(origin + hint)

    def apply_field(self, unknown=False):
        if not self.editing or not self.tree.selection(): return False
        path = self.paths[self.tree.selection()[0]]
        raw = self.value_var.get().strip()
        try:
            old = self.values[self.tree.selection()[0]]
            if unknown or raw in ("", "null", "未知"):
                value = None
            elif path[-1] == "cost" and self.task["game"] == "sts2" and raw == "无":
                value = raw
            elif path[-1] in NUMBERS or path[-1] == "cost" and raw != "X":
                value = int(raw)
            elif path[-1] in ("upgraded", "playable"):
                if raw not in ("是", "否", "true", "false"): raise ValueError("请输入是/否/未知")
                value = raw in ("是", "true")
            elif isinstance(old, (dict, list)) or path[-1] in ("hand", "enemies", "statuses", "keywords", "tooltips", "uncertainties"):
                value = json.loads(raw)
            elif path[-1] == "scene":
                value = {v: k for k,v in SCENES.items()}.get(raw, raw)
            else:
                value = raw
            note = self.note_var.get()
            self.show_task(self.service.set_value(self.task["task_id"], self.task["revision"], path, value))
            self.note_var.set(note); self.dirty = True
            return True
        except (GuanyiError, ValueError, TypeError) as exc:
            self.info_var.set("修改未采用：%s" % exc)
            return False

    def add(self, collection):
        if not self.editing: return
        try:
            note = self.note_var.get()
            self.show_task(self.service.add_item(self.task["task_id"], self.task["revision"], collection))
            self.note_var.set(note); self.dirty = True
        except GuanyiError as exc: self.info_var.set(exc.message)

    def remove(self):
        if not self.editing or not self.tree.selection(): return
        path = self.paths[self.tree.selection()[0]]
        if len(path)<2 or path[0] not in ("hand", "enemies") or type(path[1]) is not int:
            self.info_var.set("先选择一张手牌或一个敌人，再删除")
            return
        try:
            note = self.note_var.get()
            self.show_task(self.service.remove_item(self.task["task_id"], self.task["revision"], path[0], path[1]))
            self.note_var.set(note); self.dirty = True
        except GuanyiError as exc: self.info_var.set(exc.message)

    def _field_pending(self):
        if not self.tree.selection():
            return False
        current = self.values[self.tree.selection()[0]]
        expected = ("" if current is None else json.dumps(current, ensure_ascii=False)
                    if isinstance(current, (dict, list)) else display(current))
        return self.value_var.get().strip() != expected

    def save(self, confirm=False):
        if not self.editing or (self._field_pending() and not self.apply_field()):
            return
        try:
            task = self.service.save(self.task["task_id"], self.task["revision"], confirm, self.note_var.get())
            self._editing = False
            self.show_task(task)
            self.dirty = False; self.refresh_saved()
        except GuanyiError as exc:
            self.refresh_memory()
            self.info_var.set(exc.message)

    def transition(self, state):
        if not self.task: return
        if state == "review" and not self.can_open():
            self.info_var.set("请等待本次识别结束后再重新编辑")
            return
        try:
            task = (self.service.snapshot(self.task["task_id"]) if state == "review" and self.task["state"] == "review"
                    else self.service.transition(self.task["task_id"], self.task["revision"], state))
            self._editing = state == "review"
            self.show_task(task); self.dirty = False
        except GuanyiError as exc: self.info_var.set(exc.message)

    def load(self):
        if not self.can_open():
            self.info_var.set("请等待本次识别结束后再加载草稿")
            return
        if self.editing:
            self.info_var.set("请先确认或放弃当前局面，避免覆盖编辑内容")
            return
        try:
            task = self.service.load(self.saved_var.get())
            self._editing = task["state"] == "review"
            self.show_task(task); self.dirty = False
        except GuanyiError as exc: self.info_var.set(exc.message)
