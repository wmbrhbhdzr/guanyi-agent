"""Player-reported actual action, kept separate from applying advice or executing input."""

import tkinter as tk
from tkinter import ttk

from ..app.decision_record_service import DecisionRecordService
from .theme import COLORS


class DecisionRecordPanel(ttk.Frame):
    def __init__(self,parent,observations,analyses,sessions,on_saved=None,on_report=None,can_save=None):
        super().__init__(parent,padding=10)
        self.observations=observations;self.analyses=analyses;self.sessions=sessions
        self.service=DecisionRecordService(observations,analyses,sessions)
        self.on_saved=on_saved or (lambda run:None);self.on_report=on_report or (lambda run:None)
        self.can_save=can_save or (lambda:True)
        self.task=None;self.analysis_id=None;self.identity=None;self.saving=False;self.saved_run=None
        self.columnconfigure(0,weight=1);self.rowconfigure(0,weight=1)
        viewport=ttk.Frame(self);viewport.grid(row=0,column=0,sticky="nsew")
        self.canvas=tk.Canvas(viewport,highlightthickness=0,background=COLORS["background"],height=120)
        scroll=ttk.Scrollbar(viewport,orient="vertical",command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y");self.canvas.pack(fill="both",expand=True)
        content=ttk.Frame(self.canvas)
        window=self.canvas.create_window((0,0),window=content,anchor="nw")
        content.bind("<Configure>",lambda _event:self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>",lambda event:self.canvas.itemconfigure(window,width=event.width))
        self.info=tk.StringVar(value="先确认局面，再填写你实际采取的操作。")
        ttk.Label(content,textvariable=self.info,style="Muted.TLabel",wraplength=520).pack(fill="x",pady=(0,10))
        form=ttk.Frame(content);form.pack(fill="x");form.columnconfigure(1,weight=1)
        self.run_var=tk.StringVar();self.turn_var=tk.StringVar();self.card_var=tk.StringVar();self.target_var=tk.StringVar()
        self.mode=tk.StringVar(value="own");self.kind=tk.StringVar(value="play_card")
        self.hp=tk.StringVar();self.enemy_hp=tk.StringVar();self.note=tk.StringVar()
        for row,label in enumerate(("保存到对局","回合数")):
            ttk.Label(form,text=label).grid(row=row,column=0,sticky="w",padx=(0,10),pady=4)
        self.run_box=ttk.Combobox(form,textvariable=self.run_var,state="readonly");self.run_box.grid(row=0,column=1,sticky="ew")
        self.new_run_button=ttk.Button(form,text="新建对局",command=self.new_run);self.new_run_button.grid(row=0,column=2,padx=6)
        ttk.Entry(form,textvariable=self.turn_var,width=10).grid(row=1,column=1,sticky="w")
        choices=ttk.Frame(content);choices.pack(fill="x",pady=10)
        self.own_radio=ttk.Radiobutton(choices,text="按我的操作记录",value="own",variable=self.mode);self.own_radio.pack(side="left")
        self.adopt_radio=ttk.Radiobutton(choices,text="我实际采用了建议的首步",value="adopt",variable=self.mode);self.adopt_radio.pack(side="left",padx=12)
        action=ttk.LabelFrame(content,text="实际操作（不会替你点击游戏）",padding=10);action.pack(fill="x")
        self.play_radio=ttk.Radiobutton(action,text="打出手牌",variable=self.kind,value="play_card")
        self.play_radio.grid(row=0,column=0,sticky="w")
        self.end_radio=ttk.Radiobutton(action,text="结束回合",variable=self.kind,value="end_turn")
        self.end_radio.grid(row=0,column=1,sticky="w")
        self.card_box=ttk.Combobox(action,textvariable=self.card_var,state="readonly",width=20);self.card_box.grid(row=1,column=0,sticky="ew",pady=6)
        self.target_box=ttk.Combobox(action,textvariable=self.target_var,state="readonly",width=20);self.target_box.grid(row=1,column=1,sticky="ew",padx=6)
        action.columnconfigure(0,weight=1);action.columnconfigure(1,weight=1)
        results=ttk.LabelFrame(content,text="结果（未知就留空，不自动推算伤害）",padding=10);results.pack(fill="x",pady=10)
        ttk.Label(results,text="玩家血量变化").grid(row=0,column=0,sticky="w")
        ttk.Entry(results,textvariable=self.hp,width=10).grid(row=0,column=1,sticky="w",padx=8)
        ttk.Label(results,text="目标敌人血量变化").grid(row=0,column=2,sticky="w")
        ttk.Entry(results,textvariable=self.enemy_hp,width=10).grid(row=0,column=3,sticky="w",padx=8)
        ttk.Label(results,text="备注").grid(row=1,column=0,sticky="w",pady=6)
        ttk.Entry(results,textvariable=self.note).grid(row=1,column=1,columnspan=3,sticky="ew",padx=8)
        results.columnconfigure(3,weight=1)
        bar=ttk.Frame(self);bar.grid(row=1,column=0,sticky="ew",pady=(8,0))
        self.save_button=ttk.Button(bar,text="保存决策记录",style="Primary.TButton",command=self.save);self.save_button.pack(side="left")
        self.report_button=ttk.Button(bar,text="生成并查看复盘",command=self.report);self.report_button.pack(side="left",padx=6)
        self.status=tk.StringVar(value="同一局面版本只保存一次。")
        ttk.Label(self,textvariable=self.status,wraplength=520,style="Muted.TLabel").grid(row=2,column=0,sticky="ew",pady=8)
        self.mode.trace_add("write",lambda *_:self.mode_changed())
        self.controls()

    def mode_changed(self):
        if self.mode.get()=="adopt" and self.analysis_id and self.task:
            try:
                job=self.analyses.snapshot(self.analysis_id);proposal=job.get("proposal")
                if job["state"]=="succeeded" and proposal:
                    self.kind.set(proposal["action"])
                    index=proposal["card_index"];target=proposal["target_index"]
                    self.card_var.set(self.cards[index] if type(index) is int else "")
                    self.target_var.set(self.targets[target+1] if type(target) is int else self.targets[0])
            except Exception:self.status.set("建议当前不可用，请按自己的操作记录。")
        self.controls()

    def bind_task(self,task,analysis_id=None):
        identity=(task["task_id"],task["revision"]) if task else None
        changed=identity!=self.identity
        previous_analysis=self.analysis_id
        self.task=task;self.analysis_id=analysis_id;self.identity=identity
        if previous_analysis!=analysis_id:self.mode.set("own")
        if changed:
            self.saved_run=None;self.mode.set("own");self.kind.set("play_card")
            self.hp.set("");self.enemy_hp.set("");self.note.set("");self.card_var.set("");self.target_var.set("")
            self.turn_var.set("" if not task or task["payload"]["turn"] is None else str(task["payload"]["turn"]))
            self.run_var.set(task["run_id"] or "" if task else "")
            self.status.set("填写实际操作和结果后保存；不知道的结果可以留空。")
        self.refresh_choices();self.controls()

    def refresh_choices(self):
        runs=self.sessions.list_runs();self.run_box["values"]=[r["run_id"] for r in runs]
        if not self.task:
            self.cards, self.targets = [], []
            self.card_box["values"] = self.target_box["values"] = ()
            self.info.set("等待核对当前局面。")
            return
        payload=self.task["payload"]
        self.cards = []
        for i, card in enumerate(payload["hand"] or [], 1):
            cost = "费用%s" % (card["cost"] if card["cost"] is not None else "未知")
            if card.get("cost_marked") is False:
                cost = "无费用标记"
            self.cards.append("第%d张【%s】· %s" % (i, card["name"] or "未知", cost))
        self.targets=["无单体目标 / 自己 / 全体"]+["敌人%d【%s】"%(i+1,e["name"] or "未知") for i,e in enumerate(payload["enemies"] or [])]
        self.card_box["values"]=self.cards;self.target_box["values"]=self.targets
        if not self.target_var.get():self.target_var.set(self.targets[0])
        self.info.set("局面：%s / %d；%s\n建议只是参考。请填写已经在游戏中实际采取的操作。"%(
            self.task["task_id"][:16],self.task["revision"],"已确认" if self.task["state"]=="confirmed" else "尚未确认"))

    def controls(self):
        ready=bool(self.task and self.task["state"]=="confirmed" and self.can_save() and not self.saving)
        self.save_button.configure(state="normal" if ready else "disabled")
        self.run_box.configure(state="disabled" if self.task and self.task["run_id"] else "readonly")
        self.new_run_button.configure(state="disabled" if self.task and self.task["run_id"] else "normal")
        adopt=False
        if ready and self.analysis_id:
            try:adopt=self.analyses.snapshot(self.analysis_id)["state"]=="succeeded"
            except Exception:pass
        self.adopt_radio.configure(state="normal" if adopt else "disabled")
        own=self.mode.get()!="adopt"
        self.card_box.configure(state="readonly" if own and ready else "disabled")
        self.target_box.configure(state="readonly" if own and ready else "disabled")
        self.play_radio.configure(state="normal" if own and ready else "disabled")
        self.end_radio.configure(state="normal" if own and ready else "disabled")
        self.report_button.configure(state="normal" if self.saved_run else "disabled")

    def new_run(self):
        if self.task and self.task["run_id"]:return
        try:
            run=self.sessions.start_run(seed="visual-review",game_title="《杀戮尖塔2》" if self.task and self.task["game"]=="sts2" else "游戏画面复盘")
            self.refresh_choices();self.run_var.set(run.run_id)
        except Exception as exc:self.status.set(str(exc))

    def save(self):
        if not self.task or not self.can_save() or self.saving:return
        self.saving=True;self.controls()
        try:
            action=None
            if self.mode.get()!="adopt":
                if self.kind.get()=="end_turn":action={"action_type":"end_turn","card_index":None,"target_index":None}
                else:
                    if self.card_var.get() not in self.cards:raise ValueError("请选择实际打出的手牌")
                    target=self.targets.index(self.target_var.get())-1
                    action={"action_type":"play_card","card_index":self.cards.index(self.card_var.get()),"target_index":None if target<0 else target}
            result={}
            if self.hp.get().strip():result["hp_delta"]=int(self.hp.get())
            if self.enemy_hp.get().strip():result["enemy_hp_delta"]=int(self.enemy_hp.get())
            if self.note.get().strip():result["note"]=self.note.get().strip()
            response=self.service.save(self.task["task_id"],self.task["revision"],self.run_var.get(),int(self.turn_var.get()),
                action=action,result=result,analysis_id=self.analysis_id,adopt=self.mode.get()=="adopt")
            self.saved_run=response["run_id"];self.status.set(response["message"]+" · "+response["decision"]["dp_id"])
            self.on_saved(self.saved_run)
        except (ValueError,TypeError):self.status.set("保存未完成：回合与血量变化应为整数，请检查手牌与目标选择。")
        except Exception as exc:self.status.set("保存未完成：%s"%exc)
        finally:self.saving=False;self.controls()

    def report(self):
        if self.saved_run:
            try:self.on_report(self.saved_run)
            except Exception as exc:self.status.set("报告未生成：%s。决策记录已保存，可稍后重试。"%exc)
