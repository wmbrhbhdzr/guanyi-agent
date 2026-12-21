"""Advisory result view; jobs and version ownership live in AnalysisService."""

import json
import threading
import tkinter as tk
from tkinter import ttk

from ..app.window_advice import rejected_action
from .theme import COLORS


def decision_details(job):
    """Read archived data only. Never reconstruct old prompts or expose client settings."""
    trace = job.get("decision_trace") or {}
    lines = ["决策核对  ·  " + job.get("prompt_version", "版本未知"), job["analysis_id"]]
    if job.get("continued_from") or (job.get("check") or {}).get("scope") in ("empty_hand", "no_payable_cards"):
        lines.append("本次没有请求决策模型。")
    elif not trace:
        lines.append("这条记录没有保存当时的完整提示。")

    def section(title, value):
        if value is not None:
            lines.extend(["", title, value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)])

    section("首次暂缓未给有效理由，本机补问一次", trace.get("empty_abstention"))
    if exp := trace.get("experience"):
        rule = exp.get("rule") or "没有匹配，未附加经验"
        if exp.get("family") and exp["family"] != rule:
            rule = f"{exp['family']} · {rule}"
        backend = "云端" if job.get("backend") == "cloud" else "本地"
        lines.extend(["", f"{backend}决策 · 经验检索 · {rule} · {exp['version']} · {exp['elapsed_ms']} 毫秒"])
        if exp.get("message"):
            section("实际发给模型的联动与经验", exp["message"])
            section("本机比较依据（仅供核对，未作为指令发送）", exp["basis"])
    if correction := trace.get("correction"):
        issue = correction["issue"]
        failure = (f"第 {issue['first_unused']} 步未通过" if "first_unused" in issue
                   else "理由与动作中的出牌张数不一致")
        section(f"首次原答 · {failure}", correction["original"]["raw_response"])
        section("发给模型的纠错信息（同一局面，仅文字）", correction["feedback"])
        section("模型重答", (correction.get("reply") or {}).get("raw_response"))
        section("重答异常", correction.get("error"))
        labels = {"reply": "重新核对第二次回答", "original_prefix": "仅采用首次回答的合法前段", "none": "未采用"}
        lines.append(labels[correction["selected"]])
        section("首次核对", correction["original_check"])
        section("重答核对", correction.get("reply_check"))
        if correction.get("system") != trace.get("system"):
            section("重答系统提示", correction.get("system"))
        if correction.get("schema") != trace.get("schema"):
            section("重答输出限制", correction.get("schema"))
    else:
        section("模型原答（仅供核对，可能含未采用的步骤）", job.get("raw_response"))
    plan = job.get("turn_plan") or {}
    if previous := job.get("continued_from"):
        section("沿用的原分析", previous)
        section("依据新画面重新核对的剩余序列", job.get("model_sequence"))
    if trace.get("references") == "program":
        lines.append("手牌、目标、顺序和收尾由模型提出。观察依据和资料编号由程序生成。")
        section("模型提交的整段动作", job.get("model_sequence"))
    if unused := plan.get("continuation_check"):
        section(f"从模型第 {unused['first_unused']} 步起未沿用原序列", unused["reason"])
    if any("upgrade_index" in step for step in plan.get("steps", [])):
        lines.append("升级目标由模型指定，需手动选牌。" if plan.get("source") == "model"
                     else "升级目标由程序比较升级后的费用和效果后选择。")
    section("模型原理由的检查" if job.get("program_reason") else "调整首步前的检查", job.get("candidate_check"))
    section("核对后采用的步骤（手牌和敌人索引从 0 开始）", job.get("turn_plan"))
    section("检查结果", job.get("check"))
    section("本次系统提示", trace.get("system"))
    section("随请求提供的局面提示", trace.get("tactics", job.get("tactics")))
    section("本帧各首步试算（按原始牌位，每行单独计算）", trace.get("options"))
    if trace.get("options"):
        lines.append("未覆盖来袭只计打出这一张后的可见攻击。未计后续动作、随机结算和遗物。")
        if any("随后仅补格挡可达" in row for row in trace["options"]):
            lines.append("补防试算另外计算剩余能量可打出的确定格挡，包含全手牌升级。")
    section("手牌、目标与条件估算", trace.get("rules"))
    section("本地模型输出限制", trace.get("schema"))
    return "\n".join(lines)


class AnalysisPanel(ttk.Frame):
    def __init__(self,parent,service,on_busy=None,can_start=None):
        super().__init__(parent,padding=8)
        self.service=service; self.on_busy=on_busy or (lambda:None); self.can_start=can_start or (lambda:True)
        self.observation_id=None; self.observation_revision=None; self.analysis_id=None
        self.busy=False; self._poll_id=None
        self.automatic = False
        self.restoring = False
        self.outcome = ""
        self._shown_job = None
        self._details = False
        self.status_var=tk.StringVar(value="先在「核对编辑」中确认局面，再分析本回合。")
        self.backend_var = tk.StringVar(value="云端")
        ttk.Label(self,textvariable=self.status_var,wraplength=520,style="Muted.TLabel").pack(fill="x")
        bar=ttk.Frame(self);bar.pack(fill="x",pady=8)
        self.backend_box = self.backend_selector(bar)
        self.start_button=ttk.Button(bar,text="分析本回合",style="Primary.TButton",command=self.start)
        self.start_button.pack(side="left")
        self.cancel_button=ttk.Button(bar,text="取消分析",command=self.cancel);self.cancel_button.pack(side="left",padx=6)
        self.restore_button=ttk.Button(bar,text="查看上次分析",command=self.restore);self.restore_button.pack(side="left",padx=(0,6))
        self.details_button = ttk.Button(bar, text="决策核对", command=self.toggle_details)
        self.details_button.pack(side="right")

        body=ttk.Frame(self);body.pack(fill="both",expand=True)
        self.text=tk.Text(body,wrap="char",state="disabled",height=8,width=45,font=("Microsoft YaHei UI",-14))
        self.text.tag_configure("unaccepted", background=COLORS["soft"], foreground=COLORS["clay"],
                                lmargin1=8, lmargin2=8, rmargin=8, spacing1=5, spacing3=5)
        scroll=ttk.Scrollbar(body,command=self.text.yview);self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y");self.text.pack(fill="both",expand=True)
        self.controls()

    def backend_selector(self, parent):
        box = ttk.Combobox(parent, textvariable=self.backend_var, values=("本地", "云端"),
                           width=5, state="readonly")
        box.pack(side="left", padx=(0, 6))
        return box

    def controls(self):
        enabled=False
        if self.observation_id and not self.busy and self.can_start():
            try: enabled=self.service.observations.snapshot(self.observation_id)["state"]=="confirmed"
            except Exception: pass
        self.start_button.configure(state="normal" if enabled else "disabled")
        self.backend_box.configure(state="disabled" if self.busy else "readonly")
        self.cancel_button.configure(state="normal" if self.busy else "disabled")
        self.restore_button.configure(state="normal" if self.observation_id and not self.busy and self.can_start() else "disabled")
        self.details_button.configure(state="normal" if self._shown_job and not self.busy else "disabled")

    def toggle_details(self):
        if self.busy or not self._shown_job or self.analysis_id != self._shown_job["analysis_id"]:
            return
        if self._details:
            self.show_job(self._shown_job)
        else:
            self._details = True
            self.details_button.configure(text="返回建议")
            self.set_text(decision_details(self._shown_job))
            self.text.yview_moveto(0)

    def _clear_details(self):
        self._shown_job = None
        self._details = False
        self.details_button.configure(text="决策核对", state="disabled")

    def restore(self):
        if self.busy or not self.observation_id or not self.can_start():return
        try:
            job=self.service.latest_saved(self.observation_id,self.observation_revision)
            self.restoring = True
            self.analysis_id=job["analysis_id"];self.show_job(dict(job, restored=True));self.on_busy();self.controls()
        except Exception as exc:self.status_var.set(str(exc))
        finally:self.restoring = False

    def show_live(self, job):
        self.observation_id = job["observation_id"]
        self.observation_revision = job["observation_revision"]
        self.analysis_id = job["analysis_id"]
        self.automatic = True
        self.show_job(job)
        self.controls()

    def set_text(self,value):
        self.text.configure(state="normal");self.text.delete("1.0","end");self.text.insert("1.0",value);self.text.configure(state="disabled")

    def bind_observation(self,task):
        identity=(task["task_id"],task["revision"]) if task else (None,None)
        if identity!=(self.observation_id,self.observation_revision):
            if self.busy:self.cancel()
            self.automatic = False
            self._clear_details()
            self.analysis_id=None; self.set_text("")
            self.observation_id,self.observation_revision=identity
            self.status_var.set("局面已确认，可以分析本回合。" if task and task["state"]=="confirmed" else "先确认当前局面，旧版本建议不再显示。")
        self.controls()

    def start(self, *, automatic=False, backend=None, current_check=None, pending_plan=None):
        if self.busy or not self.observation_id or not self.can_start():return False
        backend = backend or ("local" if self.backend_var.get()=="本地" else "cloud")
        try:
            job = self.service.start(self.observation_id, backend=backend, automatic=automatic)
        except Exception as exc:
            self.status_var.set(str(exc));self.controls();return False
        self.automatic = automatic
        self._clear_details()
        self.analysis_id=job["analysis_id"];self.busy=True;self.set_text("")
        self.status_var.set("正在分析本帧识别结果 · 未经玩家核对" if automatic else "正在分析当前已确认局面……")
        self.on_busy();self.controls()
        options = {"current_check": current_check} if current_check else {}
        if automatic and pending_plan:
            options["pending_plan"] = pending_plan
        threading.Thread(target=self.service.run,args=(self.analysis_id,),kwargs=options,daemon=True).start()
        self._poll_id=self.after(50,self.poll)
        return True

    def poll(self):
        self._poll_id=None
        if not self.analysis_id:return
        job=self.service.snapshot(self.analysis_id)
        if job["state"] in ("queued","running"):
            self._poll_id=self.after(50,self.poll);return
        self.busy=False
        # Recheck live task before showing any answer; another view could have edited it.
        current=self.service.observations.snapshot(job["observation_id"])
        expected = "review" if job.get("automatic") else "confirmed"
        if current["state"]!=expected or current["revision"]!=job["observation_revision"]:
            self.bind_observation(current);self.status_var.set("局面已变化，旧分析结果未采用。")
        else:
            self.show_job(job)
        self.on_busy();self.controls()

    def show_job(self,job):
        self._shown_job = job
        self._details = False
        self.details_button.configure(text="决策核对", state="normal")
        labels={"succeeded":"已生成建议（基础检查通过）","abstained":"本次暂不给建议","insufficient":"信息或资料不足",
                "unsupported":"该游戏尚未接入操作分析","blocked":"建议被检查拦下","failed":"分析失败",
                "timeout":"等待超时","cancelled":"已取消","stale":"旧局面已失效","interrupted":"旧请求已中断，请重新分析"}
        cost=(job.get("cost") or {}).get("cost_total_yuan")
        backend = {"local":"本地", "cloud":"云端"}.get(job.get("backend"), "历史记录")
        model = job.get("model") or job.get("settings", {}).get("model", "")
        self.outcome = labels.get(job["state"],job["state"])
        if job.get("continued_from") and job["state"] == "succeeded":
            self.outcome = "已核对剩余步骤 · 未再请求决策模型"
            backend, model = "本机核对", ""
        elif (job.get("check") or {}).get("scope") in ("empty_hand", "no_payable_cards") and job["state"] == "succeeded":
            self.outcome = "当前无可用手牌 · 未请求决策模型"
            backend, model = "本机核对", ""
        if job.get("automatic"):
            self.outcome = "自动建议 · 未经核对 · " + self.outcome
        status = "%s · %s %s · %.2f秒"%(self.outcome, backend, model, job["elapsed_ms"]/1000)
        self.status_var.set(status + " · 估算%.4f元"%cost if backend == "云端" and cost is not None else status)
        if job.get("restored"):self.status_var.set("已保存的历史结果 · "+self.status_var.get())
        text=job["summary"]
        if job.get("error",{}):text+="\n\n错误："+job["error"]["code"]
        proposal=job.get("proposal")
        # Keep rejected text out of live tips, summaries and the executable proposal.
        # If the planner changed the opener, the initial candidate wasn't the one rejected.
        rejected = (job.get("candidate") if job["state"] == "blocked" and (job.get("check") or {}).get("basic_ok")
                    and not job.get("candidate_check") else None)
        if proposal and proposal["evidence"]:text+="\n\n观察依据：\n"+"\n".join(proposal["evidence"])
        if job["sources"]:
            cited=set((proposal or rejected or {}).get("citations", []))
            text += "\n\n本次检索资料" + ("（按模型原话标注引用）" if rejected else "") + "\n"
            for source in job["sources"]:
                text+="[%s] %s%s\n%s\n%s\n\n"%(source["id"],source["title"]," · 已引用" if source["id"] in cited else "",source["source"],source["text"])
        if job.get("storage_warning"):text+="\n"+job["storage_warning"]
        text+="\n任务：%s\n局面版本：%s / %s"%(job["analysis_id"],job["observation_id"],job["observation_revision"])
        if job.get("saved_path"):text+="\n记录："+job["saved_path"]
        self.set_text(text)
        if rejected:
            action = rejected_action(job)
            lines = [action] if action else []
            lines.extend(["模型原话（未采用）", " ".join(rejected["reason"].split())])
            if rejected.get("cautions"):
                lines.append("模型提醒（未采用）")
                lines.extend(" ".join(c.split()) for c in rejected["cautions"])
            self.text.configure(state="normal")
            self.text.insert("1.0", "\n".join(lines) + "\n", "unaccepted")
            self.text.configure(state="disabled")
            self.text.yview_moveto(0)

    def cancel(self):
        if not self.busy or not self.analysis_id:return
        self.service.cancel(self.analysis_id)
        if self._poll_id is not None:self.after_cancel(self._poll_id);self._poll_id=None
        self.busy=False;self.show_job(self.service.snapshot(self.analysis_id));self.on_busy();self.controls()

    def destroy(self):
        self.cancel()
        if self._poll_id is not None:self.after_cancel(self._poll_id)
        super().destroy()
