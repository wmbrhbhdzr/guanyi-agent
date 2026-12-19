"""Advisory result view; jobs and version ownership live in AnalysisService."""

import threading
import tkinter as tk
from tkinter import ttk

from .theme import COLORS


class AnalysisPanel(ttk.Frame):
    def __init__(self,parent,service,on_busy=None,can_start=None):
        super().__init__(parent,padding=8)
        self.service=service; self.on_busy=on_busy or (lambda:None); self.can_start=can_start or (lambda:True)
        self.observation_id=None; self.observation_revision=None; self.analysis_id=None
        self.busy=False; self._poll_id=None
        self.automatic = False
        self.restoring = False
        self.outcome = ""
        self.status_var=tk.StringVar(value="先在「核对编辑」中确认局面，再分析本回合。")
        self.backend_var = tk.StringVar(value="云端")
        ttk.Label(self,textvariable=self.status_var,wraplength=520,style="Muted.TLabel").pack(fill="x")
        bar=ttk.Frame(self);bar.pack(fill="x",pady=8)
        self.backend_box = self.backend_selector(bar)
        self.start_button=ttk.Button(bar,text="分析本回合",style="Primary.TButton",command=self.start)
        self.start_button.pack(side="left")
        self.cancel_button=ttk.Button(bar,text="取消分析",command=self.cancel);self.cancel_button.pack(side="left",padx=6)
        self.restore_button=ttk.Button(bar,text="查看上次分析",command=self.restore);self.restore_button.pack(side="left",padx=(0,6))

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
            lines = ["模型原话（未采用）", " ".join(rejected["reason"].split())]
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
