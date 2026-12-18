"""Persistent status envelopes; no workers, widgets or resumable network promises."""

import copy
import json
import os
import re
import threading
import uuid
from pathlib import Path

from ..core.errors import ValidationError, StorageError
from .observation_service import timestamp


class TaskService:
    ACTIVE=("queued","running")
    TERMINAL=("succeeded","failed","timeout","cancelled","interrupted")

    def __init__(self,out_dir="data/tasks", *, memory=None):
        self.out_dir=Path(out_dir);self._jobs={};self._lock=threading.RLock()
        self.memory = memory

    def _path(self,task_id):
        if not isinstance(task_id,str) or not re.fullmatch(r"task-[0-9a-f]{32}",task_id):raise ValidationError("任务编号不合法")
        return self.out_dir/(task_id+".json")

    def _save(self,job):
        path=self._path(job["task_id"]);temp=path.with_suffix(".tmp")
        try:
            self.out_dir.mkdir(parents=True,exist_ok=True)
            temp.write_text(json.dumps(job,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
            os.replace(temp,path)
        except (OSError,ValueError):job["storage_warning"]="任务状态未能保存；本次可继续操作，但重启后可能无法查看记录"

    def start(self,kind,context):
        with self._lock:
            job={"task_id":"task-"+uuid.uuid4().hex,"kind":kind,"context":copy.deepcopy(context),
                 "state":"queued","created_at":timestamp(),"updated_at":timestamp(),"output":None,"error":None,"adopted":False}
            if self.memory and kind == "window_recognition":
                self.memory.begin(job["task_id"], context)
            self._jobs[job["task_id"]]=job;self._save(job);return copy.deepcopy(job)

    def running(self,task_id):
        with self._lock:
            job=self._jobs[task_id]
            if job["state"]!="queued":return False
            job.update(state="running",updated_at=timestamp());self._save(job);return True

    def finish(self,task_id,result):
        with self._lock:
            job=self._jobs[task_id]
            if job["state"] not in self.ACTIVE:return copy.deepcopy(job)
            state="timeout" if result.get("status")=="timeout" else "cancelled" if result.get("status")=="stopped" else "succeeded" if result.get("ok") else "failed"
            job.update(state=state,updated_at=timestamp(),output=copy.deepcopy(result),error=copy.deepcopy(result.get("error")))
            self._save(job);return copy.deepcopy(job)

    def cancel(self,task_id):
        with self._lock:
            job=self._jobs[task_id]
            if self.memory:
                self.memory.cancel(task_id)
            if job["state"] in self.ACTIVE or (job["state"]=="succeeded" and not job.get("adopted")):
                job.update(state="cancelled",updated_at=timestamp(),output=None,error={"code":"cancelled","message":"已停止采用结果；远端处理不保证取消"})
                self._save(job)
            return copy.deepcopy(job)

    def adopted(self,task_id):
        with self._lock:
            job=self._jobs[task_id]
            if job["adopted"] or job["state"] in self.ACTIVE:
                return None
            memory = None
            if self.memory and job["kind"] == "window_recognition":
                memory = self.memory.accept(task_id, job["output"] or {})
            if job["state"] == "succeeded":
                if memory:
                    job["output"]["battle_memory"] = copy.deepcopy(memory)
                job["adopted"] = True
                self._save(job)
            return memory

    def note_advice(self, task_id, state, *, analysis_id=None, reason=None):
        with self._lock:
            job = self._jobs[task_id]
            if job["adopted"] and job["kind"] == "window_recognition":
                job["advice"] = dict(state=state, analysis_id=analysis_id, reason=reason)
                self._save(job)

    def snapshot(self,task_id):
        with self._lock:
            if task_id in self._jobs:return copy.deepcopy(self._jobs[task_id])
            try:
                job=json.loads(self._path(task_id).read_text(encoding="utf-8"))
                if job["task_id"]!=task_id or job["state"] not in self.ACTIVE+self.TERMINAL:raise ValueError()
            except (OSError,ValueError,KeyError,TypeError) as exc:raise StorageError("任务状态记录无法读取") from exc
            if job["state"] in self.ACTIVE:
                job.update(state="interrupted",output=None,error={"code":"interrupted","message":"进程已重启，无法恢复旧请求，请重新采集或识别"})
                self._save(job)
            self._jobs[task_id]=job;return copy.deepcopy(job)
