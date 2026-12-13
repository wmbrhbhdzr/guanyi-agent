"""Version-bound advisory analysis, independent of Tk and game execution."""

import copy
import hashlib
import json
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path

from ..agent.runtime import wait_call
from ..ai.llm_client import LlmClient
from ..ai.llamacpp import LlamaCppTextClient
from ..analysis import config
from ..analysis.sts2 import (CARD_SECTION, STATUS_SECTION, Sts2AnalysisAdapter, hit_summary,
                             parse_proposal, proposal_summary, tactical_summary)
from ..core.errors import ValidationError, StorageError
from ..knowledge.sts2_cards import REVISION, card_block, lookup
from ..vision.images import prepare_image
from ..vision.diagnostics import model_error
from .observation_service import timestamp


MAX_SOURCES = 16
MAX_SOURCE_CHARS = 3000


class AnalysisService:
    def __init__(self, observations, client=None, retriever=None, out_dir="data/analysis", timeout_s=config.TIMEOUT_S, local_client=None):
        self.observations=observations
        self.client=client if client is not None else LlmClient(model=config.MODEL, max_tokens=config.MAX_TOKENS)
        self.local_client = local_client if local_client is not None else LlamaCppTextClient()
        self.retriever=retriever
        self.out_dir=Path(out_dir); self.timeout_s=timeout_s
        if not math.isfinite(timeout_s) or timeout_s<=0: raise ValueError("分析等待时间必须大于0")
        self._jobs={}; self._lock=threading.RLock();self._cancels={}

    def start(self, observation_id, backend="cloud"):
        if backend not in ("local", "cloud"):
            raise ValidationError("请选择本地或云端分析")
        client = self.local_client if backend == "local" else self.client
        confirmed=self.observations.confirmed_input(observation_id)
        with self._lock:
            if any(j["state"] in ("queued","running") and j["observation_id"]==observation_id for j in self._jobs.values()):
                raise ValidationError("该局面已有分析任务，请等待或取消")
            job={"analysis_id":"analysis-"+uuid.uuid4().hex,"observation_id":observation_id,
                 "observation_revision":confirmed["revision"],"run_id":confirmed["run_id"],"game":confirmed["game"],
                 "state":"queued","created_at":timestamp(),"updated_at":timestamp(),"input":confirmed,
                 "backend":backend, "prompt_version":config.PROMPT_VERSION,"settings":{"model":getattr(client,"model",config.MODEL),"max_tokens":getattr(client,"max_tokens",config.MAX_TOKENS),
                 "thinking":"disabled","timeout_s":self.timeout_s},"sources":[],"proposal":None,
                 "candidate":None,"summary":"","check":None,"error":None,"usage":{},"cost":{},"elapsed_ms":0}
            self._jobs[job["analysis_id"]]=job
            self._cancels[job["analysis_id"]]=threading.Event()
            self._persist(job)
            return copy.deepcopy(job)

    def _persist(self, job):
        try:
            self.out_dir.mkdir(parents=True,exist_ok=True)
            path=self.out_dir/(job["analysis_id"]+".json"); temp=path.with_suffix(".tmp")
            temp.write_text(json.dumps(job,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
            os.replace(temp,path)
            job["saved_path"]=str(path)
        except (OSError, ValueError):
            job["storage_warning"]="分析记录保存失败，请检查目录权限；界面结果仍可查看"

    def snapshot(self, analysis_id):
        with self._lock:
            if analysis_id not in self._jobs: raise ValidationError("未找到该分析任务")
            job=self._jobs[analysis_id]
            if job["state"] in ("succeeded","abstained") and not self._current(job):
                job.update(state="stale",proposal=None,summary="局面已重新编辑，旧建议已失效，请确认新局面后重试。")
                self._persist(job)
            return copy.deepcopy(job)

    def _current(self, job):
        try:
            current=self.observations.confirmed_input(job["observation_id"])
            return current["revision"]==job["observation_revision"]
        except ValidationError: return False

    def load_saved(self,analysis_id):
        """Cached result load; queued/running jobs cannot resume across processes."""
        with self._lock:
            if analysis_id in self._jobs:return self.snapshot(analysis_id)
            if not re.fullmatch(r"analysis-[0-9a-f]{32}",analysis_id):raise ValidationError("分析编号不正确")
            try:
                job=json.loads((self.out_dir/(analysis_id+".json")).read_text(encoding="utf-8"))
                if job["analysis_id"]!=analysis_id or not isinstance(job["input"],dict):raise ValueError()
                self.observations.load(job["observation_id"])
                if job["state"] in ("queued","running"):
                    job.update(state="interrupted",proposal=None,summary="程序已重启，旧分析无法恢复，请重新分析。")
                job["restored"]=True
                self._jobs[analysis_id]=job;self._persist(job)
                return self.snapshot(analysis_id)
            except (OSError,ValueError,KeyError,TypeError) as exc:raise StorageError("分析记录无法恢复，请重新分析") from exc

    def latest_saved(self,observation_id,revision):
        matches=[]
        for path in self.out_dir.glob("analysis-*.json"):
            try:
                value=json.loads(path.read_text(encoding="utf-8"))
                if value.get("observation_id")==observation_id and value.get("observation_revision")==revision:
                    matches.append((value.get("created_at",""),path.stem))
            except (OSError,ValueError):continue
        if not matches:raise ValidationError("该局面没有保存的分析，可点击分析下一步")
        return self.load_saved(max(matches)[1])

    def cancel(self, analysis_id):
        with self._lock:
            job=self._jobs[analysis_id]
            if job["state"] in ("queued","running"):
                if analysis_id in self._cancels:self._cancels[analysis_id].set()
                job.update(state="cancelled",updated_at=timestamp(),proposal=None,
                           summary="已取消本次分析；远端请求不保证取消，不采用迟到结果。")
                self._persist(job)
            return copy.deepcopy(job)

    def _finish(self, analysis_id, state, started, **values):
        with self._lock:
            job=self._jobs[analysis_id]
            if job["state"]=="cancelled": return copy.deepcopy(job)
            if not self._current(job):
                state="stale"; values.update(proposal=None,summary="局面版本已变化，本次结果未采用，请确认后重新分析。")
            job.update(values,state=state,elapsed_ms=round((time.monotonic()-started)*1000,1),updated_at=timestamp())
            self._persist(job)
            return copy.deepcopy(job)

    def _sources(self, payload, *, gaps=None):
        if self.retriever is None:
            from ..knowledge import Retriever
            self.retriever=Retriever(kb_dir=str(Path(__file__).resolve().parents[2]/"knowledge"))
        cards = [(c["name"].rstrip("+＋"), CARD_SECTION)
                 for c in payload["hand"] or [] if c.get("name")]
        enemies = [(e["name"], "敌人 · 行动与出招规律")
                   for e in payload["enemies"] or [] if e.get("name")]
        statuses = [(s["name"], STATUS_SECTION)
                    for owner in [payload["player"], *(payload["enemies"] or [])]
                    for s in owner.get("statuses") or [] if s.get("name")]
        sources = []
        remaining = MAX_SOURCE_CHARS
        for name, section in dict.fromkeys(cards + enemies + statuses):
            if len(sources) == MAX_SOURCES:
                if gaps is None:
                    break
                gaps.append({"section": section, "name": name, "reason": f"达到{MAX_SOURCES}条上限，未检索"})
                continue
            hits = self.retriever.search(name, top_k=1, exact_section=section)
            # Only fill genuinely absent card titles. Never override ambiguous in-repo results.
            if section == CARD_SECTION and hits.get("code") == "not_found":
                card = lookup(name)
                if card:
                    hits = {"ok": True, "hits": [{"title": f'【{name}】{card["id"]}', "section": section,
                            "source": f"spire-codex@{REVISION[:8]}/cards", "text": card_block(card)}]}
            for hit in hits.get("hits", []) if hits.get("ok") else []:
                title = hit["title"]
                if hit.get("section", section) != section:
                    continue
                if title != name and not title.startswith("【" + name + "】"):
                    continue
                # Keep both effect versions, not repeated card numbers or monster initial stats.
                skip = ("## ", "- 来源：")
                if section == CARD_SECTION:
                    skip += ("- 数值：", "- 施加：")
                elif section == "敌人 · 行动与出招规律":
                    skip += ("- 基本：", "- 初始状态：")
                body = "\n".join(line for line in hit.get("text", "").splitlines()
                                 if not line.startswith(skip)).strip()
                if not body:
                    continue
                if len(body) > min(remaining, 1400):
                    if gaps is not None:
                        gaps.append({"section": section, "name": name, "reason": "正文超过字符预算，不截断规则"})
                    break
                remaining -= len(body)
                sources.append({"id": f"K{len(sources)+1}", "title":title, "section":section,
                                "source":hit.get("chunk_id") or hit.get("source", ""), "text":body})
                break
            else:
                if gaps is not None:
                    reason = hits.get("reason") if not hits.get("ok") else None
                    gaps.append({"section": section, "name": name, "reason": reason or "没有匹配的正文"})
        return sources

    def _decision_context(self, confirmed, adapter):
        payload = adapter.reviewed_payload(confirmed["payload"], confirmed.get("edits", []))
        gaps = []
        sources = self._sources(payload, gaps=gaps)
        rules = adapter.context(payload, sources)
        return {"visual_observation": payload, "public_target_rules": rules, "knowledge": sources,
                "tactics": adapter.tactics(payload, sources, rules)}, gaps

    def inspect_knowledge(self, observation_id):
        """Read-only preview, using the same confirmation gate and rules as run()."""
        confirmed = self.observations.confirmed_input(observation_id)
        if confirmed["game"] != "sts2":
            raise ValidationError("目前仅支持核对杀戮尖塔2的操作分析资料")
        adapter = Sts2AnalysisAdapter()
        context, gaps = self._decision_context(confirmed, adapter)
        return {"observation_id": observation_id, "observation_revision": confirmed["revision"],
                "prompt_version": config.PROMPT_VERSION, "missing": adapter.missing(confirmed["payload"]),
                "sources": context["knowledge"], "source_gaps": gaps,
                "public_target_rules": context["public_target_rules"], "tactics": context["tactics"]}

    def run(self, analysis_id):
        started=time.monotonic(); deadline=started+self.timeout_s
        with self._lock:
            job=self._jobs[analysis_id]
            if job["state"]!="queued": return copy.deepcopy(job)
            job.update(state="running",updated_at=timestamp()); self._persist(job)
            confirmed=copy.deepcopy(job["input"])
            local = job["backend"] == "local"
            client = self.local_client if local else self.client
        try:
            payload=confirmed["payload"]
            if confirmed["game"]!="sts2":
                return self._finish(analysis_id,"unsupported",started,summary="当前操作分析仅接入杀戮尖塔2；请核对游戏适配，其他游戏不套用卡牌规则。")
            adapter=Sts2AnalysisAdapter(); missing=adapter.missing(payload)
            if missing:
                return self._finish(analysis_id,"insufficient",started,summary="暂不分析，请补充："+"、".join(missing),missing=missing)
            context, gaps = self._decision_context(confirmed, adapter)
            payload, sources = context["visual_observation"], context["knowledge"]
            if not sources or (payload["hand"] and not any(s["section"] == CARD_SECTION for s in sources)):
                return self._finish(analysis_id,"insufficient",started,source_gaps=gaps,
                                    summary="资料库没有命中当前手牌，不能据此编造效果。可修改局面或转人工处理。")
            content=[{"type":"text","text":json.dumps(context,ensure_ascii=False)}]
            source=confirmed["source"]; path=source.get("image_path")
            image_status="confirmed_text_only" if local else "manual_or_unavailable"
            if path and not local:
                frame=prepare_image(path)
                expected=(source.get("image") or {}).get("submitted_sha256")
                if expected and frame.sha256!=expected:
                    return self._finish(analysis_id,"failed",started,error={"code":"image_changed","message":"原始图片已被替换，请重新采集核对"},summary="来源图片哈希不一致，未请求分析。")
                content.append({"type":"image_url","image_url":{"url":frame.data_uri}})
                image_status="attached"
            messages = [{"role": "system", "content": config.system_prompt(context["tactics"])},
                        {"role": "user", "content": content}]
            with self._lock:
                job=self._jobs[analysis_id]
                if job["state"]=="cancelled": return copy.deepcopy(job)
                if not self._current(job): return self._finish(analysis_id,"stale",started)
                job.update(sources=sources,source_gaps=gaps,tactics=context["tactics"],
                           image_status=image_status,input_hash=hashlib.sha256(
                    json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest())
                self._persist(job)
            llm=wait_call(lambda:client.chat(messages,temperature=0,thinking={"type":"disabled"},
                    max_tokens=job["settings"]["max_tokens"],timeout=self.timeout_s,deadline=deadline,cancel=self._cancels[analysis_id]),deadline-time.monotonic())
            # Do not mutate terminal/cancelled jobs even if a request eventually returns.
            if self.snapshot(analysis_id)["state"]=="cancelled": return self.snapshot(analysis_id)
            metadata={"usage":llm.usage,"cost":llm.cost,"model":llm.model,"finish_reason":llm.finish_reason,
                      "attempts":llm.attempts,"raw_response":re.sub(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{6,}","sk-***",llm.text)}
            if llm.finish_reason=="content_filter":
                return self._finish(analysis_id,"failed",started,error={"code":"model_refusal","message":"模型未提供此次分析，可转人工记录。"},
                                    summary="模型未提供建议；原局面保留，可手工记录实际操作。",**metadata)
            if not llm.ok or llm.finish_reason=="length":
                error=model_error(llm,job["settings"]["max_tokens"])
                if local:
                    error["message"] = {
                        "network_error":"连接不到本地模型。请按《本地模型部署与训练指南》第 1 节启动 llama-server，确认 18080 端口就绪后重试。",
                        "output_limit":"本地模型输出达到长度上限。",
                        "timeout":"本地模型响应超时。",
                    }.get(error["code"], "本地模型请求失败：" + (llm.error or {}).get("message", error["code"]))
                    error["action"] = "查看本地 llama-server 的状态和日志。"
                return self._finish(analysis_id,"timeout" if error["code"]=="timeout" else "failed",started,
                                    error=error,summary=error["message"],**metadata)
            try: proposal=parse_proposal(llm.text)
            except (ValueError,TypeError,AttributeError) as exc:
                return self._finish(analysis_id,"failed",started,error={"code":"invalid_proposal","message":str(exc)},
                                    summary="分析返回格式不符合要求，未采用建议。",**metadata)
            check=adapter.check(proposal,payload,sources,tactics=context["tactics"])
            notes = hit_summary(check)
            if check["basic_ok"]:
                notes += tactical_summary(payload, context["tactics"], sources, check["reason_check"]["estimate"],
                                          selected=proposal["card_index"])
            if not check["ok"]:
                prefix = "动作通过基础检查，但理由未通过核对：" if check["basic_ok"] else "建议未通过程序检查："
                return self._finish(analysis_id,"blocked",started,candidate=proposal,check=check,proposal=None,
                    summary=prefix+"；".join(check["errors"])+notes,**metadata)
            summary = proposal_summary(proposal, payload) + notes
            warnings = check["warnings"] + proposal["cautions"]
            summary += "\n\n提醒：" + "；".join(note.rstrip("。") for note in warnings) + "。"
            return self._finish(analysis_id,"abstained" if proposal["action"]=="abstain" else "succeeded",started,
                                proposal=proposal,candidate=proposal,check=check,summary=summary,**metadata)
        except TimeoutError:
            return self._finish(analysis_id,"timeout",started,summary="分析等待超时，可重新分析或转人工处理。",
                                error={"code":"timeout","message":"分析等待时间已到，不采用迟到结果"})
        except Exception:
            return self._finish(analysis_id,"failed",started,summary="分析未完成，请检查来源图片或本地资料；可回到核对页修改。",
                                error={"code":"analysis_failed","message":"来源图片、资料读取或模型调用异常"})
