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
from ..capture import CaptureError
from ..ai.llm_client import LlmClient
from ..ai.llamacpp import LlamaCppTextClient
from ..analysis import config, sts2_experience
from ..analysis.sts2 import (CARD_SECTION, STATUS_SECTION, Sts2AnalysisAdapter, hit_summary,
                             model_sequence, parse_proposal, proposal_summary, tactical_summary)
from ..analysis.sts2_turn import decision_rules, remaining_turn, turn_lines, turn_options, wait_reason
from ..analysis.sts2_growth import hand_hypothesis, hand_note
from ..analysis.sts2_decision import check_sequence, end_damage_note, replan_feedback, segment_summary
from ..core.errors import ValidationError, StorageError
from ..knowledge.sts2_cards import REVISION, card_block, lookup
from ..vision.images import prepare_image
from ..vision.diagnostics import model_error
from .observation_service import timestamp


MAX_SOURCES = 16
MAX_SOURCE_CHARS = 3000


def _response(llm):
    return dict(usage=llm.usage, cost=llm.cost, model=llm.model, finish_reason=llm.finish_reason,
                attempts=llm.attempts, latency_ms=round(llm.latency_ms, 1),
                raw_response=re.sub(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{6,}", "sk-***", llm.text))


def _combined(first, second):
    """Keep separate requests in the trace and total the billing counters on the job."""
    result = dict(first)
    for k, v in second.items():
        old = first.get(k)
        if isinstance(v, dict) and isinstance(old, dict):
            result[k] = _combined(old, v)
        elif type(v) in (int, float) and type(old) in (int, float):
            result[k] = round(old + v, 8)
        else:
            result[k] = v
    return result


def _evaluate(llm, adapter, context, record):
    sequence = model_sequence(parse_proposal(llm.text))
    record["model_sequence"] = sequence
    candidate, proposal, check, plan, extra = check_sequence(adapter, context, sequence)
    record.update(extra)
    return candidate, proposal, check, plan


class AnalysisService:
    def __init__(self, observations, client=None, retriever=None, out_dir="data/analysis", timeout_s=config.TIMEOUT_S, local_client=None):
        self.observations=observations
        self.client=client if client is not None else LlmClient(model=config.MODEL, max_tokens=config.MAX_TOKENS)
        self.attach_image = True
        self.local_client = local_client if local_client is not None else LlamaCppTextClient()
        self.retriever=retriever
        self.out_dir=Path(out_dir); self.timeout_s=timeout_s
        if not math.isfinite(timeout_s) or timeout_s<=0: raise ValueError("分析等待时间必须大于0")
        self._jobs={}; self._lock=threading.RLock();self._cancels={}

    def start(self, observation_id, backend="cloud", *, automatic=False):
        if backend not in ("local", "cloud"):
            raise ValidationError("请选择本地或云端分析")
        client = self.local_client if backend == "local" else self.client
        if automatic:
            confirmed = self.observations.automatic_input(observation_id)
            hold = Sts2AnalysisAdapter().automatic_hold(confirmed["payload"], allow_empty=True)
            if hold:
                raise ValidationError(hold)
        else:
            confirmed = self.observations.confirmed_input(observation_id)
        # Cross-frame hand evidence is separate from the shared, current-frame rules.
        if backend == "local" and confirmed["game"] == "sts2" and confirmed["source"]["kind"] == "window":
            evidence = self.observations.hand_evidence(observation_id)
            if evidence:
                confirmed = {**confirmed, "hand_evidence": evidence}
        elif backend == "cloud" and "hand_evidence" in confirmed:
            confirmed = {k: v for k, v in confirmed.items() if k != "hand_evidence"}
        with self._lock:
            if any(j["state"] in ("queued","running") and j["observation_id"]==observation_id for j in self._jobs.values()):
                raise ValidationError("该局面已有分析任务，请等待或取消")
            job={"analysis_id":"analysis-"+uuid.uuid4().hex,"observation_id":observation_id,
                 "observation_revision":confirmed["revision"],"run_id":confirmed["run_id"],"game":confirmed["game"],
                 "state":"queued","created_at":timestamp(),"updated_at":timestamp(),"input":confirmed,
                 "backend":backend, "prompt_version":config.PROMPT_VERSION,"settings":{"model":getattr(client,"model",config.MODEL),"max_tokens":getattr(client,"max_tokens",config.MAX_TOKENS),
                 "thinking":"disabled" if getattr(client, "deepseek", True) else None,
                 "cloud_image_enabled":backend == "cloud" and self.attach_image,
                 "timeout_s":self.timeout_s},"sources":[],"proposal":None,
                 "candidate":None,"summary":"","check":None,"error":None,"usage":{},"cost":{},"elapsed_ms":0}
            if confirmed["game"] == "sts2":
                job["settings"]["experience_version"] = sts2_experience.VERSION
            if automatic:
                job.update(automatic=True, prompt_version=config.AUTOMATIC_VERSION)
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
                job.update(state="stale",proposal=None,turn_plan=None,summary="局面或决策经验版本已变化，旧建议已失效，请重新分析。")
                self._persist(job)
            return copy.deepcopy(job)

    def _current(self, job):
        # Restored history stays readable. Only a live suggestion can authorize play.
        if (not job.get("restored") and job.get("game") == "sts2"
                and job["settings"].get("experience_version") != sts2_experience.VERSION):
            return False
        try:
            if ("hand_evidence" in job["input"] and job["state"] in ("queued", "running")
                    and self.observations.hand_evidence(job["observation_id"]) != job["input"]["hand_evidence"]):
                return False
            if job.get("automatic"):
                if job["state"] in ("queued", "running"):
                    current = self.observations.automatic_input(job["observation_id"])
                    return current["revision"] == job["observation_revision"]
                current = self.observations.snapshot(job["observation_id"])
                return current["state"] == "review" and current["revision"] == job["observation_revision"]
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
        if not matches:raise ValidationError("该局面没有保存的分析，可点击分析本回合")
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
                state="stale"; values.update(proposal=None,turn_plan=None,summary="局面版本已变化，本次结果未采用，请确认后重新分析。")
            job.update(values,state=state,elapsed_ms=round((time.monotonic()-started)*1000,1),updated_at=timestamp())
            self._persist(job)
            return copy.deepcopy(job)

    def _sources(self, payload, *, gaps=None, automatic=False, hand_evidence=None):
        if self.retriever is None:
            from ..knowledge import Retriever
            self.retriever=Retriever(kb_dir=str(Path(__file__).resolve().parents[2]/"knowledge"))
        cards = [(c["name"].rstrip("+＋"), CARD_SECTION)
                 for c in payload["hand"] or [] if c.get("name")]
        enemies = [] if automatic else [(e["name"], "敌人 · 行动与出招规律")
                   for e in payload["enemies"] or [] if e.get("name")]
        statuses = [(s["name"], STATUS_SECTION)
                    for owner in [payload["player"], *(payload["enemies"] or [])]
                    for s in owner.get("statuses") or [] if s.get("name")]
        sources = []
        remaining = MAX_SOURCE_CHARS
        past = [(c["name"], CARD_SECTION) for e in (hand_evidence or {}).get("events", []) for c in e["removed"]]
        for name, section in dict.fromkeys(cards + enemies + statuses + past):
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

    def _decision_context(self, confirmed, adapter, *, automatic=False):
        payload = adapter.reviewed_payload(confirmed["payload"], confirmed.get("edits", []))
        if automatic and payload.get("tooltips"):
            # Unattributed overlays can contain advice from other programs.
            # Keep the original text for review, outside the decision prompt.
            payload = {**payload, "tooltips": [t for t in payload["tooltips"] if t["owner"] != "unknown"]}
        gaps = []
        evidence = confirmed.get("hand_evidence")
        sources = self._sources(payload, gaps=gaps, automatic=automatic, hand_evidence=evidence)
        rules = adapter.context(payload, sources)
        context = {"visual_observation": payload, "public_target_rules": rules, "knowledge": sources,
                   "tactics": adapter.tactics(payload, sources, rules)}
        hypothesis = hand_hypothesis(payload, evidence, sources)
        if hypothesis:
            context["tactics"]["同场推测"] = hypothesis
        context["tactics"].update(turn_options(context))
        context["public_target_rules"] = decision_rules(context)
        return context, gaps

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

    def _remaining_plan(self, previous_id, job, context, adapter):
        last = self.snapshot(previous_id)

        def window_source(item):
            source = item["input"]["source"]
            capture = source.get("capture") or {}
            return (source.get("backend"), source.get("model"), capture.get("hwnd"),
                    capture.get("pid"), capture.get("process"))

        if (not last.get("automatic") or last.get("restored") or last["state"] != "succeeded"
                or not last.get("turn_plan") or last["backend"] != job["backend"]
                or last["settings"].get("experience_version") != job["settings"].get("experience_version")
                or window_source(last) != window_source(job)
                or last["run_id"] != job["run_id"] or last["settings"]["model"] != job["settings"]["model"]):
            return None
        previous = last["input"]["payload"]
        original = {"visual_observation": previous, "knowledge": last["sources"], "tactics": last["tactics"],
                    "public_target_rules": adapter.context(previous, last["sources"])}
        return remaining_turn(original, last["turn_plan"], context)

    def _check_frame(self, analysis_id, started, current_check, *, candidate, check, **metadata):
        if self._cancels[analysis_id].is_set():
            return self.snapshot(analysis_id)
        if not self._current(self._jobs[analysis_id]):
            return self._finish(analysis_id, "stale", started, candidate=candidate, check=check, **metadata)
        if current_check is not None and not self._cancels[analysis_id].is_set():
            try:
                current = current_check()
            except (CaptureError, OSError) as exc:
                return self._finish(analysis_id, "failed", started, candidate=candidate, check=check,
                                    error={"code": getattr(exc, "code", "capture_failed"), "message": str(exc)},
                                    summary="未能复核游戏窗口，本次建议已撤下。", **metadata)
            if not current:
                return self._finish(analysis_id, "stale", started, candidate=candidate, check=check,
                                    hand_changed=True, summary="手牌、能量或血条已变化，未采用此前的建议。", **metadata)
        return None

    def _publish(self, analysis_id, started, current_check, *, proposal=None, candidate=None, check=None, plan, summary, **metadata):
        candidate = candidate or proposal
        stop = self._check_frame(analysis_id, started, current_check, candidate=candidate, check=check, **metadata)
        if stop:
            return stop
        state = "abstained" if proposal and proposal["action"] == "abstain" else "succeeded"
        return self._finish(analysis_id, state, started, proposal=proposal, candidate=candidate, check=check,
                            turn_plan=plan, summary=summary, **metadata)

    def run(self, analysis_id, *, current_check=None, pending_plan=None):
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
            automatic = bool(job.get("automatic"))
            context, gaps = self._decision_context(confirmed, adapter, automatic=automatic)
            payload, sources = context["visual_observation"], context["knowledge"]
            if not adapter.no_payable_cards(payload) and not any(r["card_source_id"] for r in context["public_target_rules"]):
                return self._finish(analysis_id,"insufficient",started,source_gaps=gaps,
                                    summary="资料库没有命中当前手牌，不能据此编造效果。可修改局面或转人工处理。")
            prompt = config.system_prompt(context["tactics"], automatic=automatic)
            content = []
            source=confirmed["source"]; path=source.get("image_path")
            image_status="confirmed_text_only" if local else "manual_or_unavailable"
            if automatic:
                image_status = "unreviewed_text_only"
            elif not job["settings"]["cloud_image_enabled"]:
                image_status = "confirmed_text_only"
            elif path and not local:
                frame=prepare_image(path)
                expected=(source.get("image") or {}).get("submitted_sha256")
                if expected and frame.sha256!=expected:
                    return self._finish(analysis_id,"failed",started,error={"code":"image_changed","message":"原始图片已被替换，请重新采集核对"},summary="来源图片哈希不一致，未请求分析。")
                content.append({"type":"image_url","image_url":{"url":frame.data_uri}})
                image_status="attached"
            with self._lock:
                job=self._jobs[analysis_id]
                if job["state"]=="cancelled": return copy.deepcopy(job)
                if not self._current(job): return self._finish(analysis_id,"stale",started)
                job.update(sources=sources,source_gaps=gaps,tactics=context["tactics"],
                           image_status=image_status,input_hash=hashlib.sha256(
                    json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest())
                self._persist(job)
            if automatic and pending_plan:
                plan = self._remaining_plan(pending_plan, job, context, adapter)
                if plan:
                    summary = ("本帧与原建议的中间局面吻合，已按当前牌位和目标核对剩余步骤。未再请求决策模型。\n"
                               + turn_lines(plan, payload, details=True))
                    if plan["boundary"]:
                        summary += "\n" + wait_reason(plan, payload) + "。等结算后再看本回合剩余操作。"
                    if end_note := end_damage_note(context["tactics"], plan):
                        summary += "\n" + end_note
                    rebound = plan.pop("rebound_sequence", None)
                    return self._publish(analysis_id, started, current_check, plan=plan, summary=summary,
                                         continued_from=pending_plan, attempts=0, model=None, model_sequence=rebound,
                                         check={"ok": True, "scope": "verified_remaining_steps"})
            trace = dict(system=prompt, rules=context["public_target_rules"], references="program")
            # Both models receive the same short comparison. Keep the local
            # projections and retrieval metadata out of both model requests.
            request_context, trace["experience"] = sts2_experience.for_request(context)
            text = json.dumps(request_context, ensure_ascii=False, separators=(",", ":"))
            content.insert(0, {"type": "text", "text": text})
            text_only = not local and not job["settings"]["cloud_image_enabled"]
            messages = [{"role": "system", "content": prompt},
                        {"role": "user", "content": text if text_only else content}]
            def request(items, retry_trace=None):
                options = {}
                if local and isinstance(client, LlamaCppTextClient):
                    options["decision_trace"] = trace if retry_trace is None else retry_trace
                if retry_trace is not None and isinstance(client, LlmClient):
                    options["retries"] = 0
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                return wait_call(lambda:client.chat(items, temperature=0, thinking={"type":"disabled"},
                    max_tokens=job["settings"]["max_tokens"], timeout=remaining, deadline=deadline,
                    cancel=self._cancels[analysis_id], **options), remaining)

            llm = request(messages)
            # Do not mutate terminal/cancelled jobs even if a request eventually returns.
            if self.snapshot(analysis_id)["state"]=="cancelled": return self.snapshot(analysis_id)
            metadata = dict(_response(llm), decision_trace=trace)
            if llm.finish_reason=="content_filter":
                return self._finish(analysis_id,"failed",started,error={"code":"model_refusal","message":"模型未提供此次分析，可转人工记录。"},
                                    summary="模型未提供建议；原局面保留，可手工记录实际操作。",**metadata)
            if not llm.ok or llm.finish_reason=="length":
                error=model_error(llm,job["settings"]["max_tokens"])
                if error["code"] == "output_limit" and not local:
                    details = error["details"]
                    error["message"] = (f"云端决策达到输出上限，未获得完整建议。共输出 {details['output_tokens']} 个词元，"
                                        f"其中推理占 {details['reasoning_tokens']} 个。")
                    error["action"] = "请核对分析模型的输出上限和思考设置。本次未采用任何步骤。"
                if local:
                    error["message"] = {
                        "network_error":"连接不到本地模型。请按《本地模型部署与训练指南》第 1 节启动 llama-server，确认 18080 端口就绪后重试。",
                        "output_limit":"本地模型输出达到长度上限。",
                        "timeout":"本地模型响应超时。",
                    }.get(error["code"], "本地模型请求失败：" + (llm.error or {}).get("message", error["code"]))
                    error["action"] = "查看本地 llama-server 的状态和日志。"
                return self._finish(analysis_id,"timeout" if error["code"]=="timeout" else "failed",started,
                                    error=error,summary=error["message"],**metadata)
            if llm.finish_reason != "stop":
                return self._finish(analysis_id, "failed", started, summary="未确认模型输出完整，未采用建议。",
                                    error={"code": "incomplete_decision", "message": "模型未正常收尾"}, **metadata)
            try:
                candidate, proposal, check, plan = _evaluate(llm, adapter, context, metadata)
            except (ValueError, TypeError, AttributeError) as exc:
                return self._finish(analysis_id,"failed",started,error={"code":"invalid_proposal","message":str(exc)},
                                    summary="分析返回格式不符合要求，未采用建议。",**metadata)
            if rejection := check.get("replan"):
                # The model has not authorized an executable full segment. Recheck
                # this exact frame before and after one independent replacement.
                stop = self._check_frame(analysis_id, started, current_check if automatic else None,
                                         candidate=candidate, check=check, **metadata)
                if stop:
                    return stop
                feedback = replan_feedback(context, metadata["model_sequence"], rejection)
                first = {k: v for k, v in metadata.items() if k != "decision_trace"}
                correction = dict(feedback=feedback, issue=rejection, original=first,
                                  original_check=check, original_plan=plan, selected="none")
                trace["correction"] = correction
                if self._cancels[analysis_id].is_set():
                    return self.snapshot(analysis_id)
                if not self._current(job):
                    return self._finish(analysis_id, "stale", started, **metadata)
                retry_text = json.dumps({**request_context, "重新决策": feedback},
                                        ensure_ascii=False, separators=(",", ":"))
                # Never upload the screenshot a second time. The reviewed
                # observation and the same rule text are authoritative.
                correction["system"] = config.correction_prompt(prompt, context["tactics"])
                retry_messages = [{"role": "system", "content": correction["system"]},
                                  {"role": "user", "content": retry_text}]
                # Keep the first decision for audit even if the user cancels
                # while the correction is pending. Never expose an interim plan.
                with self._lock:
                    if job["state"] == "cancelled":
                        return copy.deepcopy(job)
                    job["decision_trace"] = copy.deepcopy(trace)
                    self._persist(job)
                retry_trace = {}
                try:
                    retry = request(retry_messages, retry_trace)
                except TimeoutError:
                    correction.update(error="timeout")
                    metadata["attempts"] += 1
                    return self._finish(analysis_id, "timeout", started, summary="纠错等待超时，未采用建议。",
                                        error={"code":"timeout","message":"纠错请求超过本次分析的等待时间"}, **metadata)
                if self._cancels[analysis_id].is_set():
                    return self.snapshot(analysis_id)
                second = _response(retry)
                correction["reply"] = second
                if retry_trace.get("schema"):
                    correction["schema"] = retry_trace["schema"]
                revised = None
                if retry.model and llm.model and retry.model != llm.model:
                    correction["error"] = "model_changed"
                elif retry.ok and retry.finish_reason == "stop":
                    try:
                        revised = _evaluate(retry, adapter, context, second)
                    except (ValueError, TypeError, AttributeError):
                        correction["error"] = "invalid_proposal"
                else:
                    correction["error"] = (retry.error or {}).get("code") or retry.finish_reason or "incomplete"
                if revised:
                    correction["reply_check"] = revised[2]
                    correction["reply_plan"] = revised[3]
                # Use the second response as a unit. A new abstention or safety
                # refusal must never revive the original proposal.
                if revised and (revised[2].get("replan") or {}).get("code") == "card_counts":
                    # An ambiguous answer has no identifiable safe prefix. Do not
                    # resurrect the original if a move error led to this retry.
                    candidate, proposal, check, plan = revised
                    metadata = dict(second, decision_trace=trace)
                elif revised and not (revised[1] is None and revised[2].get("replan") and plan):
                    candidate, proposal, check, plan = revised
                    correction["selected"] = "reply"
                    metadata = dict(second, decision_trace=trace)
                elif plan and (revised or correction.get("error") in ("invalid_proposal", "length")):
                    correction["selected"] = "original_prefix"
                else:
                    proposal = plan = None
                for key in ("usage", "cost"):
                    metadata[key] = _combined(first[key], second[key])
                metadata["attempts"] = first["attempts"] + second["attempts"]
                if correction.get("error") in ("model_changed", "model_mismatch"):
                    return self._finish(analysis_id, "stale", started, summary="决策模型已变化，请重新分析。",
                                        **metadata)
                if correction.get("error") == "timeout":
                    return self._finish(analysis_id, "timeout", started, summary="纠错等待超时，未采用建议。",
                                        error={"code":"timeout","message":"纠错等待超时"}, **metadata)
                if correction["selected"] == "none" and not revised:
                    return self._finish(analysis_id, "failed", started, candidate=candidate, check=check,
                                        error={"code": correction.get("error") or "invalid_correction",
                                               "message": "纠错未获得可核对的回答"},
                                        summary="纠错未获得可核对的回答，未采用建议。", **metadata)
            if proposal is None:
                label = "重答的理由和动作仍有矛盾，未采用。" if (check.get("replan") or {}).get("code") == "card_counts" else "建议未通过程序检查："
                return self._finish(analysis_id,"blocked",started,candidate=candidate,check=check,proposal=None,
                    turn_plan=None, summary=label+"；".join(check["errors"]),**metadata)
            notes = hit_summary(check) + hand_note(context["tactics"].get("同场推测"))
            notes += tactical_summary(payload, context["tactics"], sources, check["reason_check"]["estimate"],
                                      selected=proposal["card_index"])
            summary = proposal_summary(proposal, payload)
            if plan:
                summary = "模型建议 · 每步从左重新数牌，敌人按原图编号\n" + turn_lines(plan, payload, details=True)
                if plan["boundary"]:
                    summary += "\n" + plan["boundary"] + "。"
                if plan.get("note"):
                    summary += "\n" + plan["note"]
                if plan.get("lethal_risk"):
                    summary += "\n按可见伤害与格挡估算，仍有致命风险。"
                if check.get("segment"):
                    summary += "\n" + segment_summary(check["segment"])
                if plan.get("continuation_check"):
                    summary += "\n只采用已核对的前段，结算后重新决策。"
                elif metadata.get("program_reason"):
                    if not check.get("segment") and not check.get("trigger_note"):
                        summary += "\n程序说明：" + proposal["reason"]
                    summary += "\n模型动作已完整采用，原理由及核对结果见「决策核对」。"
                else:
                    summary += "\n模型理由：" + proposal["reason"]
            if trigger := check.get("trigger_note"):
                summary += "\n触发说明：" + trigger
            if end_note := end_damage_note(context["tactics"], plan):
                summary += "\n" + end_note
            if correction := trace.get("correction"):
                pos = correction["issue"].get("first_unused")
                issue = f"原答第 {pos} 步未通过" if pos else "原答理由与动作中的出牌张数不一致"
                label = ("重答未能替代原建议，仅保留原答通过检查的前段。" if correction["selected"] == "original_prefix"
                         else "模型已从原局面重新决策一次。")
                summary = f"{issue}，{label}\n" + summary
            summary += notes
            if check["warnings"]:
                summary += "\n\n提醒：" + "；".join(note.rstrip("。") for note in check["warnings"]) + "。"
            return self._publish(analysis_id, started, current_check if automatic else None,
                                 proposal=proposal, candidate=candidate, check=check, plan=plan, summary=summary, **metadata)
        except TimeoutError:
            return self._finish(analysis_id,"timeout",started,summary="分析等待超时，可重新分析或转人工处理。",
                                error={"code":"timeout","message":"分析等待时间已到，不采用迟到结果"})
        except Exception:
            return self._finish(analysis_id,"failed",started,summary="分析未完成，请检查来源图片或本地资料；可回到核对页修改。",
                                error={"code":"analysis_failed","message":"来源图片、资料读取或模型调用异常"})
