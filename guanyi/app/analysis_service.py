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
from ..analysis import config
from ..analysis.sts2 import (CARD_SECTION, STATUS_SECTION, Sts2AnalysisAdapter, hit_summary,
                             parse_proposal, proposal_summary, tactical_summary)
from ..analysis.sts2_turn import build_turn, decision_rules, remaining_turn, turn_lines, turn_options, wait_reason
from ..analysis.sts2_growth import hand_hypothesis, hand_note
from ..analysis.sts2_options import checked_block_reason, first_action_note, first_action_options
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
        if backend == "local" and confirmed["game"] == "sts2" and confirmed["source"]["kind"] == "window":
            evidence = self.observations.hand_evidence(observation_id)
            if evidence:
                confirmed["hand_evidence"] = evidence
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
                job.update(state="stale",proposal=None,turn_plan=None,summary="局面已重新编辑，旧建议已失效，请确认新局面后重试。")
                self._persist(job)
            return copy.deepcopy(job)

    def _current(self, job):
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
                or window_source(last) != window_source(job)
                or last["run_id"] != job["run_id"] or last["settings"]["model"] != job["settings"]["model"]):
            return None
        previous = last["input"]["payload"]
        original = {"visual_observation": previous, "knowledge": last["sources"], "tactics": last["tactics"],
                    "public_target_rules": adapter.context(previous, last["sources"])}
        return remaining_turn(original, last["turn_plan"], context)

    def _publish(self, analysis_id, started, current_check, *, proposal=None, candidate=None, check=None, plan, summary, **metadata):
        candidate = candidate or proposal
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
            if automatic and adapter.no_payable_cards(payload):
                # No tactical choice remains. Still recheck the current frame and
                # publish a version-bound decision just like a model suggestion.
                empty = not payload["hand"]
                proposal = dict(action="end_turn", card_index=None, target_index=None,
                                reason="画面中手牌已空。" if empty else "当前能量下没有可打出的手牌。",
                                evidence=["payload.hand"] if empty else ["payload.hand", "payload.player.energy"],
                                citations=[], cautions=[])
                return self._publish(analysis_id, started, current_check, proposal=proposal, plan=None,
                                     check={"ok": True, "scope": "empty_hand" if empty else "no_payable_cards"},
                                     attempts=0, model=None,
                                     summary=proposal_summary(proposal, payload))
            context, gaps = self._decision_context(confirmed, adapter, automatic=automatic)
            payload, sources = context["visual_observation"], context["knowledge"]
            if not sources or (payload["hand"] and not any(r["card_source_id"] for r in context["public_target_rules"])):
                return self._finish(analysis_id,"insufficient",started,source_gaps=gaps,
                                    summary="资料库没有命中当前手牌，不能据此编造效果。可修改局面或转人工处理。")
            # Preserve the full checker and replay inputs. Only change what
            # the tested local model sees for eligible automatic decisions.
            options = (first_action_options(context) if automatic and local
                       and job["settings"]["model"] == "qwen3.5-4b" else None)
            prompt, request_context = options or (config.system_prompt(context["tactics"], automatic=automatic), context)
            content=[{"type":"text","text":json.dumps(request_context,ensure_ascii=False)}]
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
            # 纯文本云端服务可能只接受字符串，不能发送多模态的内容数组。
            text_only = not local and not job["settings"]["cloud_image_enabled"]
            messages = [{"role": "system", "content": prompt},
                        {"role": "user", "content": content[0]["text"] if text_only else content}]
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
                    return self._publish(analysis_id, started, current_check, plan=plan, summary=summary,
                                         continued_from=pending_plan, attempts=0, model=None,
                                         check={"ok": True, "scope": "verified_remaining_steps"})
            trace = dict(system=messages[0]["content"], rules=request_context["public_target_rules"])
            if options:
                trace.update(tactics=request_context["tactics"], options=request_context["本帧各首步试算"])
            trace_option = {"decision_trace": trace} if local and isinstance(client, LlamaCppTextClient) else {}
            def request(items):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                return wait_call(lambda:client.chat(items, temperature=0, thinking={"type":"disabled"},
                    max_tokens=job["settings"]["max_tokens"], timeout=remaining, deadline=deadline,
                    cancel=self._cancels[analysis_id], **trace_option), remaining)

            llm = request(messages)
            first_attempts = 0
            if (local and automatic and not options and llm.ok and llm.finish_reason == "stop"
                    and not self._cancels[analysis_id].is_set() and not context["tactics"].get("分段决策")
                    and not context["tactics"].get("allowed_actions")):
                try:
                    reply = parse_proposal(llm.text)
                except (ValueError, TypeError, AttributeError):
                    reply = None  # The normal parser below reports malformed responses.
                if (reply and reply["action"] == "abstain" and not reply["cautions"]
                        and reply["card_index"] is None and reply["target_index"] is None
                        and not any(c.isalnum() for c in reply["reason"])):
                    slots = trace.get("schema", {}).get("properties", {}).get("card_index", {}).get("enum")
                    choices = "、".join(f'{r["card_index"]}{r["name"]}' for r in trace["rules"]
                                       if r["allowed_target_indices"] and (slots is None or r["card_index"] in slots))
                    if choices and not self._cancels[analysis_id].is_set():
                        first_attempts = llm.attempts
                        trace["empty_abstention"] = dict(reason=reply["reason"], system=trace["system"], usage=llm.usage)
                        trace["system"] = prompt + f"\n当前可选的出牌索引与名称为 {choices}。比较能量与收益，只给首步。不能打出的牌不用考虑。"
                        llm = request([dict(messages[0], content=trace["system"]), *messages[1:]])
            # Do not mutate terminal/cancelled jobs even if a request eventually returns.
            if self.snapshot(analysis_id)["state"]=="cancelled": return self.snapshot(analysis_id)
            metadata={"decision_trace":trace,"usage":llm.usage,"cost":llm.cost,"model":llm.model,"finish_reason":llm.finish_reason,
                      "attempts":first_attempts+llm.attempts,"raw_response":re.sub(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{6,}","sk-***",llm.text)}
            if options:
                metadata["prompt_version"] = config.OPTIONS_VERSION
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
            candidate = proposal
            guard = None
            if not check["ok"] and check["basic_ok"]:
                hit = check["reason_check"]["estimate"]
                if hit:
                    # The action has its own verified damage calculation. Replace
                    # only the prose, then check the original evidence and IDs again.
                    effect = "并施加易伤" if hit.get("applies_vulnerable") and hit["hp_after"] else ""
                    guard = dict(candidate, reason=f"造成{hit['damage']}点伤害{effect}。")
                elif options:
                    guard = checked_block_reason(context, candidate, check)
            if guard:
                verified = adapter.check(guard, payload, sources, tactics=context["tactics"])
                if verified["ok"]:
                    metadata.update(candidate_check=check, program_reason=True)
                    proposal, check = guard, verified
            plan = build_turn(context, proposal) if check["ok"] else None
            if plan and plan.get("order_check") and any(
                    plan["steps"][0][k] != proposal[k] for k in ("card_index", "target_index")):
                # A new opener needs its own references and check. Never show
                # the original hit calculation or rationale for a different card.
                metadata.setdefault("candidate_check", check)
                proposal = adapter.reordered_opener(plan, sources, context["public_target_rules"])
                check = adapter.check(proposal, payload, sources, tactics=context["tactics"])
            notes = hit_summary(check) + hand_note(context["tactics"].get("同场推测"))
            if check["basic_ok"]:
                notes += tactical_summary(payload, context["tactics"], sources, check["reason_check"]["estimate"],
                                          selected=proposal["card_index"])
            if not check["ok"]:
                prefix = "动作通过基础检查，但理由未通过核对：" if check["basic_ok"] else "建议未通过程序检查："
                return self._finish(analysis_id,"blocked",started,candidate=candidate,check=check,proposal=None,
                    summary=prefix+"；".join(check["errors"])+notes,**metadata)
            if "settlement" in candidate:
                # Keep the unverified continuation in the audit record only.
                # All views and decision records consume the checked plan.
                metadata["model_sequence"] = {"settlement": candidate.pop("settlement"),
                                              "continuation": candidate.pop("continuation")}
                # A replacement reason can make proposal a separate copy.
                proposal.pop("settlement", None)
                proposal.pop("continuation", None)
            if checked_reason := check["reason_check"]["checked_reason"]:
                # Publish the conditional estimate, not unrelated prose around the number.
                proposal = dict(proposal, reason=checked_reason)
            waiting = plan and plan["steps"][-1].get("wait_for")
            # Free-form prose can promise a follow-up despite the structured
            # stop. Retain it in the original proposal, outside the live plan.
            summary = notes if waiting else proposal_summary(proposal, payload) + notes
            if plan:
                sequence = turn_lines(plan, payload, details=True)
                if plan.get("play_limit"):
                    sequence += "\n昏眩，本回合只能打出一张牌。"
                    if plan.get("block_gain"):
                        sequence += f"预计获得 {plan['block_gain']} 点格挡。"
                    if plan.get("lethal_risk"):
                        sequence += "仍有致命风险。"
                    if plan["boundary"]:
                        sequence += plan["boundary"] + "。"
                elif waiting:
                    sequence += "\n" + wait_reason(plan, payload) + "。等结算后再看本回合剩余操作。"
                elif plan.get("manual_reason"):
                    sequence += "\n" + plan["manual_reason"] + "。"
                elif plan["boundary"]:
                    prefix = "主方案" if plan.get("upgrade_alternative") else ""
                    sequence += "\n" + prefix + plan["boundary"] + "。请看结算后的画面再决定。"
                elif plan.get("note"):
                    sequence += "\n" + plan["note"]
                if plan.get("lethal_risk") and not plan.get("play_limit"):
                    sequence += "\n按可见攻击和格挡估算，仍有致命风险。"
                count = plan.get("model_steps", 0)
                method = (f"采用模型提出的前 {count} 步，程序逐步校验并按规则补全可确定的操作。" if count
                          else "首步由模型选择，后续按可见费用和规则推算。")
                order = plan.get("order_check") or {}
                if order.get("survival"):
                    method = (f"原顺序预计承受 {order['damage']} 点伤害，生命仅 {order['hp']}。"
                              f"程序复核后改用防守，预计总格挡 {order['block_after']}，剩余生命 {order['remaining']}。")
                elif order.get("better_hit"):
                    method = ("程序核对到后一次攻击单独就能解决目标，已把多余的一击转给另一名敌人。"
                              if order["redirect"] else "程序保留原有防守，用剩余能量换成更强的攻击。")
                    method += f"预计有效伤害从 {order['before']} 提高到 {order['after']} 点（含格挡）。"
                elif order.get("single_play"):
                    method = "程序按单张牌能减少的可见攻击压力重新选择，并复核费用、目标和引用。"
                elif plan.get("play_limit"):
                    method = "按昏眩限制，只保留模型首步。"
                elif order.get("direct_clear"):
                    method = "程序按当前费用单独试算了原计划的末张群攻牌，省去前面的操作。"
                elif order.get("upgrade"):
                    method = "程序先试算升级后的费用和效果，再把升级手牌提前。"
                elif order.get("discount"):
                    method = ("程序把攻击牌排在群攻前，利用降费保持总费用不变。"
                              f"预计有效伤害从 {order['before']} 到 {order['after']} 点（含格挡）。")
                    if "block_after" in order:
                        method += f"预计格挡从 {order['block_before']} 到 {order['block_after']} 点。"
                elif order:
                    method = (f"程序调整了出牌顺序。按可见状态估算，确定步骤的有效伤害从 {order['before']} 点"
                              f"提高到 {order['after']} 点（含格挡，超出剩余生命的部分不计）。")
                    if "block_after" in order:
                        damage = (f"有效伤害仍为 {order['after']}" if order["before"] == order["after"]
                                  else f"有效伤害从 {order['before']} 到 {order['after']}")
                        method = f"程序把增益提前，预计格挡从 {order['block_before']} 到 {order['block_after']}，{damage}。"
                guide = ("升级后按牌名出牌" if any(s.get("play_by_name") for s in plan["steps"])
                         else "每步从当时手牌左侧重新数")
                if any("upgrade_index" in step for step in plan["steps"]):
                    method += "升级目标由程序按当前手牌推算，需要手动选牌。"
                if options and not order:
                    timing = metadata.get("model_sequence", {}).get("settlement")
                    method += first_action_note(trace["options"], plan["steps"][0], timing)
                if metadata.get("program_reason"):
                    method += "模型原理由未采用，说明由程序根据当前局面和牌效核对。"
                raw_first = ""
                if order and candidate.get("card_index") != plan["steps"][0].get("card_index"):
                    original = candidate.get("card_index")
                    if type(original) is int and 0 <= original < len(payload["hand"]):
                        raw_first = f"模型原选第{original+1}张，复核后首步调整为第{plan['steps'][0]['card_index']+1}张。"
                summary = (f"本回合建议 · {guide}，敌人按原图编号\n" + sequence
                           + "\n" + raw_first + method
                           + ("" if waiting else "\n\n首步") + summary)
            warnings = check["warnings"] + ([] if waiting else proposal["cautions"])
            if warnings:
                summary += "\n\n提醒：" + "；".join(note.rstrip("。") for note in warnings) + "。"
            return self._publish(analysis_id, started, current_check if automatic else None,
                                 proposal=proposal, candidate=candidate, check=check, plan=plan, summary=summary, **metadata)
        except TimeoutError:
            return self._finish(analysis_id,"timeout",started,summary="分析等待超时，可重新分析或转人工处理。",
                                error={"code":"timeout","message":"分析等待时间已到，不采用迟到结果"})
        except Exception:
            return self._finish(analysis_id,"failed",started,summary="分析未完成，请检查来源图片或本地资料；可回到核对页修改。",
                                error={"code":"analysis_failed","message":"来源图片、资料读取或模型调用异常"})
