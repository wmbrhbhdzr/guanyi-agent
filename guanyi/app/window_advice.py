"""Select a readable window decision point and present the same advice in both views."""

from dataclasses import dataclass

from ..analysis import sts2_experience
from ..analysis.sts2 import Sts2AnalysisAdapter, proposal_summary
from ..analysis.sts2_decision import end_damage_note
from ..analysis.sts2_turn import turn_lines
from ..core.errors import UnreadFrame, ValidationError
from ..observation.contracts import adapter_for, extract_payload
from ..observation.sts2_tracking import boundary, enemy_rows
from ..vision.sts2_intents import intent_parts
from ..vision.status_counters import block_warnings
from .play_plan import automatic_actions, manual_choice


@dataclass(frozen=True)
class Tip:
    title: str
    detail: str = ""
    context: str = ""
    kind: str = "waiting"
    captured_at: str = ""
    compact: str = ""
    wait_for: str = ""
    retry_vision: bool = False
    auto_hold: str = ""


def position_label(payload):
    player = payload.get("player") or {}
    fields = [("回合", payload.get("turn")), ("生命", player.get("hp")),
              ("格挡", player.get("block")), ("能量", player.get("energy"))]
    if payload.get("hand"):
        fields.append(("手牌", len(payload["hand"])))
    return "  ·  ".join(f"{key} {value}" for key, value in fields if value is not None)


def between_battles(continuous):
    return Tip("等待新战斗", "进入战斗后会自动给出建议。" if continuous else "进入战斗后点“看本回合”或“连续建议”。",
               "上场建议已清空  ·  最小化会停止采集", kind="between")


def rejected_action(job):
    """Label a checked slot for diagnosis without promoting rejected prose or a changed opener."""
    if (job.get("state") != "blocked" or not (job.get("check") or {}).get("basic_ok")
            or job.get("candidate_check")):
        return ""
    candidate = job.get("candidate") or {}
    if candidate.get("action") == "end_turn":
        return "未采用 · 结束回合"
    payload = (job.get("input") or {}).get("payload") or {}
    hand, enemies = payload.get("hand") or [], payload.get("enemies") or []
    index, target = candidate.get("card_index"), candidate.get("target_index")
    if candidate.get("action") != "play_card" or type(index) is not int or not 0 <= index < len(hand):
        return ""
    label = f'未采用 · 第{index+1}张「{hand[index].get("name") or "名称未知"}」'
    if target is not None:
        if type(target) is not int or not 0 <= target < len(enemies):
            return ""
        label += f' → 敌人{target+1}「{enemies[target].get("name") or "名称未知"}」'
    return label


def job_tip(job, *, continuous=False):
    """Keep rejected prose out of live tips and never present history as live."""
    if job.get("restored"):
        return Tip("历史分析", "请重新采集当前画面")
    state = job["state"]
    payload = job["input"]["payload"]
    context = position_label(payload)
    if state == "succeeded" and (job.get("proposal") or (job.get("continued_from") and job.get("turn_plan"))):
        proposal = job.get("proposal")
        plan = job.get("turn_plan")
        first = plan["steps"][0] if plan else proposal
        action = turn_lines(plan, payload, compact=True) if plan else proposal_summary(proposal, payload).split("\n", 1)[0]
        compact = "考虑结束回合"
        if first["action"] == "play_card":
            i, target = first["card_index"], first["target_index"]
            compact = f'第{i+1}张 {payload["hand"][i]["name"]}'
            if target is not None:
                compact += f" → 敌人{target+1}"
            if "upgrade_index" in first:
                compact += f' → 升级{payload["hand"][first["upgrade_index"]]["name"]}'
            elif first.get("upgrade_all"):
                compact += " → 升级全部手牌"
        captured = job["input"]["source"].get("captured_at") or ""
        detail = proposal["reason"] if proposal else ""
        wait_for = ""
        if plan:
            detail = "每步从左重新数牌。" if len(plan["steps"]) > 1 else ""
            if len(payload["enemies"]) > 1:
                detail += "敌人按原图编号。"
            if any(s.get("play_by_name") for s in plan["steps"]):
                detail = "升级后按牌名出牌。"
            wait_for = plan["steps"][-1].get("wait_for", "") if plan["steps"] else ""
            if plan.get("play_limit"):
                detail = "昏眩限一张"
                if gain := plan.get("block_gain"):
                    detail += f" · 格挡 {gain}"
                if plan.get("lethal_risk"):
                    detail += " · 仍有致命风险"
                if plan["boundary"]:
                    detail += " · " + plan["boundary"]
            elif wait_for:
                follow = "结算后点“看本回合”" if job.get("automatic") else "结算后重新采集"
                if continuous:
                    follow = "结算后自动续算"
                detail = f'{plan["boundary"]}，{follow}。'
            elif plan.get("if_stunned"):
                detail = "结算后自动续算。" if continuous else "先确认敌人已眩晕。"
            elif plan.get("order_check", {}).get("direct_clear") and proposal:
                detail = proposal["reason"]
            elif plan.get("manual_reason"):
                detail = plan["manual_reason"] + "。"
            elif plan["boundary"] == "目标可能已清空":
                detail = "预计清场，等待游戏结算。"
            elif plan["boundary"]:
                detail = plan["boundary"] + ("，结算后自动续算。" if continuous else "，请重新采集。")
            elif plan.get("note") or plan.get("order_check"):
                detail += plan.get("note") or (proposal or {}).get("reason", "")
        if unused := (plan or {}).get("continuation_check"):
            detail = f"第 {unused['first_unused']} 步起未采用，{unused['reason']}。结算后重新决策。"
        info = (job.get("tactics") or {}).get("同场推测", {})
        if "未知原因" in info:
            detail += f'\n{info["未知原因"]}，痛殴伤害待核对。'
        elif "痛殴" in info:
            if not any("estimated_per_hit" in step for step in (plan or {}).get("steps", [])):
                detail += f'\n若为同一张痛殴，推测 {info["痛殴"]["估计每段"]}×2。'
        elif events := info.get("消耗候选"):
            event = events[-1]
            detail += f'\n同场推测，{event["可能打出"]}可能消耗了{event["可能消耗"]}。'
        elif any((c.get("name") or "").rstrip("+＋") == "痛殴" for c in payload.get("hand") or []):
            detail += "\n缺少同场依据，痛殴当前伤害待核对。"
        choice = manual_choice(job)
        hold = ""
        if choice:
            count, instruction = choice
            prefix = f"自动可先出 {count} 张。" if count else "首步需要选牌。"
            detail = prefix + instruction + "，再点“看本回合”。" + ("升级后按牌名出牌。" if "升级" in instruction else "")
            if not count:
                hold = "需要手动选牌"
        if (not hold and not job.get("restored") and job.get("game") == "sts2"
                and job["input"]["source"].get("kind") == "window" and (job.get("check") or {}).get("ok")):
            # Detect known refusals before enabling an action. A transient
            # reading error can still use the automatic re-capture budget.
            try:
                automatic_actions(job)
            except UnreadFrame:
                pass
            except ValueError as exc:
                hold, detail = "需要手动核对", str(exc)
        if not hold and (end_note := end_damage_note(job.get("tactics") or {}, plan, compact=True)):
            detail += "\n" + end_note
        if not hold and (plan or {}).get("exhaust_preview"):
            detail += "\n" + plan["exhaust_preview"]
        if not hold and (plan or {}).get("power_preview"):
            detail += "\n" + plan["power_preview"]
        if (plan or {}).get("lethal_risk") and not plan.get("play_limit"):
            detail = "仍有致命风险，请核对来袭和格挡。" + detail
        return Tip(action, detail.strip(), context, "suggestion", captured[11:19], compact, wait_for,
                   auto_hold=hold)
    if state == "blocked":
        check = job.get("check") or {}
        errors = check.get("errors") or []
        title = "建议理由未通过核对" if check.get("basic_ok") else "建议动作未通过核对"
        retry = "同一局面不重复分析，可点“重新识图”。" if continuous else "可点“看本回合”重试。"
        detail = "\n".join(filter(None, (rejected_action(job), errors[0] if errors else "可在主窗查看核对结果", retry)))
        return Tip(title, detail, context, "error")
    if state == "abstained":
        reason = (job.get("proposal") or {}).get("reason") or ""
        return Tip("模型暂未给出动作", reason if any(c.isalnum() for c in reason)
                   else "模型没有说明原因，可点“看本回合”重试。", context)
    labels = {"queued": "正在分析", "running": "正在分析", "cancelled": "分析已停止",
              "insufficient": "信息不足",
              "timeout": "分析超时", "failed": "分析失败", "stale": "局面已变化"}
    detail = (job.get("error") or {}).get("message") or job.get("summary", "").split("\n", 1)[0]
    return Tip(labels.get(state, "暂无法建议"), detail, context,
               "error" if state in ("failed", "timeout") else "waiting")


def _position(payload, adapter):
    """Compare gameplay, not differences in tooltip wording or evidence metadata."""
    def actor(row):
        result = dict(row)
        if row.get("statuses") is not None:
            result["statuses"] = [(s.get("name"), s.get("amount")) for s in row["statuses"]]
        if "intent" in row:
            result["intent"] = intent_parts(row) or row["intent"]
        return result

    hand = []
    for card in payload["hand"]:
        if card.get("cost") is None and adapter.unplayable(card, adapter.rule_for(card["name"])):
            # A non-playable curse may have a confirmed blank badge in only one frame.
            hand.append((card["name"], "unplayable", bool(card.get("upgraded"))))
        else:
            hand.append(card)
    return payload["turn"], actor(payload["player"]), hand, [actor(e) for e in payload["enemies"]]


def _limited_play_seen(before, now):
    """Require a new hand plus a changed resource or hit, never a suggested move."""
    if before["turn"] != now["turn"] or before["hand"] == now["hand"]:
        return False
    old, new = before["player"], now["player"]
    if (new["energy"] < old["energy"]
            or old["block"] is not None and new["block"] is not None and new["block"] > old["block"]):
        return True
    targets = [(e.get("hp"), e.get("block")) for e in before["enemies"]]
    return targets != [(e.get("hp"), e.get("block")) for e in now["enemies"]]


class WindowAdvice:
    """Serial desktop workflow. Only the last completed decision can be reused."""

    def __init__(self, observations, analyses):
        self.observations = observations
        self.analyses = analyses
        self.adapter = Sts2AnalysisAdapter()
        self.reset()

    def reset(self):
        self.key = self.analysis_id = self.pending_plan = None
        self.limited_turn = None
        self.observations.end_automatic()

    def _decision_version(self, backend):
        client = self.analyses.local_client if backend == "local" else self.analyses.client
        return backend, getattr(client, "model", None), sts2_experience.VERSION

    def version_matches(self, backend):
        return not self.key or self.key[-2] == self._decision_version(backend)

    def reading_hold(self, result, payload, *, allow_empty):
        """Only gaps that block this decision matter, not every recognition warning."""
        hold = self.adapter.automatic_hold(payload, allow_empty=allow_empty)
        gallery = result.get("icon_gallery") or {}
        if ((result.get("monster_gallery") or {}).get("alignment") == "ambiguous"
                or gallery.get("enemy_alignment") == "ambiguous"):
            expected = len(payload.get("enemies") or [])
            located = len(enemy_rows(result))
            if expected != located:
                return hold or f"识图读到 {expected} 名敌人，定位到 {located} 条敌人血条，请重新采集"
            return hold or "敌人和血条无法对应，请重新采集"
        if not hold and gallery.get("rows"):
            # automatic_hold already checked whether a missing player block matters.
            # Leave the original uncertainty and all shield contradictions intact.
            hold = next(block_warnings(payload, gallery, require_player_block=False), None)
        return hold

    def prepare(self, job, backend, *, continuous=False, allow_empty=False):
        if job["kind"] != "window_recognition" or job["state"] != "succeeded" or not job["adopted"]:
            raise ValidationError("当前没有可用的窗口识别结果")
        result = job["output"]
        context = job["context"]
        window = result.get("capture") or {}
        if not window or any(window.get(k) != context["window"].get(k) for k in ("hwnd", "pid", "process")):
            raise ValidationError("窗口已变化，请重新连接")
        if result.get("game_profile") != "sts2" or not result.get("observation"):
            self.reset()
            return "skip", Tip("等待 STS2 战斗画面", "可在主窗口选择游戏适配")
        payload, _ = extract_payload(result["observation"])
        adapter_for("sts2").validate(payload)
        if boundary(None, payload) == "exit":
            self.reset()
            return "skip", between_battles(continuous)
        hold = self.reading_hold(result, payload, allow_empty=allow_empty)
        if hold:
            self.reset()
            enemies = payload.get("enemies")
            defeated = payload["player"].get("hp") == 0 or (enemies and all(e.get("hp") == 0 for e in enemies))
            return "skip", Tip("暂不分析", hold, position_label(payload), retry_vision=not defeated)

        # Only variations in pixels/recognition notes can be ignored. Preserve slot order,
        # all dynamic fields, source backend and selected decision backend.
        key = (window["hwnd"], window["pid"], window["process"], context.get("run_id"),
               result.get("backend"), result.get("model"), backend,
               (result.get("battle_memory") or {}).get("battle_id"),
               self._decision_version(backend), _position(payload, self.adapter))
        # A recommendation does not spend the allowance. Only a fresh hand
        # change with a visible cost or effect can indicate a play this turn.
        scope = key[:-2] + (payload["turn"],)
        if continuous and self.limited_turn == scope:
            return "skip", Tip("等待下一回合", "昏眩限一张，手牌已变化。", position_label(payload))
        pending = None
        if continuous and self.analysis_id and self.key and key[:-1] == self.key[:-1]:
            last = self.analyses.snapshot(self.analysis_id)
            if last["state"] in ("succeeded", "abstained", "blocked") and not last.get("restored"):
                if ((last.get("tactics") or {}).get("本回合出牌上限") == 1
                        and _limited_play_seen(last["input"]["payload"], payload)):
                    self.reset()
                    self.limited_turn = scope
                    return "skip", Tip("等待下一回合", "昏眩限一张，手牌已变化。", position_label(payload))
                if key == self.key:
                    evidence = self.observations.memory.hand_evidence(result=result) if backend == "local" else None
                    if (last["input"].get("hand_evidence") == evidence
                            or (not evidence and not (last.get("tactics") or {}).get("同场推测", {}).get("痛殴"))):
                        return "reuse", last
                steps = (last.get("turn_plan") or {}).get("steps", [])
                if len(steps) > 1 and (steps[-1].get("wait_for") or steps[0].get("upgrade_all")):
                    pending = self.analysis_id

        self.reset()
        task = self.observations.create(result, run_id=context.get("run_id"), window_task_id=job["task_id"],
                                        captured_at=result.get("captured_at") or job["created_at"])
        self.key = key
        self.pending_plan = pending
        return "ready", task
