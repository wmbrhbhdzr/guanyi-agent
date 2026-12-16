"""Conservative checks, not a combat simulator or full legality oracle."""

import json
import re
from pathlib import Path

from ..knowledge.sts2_cards import CARD_SECTION, card_rule, lookup
from ..vision.sts2_intents import intent_label, intent_parts
from .sts2_damage import calculation, check_hit_reason, check_untargeted_reason, estimate_hit
from .sts2_tactics import (card_effects, check_loss, check_payment, check_pressure,
                           loss_context, loss_notes, payment_context)

ROOT = Path(__file__).resolve().parents[2]
STATUS_SECTION = "机制 · 关键词与状态"


def _card_source_id(rule, sources):
    """A power can have the very same Chinese title and upstream ID as a card."""
    if not rule:
        return None
    titles = (rule["name"], f'【{rule["name"]}】{rule["id"]}')
    return next((s["id"] for s in sources if s.get("section") == CARD_SECTION
                 and s.get("title") in titles and s.get("text", "").strip()), None)


def _cost_error(card, energy):
    """Both the candidate list and the final check use the reviewed cost, not the base cost."""
    if card.get("cost_marked") is False:
        return "该牌无费用标记，不能按零费出牌"
    cost = card.get("cost")
    if type(energy) is not int or (type(cost) is int and cost > energy):
        return "费用超过当前能量或能量未知"
    if type(cost) is not int and cost != "X":
        return "该牌当前费用未知"
    return None


def _source_name(source):
    return source["title"].removeprefix("【").split("】", 1)[0]


def parse_proposal(text):
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    if fence: text = fence.group(1)
    def unique(pairs):
        out = {}
        for key,value in pairs:
            if key in out: raise ValueError("重复字段")
            out[key]=value
        return out
    value = json.loads(text, object_pairs_hook=unique)
    keys = {"action", "card_index", "target_index", "reason", "evidence", "citations", "cautions"}
    if not isinstance(value, dict) or set(value) != keys: raise ValueError("建议字段不完整")
    if value["action"] not in ("play_card", "end_turn", "abstain"): raise ValueError("动作类型不支持")
    for key in ("card_index", "target_index"):
        if value[key] is not None and (type(value[key]) is not int or value[key] < 0): raise ValueError("动作索引不正确")
    if not isinstance(value["reason"], str) or not 1 <= len(value["reason"]) <= 1800: raise ValueError("缺少建议理由")
    for key in ("evidence", "citations", "cautions"):
        if not isinstance(value[key], list) or len(value[key]) > 20 or any(not isinstance(x,str) or not 1<=len(x)<=500 for x in value[key]):
            raise ValueError("依据/引用/提醒格式错误")
    return value


def known_path(payload, path):
    if not path.startswith("payload."): return False
    if not re.fullmatch(r"payload(?:\.[A-Za-z_][A-Za-z0-9_]*|\.\d+|\[\d+\])+",path):return False
    path=re.sub(r"\[(\d+)\]",r".\1",path)
    current = payload
    try:
        for key in path.split(".")[1:]:
            current = current[int(key)] if isinstance(current,list) and key.isdigit() else current[key]
        return current is not None
    except (KeyError, IndexError, TypeError, ValueError): return False


class Sts2AnalysisAdapter:
    def reviewed_payload(self, payload, edits):
        """Drop resolved recognition notes from model input only."""
        paths = [e.get("path") or [] for e in edits]
        notes = payload.get("uncertainties", [])
        if not paths or any(p[:1] == ["uncertainties"] for p in paths):
            return payload
        statuses = payload["player"].get("statuses") or []
        names_reviewed = (any(p[:2] == ["player", "statuses"] and p[-1] == "name" for p in paths)
                          and statuses and all(s.get("name") for s in statuses))
        hand = payload.get("hand") or []
        reviewed_cards = {hand[p[1]]["name"] for p in paths
                          if len(p) == 3 and p[0] == "hand" and type(p[1]) is int and 0 <= p[1] < len(hand)
                          and (p[2] == "upgraded" or (p[2] == "cost" and hand[p[1]].get("cost_marked") is False))}
        resolved = set()
        for note in notes:
            if names_reviewed and re.fullmatch(r"玩家[^，。；]*状态图标名称未知[。]?", note):
                resolved.add(note)
            match = re.fullmatch(r"手牌[“「](.+?)[”」]的升级状态无法确定[。]?", note)
            if match and match[1] in reviewed_cards and all(
                c.get("upgraded") is not None or c.get("cost_marked") is False for c in hand if c.get("name") == match[1]
            ):
                resolved.add(note)
        return {**payload, "uncertainties": [n for n in notes if n not in resolved]}

    def __init__(self):
        items = json.loads((ROOT/"knowledge/visual/sts2/action_rules.json").read_text(encoding="utf-8"))
        self.rules = {r["name"]:r for r in items}

    def rule_for(self, name):
        name = (name or "").rstrip("+＋")
        if name in self.rules:
            return self.rules[name]
        card = lookup(name)
        return card_rule(card) if card else None

    @staticmethod
    def requires_enemy_target(rule):
        """Whether the player must select one enemy; None means the rule is unknown."""
        target = (rule or {}).get("target")
        if target == "AnyEnemy":
            return True
        if target in ("Self", "AllEnemies", "None", "RandomEnemy"):
            return False
        return None

    @staticmethod
    def unplayable(card, rule):
        return (card.get("playable") is False or (rule or {}).get("unplayable", False)
                or "不能被打出" in card.get("keywords", []))

    def context(self, payload, sources=None):
        """Inspect target rules alone, or bind every playable slot to the supplied card text."""
        enemies = [i for i, enemy in enumerate(payload.get("enemies") or [])
                   if enemy.get("hp") is not None and enemy["hp"] > 0]
        result = []
        for index, card in enumerate(payload["hand"] or []):
            rule = self.rule_for(card["name"])
            required = self.requires_enemy_target(rule)
            blocked = self.unplayable(card, rule)
            options = []
            if not blocked and required is not None and not _cost_error(card, payload["player"].get("energy")):
                options = enemies if required else [None]
            entry = {**(rule or {}), "card_index": index, "name": card["name"],
                     "unplayable": blocked, "requires_enemy_target": required,
                     "allowed_target_indices": options}
            if sources is not None:
                entry.pop("source", None)  # Don't repeat an API URL for each copy in hand.
                entry["card_source_id"] = _card_source_id(rule, sources)
                if not entry["card_source_id"]:
                    entry["allowed_target_indices"] = []
            if required and sources and entry["allowed_target_indices"]:
                for target in options:
                    hit = estimate_hit(payload, index, target, rule, sources)
                    if hit:
                        entry.setdefault("single_hits", []).append({
                            "target_index": target, "calculation": calculation(hit), "citations": hit["citations"]})
            result.append(entry)
        return result

    @staticmethod
    def tactics(payload, sources, rules):
        """Confirmed attack pressure and available block, not a damage forecast."""
        enemies = payload["enemies"] or []
        attacks = {}
        attack_paths = []
        incomplete = False
        labels = [None] * len(enemies)
        for i, enemy in enumerate(enemies):
            if enemy.get("hp") == 0:
                continue
            parts = intent_parts(enemy)
            labels[i] = intent_label(parts)
            if not parts or any(p["kind"] == "other" or ("count" in p and p["count"] is None) for p in parts):
                incomplete = True
            strikes = [p for p in parts if p["kind"] == "attack"]
            if strikes:
                attack_paths.append(f"payload.enemies[{i}].intent")
                damage, hits = strikes[0]["damage"], strikes[0]["hits"]
                if len(strikes) == 1 and "text" not in strikes[0] and type(damage) is int and type(hits) is int:
                    attacks[i] = damage * hits
                else:
                    incomplete = True
        player = payload["player"]
        focus = payment_context(payload, rules)
        if not any(rule["allowed_target_indices"] for rule in rules):
            # Missing rules or an unread cost are not proof that a turn is over.
            energy = player.get("energy")
            exhausted = (type(energy) is int and payload["hand"] is not None and all(
                rule["unplayable"] or (type(card.get("cost")) is int and card["cost"] > energy)
                for card, rule in zip(payload["hand"], rules)
            ))
            focus["allowed_actions"] = ["end_turn", "abstain"] if exhausted else ["abstain"]
            focus["手牌限制"] = ("若结束回合，reason只写：当前没有能在现有能量内打出的手牌。不要添加后续效果。" if exhausted
                                 else "没有依据充分的可选牌，仅暂缓建议，不能据此断定需要结束回合。")
        total = sum(attacks.values())
        effects = list(card_effects(payload, sources, rules))
        focus.update(loss_context(player, effects, total))
        if attack_paths:
            focus["攻击意图依据"] = attack_paths
        focus["当前意图"] = labels
        if incomplete:
            focus["部分意图或攻击数字未知"] = True
        if not attacks:
            return focus
        focus.update({"已知攻击意图合计": total, "当前格挡": player.get("block")})
        if len(enemies) > 1:
            focus["按敌人索引的攻击小计"] = [attacks.get(i) for i in range(len(enemies))]
        if player.get("block") is None or player["block"] >= total:
            return focus
        options = []
        for card, rule, effect in effects:
            if (rule.get("target") == "Self" and type(card.get("cost")) is int
                    and re.match(r"获得\d+点格挡", effect)):
                options.append({"card_index": rule["card_index"], "name": card["name"],
                                "card_source_id": rule["card_source_id"]})
        if options:
            focus["可考虑的格挡牌"] = options
        return focus

    def missing(self, payload):
        missing=[]
        if payload["scene"]!="combat": missing.append("当前不是已确认的战斗局面")
        for key in ("hp", "energy"):
            if payload["player"][key] is None: missing.append("玩家%s未知"%key)
        if payload["hand"] is None: missing.append("手牌区域未知")
        if payload["enemies"] is None or not payload["enemies"]: missing.append("敌人区域未知或没有敌人")
        return missing

    def _check_action(self, proposal, payload):
        errors=[]; warnings=["基础检查仅涉及索引、已知费用和目标，不保证打法最优或实际战斗结果。"]
        if proposal["action"]=="abstain":
            if proposal["card_index"] is not None or proposal["target_index"] is not None: errors.append("暂不给建议时索引必须为空")
        if proposal["action"]=="end_turn":
            if proposal["card_index"] is not None or proposal["target_index"] is not None: errors.append("结束回合不能指定卡牌或敌人")
            warnings.append("结束回合只是模型建议，程序没有证明手牌已无更好操作。")
        if proposal["action"]=="play_card":
            index=proposal["card_index"]; hand=payload["hand"] or []
            if type(index) is not int or not 0<=index<len(hand): errors.append("手牌索引越界")
            else:
                card=hand[index]; rule=self.rule_for(card["name"])
                if card["name"] is None: errors.append("该手牌名称未知")
                if self.unplayable(card, rule): errors.append("该牌标记为不能被打出")
                error = _cost_error(card, payload["player"]["energy"])
                if error: errors.append(error)
                elif card["cost"] == "X": warnings.append("X费用按当前能量变化，效果需玩家核对。")
                requires_target = self.requires_enemy_target(rule)
                if not rule: errors.append("当前资料未覆盖该牌的目标规则，暂不能通过检查")
                elif requires_target is True:
                    target=proposal["target_index"]; enemies=payload["enemies"] or []
                    if type(target) is not int or not 0<=target<len(enemies): errors.append("单体敌人目标缺失或越界")
                    elif enemies[target]["hp"] is None or enemies[target]["hp"]<=0: errors.append("目标血量未知或已为0")
                elif requires_target is False:
                    if proposal["target_index"] is not None: errors.append("该牌不应指定单体敌人")
                else: errors.append("当前未支持该牌的特殊目标类型")
        if any(card.get("upgraded") is None and card.get("cost_marked") is not False
               and not self.unplayable(card, self.rule_for(card["name"])) for card in payload["hand"] or []):
            warnings.append("有卡牌升级状态未知，不采用理由中的确定伤害、斩杀或剩余血量作为已验证结论。")
        return errors, warnings

    def check(self, proposal, payload, sources, *, tactics=None):
        action_errors, warnings = self._check_action(proposal, payload)
        limits = (tactics or {}).get("allowed_actions")
        if limits and proposal["action"] == "end_turn" and "end_turn" not in limits:
            action_errors.append("手牌信息不足，不能据此建议结束回合")
        reason_errors = []
        if not set(proposal["citations"]).issubset(s["id"] for s in sources):
            reason_errors.append("引用了本次未提供的资料")
        if any(not known_path(payload, path) for path in proposal["evidence"]):
            reason_errors.append("依据字段不存在或仍为未知")
        if proposal["action"] != "abstain":
            if not proposal["evidence"]:
                reason_errors.append("建议缺少可核对的观察依据")
            check_pressure(proposal, payload, reason_errors)

        hit = None
        uncited = []
        status = "not_applicable"
        if not action_errors and proposal["action"] == "play_card":
            index = proposal["card_index"]
            rule = self.rule_for(payload["hand"][index]["name"])
            if tactics is None:
                tactics = self.tactics(payload, sources, self.context(payload, sources))
            check_payment(proposal, payload, tactics, reason_errors, warnings)
            check_loss(proposal, tactics, reason_errors)
            ref = _card_source_id(rule, sources)
            if proposal["target_index"] is not None:
                hit = estimate_hit(payload, index, proposal["target_index"], rule, sources) if ref else None
                reason_errors.extend(check_hit_reason(proposal, hit))
                status = "conditional_estimate" if hit else "unavailable"
                if not hit:
                    warnings.append("当前牌或局面的单次伤害无法可靠估算，不据此判断斩杀。")
            else:
                reason_errors.extend(check_untargeted_reason(proposal))
            # A calculated hit already checks the full list, including the card.
            if not ref:
                reason_errors.append("本次未检索到该手牌的效果资料")
            elif not hit and ref not in proposal["citations"]:
                reason_errors.append("未引用所选手牌的效果资料：" + ref)
            # A name in prose isn't proof that the model used the effect. Flag
            # it for review without silently appending citations to the answer.
            for source in sources:
                if source.get("section") != STATUS_SECTION or source["id"] in proposal["citations"]:
                    continue
                name = _source_name(source)
                if name and name != rule["name"] and any(name in text for text in
                        [proposal["reason"], *proposal["cautions"]]):
                    uncited.append(source["id"])
                    warnings.append(f"提到「{name}」但未引用对应状态资料 {source['id']}，请核对该效果。")
        return {"ok": not action_errors and not reason_errors, "basic_ok": not action_errors,
                "errors": action_errors + reason_errors, "warnings": warnings,
                "scope": "basic_and_single_hit" if hit else "basic_checks_only",
                "reason_check": {"status": "blocked" if reason_errors else status,
                                 "errors": reason_errors, "estimate": hit, "uncited_statuses": uncited}}


def tactical_summary(payload, tactics, sources, hit=None, *, selected=None):
    """Separate program notes from model evidence, citations and estimates."""
    lines = []
    if "已知攻击意图合计" in tactics:
        block = tactics["当前格挡"]
        partial = "，另有未知项" if tactics.get("部分意图或攻击数字未知") else ""
        pressure = f"已知攻击意图合计 {tactics['已知攻击意图合计']}，当前格挡 {block if block is not None else '未知'}"
        amounts = tactics.get("按敌人索引的攻击小计", [])
        detail = "、".join(f"敌人{i}：{n}" for i, n in enumerate(amounts, 1) if n is not None)
        if detail:
            pressure += f"；攻击来源：{detail}"
        lines.append(f"{pressure}{partial}。意图不等于最终扣血。")
        if hit and hit["hp_after"] > 0:
            lines.append("按上述估算，目标仍有生命，不能据此排除本轮攻击。")
    lines.extend(loss_notes(payload, tactics, selected))
    # Show matching trigger text verbatim, not a name-based interpretation of
    # the counter. Only actual owners qualify, never cards still in hand.
    statuses = {_source_name(s): s for s in sources if s.get("section") == STATUS_SECTION}
    owners = [("玩家", payload["player"], "格挡")]
    owners.extend((f"敌人{i}", e, "受到|被攻击|反击") for i, e in enumerate(payload["enemies"] or [], 1)
                  if e.get("hp") != 0)
    notes = {}
    for label, owner, trigger in owners:
        for status in owner.get("statuses") or []:
            source = statuses.get(status.get("name"))
            if not source:
                continue
            effect = next((line.removeprefix("- 效果：") for line in source["text"].splitlines()
                           if line.startswith("- 效果：")), "")
            if not re.search(trigger, effect):
                continue
            amount = status.get("amount")
            value = f"，当前值 {amount}" if amount is not None else "，数值未知"
            note = f"「{status['name']}」{value}（{source['id']}）：{effect}"
            notes.setdefault(note, []).append(label)
    lines.extend("、".join(labels) + note for note, labels in notes.items())
    return "\n\n程序核对：\n" + "\n".join(lines) if lines else ""


def hit_summary(check):
    hit = check["reason_check"]["estimate"]
    if not hit:
        return ""
    return ("\n\n程序估算（第%d张 → 敌人%d，假设无其他修正）：" % (hit["card_index"]+1, hit["target_index"]+1)
            + calculation(hit) + " 依据：" + "、".join(hit["citations"]))


def proposal_summary(proposal, payload):
    if proposal["action"]=="abstain": action="暂不给出操作建议"
    elif proposal["action"]=="end_turn": action="考虑结束回合"
    else:
        index=proposal["card_index"]; action="建议使用第%d张【%s】"%(index+1,payload["hand"][index]["name"])
        if proposal["target_index"] is not None:
            target=proposal["target_index"]; action+=" → 敌人%d【%s】"%(target+1,payload["enemies"][target]["name"] or "名称未知")
    return action+"\n\n理由："+proposal["reason"]
