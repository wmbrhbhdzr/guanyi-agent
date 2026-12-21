"""Conservative checks, not a combat simulator or full legality oracle."""

import json
import re
from pathlib import Path

from ..knowledge.sts2_cards import CARD_SECTION, card_rule, lookup
from ..vision.sts2_intents import intent_label, intent_parts
from .sts2_damage import assess_hit, calculation, check_hit_reason, check_untargeted_reason, estimate_hit
from .sts2_tactics import (attacking, card_effects, check_loss, check_payment, check_pressure,
                           held_damage_context, loss_context, loss_notes, payment_context)

ROOT = Path(__file__).resolve().parents[2]
STATUS_SECTION = "机制 · 关键词与状态"
FINISHES = ("end_turn", "wait", "abstain")
SETTLEMENTS = ("fixed", "random", "draw", "choice", "unknown")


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


def _no_payable_cards(payload, rules):
    """Use explicit play restrictions and current prices, not missing targets or references."""
    hand, energy = payload.get("hand"), payload["player"].get("energy")
    if not isinstance(hand, list) or len(hand) != len(rules) or type(energy) is not int or energy < 0:
        return False
    for card, rule in zip(hand, rules):
        if not card.get("name"):
            return False
        if rule["unplayable"]:
            continue
        cost = card.get("cost")
        if card.get("cost_marked") is False or type(cost) is not int or cost <= energy:
            return False
    return True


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
    if isinstance(value, dict) and "steps" in value:
        if (set(value) != {"steps", "finish", "reason"} or value["finish"] not in FINISHES
                or not isinstance(value["steps"], list) or len(value["steps"]) > 30
                or not isinstance(value["reason"], str) or len(value["reason"]) > 1800):
            raise ValueError("出牌步骤、收尾方式或理由格式不正确")
        if value["finish"] == "abstain" and value["steps"]:
            raise ValueError("暂缓不能同时指定出牌")
        if value["finish"] == "wait" and not value["steps"]:
            raise ValueError("没有可等待结算的动作，未授权结束回合")
        return value
    # Read earlier response formats without inferring any unreported actions.
    keys = {"action", "card_index", "target_index", "reason", "evidence", "citations", "cautions"}
    if not isinstance(value, dict) or set(value) not in (keys, keys | {"settlement", "continuation"}):
        raise ValueError("建议字段不完整")
    if "settlement" in value:
        follow = value["continuation"]
        if (value["settlement"] not in SETTLEMENTS or not isinstance(follow, list)
                or len(follow) > 29):
            raise ValueError("结算判断或后续步骤格式不正确")
        for step in follow:
            if (not isinstance(step, dict) or set(step) != {"card_index", "target_index", "settlement"}
                    or step["settlement"] not in SETTLEMENTS
                    or type(step["card_index"]) is not int or step["card_index"] < 0
                    or (step["target_index"] is not None and
                        (type(step["target_index"]) is not int or step["target_index"] < 0))):
                raise ValueError("后续动作格式不正确")
    if value["action"] not in ("play_card", "end_turn", "abstain"): raise ValueError("动作类型不支持")
    for key in ("card_index", "target_index"):
        if value[key] is not None and (type(value[key]) is not int or value[key] < 0): raise ValueError("动作索引不正确")
    if not isinstance(value["reason"], str) or not 1 <= len(value["reason"]) <= 1800: raise ValueError("缺少建议理由")
    for key in ("evidence", "citations", "cautions"):
        if not isinstance(value[key], list) or len(value[key]) > 20 or any(not isinstance(x,str) or not 1<=len(x)<=500 for x in value[key]):
            raise ValueError("依据/引用/提醒格式错误")
    return value


def model_sequence(reply):
    if "steps" in reply:
        return reply
    # Older clients can still send an opener. Missing continuation grants no pass.
    if reply["action"] != "play_card":
        if (reply["card_index"] is not None or reply["target_index"] is not None
                or reply.get("continuation")):
            raise ValueError("结束或暂缓不能同时指定出牌")
        return dict(steps=[], finish=reply["action"], reason=reply["reason"])
    moves = [dict(card_index=r["card_index"], target_index=r["target_index"])
             for r in [reply, *reply.get("continuation", [])]]
    return dict(steps=moves, finish="wait", reason=reply["reason"])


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
    def no_payable_cards(self, payload):
        return _no_payable_cards(payload, self.context(payload))

    def automatic_hold(self, payload, *, allow_empty=False):
        """Require a legible decision point, not a perfect reading of every field."""
        if payload.get("scene") != "combat":
            return "等待战斗画面"
        if not payload.get("turn") or (not payload.get("hand") and not (allow_empty and payload.get("hand") == [])):
            return "等待玩家回合和手牌就绪"
        player = payload["player"]
        if not player.get("hp") or player.get("energy") is None:
            return "玩家血量或能量不清，请重新采集"
        if player.get("block") is None and not self.no_payable_cards(payload):
            return "玩家格挡未读清，仍可能有牌可打，请重新识图"
        unclear = []
        for index, card in enumerate(payload["hand"], 1):
            if not card.get("name"):
                return f"第{index}张手牌名称不清，请移开遮挡后重试"
            if card.get("cost") is None and not self.unplayable(card, self.rule_for(card["name"])):
                unclear.append(index)
        if unclear and not any(r["allowed_target_indices"] for r in self.context(payload)):
            return f"第{unclear[0]}张手牌费用不清，暂无其他可确定的出牌"
        enemies = payload.get("enemies") or []
        if not enemies or not any(e.get("hp") for e in enemies):
            return "等待可辨认的敌方目标"
        for index, enemy in enumerate(enemies, 1):
            if enemy.get("hp") == 0:
                continue
            if enemy.get("hp") is None or enemy.get("block") is None:
                return f"敌人{index}血量或格挡不清"
            parts = intent_parts(enemy)
            strikes = [p for p in parts if p["kind"] == "attack"]
            if (not parts or any(p["kind"] == "other" for p in parts)
                    or any(p["damage"] is None or p["hits"] is None or "text" in p for p in strikes)
                    or (not strikes and any(enemy.get(k) is not None for k in ("intent_damage", "intent_hits")))):
                return f"敌人{index}意图或攻击数字不清"
        return None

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
                            "target_index": target, "calculation": calculation(hit), "hp_after": hit["hp_after"],
                            "citations": hit["citations"]})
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
        focus.update(held_damage_context(payload, rules, sources))
        unclear = [r["card_index"] for card, r in zip(payload["hand"] or [], rules)
                   if not r["unplayable"] and card.get("cost") is None]
        if unclear:
            focus["费用不明的牌位"] = unclear
            focus["手牌限制"] = "忽略费用不明的牌位，不推断费用，也不能据此结束回合。"
        if not any(rule["allowed_target_indices"] for rule in rules):
            # Missing rules or an unread cost are not proof that a turn is over.
            exhausted = _no_payable_cards(payload, rules)
            focus["allowed_actions"] = ["end_turn", "abstain"] if exhausted else ["abstain"]
            focus["手牌限制"] = ("当前没有能在现有能量内打出的手牌。" if exhausted
                                 else "没有依据充分的可选牌，仅暂缓建议，不能据此断定需要结束回合。")
        total = sum(attacks.values())
        effects = list(card_effects(payload, sources, rules))
        potential = total + focus.get("全部留手时已知伤害", 0)
        focus.update(loss_context(player, effects, potential))
        if attack_paths:
            focus["攻击意图依据"] = attack_paths
        focus["当前意图"] = labels
        if incomplete:
            focus["部分意图或攻击数字未知"] = True
        if not attacks and not potential:
            return focus
        focus["当前格挡"] = player.get("block")
        if attacks:
            focus["已知攻击意图合计"] = total
        if len(enemies) > 1:
            focus["按敌人索引的攻击小计"] = [attacks.get(i) for i in range(len(enemies))]
        if player.get("block") is None or player["block"] >= potential:
            return focus
        # An affordable, fully checked single hit can remove the only threat.
        # Do not apply this to unsupported triggers, multiple enemies or a
        # speculative history-based estimate.
        if (len(enemies) == 1 and not incomplete and player.get("hp")
                and total >= player["block"] + player["hp"]):
            finishers = [r["card_index"] for r in rules
                         if any(h["hp_after"] == 0 for h in r.get("single_hits", []))]
            if finishers:
                focus["可单击解围的牌位"] = finishers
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

    @staticmethod
    def reordered_opener(plan, sources, rules):
        """Keep a program-selected opener separate from the model's explanation."""
        first = plan["steps"][0]
        slot, target = first["card_index"], first["target_index"]
        citations = [first["source_id"]]
        evidence = [f"payload.hand[{slot}].name", "payload.player.energy"]
        if target is not None:
            evidence.append(f"payload.enemies[{target}].hp")
        if plan["order_check"].get("better_hit"):
            evidence.append(f"payload.hand[{slot}].cost")
            reason = ("先用一张牌解决当前目标，把另一击留给其他敌人。" if plan["order_check"]["redirect"]
                      else "保留原有防守，利用剩余能量加强这一击。")
        elif plan["order_check"].get("survival"):
            evidence.extend(["payload.player.hp", "payload.player.block", "payload.enemies"])
            reason = "原顺序预计无法存活，先用格挡保命。"
        elif plan["order_check"].get("single_play"):
            evidence.extend(["payload.player.statuses", "payload.player.hp", "payload.player.block", "payload.enemies"])
            citations.extend(s["id"] for s in sources if s.get("title") == "【昏眩】RINGING")
            reason = ("昏眩限制出牌，先用格挡保命。" if plan.get("block_gain")
                      else "昏眩限制出牌，优先处理威胁。")
        elif plan["order_check"].get("direct_clear"):
            evidence.extend([f"payload.hand[{slot}].cost", "payload.enemies"])
            reason = "按当前生命、格挡和状态估算，直接群攻就能处理全部目标。"
        elif plan["order_check"].get("upgrade"):
            if "upgrade_index" in first:
                index = first["upgrade_index"]
                citations.append(first["upgrade_source_id"])
                evidence.extend([f"payload.hand[{index}].name", f"payload.hand[{index}].upgraded"])
            reason = "先获得格挡并升级手牌，让本回合接下来的出牌受益。"
        elif plan["order_check"].get("discount"):
            last = plan["order_check"]["discount_slot"]
            evidence.extend([f"payload.hand[{slot}].cost", f"payload.hand[{last}].cost"])
            for hit in rules[slot].get("single_hits", []):
                if hit["target_index"] == target:
                    citations = list(hit["citations"])
            citations.append(rules[last]["card_source_id"])
            reason = ("先打攻击牌给群攻降费，腾出能量补格挡。" if "block_after" in plan["order_check"]
                      else "先打攻击牌给后续群攻降费，同样的能量能打出更多伤害。")
        else:
            status = plan["order_check"]["setup"]
            citations.extend(s["id"] for s in sources if s["section"] == STATUS_SECTION and _source_name(s) == status)
            setup = "施加易伤" if status == "易伤" else f"提升{status}"
            reason = ("先部署增益，让后续格挡受益。" if "block_after" in plan["order_check"]
                      else f"先{setup}，让后续攻击受益。")
        if target is not None:
            for hit in rules[slot].get("single_hits", []):
                if hit["target_index"] == target:
                    citations.extend(ref for ref in hit["citations"] if ref not in citations)
        return dict(action="play_card", card_index=slot, target_index=target, reason=reason,
                    cautions=[], evidence=evidence, citations=citations)

    def check(self, proposal, payload, sources, *, tactics=None, multi_step=False):
        action_errors, warnings = self._check_action(proposal, payload)
        if tactics is None and not action_errors and proposal["action"] != "abstain":
            from .sts2_turn import turn_options
            rules = self.context(payload, sources)
            tactics = self.tactics(payload, sources, rules)
            # Some archived checks have citation IDs only. Missing rule text
            # can never authorize a projection or supply an effect.
            knowledge = [s for s in sources if all(s.get(k) for k in ("id", "title", "section", "text"))]
            if knowledge:
                tactics.update(turn_options(dict(visual_observation=payload, knowledge=knowledge,
                                                 public_target_rules=rules, tactics=tactics)))
        limits = (tactics or {}).get("allowed_actions")
        if proposal["action"] == "play_card" and limits and "play_card" not in limits:
            action_errors.append("当前不具备推荐出牌的条件")
        if proposal["action"] == "end_turn" and ((limits and "end_turn" not in limits)
                                                  or (tactics or {}).get("费用不明的牌位")):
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
        checked_reason = None
        uncited = []
        status = "not_applicable"
        if proposal["action"] == "end_turn" and (tactics or {}).get("结束依据"):
            # The model can mistake an unnecessary payment for an unaffordable
            # one. Preserve its original wording in the candidate for review.
            checked_reason = "经程序核对，" + tactics["结束依据"]
            status = "surplus_energy"
        if not action_errors and proposal["action"] == "play_card":
            index = proposal["card_index"]
            rule = self.rule_for(payload["hand"][index]["name"])
            if not multi_step:
                check_payment(proposal, payload, tactics, reason_errors, warnings)
            check_loss(proposal, tactics, reason_errors)
            ref = _card_source_id(rule, sources)
            if multi_step:
                # Whole-segment claims are checked against the adopted projection.
                status = "segment"
            elif proposal["target_index"] is not None:
                target = proposal["target_index"]
                hit, gap = assess_hit(payload, index, target, rule, sources) if ref else (None, "缺少这张牌的效果资料")
                errors, checked_reason = check_hit_reason(
                    proposal, hit, payload["hand"][index]["name"], payload["enemies"][target], gap=gap)
                reason_errors.extend(errors)
                status = "conditional_estimate" if hit else "unavailable"
                if hit and not errors and "清场" in proposal["reason"]:
                    # A single hit says nothing about removing other targets.
                    checked_reason = (f"按本帧估算，这一击足以解决敌人{target+1}。"
                                      if not hit["hp_after"] else
                                      f"按本帧估算，敌人{target+1}受击后仍有 {hit['hp_after']} 点生命。")
                    if any(i != target and e.get("hp") for i, e in enumerate(payload["enemies"])):
                        checked_reason += "其他敌人仍需处理。"
                elif (hit and hit["hp_after"] and not errors and attacking(payload["enemies"][target])
                      and re.search(r"(?:减少|消除|化解|缓解)(?:当前)?(?:攻击压力|未覆盖来袭)", proposal["reason"])):
                    checked_reason = f"先压低敌人{target+1}的生命，这一击后仍需应对其攻击。"
                if not hit:
                    warnings.append("首步缺少独立的单击估算，不据此判断斩杀。")
            else:
                reason_errors.extend(check_untargeted_reason(proposal))
                if index in (tactics or {}).get("抽牌时触发的能力牌位", ()):
                    checked_reason = "地狱狂徒只在之后抽到名称含“打击”的牌时触发，目标随机。"
                    status = "on_draw_power"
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
                                 "checked_reason": checked_reason if not reason_errors else None,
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
    if uncertain := tactics.get("回合末伤害待核对牌位"):
        positions = "、".join(str(i+1) for i in uncertain)
        lines.append(f"原第 {positions} 张手牌的回合末伤害待核对，未计入合计。")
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
    effect = ""
    if hit.get("vulnerable_stacks") and hit["hp_after"]:
        effect = f"这一击结算后再给予 {hit['vulnerable_stacks']} 层易伤，后续攻击才享受加成。"
    return ("\n\n程序估算（第%d张 → 敌人%d，假设无其他修正）：" % (hit["card_index"]+1, hit["target_index"]+1)
            + calculation(hit) + effect + " 依据：" + "、".join(hit["citations"]))


def proposal_summary(proposal, payload):
    if proposal["action"]=="abstain": action="暂不给出操作建议"
    elif proposal["action"]=="end_turn": action="考虑结束回合"
    else:
        index=proposal["card_index"]; action="建议使用第%d张【%s】"%(index+1,payload["hand"][index]["name"])
        if proposal["target_index"] is not None:
            target=proposal["target_index"]; action+=" → 敌人%d【%s】"%(target+1,payload["enemies"][target]["name"] or "名称未知")
    return action+"\n\n理由："+proposal["reason"]
