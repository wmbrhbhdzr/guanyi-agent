"""Conservative checks, not a combat simulator or full legality oracle."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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
                          if len(p) == 3 and p[0] == "hand" and p[2] == "upgraded"
                          and type(p[1]) is int and 0 <= p[1] < len(hand)}
        resolved = set()
        for note in notes:
            if names_reviewed and re.fullmatch(r"玩家[^，。；]*状态图标名称未知[。]?", note):
                resolved.add(note)
            match = re.fullmatch(r"手牌[“「](.+?)[”」]的升级状态无法确定[。]?", note)
            if match and match[1] in reviewed_cards and all(
                c.get("upgraded") is not None for c in hand if c.get("name") == match[1]
            ):
                resolved.add(note)
        return {**payload, "uncertainties": [n for n in notes if n not in resolved]}

    def __init__(self):
        items = json.loads((ROOT/"knowledge/visual/sts2/action_rules.json").read_text(encoding="utf-8"))
        self.rules = {r["name"]:r for r in items}

    def rule_for(self, name):
        return self.rules.get((name or "").rstrip("+＋"))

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

    def context(self, payload):
        """Public target rules indexed by hand slot, separate from observed pixel evidence."""
        enemies = [i for i, enemy in enumerate(payload.get("enemies") or [])
                   if enemy.get("hp") is not None and enemy["hp"] > 0]
        result = []
        for index, card in enumerate(payload["hand"] or []):
            rule = self.rule_for(card["name"])
            required = self.requires_enemy_target(rule)
            blocked = self.unplayable(card, rule)
            options = []
            if not blocked and required is not None:
                options = enemies if required else [None]
            result.append({**(rule or {}), "card_index": index, "name": card["name"],
                           "unplayable": blocked, "requires_enemy_target": required,
                           "allowed_target_indices": options})
        return result

    def missing(self, payload):
        missing=[]
        if payload["scene"]!="combat": missing.append("当前不是已确认的战斗局面")
        for key in ("hp", "energy"):
            if payload["player"][key] is None: missing.append("玩家%s未知"%key)
        if payload["hand"] is None: missing.append("手牌区域未知")
        if payload["enemies"] is None or not payload["enemies"]: missing.append("敌人区域未知或没有敌人")
        return missing

    def check(self, proposal, payload, sources):
        errors=[]; warnings=["仅检查索引、已知费用和基础目标规则，未模拟遗物、临时效果或战斗结果。"]
        if any(c not in {s["id"] for s in sources} for c in proposal["citations"]): errors.append("引用了本次未提供的资料")
        if any(not known_path(payload,p) for p in proposal["evidence"]): errors.append("依据字段不存在或仍为未知")
        if proposal["action"]=="abstain":
            if proposal["card_index"] is not None or proposal["target_index"] is not None: errors.append("暂不给建议时索引必须为空")
        elif not proposal["evidence"]: errors.append("建议缺少可核对的观察依据")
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
                cost=card["cost"]; energy=payload["player"]["energy"]
                if type(cost) is int:
                    if type(energy) is not int or cost>energy: errors.append("费用超过当前能量或能量未知")
                elif cost=="X": warnings.append("X费用按当前能量变化，效果需玩家核对。")
                else: errors.append("该牌当前费用未知")
                requires_target = self.requires_enemy_target(rule)
                if not rule: errors.append("当前资料未覆盖该牌的目标规则，暂不能通过检查")
                elif requires_target is True:
                    target=proposal["target_index"]; enemies=payload["enemies"] or []
                    if type(target) is not int or not 0<=target<len(enemies): errors.append("单体敌人目标缺失或越界")
                    elif enemies[target]["hp"] is None or enemies[target]["hp"]<=0: errors.append("目标血量未知或已为0")
                elif requires_target is False:
                    if proposal["target_index"] is not None: errors.append("该牌不应指定单体敌人")
                else: errors.append("当前未支持该牌的特殊目标类型")
        if any(card.get("upgraded") is None and card.get("playable") is not False and
               not (self.rule_for(card["name"]) or {}).get("unplayable", False) for card in payload["hand"] or []):
            warnings.append("有卡牌升级状态未知，不采用理由中的确定伤害、斩杀或剩余血量作为已验证结论。")
        return {"ok": not errors, "errors": errors, "warnings": warnings, "scope": "basic_checks_only"}


def proposal_summary(proposal, payload):
    if proposal["action"]=="abstain": action="暂不给出操作建议"
    elif proposal["action"]=="end_turn": action="考虑结束回合"
    else:
        index=proposal["card_index"]; action="建议使用第%d张【%s】"%(index+1,payload["hand"][index]["name"])
        if proposal["target_index"] is not None:
            target=proposal["target_index"]; action+=" → 敌人%d【%s】"%(target+1,payload["enemies"][target]["name"] or "名称未知")
    return action+"\n\n理由："+proposal["reason"]
