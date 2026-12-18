"""Conditional estimates from observed hand changes, never inputs to a lethal check."""

import re

from ..knowledge.sts2_cards import CARD_SECTION
from .sts2_tactics import effect_text


_THRASH = re.compile(r"造成(\d+)点伤害两次。消耗你的手牌中随机一张攻击牌，并将它的伤害添加给这张牌。")
_EXHAUST_ONE = re.compile(r"(?:造成|获得)\d+点(?:伤害|格挡)。随机消耗1张牌。")
_FIXED_ATTACK = re.compile(r"造成(\d+)点伤害。(?:将一张此牌的复制品加入你的弃牌堆。|给予\d+层(?:易伤|虚弱)。)?")


def _name(card):
    return card["name"].rstrip("+＋") + ("+" if card.get("upgraded") else "")


def _line(card, source):
    return effect_text(card, source["text"]).replace(" ", "")


def _candidate(event, cards):
    """Require a unique explanation among the two missing cards."""
    options = []
    for played, removed in (event["removed"], reversed(event["removed"])):
        if played["cost"] != event["energy"][0] - event["energy"][1]:
            continue
        first, second = cards.get(played["name"]), cards.get(removed["name"])
        if not first or not second:
            return None
        line, other = _line(played, first), _line(removed, second)
        growth = _THRASH.fullmatch(line)
        if not growth and not _EXHAUST_ONE.fullmatch(line):
            continue
        if growth and "类型 攻击" not in second["text"]:
            continue
        result = {"回合": event["turn"], "可能打出": _name(played), "可能消耗": _name(removed),
                  "能量": event["energy"], "消耗牌堆": event["exhaust"],
                  "规则": [first["id"], second["id"]]}
        if removed["copies"] > 1:
            result["同名副本无法区分"] = True
        if growth and (fixed := _FIXED_ATTACK.fullmatch(other)):
            result["每段增加候选"] = int(fixed[1])
        options.append(result)
    return options[0] if len(options) == 1 else None


def hand_hypothesis(payload, evidence, sources):
    """Use the live card's version and only the completed, prior exhausts."""
    if not evidence:
        return None
    cards = {s["title"].removeprefix("【").split("】", 1)[0]: s
             for s in sources if s["section"] == CARD_SECTION}
    candidates = [_candidate(e, cards) for e in evidence["events"]]
    changes = [c for c in candidates if c]
    now = [i for i, card in enumerate(payload["hand"] or [])
           if (card.get("name") or "").rstrip("+＋") == "痛殴"]
    if not now and not changes:
        return None
    info = {"消耗候选": changes[-3:]}
    if not now:
        return info
    source = cards.get("痛殴")
    if len(now) != 1 or evidence["multiple"]:
        info["未知原因"] = "同场出现多张痛殴，无法区分副本"
        return info
    card = payload["hand"][now[0]]
    version = _THRASH.fullmatch(_line(card, source)) if source else None
    growth = [c for c in changes if c["可能打出"].rstrip("+") == "痛殴"]
    if (not version or evidence["gap"] or None in candidates
            or any(c["可能打出"] != _name(card) or "每段增加候选" not in c for c in growth)
            or any(c["可能消耗"].rstrip("+") == "痛殴" for c in changes)):
        info["未知原因"] = "缺少连续消耗证据，或牌面版本、增量无法核对"
        return info
    initial = int(version[1])
    gain = sum(c["每段增加候选"] for c in growth)
    info["痛殴"] = {"card_index": now[0], "初始每段": initial, "推测累计增加": gain,
                    "估计每段": initial + gain, "段数": 2, "规则": source["id"],
                    "条件": "假设同一张牌、没有漏步且按被消耗攻击牌的固定牌面值累加，未计其他修正"}
    return info


def hand_note(info):
    if not info:
        return ""
    notes = []
    for event in info["消耗候选"]:
        note = f'第{event["回合"]}回合可能由{event["可能打出"]}消耗了{event["可能消耗"]}'
        if event.get("同名副本无法区分"):
            note += "，无法区分同名副本"
        if "每段增加候选" in event:
            note += f'，若成立则之后每段增加 {event["每段增加候选"]}'
        notes.append(note + "。")
    if hit := info.get("痛殴"):
        notes.append(f'{hit["条件"]}。痛殴每段 {hit["初始每段"]}＋{hit["推测累计增加"]}'
                     f'＝{hit["估计每段"]}，共两段。先攻击，再结算新的随机消耗。')
    elif "未知原因" in info:
        notes.append(f'{info["未知原因"]}，痛殴当前伤害未知。')
    return "\n\n本机同场推测（未经核对）\n" + "\n".join(notes)
