"""Conditional, single-hit calculations from the current STS2 observation."""

import re

from .sts2_tactics import effect_text


# Only these effects have been checked for a fixed, single hit with no other
# damage triggers. Never infer that a card is single-hit from its first number.
_SINGLE_HITS = {"ANGER", "STRIKE_IRONCLAD", "ASHEN_STRIKE"}
PILE_HIT = re.compile(r"造成(\d+)点伤害。你的消耗牌堆中每有一张牌，伤害增加(\d+)。")


def slow_damage(value, percent, resolved=0):
    """The red HUD counter already shows percent, e.g. 10 after one play."""
    return value * (100 + percent + 10 * resolved) / 100


def valid_slow(percent):
    return type(percent) is int and percent >= 0 and percent % 10 == 0


def _statuses(owner, understood):
    statuses = owner.get("statuses")
    if statuses is None:  # An unread bar is different from a confirmed empty bar.
        return None
    amounts = {}
    for status in statuses:
        name = status.get("name")
        if name not in understood or name in amounts:
            return None
        amounts[name] = status.get("amount")
    return amounts


def estimate_hit(payload, card_index, target_index, rule, sources):
    """Return a conditional estimate or None. Indices must already be legal."""
    card = payload["hand"][card_index]
    enemy = payload["enemies"][target_index]
    upgraded = card.get("upgraded")
    if rule["id"] not in _SINGLE_HITS or type(upgraded) is not bool:
        return None
    cost, energy = card.get("cost"), payload["player"].get("energy")
    if type(cost) is not int or type(energy) is not int or cost > energy:
        return None
    if not upgraded and card["name"].endswith(("+", "＋")):
        return None
    # Do not assume an order for block, caps and other modifiers.
    if not enemy.get("name") or enemy.get("block") != 0:
        return None
    player = _statuses(payload["player"], {"力量", "势不可当", "薪火之源", "荆棘", "昏眩"})
    target = _statuses(enemy, {"难以杀灭", "力量", "缓慢", "虚弱"})
    if player is None or target is None:
        return None

    # Bind to this request's actual knowledge chunks, never a fixed K number.
    by_title = {s.get("title"): s for s in sources}
    source = by_title.get(f'【{rule["name"]}】{rule["id"]}', {})
    line = effect_text(card, source.get("text", "")).replace(" ", "")
    detail = {}
    if rule["id"] == "ASHEN_STRIKE":
        count = payload["player"].get("exhaust_count")
        match = PILE_HIT.fullmatch(line)
        if not match or type(count) is not int or count < 0:
            return None
        detail.update(printed=int(match[1]), per_exhaust=int(match[2]), exhaust_count=count)
        base = int(match[1]) + count * int(match[2])
    else:
        match = re.fullmatch(r"造成([0-9]{1,4})点伤害。(?:将一张此牌的复制品加入你的弃牌堆。)?", line)
        if not match:
            return None
        base = int(match[1])
    required = {source["id"]}
    strength = player.get("力量", 0)
    if "力量" in player:
        source = by_title.get("【力量】STRENGTH", {})
        if type(strength) is not int or strength < 0:
            return None
        if "- 效果：按当前数值调整攻击牌造成的伤害值，正数增加，负数减少。" not in source.get("text", "").splitlines():
            return None
        required.add(source["id"])

    cap = target.get("难以杀灭")
    if "难以杀灭" in target:
        # Only the meaning is public. The cap itself is the confirmed counter,
        # not the monster's initial value in the knowledge base.
        source = by_title.get("【难以杀灭】HARD_TO_KILL", {})
        if (type(cap) is not int or cap <= 0 or
                "- 效果：单次伤害和生命减少均不超过该目标当前的上限。" not in source.get("text", "")):
            return None
        required.add(source["id"])

    before_cap = base + strength
    if "缓慢" in target:
        percent = target["缓慢"]
        source = by_title.get("【缓慢】SLOW", {})
        if (not valid_slow(percent)
                or "- 效果：你在本回合内每打出一张牌，该敌人本回合从攻击牌中受到的伤害增加10%。"
                not in source.get("text", "").splitlines()):
            return None
        detail["slow_percent"] = percent
        before_cap = int(slow_damage(before_cap, percent))
        required.add(source["id"])
    damage = min(before_cap, cap) if cap is not None else before_cap
    hp = enemy["hp"]
    loss = min(damage, hp)
    citations = [s["id"] for s in sources if s["id"] in required]
    return {**detail, "card_index": card_index, "target_index": target_index, "citations": citations,
            "base": base, "player_strength": strength, "before_cap": before_cap, "cap": cap,
            "damage": damage, "block": enemy["block"], "hp_before": hp, "hp_loss": loss, "hp_after": hp - loss}


def calculation(hit):
    text = ("牌面{printed}＋消耗牌堆{exhaust_count}张×{per_exhaust}＝{base}".format(**hit)
            if "exhaust_count" in hit else f"基础{hit['base']}")
    if "exhaust_count" not in hit or hit["player_strength"]:
        text += f"＋玩家力量{hit['player_strength']}＝{hit['base'] + hit['player_strength']}"
    if "slow_percent" in hit:
        text += "，缓慢加成{slow_percent}%，取整后{before_cap}".format(**hit)
    if hit["cap"] is not None:
        text += "，难以杀灭上限{cap}，单次伤害{damage}".format(**hit)
    return text + "；目标格挡{block}，现有{hp_before} HP，损失{hp_loss} HP，剩余{hp_after} HP。".format(**hit)


# Flag untrusted claims, not every mention of an enemy's health. This guard
# does not prove arbitrary prose. Only the program's own line is a calculation.
_MULTIPLIER = r"伤害(?:会|将|可|直接)?(?:翻倍|加倍|翻一倍)|(?:双倍|两倍|成倍)的?伤害"
_LETHAL = r"击杀|斩杀|秒杀|打死|消灭|致死|收割|清掉|(?:血量|生命|HP)(?:归零|清零|降为0)"
_OUTCOME = re.compile(
    rf"{_MULTIPLIER}|{_LETHAL}|"
    r"减伤|扣血|掉血|失去生命|(?:造成|打出|打掉|扣除|损失|失去|降至|降到|打到|将剩|还剩)\s*\d+\s*(?:点|血|HP)|"
    r"\d+\s*[+＋=＝×-]\s*\d+|\d+\s*点?伤害|(?:伤害|上限)\D{0,4}\d+|"
    r"(?:利用|借助|叠加|加上)[^，。；]*力量|力量(?:加成|增伤)|难以杀灭[^，。；]*(?:减|扣|抵消)", re.I)


# A counter can denote a duration, a cap or a trigger. Neither a matching
# citation nor a matching counter proves the HP loss from an indirect hit.
_NUMBER = r"[\d零一二三四五六七八九十百两]+"
_INDIRECT_OUTCOME = re.compile(
    rf"{_MULTIPLIER}|{_LETHAL}|(?:扣除|损失|失去)\s*{_NUMBER}\s*点?(?:血|生命|HP)|"
    rf"{_NUMBER}\s*点?\s*伤害|伤害(?:为|是|值为|：|:)\s*{_NUMBER}", re.I)


def check_untargeted_reason(proposal):
    if any(_INDIRECT_OUTCOME.search(text) for text in [proposal["reason"], *proposal["cautions"]]):
        return ["没有可核对的单体估算，不能从状态计数推断伤害数值、翻倍或斩杀"]
    return []


def check_hit_reason(proposal, hit, card_name):
    errors = []
    reason = proposal["reason"].strip()
    checked_reason = None
    if hit is not None:
        missing = [ref for ref in hit["citations"] if ref not in proposal["citations"]]
        if missing:
            errors.append("单次伤害依据缺少引用：" + "、".join(missing))
        if reason == calculation(hit):
            reason = ""
        elif match := re.search(r"造成\s*(\d+)\s*点伤害[。！.!]?$", reason):
            # Verify one direct hit, never the printed base or the HP lost.
            # Still check the rest of the explanation and every caution.
            prefix = reason[:match.start()].rstrip()
            if match[1] == str(hit["damage"]) and (not prefix or prefix.endswith(card_name)):
                reason = prefix
                checked_reason = f"按可见状态估算，{card_name}造成{hit['damage']}点伤害。"
        elif hit["hp_after"] == 0:
            # A tactical goal is reasonable here, not a guarantee of a kill.
            reason = re.sub(r"(?:优先|尝试|争取|有望)(?:击杀|斩杀)", "", reason)
    if any(_OUTCOME.search(text) for text in [reason, *proposal["cautions"]]):
        errors.append("理由含无法核对的伤害或斩杀推断，请以分步估算为准" if hit else
                      "升级、状态、格挡或规则依据不足，不能确认伤害或斩杀")
    return errors, checked_reason
