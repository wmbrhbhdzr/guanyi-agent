"""Single-step tradeoffs from reviewed costs, intents and the current card text."""

import re

from ..knowledge.sts2_cards import CARD_SECTION
from ..vision.sts2_intents import intent_parts


def attacking(enemy):
    return enemy.get("hp") != 0 and any(p["kind"] == "attack" for p in intent_parts(enemy))


_PRESSURE = re.compile(r"攻击(?:意图|压力|威胁)|伤害意图|意图(?:[为是]?攻击|伤害)|"
                       r"(?:应对|抵挡|缓解|防御|即将|当前|来袭|敌方|敌人)的?攻击(?!牌|力)")
_INTENT_PATH = re.compile(r"payload\.enemies(?:\[(\d+)\]|\.(\d+))\.intent(?:_damage|_hits)?")
MISSING_ATTACK_EVIDENCE = "提到攻击压力，却没有引用实际攻击敌人的意图字段"
_NEGATION = re.compile(r"(?:没有|并非|不是|不能|无法|并未|不会|不可|未见|无|不)(?:任何|明确的?|保证|再)?$")


def _claims(proposal, pattern):
    """Catch explicit positive claims, not e.g. '无法继续出牌'."""
    for text in [proposal["reason"], *proposal["cautions"]]:
        for match in pattern.finditer(text):
            prefix = text[:match.start()]
            if pattern is _PRESSURE and re.search(r"(?:无|没有|未见)可见的?$|(?:无需|不必)为$", prefix):
                continue
            if not _NEGATION.search(prefix):
                return True
    return False


def check_pressure(proposal, payload, errors):
    """A real field can still belong to the wrong enemy. Don't invent missing evidence."""
    if not _claims(proposal, _PRESSURE):
        return
    attackers = {i for i, enemy in enumerate(payload["enemies"] or []) if attacking(enemy)}
    cited = set()
    for path in proposal["evidence"]:
        match = _INTENT_PATH.fullmatch(path)
        if match:
            cited.add(int(match[1] or match[2]))
    supported = attackers & cited
    if not supported:
        errors.append(MISSING_ATTACK_EVIDENCE)
    elif (proposal["target_index"] is not None and proposal["target_index"] not in supported
          and re.search(r"针对[^，。；]{0,25}(?:攻击|伤害)意图", proposal["reason"])):
        errors.append("理由针对所选目标的攻击意图，但攻击依据与该目标不符")


def payment_balance(player, card):
    """Only the payment, before card effects. X is not a fixed cost."""
    energy, cost = player.get("energy"), card.get("cost")
    if type(energy) is int and type(cost) is int and 0 <= cost <= energy:
        return energy - cost
    return None


def payment_context(payload, rules):
    balances = [payment_balance(payload["player"], card) if rule["allowed_target_indices"] else None
                for card, rule in zip(payload["hand"] or [], rules)]
    if 0 not in balances:
        return {}
    return {"仅付费后余能量（按手牌索引）": balances,
            "费用提醒": "余量为零时不要假设还能支付其他牌。"}


_RESERVE = re.compile(r"(?:保留|留出|剩余(?!能量不足以?(?:再|继续|支付|打出|出牌))|还剩|仍有|还有)"
                      r"(?:了|着|足够的?|部分|一些|可用的?|多余的?|[1-9]\d*点?)?能量")
_FOLLOW_UP = re.compile(r"(?:为|给)后续(?:出牌|操作|打牌)?(?:保留|留下|留出|腾出)(?:选择|空间|余地)|"
                        r"(?:还可|还能|仍可|仍能|可以继续|可继续|继续)(?:以)?(?:出牌|打牌|打出|使用其他牌)")


def check_payment(proposal, payload, tactics, errors, warnings):
    index = proposal["card_index"]
    card = payload["hand"][index]
    if payment_balance(payload["player"], card) != 0:
        return
    if card["cost"] > 0:
        warnings.append("按牌面费用支付后，当前能量用尽，未计回能或其他效果。")
    # A second playable free card is a real choice, not evidence of energy left.
    balances = tactics.get("仅付费后余能量（按手牌索引）", [])
    free = any(i != index and other.get("cost") == 0 and balance is not None
               for i, (other, balance) in enumerate(zip(payload["hand"], balances)))
    if _claims(proposal, _RESERVE) or (not free and _claims(proposal, _FOLLOW_UP)):
        errors.append("按当前费用支付后能量为零，现有依据不支持保留能量或继续出牌的说法")


def effect_text(card, text):
    """Use only the visible upgrade version of the retrieved card."""
    upgraded = card.get("upgraded")
    if type(upgraded) is not bool or (not upgraded and (card.get("name") or "").endswith(("+", "＋"))):
        return ""
    prefix = "- 升级后：" if upgraded else "- 效果："
    return next((line[len(prefix):] for line in text.splitlines() if line.startswith(prefix)), "")


_HELD_DAMAGE = re.compile(r"在你的回合结束时[，,]如果这张牌在你的手牌中[，,]你受到(\d+)点伤害。")


def held_damage(line):
    """Only damage, never direct HP loss or cards that have not been drawn yet."""
    match = _HELD_DAMAGE.fullmatch(line.replace(" ", ""))
    return int(match[1]) if match else None


def held_damage_context(payload, rules, sources):
    texts = {s["id"]: s["text"] for s in sources if s.get("section") == CARD_SECTION}
    rows, uncertain = [], []
    for card, rule in zip(payload["hand"] or [], rules):
        ref = rule.get("card_source_id")
        text = texts.get(ref, "")
        # Unplayable status cards often have no visible upgrade marker. Only
        # use a shared value if the source does not describe another edition.
        base = held_damage(effect_text({"upgraded": False}, text))
        upgraded = held_damage(effect_text({"upgraded": True}, text))
        if base is None and upgraded is None:
            continue
        damage = held_damage(effect_text(card, text))
        if card.get("upgraded") is None and not card["name"].endswith(("+", "＋")):
            if base == upgraded or not re.search(r"^- 升级(?:后)?：", text, re.M):
                damage = base
        if damage is None:
            uncertain.append(rule["card_index"])
            continue
        rows.append(dict(card_index=rule["card_index"], name=card["name"], damage=damage, source_id=ref))
    result = {}
    if rows:
        result["回合末留手伤害"] = rows
        result["全部留手时已知伤害"] = sum(row["damage"] for row in rows)
    if uncertain:
        result["回合末伤害待核对牌位"] = uncertain
    return result


def card_effects(payload, sources, rules):
    texts = {s["id"]: s["text"] for s in sources if s.get("section") == CARD_SECTION}
    for card, rule in zip(payload["hand"] or [], rules):
        if not rule["allowed_target_indices"]:
            continue
        effect = effect_text(card, texts.get(rule.get("card_source_id"), ""))
        if effect:
            yield card, rule, effect


def loss_context(player, effects, total):
    """Compare direct HP costs with pressure; neither simulates the end of turn."""
    hp, block = player.get("hp"), player.get("block")
    risks = []
    for _, rule, effect in effects:
        # Exclude enemy loss, conditional triggers, max HP changes and future turns.
        match = re.match(r"(?:你)?失去([1-9]\d{0,3})点生命(?:值)?。", effect)
        if not match or type(hp) is not int:
            continue
        loss = int(match[1])
        high = hp <= loss or (type(block) is int and total >= block + hp - loss)
        risks.append({"card_index": rule["card_index"], "card_source_id": rule["card_source_id"],
                      "自损": loss, "高风险": high})
    if not risks:
        return {}
    context = {"自损牌": risks}
    if any(r["高风险"] for r in risks):
        context["生存提醒"] = ("自损后生命可能不足以应对当前攻击意图，不等于必死。"
                              "选择高风险牌时注意生命代价。")
    return context


def check_loss(proposal, tactics, errors):
    selected = next((r for r in tactics.get("自损牌", []) if r["card_index"] == proposal["card_index"]), None)
    if not selected:
        return
    if any(re.search(r"(?:避免|避开|规避|无|没有|不会)(?:了)?(?:自损|自伤|损失生命)", text)
           for text in [proposal["reason"], *proposal["cautions"]]):
        errors.append("所选牌有直接生命代价，不能声称避免自损")
    elif selected["高风险"] and (
        "payload.player.hp" not in proposal["evidence"]
        or not re.search(r"自损|自伤|消耗生命|损失生命|生命代价", proposal["reason"])
        or not re.search(r"风险|危险|慎|承担|冒险", proposal["reason"])
    ):
        errors.append("所选牌有较高自损风险，理由需说明生命代价并引用当前玩家生命")


def loss_notes(payload, tactics, selected):
    for risk in tactics.get("自损牌", []):
        i = risk["card_index"]
        if i != selected and not risk["高风险"]:
            continue
        card = payload["hand"][i]
        note = (f"当前生命 {payload['player']['hp']}，若使用第{i+1}张【{card['name']}】，按牌面会自损 "
                f"{risk['自损']} 点生命（{risk['card_source_id']}）。")
        if risk["高风险"]:
            note += "仅按现有生命、格挡和已知攻击意图比较，自损风险高；不预测回合结果。"
        yield note
