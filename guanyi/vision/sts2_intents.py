"""A derived, ordered view of STS2 intentions, never a second editable truth."""

import re

# Names used by the local icon reader. Keep its original spelling in the audit log.
ICON_LABELS = {
    "attack": "攻击", "buff": "增益", "defend": "防守", "card_debuff": "卡牌减益",
    "debuff": "减益", "escape": "逃跑", "stun": "眩晕", "sleep": "睡眠", "summon": "召唤",
}
_LABELS = {**ICON_LABELS, "defend": "防御", "status_card": "添加状态牌"}
_KINDS = {label: kind for kind, label in ICON_LABELS.items()}
_KINDS["防御"] = "defend"
_KINDS["沉睡"] = "sleep"
# A shape alone is NOT its meaning. Require the accompanying explicit label.
_DESCRIPTIONS = {("蓝色向上箭头", "增益"), ("红色向下箭头", "减益"),
                 ("盾牌", "防守"), ("盾牌", "防御")}
_CARD_ICON = re.compile(r"紫色(?:竖(?:向|直)?)?(?:卡片|卡牌|牌)(?:形)?(?:图标)?")
_CARDS = re.compile(r"(?:添加)?(?:状态牌(?:\s*[×xX*]\s*([1-9][0-9]{0,6}))?|([1-9][0-9]{0,6})\s*张状态牌)")
_ATTACK = re.compile(r"攻击\s*[:：]?\s*([0-9]{1,7})(?:\s*[×xX*]\s*([1-9][0-9]{0,6}))?")


def _components(text):
    for group in re.split(r"[+＋、]", text):
        words = [s.strip() for s in re.split(r"[,，]", group)]
        for i, word in enumerate(words):
            if i + 1 < len(words):
                label = words[i + 1]
                if ((word, label) in _DESCRIPTIONS
                        or (_CARD_ICON.fullmatch(word) and _CARDS.fullmatch(label))):
                    continue
            yield word


def intent_parts(enemy):
    """Preserve icon order and unknowns. Only the typed attack fields supply damage/hits."""
    text = (enemy.get("intent") or "").strip()
    if not text:
        return []
    parts = []
    for word in _components(text):
        kind = _KINDS.get(word)
        # Parenthesized numbers are another transcription of a sword label.
        attack = _ATTACK.fullmatch(re.sub(r"^攻击\s*[（(](.*)[)）]$", r"攻击\1", word))
        cards = _CARDS.fullmatch(word)
        if kind == "attack" or attack:
            damage, hits = enemy.get("intent_damage"), enemy.get("intent_hits")
            part = {"kind": "attack", "damage": damage, "hits": hits}
            if attack and (int(attack[1]) != damage or (attack[2] and int(attack[2]) != hits)):
                # Don't hide conflicting inline digits or promote them to confirmed numbers.
                part["text"] = word
        elif cards and int(cards[1] or cards[2] or 0) <= 1_000_000:
            count = cards[1] or cards[2]
            part = {"kind": "status_card", "count": int(count) if count else None}
        elif kind:
            part = {"kind": kind}
        else:
            part = {"kind": "other", "text": word}
        parts.append(part)
    # The payload contains one pair of attack numbers per enemy. Repeated
    # swords cannot each be assigned that pair; leave the raw fields intact.
    strikes = [p for p in parts if p["kind"] == "attack"]
    if len(strikes) > 1:
        for strike in strikes:
            strike.update(damage=None, hits=None)
    return parts


def intent_label(parts):
    labels = []
    for part in parts:
        label = part["text"] if "text" in part else _LABELS[part["kind"]]
        if part.get("count") is not None:
            label += f"×{part['count']}"
        labels.append(label or "？")
    return "、".join(labels) or None
