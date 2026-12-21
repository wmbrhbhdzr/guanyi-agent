"""Optional, hash-pinned STS2 card descriptions for confirmed decisions only."""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

REVISION = "198a4ea1446c6e4e62a39aba46baa9a8c8776519"
CARD_SHA256 = "54ee4a900bdadd014831a90b212783b46dad8bb4c125efe9da214207b42b7160"
CARD_FILE = Path(__file__).resolve().parents[2] / "data" / "knowledge_raw" / f"cards-{REVISION[:8]}.json"
CARD_SECTION = "卡牌"
LANG = "zhs"


def clean_text(text, amount=None):
    """清理接口文本里的富文本标记与占位符。"""
    t = str(text or "")
    t = re.sub(r"(\d+)\[energy:\1\]", r"\1 点能量", t)
    t = re.sub(r"\[energy:(\d+)\]", r"\1 点能量", t)
    rep = str(amount) if amount is not None else "若干"
    t = re.sub(r"\[(?:Amount|Repeat|Damage|Block|Heal|Cards)\]", rep, t)
    t = re.sub(r"\[/?[a-zA-Z]+\]", "", t)
    t = re.sub(r"(?i)this creature", "该生物", t)
    t = re.sub(r"\n+", " ", t)
    return re.sub(r"\s{2,}", " ", t).strip()


HELLRAISER_EFFECT = "每当你抽到名字中有“打击”的牌时，对一名随机敌人打出这张牌。"
HELLRAISER_NOTE = "地狱狂徒本身不抽牌，不会自动打出已有手牌。生效后另行抽到名称含“打击”的牌时，只自动打出刚抽到的那张。"
HOWL_HIT = re.compile(r"对所有敌人造成(\d+)点伤害。在你的回合结束时，如果这张牌在你的消耗牌堆中，则将其打出。")


def trigger_notes(rule_id, effect):
    """Keep local clarification separate from the pinned upstream description."""
    if rule_id == "HELLRAISER" and effect == HELLRAISER_EFFECT:
        return ["- 触发说明：" + HELLRAISER_NOTE]
    if rule_id == "HOWL_FROM_BEYOND" and HOWL_HIT.fullmatch(effect.replace(" ", "")):
        return ["- 触发说明：从手中打出立即造成一次群伤。只有回合末此牌在消耗堆中才自动打出。"]
    return []


def card_block(card):
    target_cn = {"AnyEnemy": "单体敌人", "AllEnemies": "所有敌人", "Self": "自己",
                 "Ally": "队友", "None": "—", "RandomEnemy": "随机敌人"}
    lines = ["## 【%s】%s" % (card.get("name", "?"), card.get("id", "")), ""]
    cost = "X" if card.get("is_x_cost") else card.get("cost")
    effect = clean_text(card.get("description"))
    upgrade = clean_text(card.get("upgrade_description"))
    # The pinned 198a4ea1 snapshot omits the prerequisite on both versions.
    # Correct that wording only, including when rebuilding the bundled KB.
    if card.get("id") == "FORGOTTEN_RITUAL":
        condition = "如果你在本回合消耗过卡牌，则"
        if re.fullmatch(r"获得\d+ ?点能量。", effect):
            effect = condition + effect
        if re.fullmatch(r"获得\d+ ?点能量。", upgrade):
            upgrade = condition + upgrade
    if cost == -1:
        cost = None
    # CLUMSY's description is empty; its behaviour is in the two keywords.
    if card.get("id") == "CLUMSY" and {"不能被打出", "虚无"} <= set(card.get("keywords") or []):
        cost = None
        effect = "不能被打出。若回合结束时仍在手牌中，因虚无而消耗。"
    elif not effect and "不能被打出" in (card.get("keywords") or []):
        effect = "不能被打出。"
    tags = [
        "费用 %s" % (cost if cost is not None else "—"),
        "类型 %s" % (card.get("type") or "—"),
        "稀有度 %s" % (card.get("rarity") or "—"),
        "目标 %s" % target_cn.get(str(card.get("target")), card.get("target") or "—"),
    ]
    if card.get("color"):
        tags.append("牌库 %s" % card["color"])
    lines.append("- 基本：%s" % "　".join(tags))
    lines.append("- 效果：%s" % effect)
    lines.extend(trigger_notes(card.get("id"), effect))
    nums = []
    for key, label in (("damage", "伤害"), ("block", "格挡"), ("hit_count", "段数"),
                       ("cards_draw", "抽牌"), ("energy_gain", "获得能量"), ("hp_loss", "失去生命"),
                       ("star_cost", "星费")):
        if key == "energy_gain" and card.get("id") == "FORGOTTEN_RITUAL":
            continue  # A standalone number would drop the condition again.
        if card.get(key):
            nums.append("%s %s" % (label, card[key]))
    if nums:
        lines.append("- 数值：%s" % "，".join(nums))
    if card.get("powers_applied"):
        lines.append("- 施加：%s" % "、".join(
            "%s %s 层" % (p.get("power"), p.get("amount")) for p in card["powers_applied"]))
    if card.get("keywords"):
        lines.append("- 关键词：%s" % "、".join(card["keywords"]))
    if upgrade:
        lines.append("- 升级后：%s" % upgrade)
    elif card.get("upgrade"):
        lines.append("- 升级：%s" % json.dumps(card["upgrade"], ensure_ascii=False))
    lines.append("- 来源：spire-codex `/api/cards?lang=%s`（id=%s，版权 Mega Crit Games）"
                 % (LANG, card.get("id")))
    lines.append("")
    return "\n".join(lines)


def verified_cards(raw):
    if hashlib.sha256(raw).hexdigest() != CARD_SHA256:
        raise ValueError("卡牌快照 SHA-256 与固定版本不符")
    return json.loads(raw)


@lru_cache(maxsize=1)
def _catalog(path, stamp):
    rows = verified_cards(path.read_bytes())
    index = {}
    for row in rows:
        name = row["name"]
        # No character inference. Homonyms must be handled by a reviewed rule.
        index[name] = None if name in index else row
    return index


def lookup(name, path=CARD_FILE):
    """Missing/changed optional data never invalidates bundled rules or triggers I/O online."""
    if not name:
        return None
    try:
        return _catalog(path, path.stat().st_mtime_ns).get(name)
    except (OSError, ValueError):
        return None


def card_rule(card):
    # The observation schema has no star balance or ally target. Do not
    # mistake an unsupported resource for an energy-only action.
    star = card.get("star_cost") is not None or card.get("is_x_star_cost")
    return {"id": card["id"], "name": card["name"], "target": None if star else card["target"],
            "unplayable": "不能被打出" in (card.get("keywords") or []),
            "source": f"https://spire-codex.com/api/cards?lang=zhs#{card['id']}"}
