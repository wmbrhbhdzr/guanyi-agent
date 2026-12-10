"""Game-specific visual conventions and public identity reference images."""

import json
import re
from pathlib import Path

from .images import prepare_image

ROOT = Path(__file__).resolve().parents[2]
INTENT_AND_UPGRADE = """逐只看敌人头顶，记录全部可见意图图标：直斜向红剑配白色数字表示攻击，D×N要分别抄单次伤害D和次数N，清晰完整的单个白色数字表示攻击1次；红色打圈弯箭头（悬停名为“懦弱”，从尾到头循环渐显，中途帧可能只显示前半截红色弧线或形似“6”的红色圆环、尚未显出箭头尖，且周围绝无白色伤害数字）表示逃跑，记intent="逃跑"，伤害和次数均填null，不要把红色圆环当成红剑或数字6。蓝色向上箭头可记为增益；盾牌记为防守；橙色卡牌形图标记为卡牌减益；其他负面图标记为减益。若同一敌人头顶并排显示多个意图图标，须用“+”合并写入intent（如“攻击+卡牌减益”“攻击+防守”“攻击+增益”），不要漏掉并排图标；没有白色攻击数字时，伤害和次数都填null。只看得出图标时仍写可见图形，遮挡或看不清才留未知。
先抄完整牌名。名称末尾可见+或＋时，name必须带这个后缀，upgraded同时填true。不要把金色稀有标题底、青/绿色可打出外框、发光效果或选中高亮当作升级标记；名称与末尾完整清晰且无升级标记时填false，末尾被遮挡或看不清时填null。玩家血条下方区域完整且没有图标时statuses填[]；不要把手牌、牌费或敌人的状态填到玩家状态里。"""
PROFILE_RULES = """当前由用户选择《杀戮尖塔2》适配。以下为该游戏显示约定，不是对局真值：
战斗中攻击意图的数字若完整可见，只有伤害D、没有×N，表示单次攻击，intent_hits=1；D×N则分别填D和N。
玩家或敌人的血条周围区域完整可见且没有格挡盾牌/数值时，block=0；被遮挡、裁掉或图标不清才填null。
没有攻击意图（如增益图标）时intent_damage和intent_hits为null，表示不适用，不列为不确定。
敌人名称往往仅悬停显示。可用附带的公开参考图按外形比对名称；匹配不明确仍填null，不按血量或意图反推身份。
参考图只有外形和身份标签，不提供当前状态。当前血量、格挡、意图仍必须从本次截图读取。
卡牌左上角没有费用标记时不要抄相邻卡牌费用；不可打出的诅咒牌没有普通能量费用，应填null。
笨拙是诅咒牌，不能被打出，具有虚无；不可把它记成费用1。其卡牌规则来源会由程序单独标注。
卡牌升级必须逐张查看名称栏和名称末尾：绿色名称并带+或＋后缀表示upgraded=true，name保留后缀。
名称末尾+清晰可见但颜色因截图不易辨别时，也可依据明确的+标记填true。
完整名称与末尾均清晰可见、普通名称颜色且无+标记时，upgraded=false，而不是null。
只有名称栏/末尾被其他手牌遮挡、裁掉、模糊或证据冲突时才填null。不要因没有单独“未升级”文字就填null。
不要把卡牌绿色外框、可打出的发光效果、选中高亮当作绿色名称；不能根据费用或资料默认卡名推断升级。
上述由显示约定可以确定的0、单次攻击1，以及不可打出牌没有费用，均不是“不确定”；
只有真实被遮挡、模糊或效果未展示时才列入uncertainties。参考图匹配名称可注明“外形匹配，待核对”。
状态证据包括血条下方图标和悬停详情窗口；必须优先读取悬停窗口的标题、说明与其中数值。
玩家血条下的图标要逐个与参考图比较，特别注意势不可当、薪火之源与敏捷、荆棘之间的区别。区分不清时只记录可见数字，名称留空等玩家悬停核对。
例如详情说明“受到的所有伤害和生命减少效果不会超过N点”，该状态amount=N；不是把N称作层数。
根据窗口位置、指向、鼠标和对应血条确定详情所属敌人；同名敌人不一定有相同状态，不能只因同名而复制详情到所有敌人。
其他敌人必须分别查看血条下的图标及数字；若图标与悬停标题旁图标一致，可用本张图的配对关系认出其名称。
敌人头顶红色剑配白色数字是攻击意图，不是力量增益；红色打圈弯箭头（悬停名为“懦弱：这个敌人将会逃跑。”，动画中途可能只显出红色弯弧或圆环，无白色数字）是逃跑意图，不是攻击。详情窗挡住某些画面时，只把被挡住的字段保留未知。
图标外形对照：难以杀灭是红褐色分节甲壳/虫壳；力量是红色剑。不要把甲壳图标匹配为力量。
若意图图标可见但效果未知，intent仍写可见图标简述（如“蓝色向上箭头，增益”），不要仅因效果未知把intent填null。
"""


def load_references(game):
    if game != "sts2":
        return []
    manifest = ROOT / "knowledge/visual/sts2/references.json"
    if not manifest.is_file():
        return []
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    return [{**entry, "frame": prepare_image(manifest.parent / entry["file"], max_edge=320)}
            for entry in entries]


def _power_catalog(references):
    by_id = {}
    by_name = {}
    ambiguous_names = set()
    power_manifest = ROOT / "data/power-gallery/manifest.json"
    if power_manifest.is_file():
        try:
            manifest = json.loads(power_manifest.read_text(encoding="utf-8"))
            catalog_url = manifest.get("catalog", "")
            for entry in manifest.get("entries") or []:
                rid, name = entry.get("id"), entry.get("name")
                if not rid or not name:
                    continue
                item = {
                    "id": rid,
                    "name": name,
                    "effect_type": entry.get("effect_type"),
                    "stack_type": entry.get("stack_type"),
                    "source": entry.get("source") or (f"{catalog_url}#{rid}" if catalog_url else rid),
                }
                by_id[rid] = item
                if name in by_name and by_name[name]["id"] != rid:
                    ambiguous_names.add(name)
                else:
                    by_name[name] = item
        except (OSError, ValueError, TypeError):
            pass
    for entry in references:
        if entry.get("kind") != "power":
            continue
        by_id[entry["id"]] = entry
        if entry["name"] not in ambiguous_names:
            by_name[entry["name"]] = entry
    return by_id, by_name, ambiguous_names


def _monster_names(references):
    names = {r["name"] for r in references if r.get("kind") != "power" and r.get("name")}
    monster_manifest = ROOT / "data/monster-gallery/manifest.json"
    if monster_manifest.is_file():
        try:
            manifest = json.loads(monster_manifest.read_text(encoding="utf-8"))
            names.update(e["name"] for e in manifest.get("entries") or [] if e.get("name"))
        except (OSError, ValueError, TypeError):
            pass
    return names


def _nullish(value):
    return value is None or (isinstance(value, str) and value.strip().lower() in ("null", "none"))


def apply_rules(value, game, *, check_enemy_names=False):
    """Keep normalization traceable; never overwrite historical raw responses."""
    changes = []
    if game == "sts2":
        for i, card in enumerate(value.get("hand") or []):
            if isinstance(card.get("name"), str) and _nullish(card["name"]):
                prev = card["name"]
                card["name"] = None
                changes.append({"field": f"hand[{i}].name", "previous": prev,
                                "reason": "模型将空值输出为占位字符串，已归一为null"})
        for i, enemy in enumerate(value.get("enemies") or []):
            for key in ("name", "intent"):
                if isinstance(enemy.get(key), str) and _nullish(enemy[key]):
                    prev = enemy[key]
                    enemy[key] = None
                    changes.append({"field": f"enemies[{i}].{key}", "previous": prev,
                                    "reason": "模型将空值输出为占位字符串，已归一为null"})
        for owner_key, owner in [("player", value["player"])] + [
            (f"enemies[{i}]", e) for i, e in enumerate(value.get("enemies") or [])
        ]:
            for j, status in enumerate(owner.get("statuses") or []):
                if isinstance(status.get("name"), str) and _nullish(status["name"]):
                    prev = status["name"]
                    status["name"] = None
                    changes.append({"field": f"{owner_key}.statuses[{j}].name", "previous": prev,
                                    "reason": "模型将空值输出为占位字符串，已归一为null"})
        references = json.loads((ROOT / "knowledge/visual/sts2/references.json").read_text(encoding="utf-8"))
        powers_by_id, powers_by_name, ambiguous_power_names = _power_catalog(references)
        all_power_names = set(powers_by_name) | ambiguous_power_names
        if check_enemy_names:
            monster_names = _monster_names(references)
            for i, enemy in enumerate(value["enemies"] or []):
                name = enemy["name"]
                reason = None
                if name in all_power_names and name not in monster_names:
                    reason = "模型把已知状态当作敌人名，需悬停核对本名"
                elif name and re.fullmatch(r"E[1-9][0-9]*", name.strip(), re.IGNORECASE):
                    reason = "模型抄入了状态栏局部图的敌人序号，需悬停核对本名"
                if reason:
                    enemy["name"] = None
                    changes.append({"field":f"enemies[{i}].name", "previous":name,
                                    "reason":reason})
        for owner in [value["player"]] + (value["enemies"] or []):
            for status in owner.get("statuses") or []:
                rule = powers_by_id.get(status.get("rule_id"))
                if rule is None and status.get("name") not in ambiguous_power_names:
                    rule = powers_by_name.get(status.get("name"))
                if rule:
                    status.update(rule_id=rule["id"], effect_type=rule["effect_type"],
                                  stack_type=rule["stack_type"], rules_source=rule["source"])
        rules = json.loads((ROOT / "knowledge/visual/sts2/card_rules.json").read_text(encoding="utf-8"))
        by_name = {rule["name"]: rule for rule in rules}
        for index, card in enumerate(value["hand"] or []):
            if (card["name"] or "").rstrip().endswith(("+", "＋")) and card["upgraded"] is not True:
                changes.append({"field":f"hand[{index}].upgraded", "previous":card["upgraded"],
                                "reason":"转录的牌名末尾有升级标记"})
                card["upgraded"] = True
            if card["name"] in by_name:
                rule = by_name[card["name"]]
                before = card["cost"]
                card.update({key: rule[key] for key in ("cost", "card_type", "playable", "keywords")})
                card["rules_source"] = rule["source"] + "#" + rule["id"]
                changes.append({"field": "hand[%d]" % index, "previous_cost": before,
                                "reason": "CLUMSY规则：不可打出且无普通能量费用；这是规则资料，不是OCR数值"})
        changes.extend(apply_intent_tooltips(value))
    return changes


def apply_intent_tooltips(value):
    """Cross-check visible STS2 intent tooltips (e.g. 懦弱 -> 逃跑) against enemy intents."""
    changes = []
    enemies = value.get("enemies") or []
    tooltips = value.get("tooltips") or []
    if not enemies or not tooltips:
        return changes
    by_enemy = {}
    for tip in tooltips:
        idx = tip.get("owner_index")
        if tip.get("owner") == "enemy" and type(idx) is int and 0 <= idx < len(enemies):
            by_enemy.setdefault(idx, []).append(tip)
        elif tip.get("owner") in ("enemy", "unknown") and len(enemies) == 1:
            by_enemy.setdefault(0, []).append(tip)
    for idx, tips in by_enemy.items():
        has_escape = any(
            (t.get("title") or "").strip() == "懦弱" or "将会逃跑" in (t.get("text") or "")
            for t in tips
        )
        has_buff = any(
            (t.get("title") or "").strip() == "强化" or "使用一个强化效果" in (t.get("text") or "")
            for t in tips
        )
        has_attack = any((t.get("title") or "").strip() == "攻势" for t in tips)
        enemy = enemies[idx]
        if has_escape and not has_attack and enemy.get("intent") != "逃跑":
            prev = [enemy.get("intent"), enemy.get("intent_damage"), enemy.get("intent_hits")]
            enemy["intent"] = "逃跑"
            enemy["intent_damage"] = None
            enemy["intent_hits"] = None
            changes.append({
                "field": f"enemies[{idx}].intent",
                "previous": prev,
                "reason": "悬停详情显示“懦弱”（将会逃跑），修正意图为逃跑",
            })
        elif has_buff and not has_attack and enemy.get("intent") in (None, "攻击"):
            prev = [enemy.get("intent"), enemy.get("intent_damage"), enemy.get("intent_hits")]
            enemy["intent"] = "增益"
            enemy["intent_damage"] = None
            enemy["intent_hits"] = None
            changes.append({
                "field": f"enemies[{idx}].intent",
                "previous": prev,
                "reason": "悬停详情显示“强化”，修正意图为增益",
            })
    return changes
