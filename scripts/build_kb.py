# -*- coding: utf-8 -*-
"""整理《杀戮尖塔 2》公开数据，生成 knowledge/*.md。

数据来源
--------
`https://spire-codex.com/api/*?lang=zhs` 及上游稳定快照 `198a4ea1446c6e4e62a39aba46baa9a8c8776519`
    /api/characters  角色（含起始卡组与起始遗物）
    /api/cards       卡牌（含已解析数值：damage / block / hit_count / keywords 等）
    /api/keywords    技能关键词
    /api/powers      增益与减益
    /api/monsters    怪物（含 moves、innate_powers 与 attack_pattern 出招状态机）
    /api/relics      遗物

说明：卡牌、状态与怪物等游戏数据版权归 Mega Crit Games，spire-codex 以社区接口形式提供；
原始 JSON 落在 `data/knowledge_raw/`（已被 .gitignore 忽略），仓库只保留整理后的中文检索条目。

用法：
    .venv\\Scripts\\python.exe scripts\\build_kb.py
    .venv\\Scripts\\python.exe scripts\\build_kb.py --offline --enemies-only
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = "https://spire-codex.com/api"
if __name__ == "__main__":
    sys.path.insert(0, ROOT)
from guanyi.knowledge.sts2_cards import (CARD_FILE, CARD_SECTION, REVISION as PINNED_REVISION,
                                        card_block, clean_text, trigger_notes, verified_cards)
LANG = "zhs"
UA = {"User-Agent": "GuanYi/0.1 (https://github.com/wmbrhbhdzr/guanyi-agent)",
      "Accept": "application/json"}

RAW_DIR = os.path.join(ROOT, "data", "knowledge_raw")
KB_DIR = os.path.join(ROOT, "knowledge")

EXTRA_CARDS = ["UPPERCUT", "IMPERVIOUS", "DEMON_FORM", "JUGGERNAUT", "FLAME_BARRIER", "PYRE",
               "INFLAME", "CLUMSY", "BLOODLETTING", "STOMP", "ULTIMATE_STRIKE", "NEUTRALIZE"]
KEYWORDS_KEEP = None
POWERS_KEEP = ["VULNERABLE", "WEAK", "STRENGTH", "DEXTERITY", "FRAIL", "THORNS",
               "DEMON_FORM", "JUGGERNAUT", "REGEN", "BLOCK_NEXT_TURN", "FLAME_BARRIER", "PYRE",
               "ESCAPE_ARTIST", "HARD_TO_KILL", "SWIPE", "FLUTTER", "IMBALANCED", "PLATING",
               "SLUMBER", "ARTIFACT", "AGGRESSION", "MAYHEM", "MINION", "SETUP_STRIKE",
               "SHRINK", "ILLUSION", "TERRITORIAL", "BURROWED", "REATTACH", "DARK_EMBRACE",
               "SLIPPERY", "SANDPIT", "INFESTED", "SLOW", "ASLEEP", "PLOW", "RINGING", "STAMPEDE",
               "HELLRAISER", "FEEL_NO_PAIN"]
RELICS_KEEP = ["BURNING_BLOOD", "RED_SKULL", "PAPER_PHROG", "SELF_FORMING_CLAY", "BAG_OF_MARBLES"]

ACT_CN = {
    "Act 1 - Overgrowth": "第一章·过度生长",
    "Act 1 - Underdocks": "第一章·下水道船坞",
    "Act 2 - Hive": "第二章·蜂巢",
    "Act 3 - Glory": "第三章·荣耀",
}

INTENT_PART_CN = {
    "Attack": "攻击",
    "Defend": "防御",
    "Buff": "强化",
    "Debuff": "减益",
    "Status": "状态牌减益",
    "Escape": "逃跑",
    "Stun": "眩晕",
    "Sleep": "睡眠",
    "Heal": "回复",
    "Summon": "召唤",
    "Unknown": "未知",
    "Special": "特殊",
    "Attack Debuff": "攻击+减益",
    "Attack Buff": "攻击+强化",
}

COND_CN = {
    'base.Creature.SlotName == "first"': "位于1号位",
    'base.Creature.SlotName == "second"': "位于2号位",
    'base.Creature.SlotName == "third"': "位于3号位",
    'base.Creature.SlotName == "fourth"': "位于4号位",
    'base.Creature.SlotName == "wriggler1"': "位于1号位",
    'base.Creature.SlotName == "wriggler2"': "位于2号位",
    'base.Creature.SlotName == "wriggler3"': "位于3号位",
    'base.Creature.SlotName == "wriggler4"': "位于4号位",
    "((Nibbit)base.Creature.Monster).IsAlone": "独自在场",
    "((Nibbit)base.Creature.Monster).IsFront": "位于前排",
    "!((Nibbit)base.Creature.Monster).IsFront": "不在前排",
    "((Toadpole)base.Creature.Monster).IsFront": "位于前排",
    "!((Toadpole)base.Creature.Monster).IsFront": "不在前排",
    "GetAllyCount() == 0": "场上无队友",
    "GetAllyCount() > 0": "场上有队友",
    "CanFabricate": "可继续召唤时",
    "!CanFabricate": "无法继续召唤时",
    "CanLay": "可产卵时",
    "!CanLay": "不可产卵时",
    "HasAmalgamDied": "融合怪已阵亡时",
    "!HasAmalgamDied": "融合怪未阵亡时",
    "!HasBeetleCharged && base.Creature.CurrentHp < base.Creature.MaxHp / 2": "未蓄力过且生命低于50%时",
    "HasBeetleCharged || base.Creature.CurrentHp >= base.Creature.MaxHp / 2": "已蓄力过或生命不低于50%时",
    "Respawns < 2": "复活少于2次时",
    "Respawns >= 2": "复活达2次及以上时",
    "_curseOfKnowledgeCounter < 3": "知识诅咒计数未满3次时",
    "_curseOfKnowledgeCounter >= 3": "知识诅咒计数达3次及以上时",
}

REPEAT_CN = {
    "CannotRepeat": "不连续重复",
    "UseOnlyOnce": "整场限1次",
    "CanRepeatXTimes": "限制连续次数",
}


def norm_id(value):
    return str(value or "").upper().replace("_", "").replace(" ", "")


def fetch(path, offline=False):
    name = path.split("?")[0].strip("/").replace("/", "_")
    raw_path = os.path.join(RAW_DIR, name + ".json")
    if offline:
        with open(raw_path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    url = "%s%s" % (API, path)
    req = urllib.request.Request(url, headers=UA)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read()
    data = json.loads(body.decode("utf-8"))
    os.makedirs(RAW_DIR, exist_ok=True)
    with open(raw_path, "wb") as fp:
        fp.write(body)
    print("  取到 %-26s %5d 条  %6.1f KB  %.1fs" % (path, len(data), len(body) / 1024, time.time() - t0))
    return data


def by_id(items):
    return {norm_id(it.get("id", "")): it for it in items}


def translate_intent(raw_intent):
    raw = str(raw_intent or "").strip()
    if not raw:
        return ""
    if raw in INTENT_PART_CN:
        return INTENT_PART_CN[raw]
    parts = [INTENT_PART_CN.get(p.strip(), p.strip()) for p in raw.split("+")]
    return "+".join(parts)


def format_span(low, high):
    if low is None and high is None:
        return "—"
    if low is None:
        return str(high)
    if high and high != low:
        return "%s–%s" % (low, high)
    return str(low)


def format_attack_pattern(mon, monster_map=None):
    """将怪物的出招状态机（initial_move + states）转写为可读中文说明。"""
    ap = mon.get("attack_pattern")
    prefix = ""
    if not ap and str(mon.get("id") or "").startswith("DECIMILLIPEDE_SEGMENT_") and monster_map:
        base = monster_map.get("DECIMILLIPEDE_SEGMENT")
        if base and base.get("attack_pattern"):
            ap = base["attack_pattern"]
            prefix = "同「残杀千足虫」分节："
    if not ap:
        return "社区数据未收录固定出招顺序（请以当前回合可见意图为准）"

    mv_names = {mv["id"]: str(mv.get("name") or mv["id"]) for mv in (mon.get("moves") or []) if isinstance(mv, dict)}
    states, state_order, move_to_state = {}, [], {}
    for raw_s in (ap.get("states") or []):
        sid = raw_s["id"]
        if sid not in states:
            states[sid] = dict(raw_s)
            state_order.append(sid)
        else:
            if raw_s.get("branches") and not states[sid].get("branches"):
                states[sid]["branches"] = raw_s["branches"]
            if raw_s.get("next") and not states[sid].get("next"):
                states[sid]["next"] = raw_s["next"]
        if raw_s.get("type") == "move" and raw_s.get("move_id"):
            move_to_state.setdefault(raw_s["move_id"], sid)

    def resolve_sid(ref):
        if not ref:
            return None
        if ref in states:
            return ref
        if ref in move_to_state:
            return move_to_state[ref]
        if ref + "_MOVE" in states:
            return ref + "_MOVE"
        return None

    def label_target(ref):
        if not ref:
            return "？"
        if ref in mv_names:
            return "「%s」" % mv_names[ref]
        sid = resolve_sid(ref)
        if sid and states[sid].get("type") == "move":
            mid = states[sid].get("move_id")
            return "「%s」" % mv_names.get(mid, mid)
        if sid and states[sid].get("type") == "random":
            return "随机池"
        if sid and states[sid].get("type") == "conditional":
            return "条件分支"
        return str(ref)

    def fmt_random(state):
        branches = state.get("branches") or []
        if not branches:
            return "在可用招式间随机选择"
        weights = [b.get("weight") for b in branches if b.get("weight") is not None]
        show_weight = len(set(weights)) > 1
        items = []
        for branch in branches:
            target = label_target(branch.get("move_id"))
            notes = []
            if show_weight and branch.get("weight") is not None:
                w = branch["weight"]
                notes.append("权重%s" % (int(w) if w == int(w) else w))
            rep = branch.get("repeat")
            if rep == "CanRepeatXTimes" and branch.get("max_times"):
                notes.append("最多连续%s次" % branch["max_times"])
            elif rep in REPEAT_CN:
                notes.append(REPEAT_CN[rep])
            if branch.get("condition"):
                notes.append(COND_CN.get(branch["condition"], branch["condition"]))
            if notes:
                target += "（%s）" % "，".join(notes)
            items.append(target)
        return "随机选择 " + " / ".join(items)

    def fmt_cond(state):
        items = []
        for branch in (state.get("branches") or []):
            cond = COND_CN.get(branch.get("condition") or "", branch.get("condition") or "默认")
            items.append("%s→%s" % (cond, label_target(branch.get("move_id"))))
        return "，".join(items)

    def walk_move_chain(start_sid):
        chain, seen = [], {}
        cur = start_sid
        while cur and cur in states and states[cur].get("type") == "move":
            if cur in seen:
                return chain, cur, None
            seen[cur] = len(chain)
            chain.append(cur)
            nxt = resolve_sid(states[cur].get("next"))
            if nxt and nxt in states and states[nxt].get("type") != "move":
                return chain, None, nxt
            cur = nxt
        return chain, None, None

    def fmt_chain(chain, loop_sid, tail_nonmove, is_initial=False):
        names = [label_target(states[sid].get("move_id")) for sid in chain]
        if len(chain) == 1 and loop_sid == chain[0]:
            return "每回合固定使用%s" % names[0]
        seq = " → ".join(names)
        if loop_sid == chain[0]:
            return ("固定循环：" if is_initial else "") + "%s → %s（循环）" % (seq, names[0])
        if loop_sid == chain[-1]:
            return ("固定顺序：" if is_initial else "") + "%s（此后持续使用%s）" % (seq, names[-1])
        if loop_sid in chain:
            idx = chain.index(loop_sid)
            return "起手 %s，随后按 %s 循环" % (seq, " → ".join(names[idx:]))
        if tail_nonmove:
            return "%s → %s" % (seq, label_target(tail_nonmove))
        return seq

    init_sid = resolve_sid(ap.get("initial_move"))
    non_moves = [sid for sid in state_order if states[sid].get("type") in ("random", "conditional")]
    move_sids = [sid for sid in state_order if states[sid].get("type") == "move"]
    any_next = any(states[sid].get("next") for sid in move_sids)

    if not non_moves:
        if not any_next and not init_sid:
            if len(move_sids) == 1 and states[move_sids[0]].get("move_id") == "NOTHING":
                return prefix + "无主动攻击行动"
            return prefix + "社区数据仅收录招式列表，未解析出固定转换顺序（请以当前回合可见意图为准）"
        parts, visited = [], set()
        if init_sid and states[init_sid].get("type") == "move":
            chain, loop_sid, tail = walk_move_chain(init_sid)
            visited.update(chain)
            parts.append(fmt_chain(chain, loop_sid, tail, is_initial=True))
        rem = [sid for sid in move_sids if sid not in visited and states[sid].get("next")]
        indeg = {sid: 0 for sid in rem}
        for sid in rem:
            nxt = resolve_sid(states[sid].get("next"))
            if nxt in indeg and nxt != sid:
                indeg[nxt] += 1
        for sid in [s for s in rem if indeg[s] == 0] + rem:
            if sid in visited:
                continue
            chain, loop_sid, tail = walk_move_chain(sid)
            if len(chain) > 1 or loop_sid:
                visited.update(chain)
                tag = "循环顺序：" if not parts else "特殊/后续阶段："
                parts.append(tag + fmt_chain(chain, loop_sid, tail, is_initial=False))
        return prefix + ("；".join(parts) if parts else "社区数据仅收录招式列表，未解析出固定转换顺序")

    parts, described_nonmoves = [], set()
    if init_sid:
        st = states[init_sid]
        if st.get("type") == "move":
            parts.append("起手固定为%s" % label_target(st.get("move_id")))
        elif st.get("type") == "conditional":
            parts.append("起手按条件：" + fmt_cond(st))
            described_nonmoves.add(init_sid)
        elif st.get("type") == "random":
            parts.append("起手" + fmt_random(st))
            described_nonmoves.add(init_sid)
    elif "INIT_MOVE" in states and states["INIT_MOVE"].get("type") == "conditional":
        parts.append("初始按条件：" + fmt_cond(states["INIT_MOVE"]))
        described_nonmoves.add("INIT_MOVE")

    to_rand, to_cond, det_edges = [], [], []
    for sid in move_sids:
        nxt = resolve_sid(states[sid].get("next"))
        if not nxt:
            continue
        src_lbl = label_target(states[sid].get("move_id"))
        nst = states[nxt]
        if nst.get("type") == "random":
            to_rand.append(src_lbl)
        elif nst.get("type") == "conditional":
            to_cond.append(src_lbl)
        elif nst.get("type") == "move":
            det_edges.append("%s→%s" % (src_lbl, label_target(nst.get("move_id"))))
    if det_edges:
        parts.append("固定衔接：" + "，".join(det_edges))
    if to_rand:
        if len(to_rand) == len(move_sids) and not det_edges:
            parts.append("各招式后均进入随机池")
        else:
            parts.append("".join(to_rand) + "后进入随机池")
    if to_cond:
        parts.append("".join(to_cond) + "后重新判定条件分支")

    for sid in non_moves:
        st = states[sid]
        if st.get("type") == "random":
            if sid not in described_nonmoves or any(resolve_sid(states[m].get("next")) == sid for m in move_sids):
                parts.append("随机池：" + fmt_random(st))
        elif st.get("type") == "conditional" and sid not in described_nonmoves:
            parts.append("条件分支：" + fmt_cond(st))
    return prefix + "；".join(parts)


def power_block(power):
    # Never turn example values or [Amount] placeholders into live counters.
    text = power.get("description") or ""
    if power.get("stack_type") == "Counter":
        # Rendered point gains / damage can contain example amounts. Leave
        # percentages, durations and fixed per-turn decrements untouched.
        text = re.sub(r"(获得|造成)\[blue\]\d+\[/blue\]点", r"\1相应", text)
        text = re.sub(r"抽\[blue\]\d+\[/blue\]张牌", "抽相应数量的牌", text)
        # The rendered description may contain an empty amount and only the
        # positive branch. Preserve both directions, not a made-up counter.
        raw = power.get("description_raw") or ""
        if "{Amount:cond:<0?减少|增加}" in raw and "{Amount:abs()}" in raw:
            text = re.sub(r"^增加(.+?)值\[blue\]\[/blue\]点。$",
                          r"按当前数值调整\1值，正数增加，负数减少。", text)
        if "{Amount:energyIcons()}" in raw:
            text = re.sub(r"\[energy:\d+\]", "相应能量", text)
    effect = clean_text(text)
    if power.get("stack_type") == "Counter" and re.fullmatch(r"[^。]+的能力。", effect):
        # An attribution alone does not define what this counter measures.
        effect += "该条目未说明计数的具体作用，不据此推算伤害或剩余回合。"
    if power.get("id") == "ESCAPE_ARTIST":
        effect = "试图在当前计数所示的回合后逃离战斗。"
    elif power.get("id") == "HARD_TO_KILL":
        effect = "单次伤害和生命减少均不超过该目标当前的上限。上限取已确认的状态数值，不是固定减伤。"
    elif power.get("id") == "FLUTTER":
        effect = "受到的攻击牌伤害减少50%。造成足够次数的攻击伤害可使其击晕，所需次数以当前确认的计数为准。"
    elif power.get("id") == "PLOW":
        effect = "该生物的生命值首次降至图标所示数值或更低时，会被击晕并失去所有力量。"
    elif power.get("id") == "STAMPEDE":
        effect = "回合结束时，从手牌中随机打出当前计数所示数量的攻击牌，目标随机。"
    elif power.get("id") == "SWIPE":
        effect += "该图标不表示被偷的张数或牌名。"
    name, rule_id = power.get("name", "?"), power.get("id", "")
    if name == "Temporary Strength":
        # Several sources share this effect; a translated label does not identify the card.
        name, rule_id = "临时力量", "TEMPORARY_STRENGTH"
        effect = "本回合临时获得力量。与力量同时显示时，不要将两个图标的数值直接相加。"
    return "\n".join([
        "## 【%s】%s" % (name, rule_id),
        "",
        "- 效果：%s" % effect,
        *trigger_notes(rule_id, effect),
        "- 来源：spire-codex `/api/powers?lang=%s`（id=%s）" % (LANG, power.get("id")),
        "",
    ])


def keyword_block(kw):
    return "\n".join([
        "## 【%s】%s" % (kw.get("name", "?"), kw.get("id", "")),
        "",
        "- 说明：%s" % clean_text(kw.get("description")),
        "- 来源：spire-codex `/api/keywords?lang=%s`（id=%s）" % (LANG, kw.get("id")),
        "",
    ])


def monster_block(mon, power_map=None, monster_map=None):
    """把一只敌人渲染为独立知识片段：基本属性 + 初始状态 + 招式与意图 + 出招规律。"""
    power_map = power_map or {}
    type_cn = {"Normal": "普通", "Elite": "精英", "Boss": "首领"}

    hp_span = format_span(mon.get("min_hp"), mon.get("max_hp"))
    asc_span = format_span(mon.get("min_hp_ascension"), mon.get("max_hp_ascension"))
    hp_text = hp_span if asc_span in ("—", hp_span) else "%s（进阶 %s）" % (hp_span, asc_span)

    acts = []
    for enc in (mon.get("encounters") or []):
        act = ACT_CN.get(str(enc.get("act") or ""), enc.get("act"))
        if act and act not in acts:
            acts.append(str(act))
    tags = ["类型 %s" % type_cn.get(str(mon.get("type")), mon.get("type") or "—"),
            "生命 %s" % hp_text]
    if acts:
        tags.append("章节 %s" % " / ".join(acts))

    innate_items = []
    for ip in (mon.get("innate_powers") or []):
        pid = ip.get("power_id", "")
        p_info = power_map.get(pid) or {}
        pname = p_info.get("name") or pid
        amt = ip.get("amount")
        asc_amt = ip.get("amount_ascension")
        amt_str = ""
        if amt is not None:
            amt_str = " %s" % amt
            if asc_amt is not None and asc_amt != amt:
                amt_str += "（进阶 %s）" % asc_amt
        raw_desc = ("试图在%s回合后逃离战斗。" % (amt if amt is not None else "若干")
                    if pid == "ESCAPE_ARTIST" else p_info.get("description"))
        desc = clean_text(raw_desc, amount=amt)
        piece = "%s%s" % (pname, amt_str)
        if desc:
            piece += "（%s）" % desc.rstrip("。")
        innate_items.append(piece)

    moves = []
    for mv in (mon.get("moves") or []):
        if not isinstance(mv, dict):
            continue
        name = str(mv.get("name") or mv.get("id") or "?")
        details = []
        dmg = mv.get("damage") or mv.get("damage_values")
        if isinstance(dmg, dict) and (dmg.get("normal") is not None or dmg.get("ascension") is not None):
            base_d = dmg.get("normal")
            asc_d = dmg.get("ascension")
            d_str = str(base_d) if base_d is not None else str(asc_d)
            if asc_d is not None and asc_d != base_d and base_d is not None:
                d_str = "%s（进阶 %s）" % (base_d, asc_d)
            hits = dmg.get("hit_count")
            if hits and int(hits) > 1:
                d_str = "%s×%s" % (d_str, hits)
            details.append("伤害 %s" % d_str)
        elif isinstance(dmg, (int, str)) and dmg != "":
            details.append("伤害 %s" % dmg)

        if mv.get("block") is not None:
            details.append("格挡 %s" % mv["block"])
        if mv.get("heal") is not None:
            details.append("回复 %s" % mv["heal"])
        for mp in (mv.get("powers") or []):
            pid = mp.get("power_id", "")
            pname = (power_map.get(pid) or {}).get("name") or pid
            amt = mp.get("amount")
            tgt = "自身" if mp.get("target") == "self" else "玩家"
            if amt is not None:
                details.append("%s%s %s" % ("自身获得" if tgt == "自身" else "对玩家施加", pname, amt))
            else:
                details.append("%s%s" % ("自身获得" if tgt == "自身" else "对玩家施加", pname))

        intent = translate_intent(mv.get("intent"))
        piece = name
        if details:
            piece += "（%s）" % "，".join(details)
        if intent:
            piece += "［%s］" % intent
        moves.append(piece)

    pattern_text = format_attack_pattern(mon, monster_map=monster_map)
    lines = [
        "## 【%s】%s" % (mon.get("name", "?"), mon.get("id", "")),
        "",
        "- 基本：%s" % "　".join(tags),
    ]
    if innate_items:
        lines.append("- 初始状态：%s" % "；".join(innate_items))
    lines.append("- 招式与意图：%s" % ("；".join(moves) if moves else "—"))
    lines.append("- 出招规律：%s" % pattern_text)
    lines.append("- 来源：spire-codex `/api/monsters?lang=%s`（id=%s，快照 %s）"
                 % (LANG, mon.get("id"), PINNED_REVISION[:8]))
    lines.append("")
    return "\n".join(lines)


def relic_block(relic):
    return "\n".join([
        "## 【%s】%s" % (relic.get("name", "?"), relic.get("id", "")),
        "",
        "- 稀有度：%s" % (relic.get("rarity") or "—"),
        "- 效果：%s" % clean_text(relic.get("description")),
        "- 来源：spire-codex `/api/relics?lang=%s`（id=%s）" % (LANG, relic.get("id")),
        "",
    ])


def sort_monsters(monsters):
    order = {"Normal": 0, "Elite": 1, "Boss": 2}
    return sorted(monsters, key=lambda m: (order.get(str(m.get("type")), 3), str(m.get("id"))))


def write_enemies_md(monsters, powers, header):
    os.makedirs(KB_DIR, exist_ok=True)
    power_map = {str(p.get("id")): p for p in powers}
    monster_map = {str(m.get("id")): m for m in monsters}
    ordered = sort_monsters(monsters)
    legacy_path = os.path.join(KB_DIR, "第一章-敌人.md")
    if os.path.exists(legacy_path):
        os.remove(legacy_path)
    out_path = os.path.join(KB_DIR, "敌人.md")
    with open(out_path, "w", encoding="utf-8") as fp:
        fp.write(header + "# 敌人 · 行动与出招规律\n\n"
                 "> 收录《杀戮尖塔 2》全部 %d 个敌人条目（普通/精英/首领），含基础属性、初始状态、招式数值及出招状态机规律。"
                 "仅在局面确认后的操作分析、知识问答与复盘中按需检索，不注入识图阶段。\n\n" % len(ordered))
        fp.write("\n".join(monster_block(m, power_map=power_map, monster_map=monster_map) for m in ordered))
    return ordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="直接读取 data/knowledge_raw/*.json，不联网请求")
    parser.add_argument("--enemies-only", action="store_true", help="仅重生成 knowledge/敌人.md，保留其余知识文件")
    parser.add_argument("--card-cache", nargs="?", const="", metavar="FILE",
                        help="只安装固定版全牌库本机缓存；可传入已下载的 cards.json")
    args = parser.parse_args()
    if args.card_cache is not None:
        if args.card_cache:
            with open(args.card_cache, "rb") as fp:
                raw = fp.read()
        else:
            if args.offline:
                parser.error("--offline 时请给 --card-cache 提供本地文件")
            url = f"https://raw.githubusercontent.com/ptrlrd/spire-codex/{PINNED_REVISION}/data/zhs/cards.json"
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as resp:
                raw = resp.read()
        try:
            cards = verified_cards(raw)
        except ValueError as exc:
            parser.error(str(exc))
        CARD_FILE.parent.mkdir(parents=True, exist_ok=True)
        CARD_FILE.write_bytes(raw)
        print(f"已校验并安装 {len(cards)} 个卡牌条目：{CARD_FILE}")
        return 0

    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    header = ("<!-- 由 scripts/build_kb.py 生成，更新时间 %s -->\n"
              "<!-- 数据来源：https://spire-codex.com/api/*?lang=%s（快照 %s，数据版权归 Mega Crit Games）-->\n\n"
              % (stamp, LANG, PINNED_REVISION[:10]))

    if args.enemies_only:
        powers = fetch("/powers?lang=%s" % LANG, offline=args.offline)
        monsters = fetch("/monsters?lang=%s" % LANG, offline=args.offline)
        ordered = write_enemies_md(monsters, powers, header)
        print("已生成 knowledge/敌人.md：共 %d 个敌人条目" % len(ordered))
        return 0

    print("加载 spire-codex（《杀戮尖塔 2》社区数据接口）")
    characters = fetch("/characters?lang=%s" % LANG, offline=args.offline)
    cards = (verified_cards(CARD_FILE.read_bytes()) if CARD_FILE.exists()
             else fetch("/cards?lang=%s" % LANG, offline=args.offline))
    keywords = fetch("/keywords?lang=%s" % LANG, offline=args.offline)
    powers = fetch("/powers?lang=%s" % LANG, offline=args.offline)
    monsters = fetch("/monsters?lang=%s" % LANG, offline=args.offline)
    relics = fetch("/relics?lang=%s" % LANG, offline=args.offline)

    ironclad = next((ch for ch in characters if str(ch.get("id", "")).lower() in ("ironclad", "the_ironclad")), None)
    if ironclad is None:
        print("[错误] 没找到铁甲战士角色数据")
        return 2

    cbi, pbi, rbi = by_id(cards), by_id(powers), by_id(relics)
    starting = [norm_id(x) for x in (ironclad.get("starting_deck") or [])]

    # Published descriptions and target rules must stay in sync across balance patches.
    with open(os.path.join(KB_DIR, "visual", "sts2", "action_rules.json"), encoding="utf-8") as fp:
        auto_ids = [r["id"] for r in json.load(fp)]
    picked_ids, seen = [], set()
    for cid in list(dict.fromkeys(starting + [norm_id(x) for x in auto_ids + EXTRA_CARDS])):
        if cid in cbi and cid not in seen:
            seen.add(cid)
            picked_ids.append(cid)
    picked_cards = [cbi[c] for c in picked_ids]

    os.makedirs(KB_DIR, exist_ok=True)
    with open(os.path.join(KB_DIR, "铁甲战士-卡牌.md"), "w", encoding="utf-8") as fp:
        fp.write(header + f"# {CARD_SECTION}\n\n"
                 "> 随库条目覆盖多种牌库，共 %d 张。静态费用不覆盖当前手牌费用。\n\n" % len(picked_cards))
        fp.write("\n".join(card_block(c) for c in picked_cards))

    kw_sel = keywords if KEYWORDS_KEEP is None else [
        k for k in keywords if norm_id(k.get("id")) in {norm_id(x) for x in KEYWORDS_KEEP}]
    pw_sel = [pbi[norm_id(k)] for k in POWERS_KEEP if norm_id(k) in pbi]
    with open(os.path.join(KB_DIR, "机制-关键词与状态.md"), "w", encoding="utf-8") as fp:
        fp.write(header + "# 机制 · 关键词与状态\n\n"
                 "> 技能关键词 %d 条 + 增益/减益 %d 条。解释“为什么这样打更好”时引用这里。\n\n"
                 % (len(kw_sel), len(pw_sel)))
        fp.write("\n".join(keyword_block(k) for k in kw_sel) + "\n")
        fp.write("\n".join(power_block(p) for p in pw_sel))

    mon_sel = write_enemies_md(monsters, powers, header)

    rel_sel = [rbi[norm_id(k)] for k in RELICS_KEEP if norm_id(k) in rbi]
    with open(os.path.join(KB_DIR, "遗物.md"), "w", encoding="utf-8") as fp:
        fp.write(header + "# 遗物\n\n> 收录 %d 件（含起始遗物）。\n\n" % len(rel_sel))
        fp.write("\n".join(relic_block(r) for r in rel_sel))

    total = len(picked_cards) + len(kw_sel) + len(pw_sel) + len(mon_sel) + len(rel_sel)
    print("\n生成完毕：卡牌 %d、关键词 %d、状态 %d、敌人 %d、遗物 %d，合计 %d 条"
          % (len(picked_cards), len(kw_sel), len(pw_sel), len(mon_sel), len(rel_sel), total))
    print("输出目录：knowledge/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
