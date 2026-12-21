"""Bind the model's ordered plays to visible evidence, separate from its prose."""

from collections import Counter
import re

from ..knowledge.sts2_cards import HELLRAISER_NOTE
from .sts2 import known_path
from .sts2_turn import _Turn, build_turn, project_moves, projection_facts


def _opener(sequence, context):
    """The original sequence is kept intact. References belong to the adapter."""
    payload, rules = context["visual_observation"], context["public_target_rules"]
    first = sequence["steps"][0] if sequence["steps"] else {}
    if not isinstance(first, dict):
        raise ValueError("首步不是有效的动作")
    action = "play_card" if sequence["steps"] else sequence["finish"]
    i, target = first.get("card_index"), first.get("target_index")
    evidence = ["payload.player.energy", "payload.player.hp"]
    citations = []
    if type(i) is int and 0 <= i < len(rules):
        rule = rules[i]
        evidence.extend([f"payload.hand[{i}].name", f"payload.hand[{i}].cost"])
        if type(target) is int:
            evidence.append(f"payload.enemies[{target}].hp")
        elif rule.get("target") == "AllEnemies":
            for k, enemy in enumerate(payload["enemies"] or []):
                if enemy.get("hp"):
                    evidence.extend([f"payload.enemies[{k}].hp", f"payload.enemies[{k}].block"])
        if rule.get("card_source_id"):
            citations = next((h["citations"] for h in rule.get("single_hits", [])
                              if h["target_index"] == target), [rule["card_source_id"]])
    elif action == "end_turn":
        evidence.append("payload.hand")
    evidence.extend(context["tactics"].get("攻击意图依据", []))
    return dict(action=action, card_index=i, target_index=target, reason=sequence["reason"],
                evidence=[p for p in evidence if known_path(payload, p)], citations=citations, cautions=[])


def _conflict(candidate, payload, errors):
    """Only explicit identity/safety contradictions can block an otherwise legal action."""
    if any("理由中的目标与所选敌人" in e or "自损" in e for e in errors):
        return "理由与所选目标或自损风险冲突"
    text = candidate["reason"].strip()
    if candidate["action"] == "end_turn":
        if re.search(r"(?:不要|不能|暂不|不应)结束回合", text):
            return "理由明确反对结束回合"
    if candidate["action"] != "play_card":
        return ""
    i, target = candidate["card_index"], candidate["target_index"]
    if re.match(r"(?:建议)?(?:直接结束回合|暂不出牌|不出牌)", text):
        return "理由与出牌动作冲突"
    if found := re.search(r"(?:首步|先)(?:使用|打出|出)?第\s*(\d+)\s*张", text):
        if int(found[1]) != i + 1:
            return "理由与所选手牌位置冲突"
    if found := re.search(r"(?:优先|先|首步)?(?:攻击|指定|瞄准|打向|目标为)\s*敌人\s*(\d+)", text):
        if target is not None and int(found[1]) != target + 1:
            return "理由与所选敌人冲突"
    name = payload["hand"][i]["name"].rstrip("+＋")
    for card in payload["hand"]:
        other = (card["name"] or "").rstrip("+＋")
        if other and other != name and re.match(
                r"(?:建议)?(?:优先|先|首步)(?:使用|打出|出)\s*[「【]?" + re.escape(other) + r"(?=[＋+」】，。或\s]|$)", text):
            return "理由与所选首牌名称冲突"
    return ""


def _adopted_facts(context, plan):
    """Recompute the adopted prefix, independently of any pre-request comparison."""
    if not plan or not plan["model_steps"]:
        return None
    if plan["model_steps"] == 1:
        first = plan["steps"][0]["card_index"]
        if (plan["boundary"] != "目标可能已清空"
                or context["public_target_rules"][first].get("target") != "AllEnemies"):
            return None
    start = _Turn(context)
    moves = [(s["card_index"], s["target_index"]) for s in plan["steps"] if s["action"] == "play_card"]
    end = project_moves(start, *moves)
    if not end:
        return None
    facts = projection_facts(start, end)
    facts["upgrade"] = any(s.get("upgrade_all") for s in end.steps)
    return facts


def segment_summary(facts):
    result = [f"合计{sum(facts['costs'])}费", f"余{facts['energy_left']}能量"]
    for k, loss in enumerate(facts["hp_loss"]):
        if loss:
            result.append(f"敌人{k+1}扣血{loss}，剩余{facts['hp_after'][k]}生命")
    if facts["block_gain"]:
        result.append(f"增加至少{facts['block_gain']}格挡")
    if facts.get("uncovered") and facts["boundary"] == "确定":
        result.append(f"仍有{facts['uncovered']}点伤害未覆盖")
    return "按已采用的步骤估算，" + "，".join(result) + "。"


_COUNTS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5}
_COUNTED_PLAY = re.compile(
    r"(?:(?:^|[，,：:；;])(?:本回合|本段|计划|建议|先|接着|随后|然后|再|最后|剩余\d+点?能量)?"
    r"(?:打出|使用|出|打|用)|(?P<joined>[和与、]))"
    r"(?P<count>[一二两三四五1-5])张(?P<name>[\u4e00-\u9fff]{1,12}?)"
    r"(?=$|[，,；;、]|可获|获得|共|合计|造成|提供|以|来|用于|和|与)")
# A comparison can span sentences. A condition about unrelated end damage need
# not disqualify later, independent statements of what the model will play.
_COMPARISON = re.compile(r"不采用|不划算|不合适|改为|改用|另一种|对比|备选|换成|相较|相比|方案[甲乙一二AB12]")
_CONDITIONAL = re.compile(
    r"若|如果|假如|假设|假使|可以选择|可能|考虑|尝试|例如|比如|或|而非|不如|不打|不出|"
    r"不选|无需|不能|无法打出|放弃|不宜|不建议|至多|至少|最多|每当|之前|上回合|下回合|"
    r"下轮|抽到|自动|随机|假定|本可以|[？?]")


def _count_conflict(context, plan, facts, text):
    """Compare only complete, explicit play counts. Never infer order, targets or optimality."""
    if (plan["finish"] != "end_turn" or plan["boundary"] or facts["upgrade"]
            or facts["boundary"] != "确定" or "张" not in text):
        return
    hand = context["visual_observation"]["hand"]
    played = Counter(hand[i]["name"] for i in facts["cards"])
    if len(played) < 2 or len(played) == len(facts["cards"]):
        return
    # Only ordinary, identified copies. No guesses about upgraded names or triggered plays.
    if any(c.get("upgraded") is not False for c in hand if c.get("name") in played):
        return
    declared = {}
    text = re.sub(r"""[\s“”‘’「」【】"']""", "", text)
    if _COMPARISON.search(text):
        return
    for sentence in re.split(r"[。！!]", text):
        if "张" not in sentence:
            continue
        if _CONDITIONAL.search(sentence):
            return
        last_end = None
        for match in _COUNTED_PLAY.finditer(sentence):
            if match["joined"] and match.start() != last_end:
                return
            qty, name = match["count"], match["name"]
            if name not in played or name in declared:
                return
            declared[name] = int(qty) if qty.isdigit() else _COUNTS[qty]
            last_end = match.end()
    if (text.count("张") != len(declared) or declared.keys() != played.keys()
            or sum(declared.values()) != len(facts["cards"])
            or declared == played):
        return
    slots = {name: [i for i, r in enumerate(context["public_target_rules"])
                    if r["name"] == name and r["allowed_target_indices"]] for name in declared}
    if any(len(slots[name]) < count for name, count in declared.items()):
        return

    def describe(counts):
        return "、".join(f"{name}{counts[name]}张" for name in declared)

    return dict(code="card_counts", declared=declared, played=dict(played), slots=slots,
                reason=f"理由写的是{describe(declared)}，动作对应{describe(played)}")


_TOTAL = re.compile(r"(?:两张|本段)?(?:合计|总计|共)(?:造成|扣除)?(\d+)点?(伤害|生命)"
                    r"(?:[，,](?:敌人|目标)?剩余?(\d+)点?(?:生命|血量|血))?[。！]?")


def _segment_errors(text, facts, payload):
    """Only accept an exact, unambiguous aggregate. Never verify it against the opener."""
    if facts["targets"] == [None] and facts["boundary"] == "目标可能已清空":
        # A single projected area hit can verify an explicit count. Do not
        # infer a win, a second hit, or any additional effect from the wording.
        name = payload["hand"][facts["cards"][0]]["name"]
        cleared = sum(loss > 0 for loss in facts["hp_loss"])
        match = re.fullmatch(
            rf"(?:{re.escape(name)}|群攻)?(?:预计|可|有望)(?:同时|直接)?"
            r"(?:清场|击倒(?:所有|全部|([一二两三四五]|\d+)[名个只])敌人)"
            r"(?:[，,](?:需要?|选择)?等待?(?:群攻|战斗)?结算(?:后的新画面)?)?[。！]?", text)
        if match and cleared and (not match[1] or str(_COUNTS.get(match[1], match[1])) == str(cleared)):
            return []
    if match := _TOTAL.fullmatch(re.sub(r"\s+", "", text)):
        if len(facts["hp_after"]) == 1 and (not text.startswith("两张") or len(facts["cards"]) == 2):
            # HP loss equals raw damage only without a shield or overkill.
            comparable = match[2] == "生命" or (
                payload["enemies"][0]["block"] == 0 and facts["hp_after"][0] > 0)
            if (comparable and match[1] == str(facts["hp_loss"][0])
                    and (not match[3] or match[3] == str(facts["hp_after"][0]))):
                return []
        return ["合计数值无法由本段实际扣血和剩余生命证实"]
    if re.search("触发升级|升级效果|升级手牌|升级全部|升级所有", text) and not facts["upgrade"]:
        return ["本段没有升级手牌的步骤"]
    if facts.get("uncovered") and any(
            re.search(r"全挡|完全挡住|覆盖(?:全部|所有)?来袭", clause)
            and not re.search(r"未|无法|不能|不足|难以|部分|没有", clause)
            for clause in re.split(r"[，,。；！]", text)):
        return ["按可见效果仍有未覆盖的伤害，无法证实全挡"]
    # Ignore the negated phrase only, so another, positive claim is still checked.
    claims = re.sub(r"(?:未能?|无法|不能|没能|没有|不足以)(?:直接|立即|完成|实现)?"
                    r"(?:击杀|杀死|消灭|斩杀|击倒|清场)", "", text)
    if re.search(r"击杀|杀死|消灭|斩杀|击倒|清场", claims):
        if all(facts["hp_after"]):
            return ["本段结算后仍有生命，无法证实击杀"]
        return ["击杀对象和额外结论请以本段逐目标估算为准"]
    if re.search(r"\d|翻倍|必定|保证|确保|回能|恢复能量|获得能量|保留能量|剩余能量保留", text):
        return ["原话中的数值或结算结论未逐项核实"]
    return []


def replan_feedback(context, sequence, rejection):
    """Describe an inconsistency without treating any part of the answer as played."""
    if rejection["code"] == "card_counts":
        slots = "、".join(f"{name}{indices}" for name, indices in rejection["slots"].items())
        return (f"上次{rejection['reason']}。原手牌索引为{slots}。尚未出牌。"
                "请从原局面重新决定，可以改变打法。按牌名逐张核对原索引，让理由和动作一致。")
    turn = _Turn(context)
    number = rejection["first_unused"]
    move = sequence["steps"][number-1]
    slot, target = move["card_index"], move["target_index"]
    detail = f"手牌索引{slot}" if type(slot) is int else "手牌索引不合法"
    if type(target) is int:
        detail += f"，敌人索引{target}"
    if rejection["code"] == "upgrade":
        upgrade = move.get("upgrade_index")
        detail += f"，升级目标索引{upgrade}" if type(upgrade) is int else "，升级目标无效"
        used = [s["card_index"] for s in sequence["steps"][:number-1]]
        if type(upgrade) is int and upgrade in used:
            detail += f"在上次方案第{used.index(upgrade)+1}步已经打出，离手后不能升级"
    problem = f"上次第{number}步（{detail}）未通过，{rejection['reason']}。"
    budget = f"原局面有{turn.energy}能量。"
    if count := turn.tactics.get("按当前费用最多可打张数"):
        budget += f"按当前费用最多支付{count}张牌。"
    if turn.tactics.get("抽牌时触发的能力牌位"):
        prefix = [(m["card_index"], m["target_index"]) for m in sequence["steps"][:number-1]]
        projection = project_moves(turn, *prefix) if prefix else None
        if projection and projection.block is not None and not turn.tactics.get("部分意图或攻击数字未知"):
            facts = projection_facts(turn, projection)
            budget += (f"上次前{len(prefix)}张按原索引{facts['cards']}试算，格挡{projection.block}，"
                       f"合计扣敌人{sum(facts['hp_loss'])}血，未覆盖来袭{facts['uncovered']}，余{projection.energy}费。")
        if projection and any(projection.health):
            budget += "这段已试算的动作不会抽牌或自动出牌，结算确定。"
        budget += "地狱狂徒只对之后新抽到的牌生效，不能把已有打击算作免费攻击。"
        if not turn.tactics.get("部分意图或攻击数字未知") and turn.tactics.get("已知攻击意图合计"):
            budget += f"可见攻击总计{turn.tactics['已知攻击意图合计']}点，普通扣血不降低存活敌人的来袭。"
    return problem + "尚未出牌。" + budget + "从原局面重新选择全部步骤和收尾，前面的选择也可以改。"


def end_damage_note(tactics, plan, *, compact=False):
    risks = tactics.get("回合末留手伤害", [])
    if not risks or not plan or plan.get("boundary") == "目标可能已清空":
        return ""
    result = plan.get("end_damage")
    if not result:
        names = "、".join(dict.fromkeys(r["name"] for r in risks))
        total = sum(r["damage"] for r in risks)
        return f"{names}若全部留手，回合末有{total}点伤害，结算后再核对。"
    if not result["cards"]:
        return "已打出原有的回合末伤害牌。"
    names = "、".join(dict.fromkeys(r["name"] for r in result["cards"]))
    text = f"{names}留手，回合末{result['damage']}点伤害"
    if result["uncovered"] is None:
        return text + "，格挡待核对。"
    if compact:
        return text + (f"，还差{result['uncovered']}格挡。" if result["uncovered"] else "，预计能挡住。")
    text += f"。按预计{result['block']}格挡计算，单看留手伤害，预计损失{result['uncovered']}点生命。"
    if result.get("incoming"):
        text += f"计入剩余敌人{result['incoming']}点攻击后，共有{result['total_uncovered']}点未覆盖。"
    return text


def _false_trigger(text, plan, deployed):
    """Flag an invented immediate draw, not a conditional future draw or a deliberate wait."""
    fixed = not any(s.get("wait_for") for s in plan["steps"])
    for clause in re.split(r"[，,。；！]", text):
        if re.search(r"不会|不能|不触发|不抽牌|不自动|不打出|无需|不需要|不必|没有|并非|无法", clause):
            continue
        if fixed and re.search(r"等待.{0,10}抽牌|确认是否抽牌|未知抽牌触发", clause):
            return True
        if not (deployed or "地狱狂徒" in clause):
            continue
        if re.search(r"地狱狂徒[+＋」】\s]*(?:本身|会|能|可以|直接|立即)*(?:触发抽牌|抽牌|抽取|抽\d+张|的抽牌能力)|"
                     r"(?:自动打出|免费打出).{0,12}(?:手牌|手里|手中|已有|现有|索引)|"
                     r"(?:手牌|手里|手中|已有|现有).{0,10}自动打出", clause):
            return True
        if fixed and re.search(r"触发抽牌|立即抽牌|主动抽牌", clause):
            return True
    return False


def _claims_block_stops_debuff(text):
    """A positive block claim about a debuff, not damage in a mixed intent."""
    for clause in re.split(r"[，,。；;！]", text):
        if re.search(r"不能|无法|不会|不可|无需|不必|并非|不靠|不应|没有|未能|不防|不挡|若|如果", clause):
            continue
        if re.search(r"(?:防御|格挡)(?:牌|值)?(?:来|以|可以|能|可|用于|用来)?"
                     r"(?:应对|阻止|抵消|防止|抵挡|挡住|防住|避免|免受|抵御|防)"
                     r"(?:敌人|敌方)?的?(?:(?:卡牌)?减益|添加状态牌|塞牌)(?!后|造成|带来|附带|伤害|的伤害)", clause):
            return True
    return False


def _unverified_retain(context, plan, text):
    """Only check a named, unplayed card at an explicit pass, never a mid-turn hold."""
    if plan["finish"] != "end_turn" or not re.search("保留|留到|留给|留至", text):
        return
    payload = context["visual_observation"]
    sources = {s["id"]: s.get("text", "") for s in context["knowledge"]}
    played = {s["card_index"] for s in plan["steps"] if s["action"] == "play_card"}
    rules = context["public_target_rules"]
    if (payload["player"].get("statuses") is None
            or any("保留" in s.get("text", "") for s in context["knowledge"]
                   if s.get("section") == "机制 · 关键词与状态")
            or any("保留" in sources.get(rules[i].get("card_source_id"), "") for i in played)):
        return
    text = re.sub(r"""[\s“”‘’「」【】"']""", "", text)
    for i, card in enumerate(payload["hand"]):
        name = card.get("name")
        source = sources.get(rules[i].get("card_source_id"))
        if (i in played or not name or not source or "保留" in source
                or "保留" in (card.get("keywords") or [])):
            continue
        label = re.escape(name.rstrip("+＋")) + r"[+＋]?"
        if re.search(rf"(?:^|[，,。；;])(?:并|同时|再)?(?:保留(?:[一二两三四五1-5]张)?{label}"
                     rf"(?=$|[，,。；;！]|供后续|以备|待下|到下|用于下|下回合)|(?:把|将)?"
                     rf"{label}留(?:到|给|至)下回合)", text):
            return f"没有「{name}」跨回合保留的依据，普通未打手牌在回合末弃掉。"


def check_sequence(adapter, context, sequence):
    payload = context["visual_observation"]
    candidate = _opener(sequence, context)
    plan = build_turn(context, sequence)
    facts = _adopted_facts(context, plan)
    check = adapter.check(candidate, payload, context["knowledge"], tactics=context["tactics"],
                          multi_step=facts is not None and len(facts["cards"]) > 1)
    if facts:
        check["segment"] = facts
        check["reason_check"]["errors"].extend(_segment_errors(sequence["reason"], facts, payload))
    issue = ""
    if plan is not None and not plan["steps"]:
        issue = plan["continuation_check"]["reason"]
    elif check["basic_ok"]:
        issue = _conflict(candidate, payload, check["reason_check"]["errors"])
    if issue:
        check = dict(check, ok=False, basic_ok=False, errors=[issue, *check["errors"]])
    if (plan and plan.get("continuation_check") and (not plan["steps"] or check["basic_ok"])):
        rejected = plan["continuation_check"]
        if rejected.get("code") in {"slot", "limit", "unplayable", "target", "energy", "upgrade"}:
            check["replan"] = rejected
    if not check["basic_ok"]:
        return candidate, None, check, None, {}
    if facts and (mismatch := _count_conflict(context, plan, facts, sequence["reason"])):
        # No individual step can be blamed. Never dispatch or salvage a prefix of this answer.
        check["reason_check"].update(status="blocked", checked_reason=None)
        check["reason_check"]["errors"].insert(0, mismatch["reason"])
        check.update(ok=False, errors=[mismatch["reason"]], replan=mismatch)
        return candidate, None, check, None, {}
    reason = check["reason_check"]
    extra = {}
    proposal = candidate
    text = candidate["reason"]
    if plan and (note := _unverified_retain(context, plan, text)):
        reason["errors"].append(note)
        check["trigger_note"] = note
    if plan and _claims_block_stops_debuff(text):
        note = "格挡能吸收伤害，不能阻止减益或添加状态牌。"
        reason["errors"].append(note)
        check["trigger_note"] = check.get("trigger_note", "") + note
    if plan and context["tactics"].get("抽牌时触发的能力牌位"):
        powers = context["tactics"]["抽牌时触发的能力牌位"]
        deployed = any(step.get("card_index") in powers for step in plan["steps"])
        if deployed:
            check["trigger_note"] = check.get("trigger_note", "") + HELLRAISER_NOTE
        if _false_trigger(text, plan, deployed):
            reason["errors"].append(HELLRAISER_NOTE)
    if (plan and plan["boundary"] and not facts and not reason["checked_reason"]
            and re.search(r"\d|能量不足|费用不足|必定|保证|确保|付不起|无法支付", text)):
        reason["errors"].append("结算尚待核对，原理由中的费用或效果无法完整证实")
    if plan and re.search("回能|获得能量|恢复能量", text) and not re.search("不能|无法|没有|不会", text):
        turn = _Turn(context)
        if not any(turn.effects[s["card_index"]].energy and s.get("energy_after") is not None
                   for s in plan["steps"] if s["action"] == "play_card"):
            reason["errors"].append("已核对的步骤没有确定的回能效果")
    if plan and context["tactics"].get("回合末留手伤害") and re.search(
            r"结束回合.{0,10}(?:避免|免受|跳过|规避|躲避)|未知费用的牌", text):
        reason["errors"].append("留手伤害在回合末结算，直接结束不会跳过这次伤害")
    if plan and not facts and "清场" in text and plan["boundary"] != "目标可能已清空":
        reason["errors"].append("本段无法核实清场结论")
    if plan and plan.get("continuation_check"):
        reason["errors"].append("原理由针对完整序列，未作为已采用前段的依据")
    if plan and plan["finish"] == "wait" and re.search("最后结束回合|然后结束回合", text):
        reason["errors"].append("文字提到结束回合，动作只指定了等待")
    if reason["errors"] or not any(c.isalnum() for c in text):
        if not reason["errors"]:
            reason["errors"].append("缺少可读理由")
        reason.update(status="blocked", checked_reason=None)
        check = dict(check, ok=False, errors=list(reason["errors"]))
        # Keep the failed explanation in the audit only. No tactic is invented.
        extra.update(candidate_check=check, program_reason=True)
        check = dict(check, ok=True, errors=[])
        proposal = dict(candidate, reason=segment_summary(facts) if facts else "模型未给出可核实的理由，请核对局面和牌效。")
    elif reason["checked_reason"]:
        proposal = dict(candidate, reason=reason["checked_reason"])
        extra.update(candidate_check=check, program_reason=True)
    return candidate, proposal, check, plan, extra
