"""Shared decision hints from public card rules and anonymized player feedback.

Only the two message fields go to the model. Trials are disposable projections,
never an executable plan or a source of observed facts.
"""

from hashlib import sha256
import json
from itertools import combinations
from time import perf_counter

from .sts2_turn import (_Turn, _statuses, guard_line, move_issue, projected_hp as _hp,
                        project_moves as _trial, projection_facts as _facts)


# Keep specific comparisons in the trace, but share the preference across
# equivalent decisions. Only the selected principle can reach the model.
PRINCIPLES = {
    "易伤与有效伤害": "若都打同一目标，比较先施加易伤能多扣多少血。",
    "目标和过量伤害": "比较集火和转火后的剩余来袭，伤害够击倒时再看余费能否补防或打其他目标。",
    "存活和防守": "比较击倒或格挡后还会失多少血，玩家倾向少失血并兼顾输出。",
    "同费格挡和条件收益": "同费时先比较实际减伤，减伤相同再看额外收益。",
    "持续增益和升级": "不耽误击杀和防守时，玩家倾向尽早部署持续增益，哪怕本回合不触发。",
    "攻击降费": "从当前费用算总支出，比较降费后的输出和失血。",
    "能量与消耗": "没有额外收益时，玩家倾向少操作，可以剩能量结束。",
    "随机消耗与后续收益": "权衡缩小随机范围的收益和失去关键牌的风险。",
    "回合末随机攻击": "可把攻击牌留到本回合末供随机触发，不能据此保证击杀或减伤。",
}
RULE_FAMILIES = {
    "易伤与防守取舍": "存活和防守",
    "回合末留手伤害": "存活和防守",
    "无来袭时的格挡": "能量与消耗",
    "单张升级与格挡": "同费格挡和条件收益",
    "升级另一张武装": "同费格挡和条件收益",
    "消耗触发格挡": "同费格挡和条件收益",
    "余费与持续能力": "持续增益和升级",
    "易伤与集中攻击": "目标和过量伤害",
}
# Bump the revision when matching or arithmetic changes.
VERSION = "sts2-exp-12-" + sha256(json.dumps([PRINCIPLES, RULE_FAMILIES], sort_keys=True).encode()).hexdigest()[:10]


def _label(turn, i):
    return f'{turn.cards[i]["name"]}[{i}]'


def _available(turn, i):
    rule = turn.rules[i]
    return (bool(rule["allowed_target_indices"]) and type(turn.cost(i)) is int
            and type(turn.cards[i].get("upgraded")) is bool)


def _hit(rule, text, *, facts_only=False, **basis):
    family = RULE_FAMILIES.get(rule, rule)
    message = {"本局联动": text}
    if not facts_only:
        message["经验参考"] = PRINCIPLES[family]
    return dict(rule=rule, family=family, message=message, basis=basis)


def _free_hit_and_area(t, slots):
    live = [k for k, hp in enumerate(t.health) if hp]
    if len(live) != 1:
        return
    k = live[0]
    hits = [i for i in slots if t.effects[i].damage and not t.effects[i].loss and not t.effects[i].boundary]
    for i in hits:
        if t.cost(i) or not t.rules[i]["requires_enemy_target"]:
            continue
        for j in hits:
            if t.rules[j]["target"] != "AllEnemies" or t.cost(j) != t.energy:
                continue
            line = _trial(t, (i, k), (j, None))
            if not line or not line.health[k]:
                continue
            for other in hits:
                if not t.cost(other) or not t.rules[other]["requires_enemy_target"]:
                    continue
                basic = _trial(t, (i, k), (other, k))
                if basic and _hp(basic)[k] > _hp(line)[k]:
                    return _facts(t, line), _facts(t, basic)


def _idle_block(t, slots):
    """Only ordinary block and retaliation, with no visible source of damage or payoff."""
    if (not t.tactics.get("当前没有攻击意图") or t.tactics.get("回合末伤害待核对牌位")
            or t.held_risks() or t.random_block or any("缓慢" in _statuses(e) for e in t.enemies)
            or any(e.grants_random_block or e.upgrade or (e.boundary and not rule["unplayable"])
                   for e, rule in zip(t.effects, t.rules))):
        return
    guards = [i for i in slots if (t.effects[i].plain_block or t.effects[i].retaliate)
              and not t.effects[i].exhaust_self and _trial(t, (i, None))]
    if not guards:
        return
    labels = "、".join(_label(t, i) for i in guards)
    text = f"敌人不攻击，也无已知留手伤害。{labels}本回合可减少的失血为0。"
    basis = dict(slots=guards, saved_hp=0, sources=[t.rules[i]["card_source_id"] for i in guards])
    if any("减益" in (label or "") or "添加状态牌" in (label or "") for label in t.tactics.get("当前意图", [])):
        text += "格挡不能阻止减益或塞牌。"
        if comparison := _free_hit_and_area(t, slots):
            area, basic = comparison
            free, group = area["cards"]
            text += (f"若用零费{_label(t, free)}，配{_label(t, group)}合计{sum(area['costs'])}费，"
                     f"扣敌{sum(area['hp_loss'])}血，配{_label(t, basic['cards'][1])}则扣{sum(basic['hp_loss'])}血。")
            basis.update(area=area, basic=basic)
    if any(t.effects[i].retaliate for i in guards):
        text += "没有受击就不触发反伤。"
    return _hit("无来袭时的格挡", text, **basis)


def _upgrade_preview(t, slot, target):
    """Conditional on a manual selection. Never authorize a suffix across the choice."""
    if (not _available(t, slot) or t.effects[slot].upgrade != "one" or t.effects[slot].boundary
            or move_issue(t, dict(card_index=slot, target_index=None, upgrade_index=target))):
        return
    choice = t._branch()
    if not choice.advance(slot, None, upgrade_index=target) and choice.cards[target].get("upgraded"):
        return choice


def _upgrade_another(t, slots):
    upgrades = [i for i in slots if t.effects[i].upgrade == "one" and not t.effects[i].boundary]
    barriers = [i for i in slots if t.effects[i].retaliate and not t.effects[i].boundary]
    if len(upgrades) < 2 or not barriers or t.tactics.get("回合末伤害待核对牌位"):
        return
    hits = _incoming_hits(t)
    if not hits:
        return
    for i, j in combinations(upgrades, 2):
        future = _upgrade_preview(t, i, j)
        if not future or future.effects[j].upgrade != "all":
            continue
        for b in barriers:
            now = _upgrade_preview(t, i, b)
            if not now or not now.effects[b].retaliate:
                continue
            later = _trial(future, (b, None))
            direct = _trial(now, (b, None))
            if (not later or not direct or later.energy != direct.energy or later.cost(j) <= later.energy
                    or later._pressure(later.health) or direct._pressure(direct.health)):
                continue
            low, high = future.effects[b].retaliate * hits, now.effects[b].retaliate * hits
            if any(hp and damage and hp <= now.effects[b].retaliate * (enemy.get("intent_hits") or 0)
                   for enemy, hp, damage in zip(t.enemies, t.health, t.incoming)):
                continue  # A death can interrupt the remaining hits.
            text = (f"来袭{sum(n or 0 for n in t.incoming)}，共{hits}击。若先用{_label(t, i)}，"
                    f"选另一张{_label(t, j)}升级（upgrade_index={j}），余{future.energy}费足够重看后打"
                    f"{_label(t, b)}，合计{later.block}格挡、反伤{low}。改升屏障再用则{direct.block}挡、反伤{high}。"
                    "两者都挡满。另一张武装若升级，本场再抽到可升级全手牌。已出牌不能再升级，手选后wait。")
            return _hit("升级另一张武装", text, slot=i, other=j, barrier=b, hits=hits,
                        conditional_other=dict(block=later.block, retaliation=low),
                        conditional_barrier=dict(block=direct.block, retaliation=high))


def _incoming_hits(t):
    return sum(enemy.get("intent_hits") or 0 for enemy, damage in zip(t.enemies, t.incoming) if damage)


def _single_upgrade(t, slots, attack, *prefix):
    """Compare an explicit hypothetical choice only. A live plan must stop at selection."""
    i, k = attack
    if (not any(t.effects[u].upgrade == "one" for u in slots) or t.tactics.get("回合末伤害待核对牌位")
            or t.cards[i].get("upgraded") is not False or not t.effects[i].damage
            or t.effects[i].boundary or t.effects[i].loss or t.effects[i].block
            or "缓慢" in _statuses(t.enemies[k])):
        return
    before = _trial(t, *prefix)
    if not before or not before._pressure(before.health):
        return
    for u in before.left:
        if before.effects[u].upgrade != "one":
            continue
        guard = next((g for g in slots if g in before.left and before.effects[g].plain_block
                      and not before.effects[g].boundary and before.cost(g) == before.cost(u)), None)
        if guard is None:
            continue
        defended = _trial(before, (guard, None), attack)
        if not defended or not defended.health[k]:
            continue
        choice = _upgrade_preview(before, u, i)
        if not choice:
            continue
        result = _trial(choice, attack)
        if (not result or result.energy != defended.energy or choice.cost(i) != before.cost(i)
                or choice.block != defended.block
                or result.block != defended.block or choice._pressure(choice.health)
                or result.hp != defended.hp or _hp(result)[k] >= _hp(defended)[k]):
            continue
        base, upgraded = _facts(t, defended), _facts(t, result)
        lead = "若先用" + "、".join(_label(t, j) for j, _ in prefix) + "，" if prefix else ""
        text = (f"来袭{t.incoming[k]}。{lead}{_label(t, u)}与{_label(t, guard)}都花{before.cost(u)}费，"
                f"任选一张格挡就到{choice.block}，余{choice.energy}费。"
                f"{_label(t, i)}打出需{choice.cost(i)}费，普通扣敌{base['hp_loss'][k]}血，"
                f"若用{_label(t, u)}手动升级后再打，可扣{upgraded['hp_loss'][k]}血。"
                f"若选升级，本段停在升级牌，upgrade_index={i}，finish用wait，重看后再决定攻击。")
        upgraded["boundary"] = "假设手动升级完成后再攻击，需重新核对"
        return _hit("单张升级与格挡", text, defended=base, upgrade_slot=u, upgrade_target=i,
                    energy_at_choice=choice.energy, conditional_after_choice=upgraded)


def _guard_tradeoff(t, line, k, basis):
    """Compare only the last payment in a verified vulnerability example."""
    last = line.steps[-1]
    attack = basis.get("combined", basis["with_bonus"])
    if (line.energy or not last["cost"] or not line.health[k] or not attack["uncovered"]
            or t.tactics.get("回合末伤害待核对牌位")):
        return
    prefix = [(s["card_index"], s["target_index"]) for s in line.steps[:-1]]
    for guard in line.left:
        effect = t.effects[guard]
        if not effect.plain_block or effect.boundary or t.cost(guard) != last["cost"]:
            continue
        defended = _trial(t, *prefix, (guard, None))
        if not defended or defended.energy != line.energy:
            continue
        defense = _facts(t, defended)
        saved = attack["uncovered"] - defense["uncovered"]
        if saved <= 0 or not defense["hp_loss"][k]:
            continue
        common = "再用".join(_label(t, i) for i, _ in prefix)
        extra = _label(t, last["card_index"])
        text = (f"来袭{t.incoming[k]}，现有格挡{t.block}。若用{common}，余{last['cost']}费。"
                f"易伤下追加{extra}，敌余{attack['hp_after'][k]}血，格挡{line.block}，预计失血{attack['uncovered']}。"
                f"同费改用{_label(t, guard)}，敌余{defense['hp_after'][k]}血，格挡{defended.block}，"
                f"预计失血{defense['uncovered']}。")
        return _hit("易伤与防守取舍", text, **basis, defended=defense, saved_hp=saved,
                    damage_given_up=attack["hp_loss"][k] - defense["hp_loss"][k])


def _focus_attacker(t, slots, attacking):
    """Compare concentrating two hits with splitting them across active attackers."""
    if t.tactics.get("回合末伤害待核对牌位") or not t._pressure(t.health):
        return
    sources = [i for i in slots if t.effects[i].vulnerable and not t.effects[i].damage
               and not t.effects[i].loss and not t.effects[i].boundary and t.rules[i]["requires_enemy_target"]]
    hits = [i for i in slots if t.effects[i].damage and not t.effects[i].vulnerable
            and not t.effects[i].loss and not t.effects[i].boundary and t.rules[i]["requires_enemy_target"]]
    if not sources or len(hits) < 2:
        return
    for k in sorted(attacking, key=lambda k: -t.incoming[k]):
        if t.vulnerable[k] or set(_statuses(t.enemies[k])) & {"人工制品", "振翅", "缓慢"}:
            continue
        for s in sources:
            setup = _trial(t, (s, k))
            if not setup or not setup.vulnerable[k]:
                continue
            for a, b in combinations(hits, 2):
                if setup.cost(b) < setup.cost(a):
                    a, b = b, a
                focus = _trial(setup, (a, k), (b, k))
                if not focus or focus.health[k] or not any(focus.health):
                    continue
                for other in attacking:
                    if other == k:
                        continue
                    split = _trial(setup, (a, k), (b, other))
                    if (not split or not split.health[other] or split.block != focus.block
                            or split.energy != focus.energy
                            or split._pressure(split.health) <= focus._pressure(focus.health)):
                        continue
                    result = _facts(t, focus)
                    evidence = dict(target=k, focus=result, split=_facts(t, split))
                    text = (f"敌人索引{k}有{t.health[k]}生命加格挡。{_label(t, s)}给它易伤后，"
                            f"{_label(t, a)}打它仍剩{_hp(split)[k]}血，若{_label(t, b)}也打它可击倒。"
                            f"三张合计{sum(result['costs'])}费，余{focus.energy}费，未挡{result['uncovered']}。"
                            f"末击转打索引{other}则未挡{evidence['split']['uncovered']}。")
                    if result["uncovered"]:
                        text += _remaining_upgrade(t, focus, evidence)
                    if evidence.get("conditional_upgrade", result)["uncovered"] < focus.hp:
                        return _hit("易伤与集中攻击", text, **evidence)


def _remaining_upgrade(t, focus, evidence):
    """An upgrade in the remaining hand ends the segment, even with a unique target."""
    for u in focus.left:
        if focus.effects[u].upgrade != "one":
            continue
        targets = [j for j in focus.left if j != u and focus.cards[j].get("upgraded") is not True
                   and not focus.rules[j]["unplayable"]]
        if len(targets) != 1:
            continue
        j = targets[0]
        choice = _upgrade_preview(focus, u, j)
        if choice and choice.block > focus.block:
            facts = _facts(t, choice)
            facts.update(upgrade_target=j, boundary="需手动选择升级目标")
            evidence["conditional_upgrade"] = facts
            return (f"若余费用{_label(t, u)}，总格挡{choice.block}，未挡{facts['uncovered']}。"
                    f"此时仅可升级{_label(t, j)}，upgrade_index={j}，手选后wait。")
    return ""


def _vulnerable(t, slots, alive, pressure):
    # Compare the same two objects against the same enemy. Ambiguous target
    # priorities and mixed modifiers make a generic ordering claim misleading.
    attacking = [k for k in alive if t.incoming[k]]
    if len(attacking) > 1:
        return _focus_attacker(t, slots, attacking)
    if len(alive) > 1 and not attacking:
        return
    k = (attacking or alive)[0]
    if t.vulnerable[k] or set(_statuses(t.enemies[k])) & {"人工制品", "振翅", "缓慢"}:
        return
    candidates = []
    for i in slots:
        a = t.effects[i]
        if not a.vulnerable or k not in t.rules[i]["allowed_target_indices"] or a.boundary or a.loss:
            continue
        for j in slots:
            b = t.effects[j]
            if (i == j or k not in t.rules[j]["allowed_target_indices"] or not b.damage
                    or b.vulnerable or b.boundary or b.loss or b.per_exhaust and a.exhaust_self):
                continue
            before = _trial(t, (j, k), (i, k))
            after = _trial(t, (i, k), (j, k))
            if not before or not after or before.energy != after.energy or before.block != after.block:
                continue
            diff = _hp(before)[k] - _hp(after)[k]
            if diff <= 0 or after._pressure(after.health) >= after.hp:
                continue
            setup = _trial(t, (i, k))
            if not setup or not setup.vulnerable[k]:
                continue
            normal, boosted = t.damage(b, k), setup.damage(b, k)
            # Do not attribute an unrelated strength or pile-count change to vulnerability.
            setup.vulnerable[k] = False
            if normal != setup.damage(b, k) or boosted <= normal:
                continue
            # Rank evidence only. Break an equal gain by actual exposure, HP
            # loss and cost, then stable identities rather than hand position.
            rank = (diff, -after._pressure(after.health), _hp(t)[k] - _hp(after)[k],
                    after.energy, t.cards[i]["name"], t.cards[j]["name"])
            candidates.append((rank, i, j, normal, boosted, before, after))
    if not candidates:
        return
    candidates.sort(key=lambda row: row[0], reverse=True)
    rank, i, j, normal, boosted, before, after = candidates[0]
    a = t.effects[i]
    target = "目标" if len(alive) == 1 else f"敌人索引{k}"
    hit = f"造成{t.damage(a, k)}伤后" if a.damage else ""
    text = f"{_label(t, i)}{hit}给{target}易伤。"
    basis = dict(target=k, mechanism="施加易伤后，后续攻击增伤50%", damage_before=normal,
                 damage_after=boosted, extra_hp_loss=rank[0],
                 without_bonus=_facts(t, before), with_bonus=_facts(t, after))
    line = after
    label = _label(t, j)
    # Mention at most one other matching hit. Both orders must actually work,
    # with identical results, without assuming a draw, a discount or a kill.
    for _, source, other, low, high, _, _ in candidates[1:]:
        if source != i or (low, high) != (normal, boosted):
            continue
        three = _trial(t, (i, k), (j, k), (other, k))
        reverse = _trial(t, (i, k), (other, k), (j, k))
        if not three or not reverse or three._pressure(three.health) >= three.hp:
            continue
        if not three.health[k]:
            if pressure and len(alive) == 1 and not reverse.health[k]:
                paid = sum(step["cost"] for step in three.steps)
                text += (f"若再用{_label(t, j)}和{_label(t, other)}，三张合计{paid}费，"
                         f"预计扣敌{_hp(t)[k]}血，来袭目标离场，用 wait 等结算。")
                return _hit("易伤与有效伤害", text, facts_only=True, **basis, combined=_facts(t, three))
            continue
        if (three.health != reverse.health or three.energy != reverse.energy or three.block != reverse.block
                or after.health[k] - three.health[k] != boosted):
            continue
        line = three
        label += f"和{_label(t, other)}均"
        basis["combined"] = _facts(t, line)
        break
    if pressure and len(alive) == 1 and all(result.health[k] for *_, result in candidates):
        if comparison := _single_upgrade(t, slots, (j, k), (i, k)):
            return comparison
        if tradeoff := _guard_tradeoff(t, line, k, basis):
            return tradeoff
    count = "三" if line is not after else "两"
    cost = sum(s["cost"] for s in line.steps)
    text += (f"同一目标有易伤时，{label}从{normal}伤变{boosted}伤。"
             f"这{count}张若都出，合计{cost}费，余{line.energy}费，"
             f"目标扣血{_hp(t)[k]-_hp(line)[k]}，剩{_hp(line)[k]}血。")
    if not any(line.health):
        return _hit("易伤与有效伤害", text + "若采用则用 wait 等结算。", facts_only=True, **basis)
    if line is not after:
        text += "三张均确定结算，无需等新画面。"
    if pressure:
        text += f"此时未覆盖来袭{line._pressure(line.health)}。"
    return _hit("易伤与有效伤害", text, **basis)


def _area_clear(t, slots, alive):
    """Only a complete projection can displace the usual defense or resource hint."""
    attacks = [i for i in slots if t.rules[i]["target"] == "AllEnemies"
               and t.effects[i].damage and not t.effects[i].loss and not t.effects[i].boundary]
    for i in sorted(attacks, key=lambda n: (t.cost(n), t.cards[n]["name"])):
        direct = _trial(t, (i, None))
        if not direct or any(direct.health):
            continue
        damage = [t.damage(t.effects[i], k) for k in alive]
        required = [t.health[k] for k in alive]
        text = (f"{_label(t, i)}单独打出花{t.cost(i)}费，立即群攻，target_index=null。"
                f"按存活敌人顺序，预计伤害{damage}，生命加格挡{required}。"
                "预计可见敌人全部离场，若采用则用 wait 等结算。")
        return _hit("目标和过量伤害", text, facts_only=True, enemies=alive, damage=damage,
                    hp_and_block=required, direct=_facts(t, direct))


def _overkill(t, slots, alive, pressure):
    if len(alive) < 2:
        return
    for i in slots:
        effect = t.effects[i]
        if not effect.damage or effect.boundary or effect.loss or not t.rules[i]["requires_enemy_target"]:
            continue
        for k in alive:
            if pressure and not t.incoming[k]:
                continue
            single = _trial(t, (i, k))
            if not single or single.health[k]:
                continue
            for j in slots:
                if (j == i or not t.effects[j].damage or t.effects[j].loss
                        or not t.rules[j]["requires_enemy_target"]):
                    continue
                for other in alive:
                    if other == k:
                        continue
                    split = _trial(t, (i, k), (j, other))
                    if not split or _hp(split)[other] >= _hp(t)[other]:
                        continue
                    text = (f"{_label(t, i)}单独打敌人索引{k}已足以击倒，余{single.energy}费。"
                            f"{_label(t, j)}若打敌人索引{other}，可再扣{_hp(t)[other]-_hp(split)[other]}点生命。")
                    basis = dict(single=_facts(t, single), split=_facts(t, split))
                    if not any(split.health):
                        text += "若按此结算，可见目标可能全部离场，finish 用 wait。"
                        return _hit("目标和过量伤害", text, facts_only=True, **basis)
                    elif single._pressure(single.health):
                        text += f"两张后余{split.energy}费，未覆盖来袭{split._pressure(split.health)}。"
                        # Compare spending the same energy on block when it actually reduces loss.
                        for guard in single.left:
                            if not t.effects[guard].plain_block or single.cost(guard) != single.cost(j):
                                continue
                            defend = _trial(t, (i, k), (guard, None))
                            if defend and defend._pressure(defend.health) < split._pressure(split.health):
                                text += (f"同费的{_label(t, guard)}若替代{_label(t, j)}，"
                                         f"未覆盖来袭{defend._pressure(defend.health)}。")
                                basis["defend"] = _facts(t, defend)
                                break
                    return _hit("目标和过量伤害", text, **basis)


def _damage_summary(t):
    rows = t.held_risks()
    incoming = sum(n or 0 for n in t.incoming)
    if rows:
        labels = "、".join(dict.fromkeys(r["name"] for r in rows))
        damage = sum(r["damage"] for r in rows)
        return f"{labels}留手时回合末共造成{damage}点伤害，敌人攻击{incoming}，现有格挡{t.block}。"
    return f"可见来袭{incoming}，现有格挡{t.block}，生命{t.hp}。"


def _exhaust_defense(t, slots):
    """Isolate the extra block by swapping deployment and a certain self-exhaust."""
    powers = [i for i in slots if t.effects[i].block_on_exhaust]
    if not powers or t.tactics.get("回合末伤害待核对牌位"):
        return
    guards = [i for i in slots if t.effects[i].plain_block and not t.effects[i].boundary
              and not t.effects[i].exhaust_self]
    for x in slots:
        e = t.effects[x]
        if not e.exhaust_self or e.boundary or e.loss or e.requires_exhaust or e.damage:
            continue
        for p in powers:
            for target in t.rules[x]["allowed_target_indices"]:
                before = _trial(t, (x, target), (p, None))
                after = _trial(t, (p, None), (x, target))
                if (not before or not after or before.energy != after.energy or before.health != after.health
                        or after.block - before.block != t.effects[p].block_on_exhaust):
                    continue
                # The target is just a witness. Do not suggest a target based on hand/enemy order.
                base, line = before, after
                for g in guards:
                    direct = _trial(before, (g, None))
                    combined = _trial(after, (g, None))
                    if (direct and combined and direct.energy == combined.energy
                            and combined._pressure(combined.health) < line._pressure(line.health)):
                        base, line = direct, combined
                gain = base._pressure(base.health) - line._pressure(line.health)
                if gain <= 0 or line._pressure(line.health) >= line.hp:
                    continue
                facts = _facts(t, line)
                text = (_damage_summary(t) + f"若先部署{_label(t, p)}，"
                        f"{_label(t, x)}消耗自身时多得{after.block-before.block}格挡。")
                if line is not after:
                    text += f"再配{_label(t, line.steps[-1]['card_index'])}，"
                text += (f"合计{sum(facts['costs'])}费，格挡{line.block}，预计失血{facts['uncovered']}，"
                         f"比先消耗后部署少掉{gain}血。")
                basis = dict(activated=facts, late=_facts(t, base), saved_hp=gain)
                if t.held_risks():
                    basis["held"] = t.held_risks()
                attacks = [i for i in slots if t.rules[i]["requires_enemy_target"] and t.effects[i].damage
                           and not t.effects[i].boundary and not t.effects[i].loss]
                if len(attacks) == 2:
                    k = min((k for k, hp in enumerate(t.health) if hp), key=t.health.__getitem__)
                    a, b = attacks
                    pair = _trial(t, (a, k), (b, k))
                    if pair and pair.health[k]:
                        basis["pair"] = _facts(t, pair)
                        text += (f"{_label(t, a)}和{_label(t, b)}单独合击"
                                 f"敌人索引{k}后仍剩{_hp(pair)[k]}血。")
                return _hit("消耗触发格挡", text, **basis)


def _spare_power(t, slots, base):
    """Compare deploying a known ability without spending the defensive budget."""
    powers = [i for i in slots if "类型 能力" in t.texts.get(t.rules[i].get("card_source_id"), "")]
    if not powers or t.tactics.get("费用不明的牌位") or t.tactics.get("回合末伤害待核对牌位"):
        return
    if base._pressure(base.health) >= base.hp:
        return
    # An unverified upgrade or missing rule can exclude a payable card from
    # the comparison. That does not prove the energy is spare.
    if any(j not in slots and not base.rules[j]["unplayable"]
           and (type(base.cost(j)) is not int or base.cost(j) <= base.energy) for j in base.left):
        return
    for i in powers:
        effect = base.effects[i]
        if effect.boundary or effect.loss or effect.end_turn_attacks:
            continue
        both = _trial(base, (i, None))
        if (not both or both.block != base.block or both.hp != base.hp
                or both._pressure(both.health) != base._pressure(base.health)):
            continue
        # Extra defense or an immediate attack may compete for this energy.
        alternatives = [j for j in slots if j in base.left and j != i and base.cost(j) <= base.energy]
        if any(base.effects[j].boundary or base.effects[j].upgrade or base.effects[j].needs_choice
               for j in alternatives):
            continue
        if sum(base.cost(j) for j in alternatives if base.effects[j].damage or
               (base.effects[j].block and base._pressure(base.health))) > both.energy:
            continue
        label = _label(base, i)
        text = f"{label}花{base.cost(i)}费，部署本身不加格挡。"
        if effect.block_on_exhaust:
            text += f"本场此后每消耗一张牌获得{effect.block_on_exhaust}格挡。"
        if base.steps:
            text = f"此时余{base.energy}费，" + text
        elif not alternatives:
            loss = both._pressure(both.health)
            result = f"都还差{loss}点格挡，预计失血{loss}" if loss else "都预计不失血"
            text += f"这是唯一可打的牌，部署和直接结束{result}。"
        return text, _facts(t, both)


def _held_attacks(t, slots, guard, basis):
    """One optional damage comparison, with the same block as the example."""
    if len(t.enemies) != 1:
        return ""
    attacks = [i for i in slots if t.effects[i].damage and not t.effects[i].loss
               and not t.effects[i].boundary and t.rules[i]["requires_enemy_target"]]
    if len(attacks) < 2:
        return ""
    a, b = attacks[:2]
    pair = _trial(t, (a, 0), (b, 0))
    if not pair:
        return ""
    basis["attacks"] = _facts(t, pair)
    text = f"{_label(t, a)}与{_label(t, b)}合计扣血{_hp(t)[0]-_hp(pair)[0]}，余{pair.energy}费。"
    if guard.steps and any(pair.health):
        combined = _trial(pair, *((s["card_index"], None) for s in guard.steps))
        if combined and not combined._pressure(combined.health):
            basis["combined"] = _facts(t, combined)
            text += f"配上述格挡共{t.energy-combined.energy}费，预计不失血。"
    return text


def _defense(t, slots, pressure):
    """Compare the same block budget against attacks and end-of-turn damage."""
    held = t.held_risks()
    urgent = pressure >= t.hp
    guards = [i for i in slots if t.effects[i].block and not t.effects[i].loss]
    text = _damage_summary(t)
    evidence = dict(hp=t.hp, incoming=t.incoming, block=t.block, uncovered=pressure)
    if held:
        evidence.update(held=held, incoming=sum(n or 0 for n in t.incoming))
    if urgent:
        text += f"若局面不变，至少还需减免{pressure-t.hp+1}点才能存活。"
    if t.player_needs_check():
        text += t.player_check_reason() + "，本段若出牌只能列一步，等新画面再决定后续。"
    if (t._known_triggers() and t.dexterity is not None and t.tactics.get("本回合出牌上限") != 1
            and not t.tactics.get("回合末伤害待核对牌位")):
        # Stop as soon as known damage is covered. Reuse this projection so
        # that a point of energy cannot be promised to both a guard and a power.
        line = guard_line(t, depth=2)
        if line.steps:
            evidence["guard" if held else "example"] = _facts(t, line)
            labels = "、".join(_label(t, s["card_index"]) for s in line.steps)
            text += f"{labels}可增加至少{line.block-t.block}格挡，"
            remaining = line._pressure(line.health)
            if remaining:
                text += f"按下限还差{remaining}点。"
            else:
                text += "已挡满。"
                if any(i in slots and line.effects[i].plain_block and not line.effects[i].boundary
                       and line.cost(i) <= line.energy for i in line.left):
                    text += "再叠普通格挡可减少的失血为0。"
        elif held and not pressure:
            text += "现有格挡已足够。"
        if not urgent and (power := _spare_power(t, slots, line)):
            note, evidence["with_power"] = power
            return _hit("余费与持续能力", text + note, **evidence)
        if held and not urgent:
            text += _held_attacks(t, slots, line, evidence)
    elif guards:
        text += "无法确认最终格挡。"
    if not held and not urgent and (not pressure or not guards or len(slots) < 2):
        return
    if urgent and guards:
        printed = [i for i in guards if not t.effects[i].boundary and not t.effects[i].needs_choice]
        full = next((i for i in slots if t.effects[i].damage and not t.effects[i].block
                     and not t.effects[i].energy and t.cost(i) == t.energy and t.energy > 0), None)
        if (full is not None and printed and all(t.cost(i) > 0 for i in guards)
                and not t.tactics.get("费用不明的牌位")
                and all(t.rules[i]["unplayable"] or t.cost(i) != 0 for i in t.left)):
            text += f"{_label(t, full)}先出花完{t.energy}费，按当前费用付不起任何格挡牌。"
            evidence["payment"] = dict(slot=full, cost=t.cost(full), energy_after_payment=0)
        if printed:
            guard = max(printed, key=lambda i: (bool(t.effects[i].upgrade), t.effects[i].block))
            example = evidence.get("guard") or evidence.get("example")
            if not example or guard not in example["cards"]:
                e = t.effects[guard]
                label = "并升级全手牌" if e.upgrade == "all" else ""
                text += f"{_label(t, guard)}花{t.cost(guard)}费，牌面加{e.block}格挡{label}。"
                evidence["printed_guard"] = dict(slot=guard, cost=t.cost(guard), printed=e.block,
                                                   source=t.rules[guard]["card_source_id"])
    return _hit("回合末留手伤害" if held else "存活和防守", text, **evidence)


def _block(t, slots, pressure):
    if not pressure:
        return
    blocks = [i for i in slots if t.effects[i].plain_block and not t.effects[i].boundary]
    for i, j in combinations(blocks, 2):
        if t.cost(i) != t.cost(j):
            continue
        a, b = _trial(t, (i, None)), _trial(t, (j, None))
        if not a or not b or a.block == b.block or min(a.block, b.block)-t.block >= pressure:
            continue
        text = (f"未覆盖来袭{pressure}。同为{t.cost(i)}费，{_label(t, i)}至少挡{a.block-t.block}，"
                f"{_label(t, j)}至少挡{b.block-t.block}。")
        basis = dict(first=_facts(t, a), second=_facts(t, b))
        bonus = next((n for n in (i, j) if t.effects[n].exhausted_bonus), None)
        if bonus is not None:
            for n in slots:
                if not t.effects[n].exhaust_self or t.effects[n].loss or t.effects[n].requires_exhaust:
                    continue
                target = t.rules[n]["allowed_target_indices"][0]
                setup = _trial(t, (n, target))
                follow = _trial(t, (n, target), (bonus, None))
                if setup and follow:
                    text += f"若{_label(t, n)}先消耗自身，{_label(t, bonus)}可挡{follow.block-setup.block}。"
                    basis["after_exhaust"] = _facts(t, follow)
                    break
            if "after_exhaust" not in basis:
                risk = next((n for n in slots if t.effects[n].random_exhaust
                             and t.cost(n)+t.cost(bonus) <= t.energy), None)
                if risk is not None:
                    text += f"{_label(t, risk)}会随机消耗手牌，不能保证随后还能打出{_label(t, bonus)}。"
                    basis["random_slot"] = risk
        return _hit("同费格挡和条件收益", text, **basis)


def _discount(t, slots, alive, pressure):
    held = t.held_risks()
    if held and (not pressure or t.tactics.get("回合末伤害待核对牌位")):
        return
    for i, effect in enumerate(t.effects):
        if (not effect.discount or type(t.cost(i)) is not int or not t.cost(i)
                or t.rules[i]["target"] != "AllEnemies" or t.cards[i].get("upgraded") is None):
            continue
        direct = _trial(t, (i, None))
        # A price comparison only. Compare a feasible number of attacks, without
        # sending an attack order or any target choice to the model.
        attacks = [j for j in slots if j != i and t.effects[j].damage and not t.effects[j].loss
                   and not t.effects[j].boundary and t.rules[j]["requires_enemy_target"]]
        for k in alive:
            moves = []
            prices = [t.cost(i)]
            for j in attacks:
                if not prices[-1]:
                    break
                setup = _trial(t, *moves, (j, k))
                if not setup or not setup.health[k] or setup.cost(i) >= prices[-1]:
                    continue
                moves.append((j, k))
                prices.append(setup.cost(i))
            while moves:
                combined = _trial(t, *moves, (i, None))
                if combined:
                    if held:
                        # Displace the held-damage hint only when the discount also
                        # removes an attack, without borrowing energy from defense.
                        if (not direct or combined.energy < direct.energy or not t.incoming[k]
                                or not direct.health[k] or combined.health[k]
                                or combined._pressure(combined.health) >= direct._pressure(direct.health)):
                            break
                        first = "、".join(_label(t, j) for j, _ in moves)
                        text = (_damage_summary(t) + f"单用{_label(t, i)}花{prices[0]}费，"
                                f"预计失血{direct._pressure(direct.health)}。若先用{first}打敌人索引{k}，"
                                f"{_label(t, i)}降至{prices[-1]}费，合计{t.energy-combined.energy}费，"
                                f"可击倒该攻击者，预计失血{combined._pressure(combined.health)}。")
                        return _hit("攻击降费", text, prices=prices, held=held, example=_facts(t, combined),
                                    direct=_facts(t, direct))
                    paid = sum(step["cost"] for step in combined.steps[:-1])
                    text = (f"{_label(t, i)}当前{prices[0]}费。若先支付{paid}费打出{len(moves)}张攻击，"
                            f"费用降至{prices[-1]}，合计{paid+prices[-1]}费，余{combined.energy}费。")
                    if pressure:
                        text += f"当前未覆盖来袭{pressure}。"
                    return _hit("攻击降费", text, prices=prices, example=_facts(t, combined),
                                direct=_facts(t, direct) if direct else None)
                moves.pop()
                prices.pop()


def _upgraded_block_and_hits(t, setup, i):
    """Describe a payable mix of block and damage after a mass upgrade, without choosing a target."""
    attackers = [k for k, n in enumerate(t.incoming) if n and t.health[k]]
    if len(attackers) < 2 or any(_statuses(t.enemies[k]) for k in attackers):
        return
    hits = [j for j in setup.left if setup.rules[j]["requires_enemy_target"]
            and setup.effects[j].damage and not setup.effects[j].boundary and not setup.effects[j].loss
            and not setup.effects[j].discount and not setup.effects[j].vulnerable]
    for g in setup.left:
        e = setup.effects[g]
        if (not e.vulnerable or not e.block or e.damage or e.boundary or e.loss or not setup.cards[g].get("upgraded")
                or not setup.rules[g]["requires_enemy_target"]):
            continue
        for a, b in combinations(hits, 2):
            if setup.cost(a) and setup.cost(b):
                continue
            rows = []
            for k in attackers:
                together = _trial(setup, (g, k), (a, k), (b, k))
                if not together or together._pressure(together.health) or together.health[k]:
                    break
                rows.append(_facts(t, together))
            if len(rows) != len(attackers):
                continue
            text = (f"若用{_label(t, i)}，余{setup.energy}费。升级后的{_label(setup, g)}给易伤，"
                    f"总格挡{rows[0]['block_gain']+t.block}。{_label(setup, a)}和{_label(setup, b)}分别"
                    f"{setup.cost(a)}费和{setup.cost(b)}费。四张合计{sum(rows[0]['costs'])}费。"
                    f"易伤和两击集中在同一名攻击者可击倒它，目标原索引{attackers}任选其一。")
            return _hit("持续增益和升级", text, facts_only=True, targets=attackers, examples=rows)


def _power_kill(t, slots, i):
    attacks = [j for j in slots if t.effects[j].damage and not t.effects[j].boundary
               and not t.effects[j].loss and t.rules[j]["requires_enemy_target"]]
    for k, hp in enumerate(t.health):
        if not hp:
            continue
        for a, b in combinations(attacks, 2):
            strikes = ((a, k), (b, k))
            without = _trial(t, *strikes)
            if not without or not without.health[k]:
                continue
            with_power = _trial(t, (i, None), *strikes)
            if with_power and not with_power.health[k]:
                if not t.incoming[k] and with_power._pressure(with_power.health):
                    continue
                text = (f"{_label(t, a)}和{_label(t, b)}打敌人索引{k}后仍有{_hp(without)[k]}生命。"
                        f"若先用{_label(t, i)}，这两击可击倒该目标，余{with_power.energy}费。")
                return _hit("持续增益和升级", text, direct=_facts(t, without), setup=_facts(t, with_power))


def _upgrade_tradeoff(t, slots, pressure):
    """Compare what the same remaining energy buys after a whole-hand upgrade."""
    if not pressure or not any(e.on_draw_attack for e in t.effects):
        return
    for i in slots:
        if t.effects[i].upgrade != "all":
            continue
        setup = _trial(t, (i, None))
        if not setup:
            continue
        for j in setup.left:
            if not setup.effects[j].plain_block or setup.effects[j].boundary:
                continue
            prefix = ((i, None), (j, None))
            defended = _trial(t, *prefix)
            if not defended or defended._pressure(defended.health) >= defended.hp:
                continue
            powers = [k for k in defended.left if defended.effects[k].on_draw_attack]
            for k in powers:
                power = _trial(t, *prefix, (k, None))
                if not power or power.energy != 0:
                    continue
                for a in defended.left:
                    e = defended.effects[a]
                    if (not e.damage or e.boundary or e.loss or not t.rules[a]["requires_enemy_target"]
                            or defended.cost(a) != defended.cost(k)):
                        continue
                    # A single target avoids suggesting a preferred enemy by position.
                    targets = [n for n, h in enumerate(defended.health) if h]
                    if len(targets) != 1:
                        continue
                    target = targets[0]
                    attack = _trial(t, *prefix, (a, target))
                    if not attack or power.block != attack.block or power.energy != attack.energy:
                        continue
                    loss = _hp(t)[target] - _hp(attack)[target]
                    if not loss:
                        continue
                    text = (f"已知来袭合计{sum(x or 0 for x in t.incoming)}。若{_label(t, i)}升级手牌再用"
                            f"{_label(setup, j)}，格挡至少{defended.block}，余{defended.energy}费。"
                            f"同费的{_label(defended, k)}仅在后续抽到相应攻击时触发，本次不抽牌、不攻击。"
                            f"{_label(defended, a)}本次扣血{loss}。")
                    return _hit("持续增益和升级", text, facts_only=True, after_block=_facts(t, defended),
                                future_trigger=_facts(t, power), direct_hit=_facts(t, attack))


def _power(t, slots, pressure):
    for i in slots:
        effect = t.effects[i]
        if not (effect.upgrade == "all" or effect.on_draw_attack or effect.strength or effect.dexterity):
            continue
        if t.rules[i]["target"] != "Self" or effect.loss:
            continue
        setup = _trial(t, (i, None))
        if not setup or setup._pressure(setup.health) >= setup.hp:
            continue
        if effect.upgrade == "all" and pressure:
            if comparison := _upgraded_block_and_hits(t, setup, i):
                return comparison
        if effect.strength or effect.upgrade == "all":
            if kill := _power_kill(t, slots, i):
                return kill
        if effect.on_draw_attack and not pressure:
            return _hit("持续增益和升级",
                        f"{_label(t, i)}部署后余{setup.energy}费，仅之后抽到对应攻击时触发，手中已有牌不会自动打出。",
                        setup=_facts(t, setup))
        for j in slots:
            if i == j or t.effects[j].loss or t.effects[j].boundary:
                continue
            if pressure and not t.effects[j].plain_block:
                continue
            if not pressure and not t.effects[j].damage:
                continue
            target = t.rules[j]["allowed_target_indices"][0]
            direct = _trial(t, (j, target))
            line = _trial(t, (i, None), (j, target))
            if not direct or not line or not any(direct.health):
                continue
            if pressure:
                for b in slots if effect.upgrade == "all" else ():
                    if not t.effects[b].retaliate or t.effects[b].boundary:
                        continue
                    barrier = _trial(t, (b, None))
                    if (barrier and barrier.energy == line.energy and not barrier._pressure(barrier.health)
                            and not line._pressure(line.health) and (hits := _incoming_hits(t))):
                        reflected = hits * t.effects[b].retaliate
                        text = (f"来袭{sum(x or 0 for x in t.incoming)}。{_label(t, i)}配{_label(setup, j)}"
                                f"共{line.block}格挡。单用{_label(t, b)}也有{barrier.block}格挡，"
                                f"同样挡满，若受击{hits}次还可反伤{reflected}。")
                        return _hit("同费格挡和条件收益", text, facts_only=True, setup=_facts(t, line),
                                    barrier=_facts(t, barrier), retaliation=reflected)
                low, high = direct.block-t.block, line.block-setup.block
                label = "格挡下限"
            else:
                low = sum(_hp(t))-sum(_hp(direct))
                high = sum(_hp(setup))-sum(_hp(line))
                label = f"对敌人索引{target}的扣血" if target is not None else "总扣血"
            if high <= low:
                continue
            text = (f"若先用{_label(t, i)}，{_label(t, j)}{label}从{low}变{high}，两张后余{line.energy}费。")
            if pressure:
                text += f"按格挡下限未覆盖来袭{line._pressure(line.health)}。"
            return _hit("持续增益和升级", text, direct=_facts(t, direct), setup=_facts(t, line))


def _resources(t, slots):
    for i in slots:
        effect = t.effects[i]
        if effect.requires_exhaust:
            for j in slots:
                if not t.effects[j].exhaust_self or t.effects[j].requires_exhaust or t.effects[j].loss:
                    continue
                target = t.rules[j]["allowed_target_indices"][0]
                line = _trial(t, (j, target), (i, None))
                if line:
                    return _hit("能量与消耗",
                                f"{_label(t, i)}不能靠自身消耗回能。若{_label(t, j)}先消耗自身，两张结算后余{line.energy}费。",
                                example=_facts(t, line))
            condition = ("当前消耗堆为空，首步无回能依据" if t.exhaust_count == 0
                         else "消耗堆总数无法证明本回合已消耗")
            return _hit("能量与消耗", f"{_label(t, i)}需此前在本回合消耗过牌。{condition}，自身消耗发生在回能判断之后。",
                        slot=i, exhaust_count=t.exhaust_count, cost=t.cost(i))
        if effect.draw and effect.exhaust_self and len(slots) > 1:
            return _hit("能量与消耗", f"{_label(t, i)}本次付{t.cost(i)}费，抽牌并消耗自身，抽到什么尚不确定。",
                        slot=i, cost=t.cost(i), boundary=effect.boundary)


def _random_hit(t, slots, alive):
    # The printed hit precedes the random exhaust. Never project a follow-up.
    for i in slots:
        e = t.effects[i]
        if not (e.random_exhaust and e.hits == 1 and e.damage and t.rules[i]["requires_enemy_target"]):
            continue
        for k in alive:
            if not t._can_project_hit(k, e) or t.damage(e, k) < t.health[k]:
                continue
            if set(_statuses(t.enemies[k])) & {"振翅", "横冲直撞", "幻象", "顺走"}:
                continue
            text = (f"{_label(t, i)}对敌人索引{k}估计{t.damage(e, k)}伤，可耗尽其{t.health[k]}点生命与格挡。"
                    "之后随机消耗，需重新核对。")
            if "寄生物" in _statuses(t.enemies[k]):
                text += "击倒可能触发召唤。"
            return _hit("目标和过量伤害", text, facts_only=True, slot=i, target=k,
                        damage=t.damage(e, k), hp_and_block=t.health[k], boundary=e.boundary)


def _random(t, slots, pressure):
    for i in slots:
        e = t.effects[i]
        if not e.random_exhaust or e.needs_choice or e.hits != 1:
            continue
        for j in slots:
            if i == j or t.cost(i)+t.cost(j) > t.energy:
                continue
            other = t.effects[j]
            if (other.exhausted_bonus and pressure) or other.per_exhaust:
                if len(t.left) == 2:
                    return _hit("随机消耗与后续收益",
                                f"{_label(t, i)}随机消耗时手中只剩{_label(t, j)}，不能预先计入后者收益。",
                                facts_only=True, random_slot=i, payoff_slot=j, boundary=e.boundary)
                return _hit("随机消耗与后续收益",
                            f"{_label(t, i)}会随机消耗手牌。{_label(t, j)}可能因消耗获益，也可能被消耗，结算后再核对。",
                            random_slot=i, payoff_slot=j, boundary=e.boundary)
        if len(t.left) > 2 and any(j != i and t.cost(i)+t.cost(j) <= t.energy
                                   and not t.effects[j].boundary for j in slots):
            return _hit("随机消耗与后续收益",
                        f"{_label(t, i)}会随机消耗手牌。先打其他确定牌可以缩小候选范围，随机结果未知。",
                        random_slot=i, hand_size=len(t.left), boundary=e.boundary)


def _end_power(t, slots, pressure):
    for i in slots:
        effect = t.effects[i]
        if effect.end_turn_attacks and any(t.effects[j].damage for j in slots if j != i):
            return _hit("回合末随机攻击",
                        f"{_label(t, i)}需{t.cost(i)}费，回合末从手中随机打出攻击，目标随机。当前未覆盖来袭{pressure}。",
                        slot=i, cost=t.cost(i), count=effect.end_turn_attacks, uncovered=pressure)


def _match(t):
    if (t.block is None or t.tactics.get("部分意图或攻击数字未知")
            or t.tactics.get("allowed_actions") or not t.hp or not any(t.health)
            or any(e.get("hp") is None or e.get("block") is None for e in t.enemies)):
        return
    alive = [i for i, hp in enumerate(t.health) if hp]
    slots = [i for i in t.left if _available(t, i)]
    if not slots:
        return
    if clear := _area_clear(t, slots, alive):
        return clear
    pressure = t._pressure(t.health)
    if pressure >= t.hp:
        # Unknown status values still allow a comparison of visible intent and HP.
        return _defense(t, slots, pressure)
    if not t._known_triggers() or t.tactics.get("本回合出牌上限") == 1:
        return _defense(t, slots, pressure) if t.held_risks() else None
    # Rank topics, never actions. Avoid using an order comparison for a target
    # that a single attack could remove, or suggesting an unverified random line.
    if not t.held_risks():
        if single := _random_hit(t, slots, alive) or _overkill(t, slots, alive, pressure):
            return single
    if pressure and (combo := _exhaust_defense(t, slots)):
        return combo
    if t.held_risks():
        return _discount(t, slots, alive, pressure) or _defense(t, slots, pressure)
    if end_power := _end_power(t, slots, pressure):
        return end_power
    if pressure:
        if upgrade := _upgrade_another(t, slots):
            return upgrade
        if block := _block(t, slots, pressure):
            return block
        if power := _upgrade_tradeoff(t, slots, pressure) or _power(t, slots, pressure):
            return power
    if bonus := _vulnerable(t, slots, alive, pressure):
        return bonus
    if pressure and len(alive) == 1 and any(t.effects[i].upgrade == "one" for i in slots):
        k = alive[0]
        hits = [i for i in slots if t.rules[i]["requires_enemy_target"] and t.effects[i].damage
                and not t.effects[i].boundary and not t.effects[i].loss]
        if hits:
            i = max(hits, key=lambda n: t.damage(t.effects[n], k))
            if comparison := _single_upgrade(t, slots, (i, k)):
                return comparison
    if discount := _discount(t, slots, alive, pressure):
        return discount
    if not pressure and (power := _power(t, slots, pressure)):
        return power
    return (_random(t, slots, pressure) or _resources(t, slots) or _defense(t, slots, pressure)
            or _idle_block(t, slots))


def for_request(context):
    """Never modify the evidence, tactics, schema, or the context used for validation."""
    started = perf_counter()
    hit = _match(_Turn(context))
    trace = dict(version=VERSION, rule=None, family=None, message={}, basis={})
    if hit:
        trace.update(hit)
    trace["elapsed_ms"] = round((perf_counter()-started)*1000, 3)
    return ({**context, **trace["message"]} if hit else context), trace
