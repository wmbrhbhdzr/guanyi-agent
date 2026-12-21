"""Shared decision hints from public card rules and anonymized player feedback.

Only the two message fields go to the model. Trials are disposable projections,
never an executable plan or a source of observed facts.
"""

from hashlib import sha256
import json
from itertools import combinations
from time import perf_counter

from .sts2_turn import (_Turn, _statuses, projected_hp as _hp, project_moves as _trial,
                        projection_facts as _facts)


# One principle per family. Bump the revision when matching or arithmetic changes.
PRINCIPLES = {
    "易伤与有效伤害": "施加易伤后，后续打向同一目标的攻击才能获得增伤。比较相同费用下的实际扣血。",
    "目标和过量伤害": "一张牌足以解决目标时，比较另一张牌打其他敌人或留出费用的收益。",
    "回合末留手伤害": "比较同等失血下的输出。按收益和总费用选牌，手牌索引只标位置。",
    "存活和防守": "比较整段结束时还会损失多少生命。击杀可减少来袭，随机收益不能算成确定减伤。",
    "攻击降费": "从当前费用比较攻击降费前后的总支出，以及余下能量能否兼顾防守。",
    "同费格挡和条件收益": "比较同费牌能挡住多少来袭。额外格挡要看本回合是否已有确定消耗。",
    "持续增益和升级": "比较部署前后的当回合收益和持续收益，同时核对是否耽误击杀或防守。",
    "能量与消耗": "付费不等于消耗卡牌。比较当下收益和保留资源的价值，可以留能量结束。",
    "随机消耗与后续收益": "比较缩小随机范围的收益和失去关键牌的风险，结算前不能保证某张牌留在手里。",
    "回合末随机攻击": "保留攻击牌是一个备选，随机出牌不能计入确定击杀或防守。",
}
VERSION = "sts2-exp-7-" + sha256(json.dumps(PRINCIPLES, sort_keys=True).encode()).hexdigest()[:10]


def _label(turn, i):
    return f'{turn.cards[i]["name"]}[{i}]'


def _available(turn, i):
    rule = turn.rules[i]
    return (bool(rule["allowed_target_indices"]) and type(turn.cost(i)) is int
            and type(turn.cards[i].get("upgraded")) is bool)


def _hit(rule, text, *, facts_only=False, **basis):
    message = {"本局联动": text}
    if not facts_only:
        message["经验参考"] = PRINCIPLES[rule]
    return dict(rule=rule, message=message, basis=basis)


def _vulnerable(t, slots, alive, pressure):
    # Compare the same two objects against the same enemy. Ambiguous target
    # priorities and mixed modifiers make a generic ordering claim misleading.
    attacking = [k for k in alive if t.incoming[k]]
    if len(alive) > 1 and len(attacking) != 1:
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
        if not three or not reverse or not three.health[k] or three._pressure(three.health) >= three.hp:
            continue
        if (three.health != reverse.health or three.energy != reverse.energy or three.block != reverse.block
                or after.health[k] - three.health[k] != boosted):
            continue
        line = three
        label += f"和{_label(t, other)}均"
        basis["combined"] = _facts(t, line)
        break
    count = "三" if line is not after else "两"
    cost = sum(s["cost"] for s in line.steps)
    text += (f"同一目标有易伤时，{label}从{normal}伤变{boosted}伤。"
             f"这{count}张若都出，合计{cost}费，余{line.energy}费，"
             f"目标扣血{_hp(t)[k]-_hp(line)[k]}，剩{_hp(line)[k]}血。")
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


def _held_damage(t, slots, pressure):
    rows = t.held_risks()
    damage = sum(r["damage"] for r in rows)
    labels = "、".join(dict.fromkeys(r["name"] for r in rows))
    incoming = t.tactics.get("已知攻击意图合计", 0)
    text = f"{labels}若留手，回合末受到{damage}点伤害。敌人攻击合计{incoming}，现有格挡{t.block}。"
    basis = dict(held=rows, incoming=incoming, block=t.block, uncovered=pressure)
    if pressure >= t.hp:
        text += f"若局面不变，至少还需减免{pressure-t.hp+1}点才能存活。"
    if t._known_triggers() and not t.tactics.get("回合末伤害待核对牌位"):
        guards = [i for i in slots if t.effects[i].plain_block and not t.effects[i].boundary]
        if guards:
            first = _trial(t, (guards[0], None))
            if first:
                extra = first._pressure(first.health)
                text += f"一张{t.cards[guards[0]]['name']}加至少{first.block-t.block}格挡，未覆盖伤害降至{extra}。"
                basis["guard"] = _facts(t, first)
                if not extra and len(guards) > 1:
                    text += "再叠普通格挡不能进一步减少已知失血。"
        attacks = [i for i in slots if t.effects[i].damage and not t.effects[i].loss
                   and not t.effects[i].boundary and t.rules[i]["requires_enemy_target"]]
        if len(t.enemies) == 1 and len(attacks) >= 2:
            a, b = attacks[:2]
            pair = _trial(t, (a, 0), (b, 0))
            if pair:
                text += (f"{_label(t, a)}与{_label(t, b)}合计扣血{_hp(t)[0]-_hp(pair)[0]}，"
                         f"余{pair.energy}费。")
                basis["attacks"] = _facts(t, pair)
                if guards and any(pair.health):
                    combined = _trial(t, (a, 0), (b, 0), (guards[0], None))
                    if combined and not combined._pressure(combined.health):
                        basis["combined"] = _facts(t, combined)
                        text += (f"这两张攻击和一张{t.cards[guards[0]]['name']}合计"
                                 f"{sum(step['cost'] for step in combined.steps)}费，预计不失血。")
    return _hit("回合末留手伤害", text, **basis)


def _defense(t, slots, pressure, *, urgent=False):
    if not pressure:
        return
    guards = [i for i in slots if t.effects[i].block and not t.effects[i].loss]
    if not urgent and (not guards or len(slots) < 2):
        return
    text = f"可见来袭{sum(x or 0 for x in t.incoming)}，现有格挡{t.block}，生命{t.hp}。"
    if urgent:
        text += f"若来袭不变，至少还需减免{pressure-t.hp+1}点才能存活。"
    evidence = dict(hp=t.hp, incoming=t.incoming, block=t.block, uncovered=pressure)
    if t.player_needs_check():
        text += "玩家状态未读全，本段若出牌只能列一步，等新画面再决定后续。"
    if t._known_triggers() and t.dexterity is not None:
        known = [i for i in guards if t.effects[i].plain_block]
        if known:
            pair = [(i, None) for i in known[:2]]
            line = _trial(t, *pair) or _trial(t, pair[0])
            if line:
                evidence["example"] = _facts(t, line)
                labels = "、".join(_label(t, s["card_index"]) for s in line.steps)
                text += f"{labels}可增加至少{line.block-t.block}格挡，按下限仍有{line._pressure(line.health)}点未覆盖。"
    elif guards:
        text += "无法确认最终格挡。"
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
            e = t.effects[guard]
            label = "并升级全手牌" if e.upgrade == "all" else ""
            text += f"{_label(t, guard)}花{t.cost(guard)}费，牌面加{e.block}格挡{label}。"
            evidence["printed_guard"] = dict(slot=guard, cost=t.cost(guard), printed=e.block,
                                               source=t.rules[guard]["card_source_id"])
    return _hit("存活和防守", text, **evidence)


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
        return _hit("同费格挡和条件收益", text, **basis)


def _discount(t, slots, alive, pressure):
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
                    paid = sum(step["cost"] for step in combined.steps[:-1])
                    text = (f"{_label(t, i)}当前{prices[0]}费。若先支付{paid}费打出{len(moves)}张攻击，"
                            f"费用降至{prices[-1]}，合计{paid+prices[-1]}费，余{combined.energy}费。")
                    if pressure:
                        text += f"当前未覆盖来袭{pressure}。"
                    return _hit("攻击降费", text, prices=prices, example=_facts(t, combined),
                                direct=_facts(t, direct) if direct else None)
                moves.pop()
                prices.pop()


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
                            f"同费的{_label(defended, k)}只提供后续抽牌时的能力，本次不抽牌、不攻击；"
                            f"{_label(defended, a)}本次扣血{loss}。")
                    return _hit("持续增益和升级", text, after_block=_facts(t, defended),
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
    if t.held_risks():
        return _held_damage(t, slots, pressure)
    if pressure >= t.hp:
        # Unknown status values still allow a comparison of visible intent and HP.
        return _defense(t, slots, pressure, urgent=True)
    if not t._known_triggers() or t.tactics.get("本回合出牌上限") == 1:
        return
    # Rank topics, never actions. Avoid using an order comparison for a target
    # that a single attack could remove, or suggesting an unverified random line.
    if single := _random_hit(t, slots, alive):
        return single
    if single := _overkill(t, slots, alive, pressure):
        return single
    if end_power := _end_power(t, slots, pressure):
        return end_power
    if pressure:
        if block := _block(t, slots, pressure):
            return block
        if power := _upgrade_tradeoff(t, slots, pressure) or _power(t, slots, pressure):
            return power
    if bonus := _vulnerable(t, slots, alive, pressure):
        return bonus
    if discount := _discount(t, slots, alive, pressure):
        return discount
    if not pressure and (power := _power(t, slots, pressure)):
        return power
    return _random(t, slots, pressure) or _resources(t, slots) or _defense(t, slots, pressure)


def for_request(context):
    """Never modify the evidence, tactics, schema, or the context used for validation."""
    started = perf_counter()
    hit = _match(_Turn(context))
    trace = dict(version=VERSION, rule=None, message={}, basis={})
    if hit:
        trace.update(hit)
    trace["elapsed_ms"] = round((perf_counter()-started)*1000, 3)
    return ({**context, **trace["message"]} if hit else context), trace
