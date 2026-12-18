"""Build from one frame or recheck a pending sequence against a new observation."""

from copy import copy
from dataclasses import dataclass, replace
import re

from .sts2_damage import PILE_HIT, slow_damage, valid_slow
from .sts2_tactics import effect_text

# Only project through known modifiers and passive effects. Unknown triggers
# end the projection instead of assuming a value.
_PLAYER = {"力量", "荆棘", "薪火之源", "敏捷", "易伤", "虚弱", "势不可当",
           "好勇斗狠", "乱战", "临时力量", "缩小", "脆弱", "昏眩"}
_TARGET = {"力量", "虚弱", "易伤", "难以杀灭", "领地意识", "人工制品", "覆甲", "失衡", "幻象",
           "爪牙", "逃脱大师", "顺走", "振翅", "寄生物", "缓慢", "横冲直撞"}


@dataclass(frozen=True)
class Effect:
    damage: int = 0
    max_damage: int = 0
    per_exhaust: int = 0
    max_per_exhaust: int = 0
    exhaust_self: bool = False
    hits: int = 1
    block: int = 0
    upgrade: str = ""
    plain_block: bool = False
    strength: int = 0
    vulnerable: int = 0
    loss: int = 0
    energy: int = 0
    discount: bool = False
    draw: bool = False
    boundary: str = ""
    random: bool = False
    grants_random_block: bool = False
    random_exhaust: bool = False
    unresolved: bool = False
    needs_choice: bool = False
    copy_to_discard: bool = False
    copy_gain: int = 0


def _effect(card, rule, text):
    """Separate fixed effects from the outcome that requires a new observation."""
    line = effect_text(card, text).replace(" ", "")
    if (not line and card.get("upgraded") is True
            and re.search(r'^- 升级：\{(?:"add_innate": true|"cost": \d+)\}$', text, re.M)):
        # The only documented change is innate or cost. Use the printed
        # effect, still paying the cost shown on the actual card.
        line = effect_text({"upgraded": False}, text).replace(" ", "")
    if rule.get("target") == "RandomEnemy" and (type(card["cost"]) is int or card["cost"] == "X"):
        return Effect(boundary="随机选择攻击目标", random=True)
    if type(card["cost"]) is not int:
        return Effect(boundary="费用会变化或未读清")
    if line == "打出抽牌堆顶部的牌并将其消耗。":
        return Effect(boundary="打出并消耗未知的牌堆顶牌", unresolved=True)
    # Playing a power is deterministic. The next gain of block triggers
    # the random hit, even when both cards were in the original hand.
    if re.fullmatch(r"每当你获得格挡时，对随机敌人造成\d+点伤害。", line):
        return Effect(grants_random_block=True)
    if line.startswith(("在你的回合开始时，", "在回合开始时，")) and "类型 能力" in text:
        return Effect()
    if "随机" in line:
        match = re.fullmatch(r"(?:造成(\d+)点伤害|获得(\d+)点格挡)。随机消耗\d+张牌。", line)
        if match:
            return Effect(damage=int(match[1] or 0), block=int(match[2] or 0),
                          boundary="随机消耗手牌", random=True, random_exhaust=True)
        return Effect(boundary="涉及随机效果", random=True)
    if not line:
        if card.get("upgraded") is not None:
            return Effect(boundary="升级或效果未读清")
        versions = [effect_text({**card, "upgraded": value}, text) for value in (False, True)]
        if all("随机" in v and not v.startswith(("在你的回合开始时", "在回合开始时", "每当")) for v in versions):
            return Effect(boundary="涉及随机效果", random=True)
        # A missing upgrade can still allow another action if BOTH versions
        # are single attacks and the target survives even the larger value.
        if rule.get("target") == "AnyEnemy":
            scaled = [PILE_HIT.fullmatch(v.replace(" ", "")) for v in versions]
            if all(scaled) and scaled[0][1] == scaled[1][1]:
                bonuses = [int(hit[2]) for hit in scaled]
                return Effect(damage=int(scaled[0][1]), per_exhaust=min(bonuses), max_per_exhaust=max(bonuses))
            hits = [re.fullmatch(r"造成(\d+)点伤害。", v) for v in versions]
            if all(hits):
                amounts = [int(hit[1]) for hit in hits]
                return Effect(damage=min(amounts), max_damage=max(amounts))
        return Effect(boundary="升级或效果未读清")
    if rule.get("target") == "AnyEnemy" and (match := PILE_HIT.fullmatch(line)):
        # Read the pile at play time. This effect consumes no other card.
        return Effect(damage=int(match[1]), per_exhaust=int(match[2]))
    if rule.get("target") == "Self" and (match := re.fullmatch(r"获得(\d+)点格挡。升级你手牌中的(一张|所有)牌。", line)):
        return Effect(block=int(match[1]), upgrade="all" if match[2] == "所有" else "one")
    if match := re.fullmatch(r"获得(\d+)点格挡。消耗\d+张牌。", line):
        return Effect(block=int(match[1]), boundary="需选择消耗的牌", needs_choice=True)
    if re.search(r"消耗\d+张|升级你手牌|选择|弃牌堆中", line):
        return Effect(boundary="需要另选卡牌或更新手牌", needs_choice=True)
    if match := re.fullmatch(r"(?:(?:获得(\d+)点格挡|造成(\d+)点伤害)。)?抽\d+张牌。", line):
        return Effect(block=int(match[1] or 0), damage=int(match[2] or 0),
                      draw=True, boundary="会抽牌")
    if re.fullmatch(r"在(?:你的)?回合开始时，获得\d+点(?:力量|能量)。", line):
        return Effect()
    values = {}
    for part in line.rstrip("。").replace("，给予", "。给予").split("。"):
        if match := re.fullmatch(r"(?:对所有敌人)?造成(\d+)点伤害(两次)?", part):
            values.update(damage=int(match[1]), hits=2 if match[2] else 1)
        elif match := re.fullmatch(r"获得(\d+)点格挡", part):
            values["block"] = int(match[1])
        elif match := re.fullmatch(r"(?:在本回合内)?获得(\d+)点力量", part):
            values["strength"] = int(match[1])
        elif match := re.fullmatch(r"给予(\d+)层易伤", part):
            values["vulnerable"] = int(match[1])
        elif match := re.fullmatch(r"失去(\d+)点生命", part):
            values["loss"] = int(match[1])
        elif match := re.fullmatch(r"获得(\d+)点能量", part):
            values["energy"] = int(match[1])
        elif part == "你在本回合中每打出过一张攻击牌，其耗能减少1点能量":
            values["discount"] = True
        elif part == "将一张此牌的复制品加入你的弃牌堆":
            values["copy_to_discard"] = True
        elif (re.fullmatch(r"给予\d+层虚弱", part)
              or re.fullmatch(r"你在这个回合每受到一次攻击，都会对攻击者造成\d+点伤害", part)):
            # Does not change the hand or payment. Keep the original intent as an upper bound.
            continue
        else:
            return Effect(boundary="后续效果需核对", unresolved=True)
    return (Effect(**values, plain_block=bool(re.fullmatch(r"获得\d+点格挡。", line))) if values
            else Effect(boundary="后续效果需核对", unresolved=True))


def _on_block(effect):
    if not effect.block or (effect.random and not effect.random_exhaust):
        return effect
    reason = "格挡触发随机攻击"
    if effect.draw:
        reason += "并抽牌"
    elif effect.random_exhaust:
        reason += "并随机消耗手牌"
    return replace(effect, boundary=reason, random=True, plain_block=False)


def _effects(context):
    payload = context["visual_observation"]
    texts = {s["id"]: s["text"] for s in context["knowledge"]}
    growth = context["tactics"].get("同场推测", {}).get("痛殴")
    random_block = any(s.get("name") == "势不可当" for s in payload["player"].get("statuses") or [])
    effects = []
    for card, rule in zip(payload["hand"] or [], context["public_target_rules"]):
        text = texts.get(rule.get("card_source_id"), "")
        effect = _effect(card, rule, text)
        if rule.get("id") == "THRASH" and effect.random:
            # Rank the pre-exhaust hits only. advance() stops before any
            # state update and single_hits never includes this estimate.
            per_hit = growth["估计每段"] if growth and growth["card_index"] == rule["card_index"] else 0
            effect = replace(effect, damage=per_hit, hits=2, random_exhaust=True,
                             boundary="随机消耗一张攻击牌")
        if effect.per_exhaust and payload["player"].get("exhaust_count") is None:
            effect = replace(effect, boundary="消耗牌堆张数未读清，需核对目标是否仍在场")
        if any("消耗" in line.removeprefix("- 关键词：").split("、")
               for line in text.splitlines() if line.startswith("- 关键词：")):
            effect = replace(effect, exhaust_self=True)
        effects.append(effect)
    return [_on_block(e) for e in effects] if random_block else effects


def _limits(context, effects):
    """Expose uncertain slots to both backends without editing the observation or target rules."""
    rules = context["public_target_rules"]
    random_slots = [r["card_index"] for r, effect in zip(rules, effects)
                    if r["allowed_target_indices"] and effect.random]
    if not random_slots:
        # A hand with only surplus plain block should not get a fabricated
        # defensive rationale. Don't infer this for draw, damage or triggers.
        payload = context["visual_observation"]
        player = payload["player"]
        focus = context["tactics"]
        payable = [i for i, (r, card) in enumerate(zip(rules, payload["hand"] or []))
                   if not r["unplayable"] and (type(card["cost"]) is not int
                                               or player.get("energy") is None or card["cost"] <= player["energy"])]
        if (payable and not focus.get("部分意图或攻击数字未知") and player.get("block") is not None
                and player["block"] >= focus.get("已知攻击意图合计", 0)
                and player.get("statuses") is not None and not set(_statuses(player)) - _PLAYER
                and all(rules[i]["allowed_target_indices"] and rules[i]["target"] == "Self"
                        and effects[i].plain_block for i in payable)):
            return {"allowed_actions": ["end_turn", "abstain"],
                    "手牌限制": "现有格挡已覆盖可见攻击，可支付的手牌只增加格挡。建议结束回合或暂缓。",
                    "可选理由": ["当前格挡已够，剩余可用牌只提供格挡。", "暂缓建议。"]}
        return {}
    result = {"随机牌位": random_slots,
              "随机限制": "这些牌可以打出，作为本段最后一步。结算前不安排下一步，也不预判随机结果。"}
    random_targets = [i for i in random_slots if rules[i]["target"] == "RandomEnemy"]
    if random_targets:
        result["随机目标牌位"] = random_targets
    return result


def _statuses(owner):
    return {s.get("name"): s.get("amount") for s in owner.get("statuses") or []}


class _Turn:
    """Private projection for selecting subsequent slots. Never saved as observed game state."""

    def __init__(self, context, effects=None):
        payload = context["visual_observation"]
        player = payload["player"]
        self.cards = payload["hand"]
        self.enemies = payload["enemies"]
        self.rules = context["public_target_rules"]
        self.effects = _effects(context) if effects is None else effects
        self.texts = {s["id"]: s["text"] for s in context["knowledge"]}
        self.hand_reordered = False
        self.tactics = context["tactics"]
        self.growth = self.tactics.get("同场推测", {}).get("痛殴")
        self.left = list(range(len(self.cards)))
        self.energy = player["energy"]
        self.hp = player["hp"]
        self.block = player.get("block")
        self.unread_player = player.get("statuses") is None
        self.statuses = _statuses(player)
        self.random_block = "势不可当" in self.statuses
        self.known_statuses = {s["title"].removeprefix("【").split("】", 1)[0]
                               for s in context["knowledge"] if s["section"] == "机制 · 关键词与状态"}
        self.strength = self.statuses.get("力量", 0)
        self.attacks = 0
        self.stun_energy = None
        self.copy_gain = 0
        self.exhaust_count = player.get("exhaust_count")
        self.health = [(e.get("hp") or 0) + (e.get("block") or 0) if e.get("hp") else 0 for e in self.enemies]
        self.min_health = self.health.copy()
        self.vulnerable = ["易伤" in _statuses(e) for e in self.enemies]
        self.flutter = [_statuses(e).get("振翅") for e in self.enemies]
        self.slow = [_statuses(e).get("缓慢") for e in self.enemies]
        self.steps = []
        total = self.tactics.get("已知攻击意图合计", 0)
        self.incoming = self.tactics.get("按敌人索引的攻击小计", [total] * len(self.enemies))

    def cost(self, slot):
        current = self.cards[slot]["cost"]
        return max(0, current - self.attacks) if self.effects[slot].discount else current

    def damage(self, effect, target, *, upper=False):
        if not effect.damage:
            return 0
        base = effect.max_damage if upper and effect.max_damage else effect.damage
        if effect.per_exhaust and self.exhaust_count is not None:
            rate = effect.max_per_exhaust if upper and effect.max_per_exhaust else effect.per_exhaust
            base += self.exhaust_count * rate
        value = max(0, base + (self.strength or 0))
        if "虚弱" in self.statuses:
            value *= .75
        if "缩小" in self.statuses:
            value *= .70
        if self.vulnerable[target]:
            value *= 1.5
        if self.flutter[target]:
            value *= .5
        if valid_slow(self.slow[target]):
            # Only cards already resolved this turn contribute to the next hit.
            value = slow_damage(value, self.slow[target], len(self.cards) - len(self.left))
        cap = _statuses(self.enemies[target]).get("难以杀灭")
        return min(int(value), cap if type(cap) is int and cap > 0 else int(value)) * effect.hits

    def _can_project_hit(self, i, effect):
        enemy = self.enemies[i]
        states = _statuses(enemy)
        return (self.strength is not None and enemy.get("block") is not None
                and not self.unread_player and not set(self.statuses) - (_PLAYER & self.known_statuses)
                and enemy.get("statuses") is not None and not set(states) - (_TARGET & self.known_statuses)
                and not ("人工制品" in states and effect.vulnerable)
                and not ("缓慢" in states and not valid_slow(self.slow[i]))
                and not ("振翅" in states and not self.flutter[i])
                and ("横冲直撞" not in states or
                     (type(states["横冲直撞"]) is int and 0 < states["横冲直撞"] < (enemy.get("hp") or 0)))
                and not ("难以杀灭" in states and not states["难以杀灭"]))

    def advance(self, slot, target):
        effect, rule = self.effects[slot], self.rules[slot]
        cost = self.cost(slot)
        # 'slot' stays bound to the original hand. Also record the current
        # position, before removing this copy from the shrinking hand.
        step = dict(action="play_card", card_index=slot, target_index=target, cost=cost,
                    hand_position=self.left.index(slot)+1, source_id=rule["card_source_id"])
        self.steps.append(step)
        if effect.needs_choice or effect.upgrade == "one":
            step["needs_choice"] = True
        if self.hand_reordered:
            # A selected upgrade can return on the other side of the hand.
            step["play_by_name"] = self.cards[slot]["name"]
            step.pop("hand_position")
        if self.growth and slot == self.growth["card_index"] and not self.hand_reordered:
            step["estimated_per_hit"] = self.growth["估计每段"]
        if effect.random or effect.draw:
            step["wait_for"] = "random" if effect.random else "draw"
            if type(cost) is int:
                step["energy_after_payment"] = self.energy - cost
            if effect.upgrade and self.block is not None and self.hp and not self.tactics.get("部分意图或攻击数字未知"):
                # A block-triggered random hit still ends this segment.
                # Identify a choice without propagating an imagined hit.
                trial = self._branch()
                trial.left.remove(slot)
                trial.energy -= cost
                trial._upgrade_hand(step, effect.upgrade)
            return effect.boundary
        if effect.boundary:
            return effect.boundary
        if effect.per_exhaust:
            step["exhaust_count"] = self.exhaust_count
            if not effect.max_per_exhaust:
                step["base_damage"] = effect.damage + effect.per_exhaust * self.exhaust_count
        if effect.grants_random_block:
            self.random_block = True
            self.effects = [_on_block(e) for e in self.effects]
        self.energy += effect.energy - cost
        self.hp -= effect.loss
        step["energy_after"] = self.energy
        if self.block is None or self.tactics.get("部分意图或攻击数字未知"):
            return "格挡或意图未读清"
        if any(e.get("hp") is None for e in self.enemies):
            return "目标血量未读清"
        if self.hp <= 0:
            return "自损后需核对生命"
        if self.unread_player or set(self.statuses) - (_PLAYER & self.known_statuses):
            return "玩家状态需核对"
        if effect.block:
            gain = self._block_gain(effect)
            if gain is None:
                return "敏捷数值不明"
            self.block += gain
        if effect.damage or effect.vulnerable:
            targets = [target] if target is not None else [i for i, hp in enumerate(self.health) if hp]
            if self.strength is None or (target is None and rule["target"] != "AllEnemies"):
                return "攻击修正需核对"
            for i in targets:
                enemy = self.enemies[i]
                states = _statuses(enemy)
                if effect.damage and ("沉睡" in states or "熟睡" in states):
                    return "目标有受击苏醒状态，需核对结算后的意图"
                if not self._can_project_hit(i, effect):
                    return "目标状态或受击效果需核对"
                self.health[i] = max(0, self.health[i] - self.damage(effect, i))
                self.min_health[i] = max(0, self.min_health[i] - self.damage(effect, i, upper=True))
                if not self.min_health[i] and self.health[i]:
                    return "升级状态不明，目标可能已离场"
                if (self.stun_energy is None and "横冲直撞" in states
                        and self.min_health[i] <= states["横冲直撞"]):
                    if (0 < self.health[i] <= states["横冲直撞"] and len(self.enemies) == 1
                            and self.min_health[i] == self.health[i] and not self.flutter[i]):
                        step["stun_threshold"] = states["横冲直撞"]
                    else:
                        return "可能触发横冲直撞，需核对眩晕、力量和意图"
                self.vulnerable[i] |= bool(effect.vulnerable)
                if self.health[i] == 0:
                    if "寄生物" in states:
                        return "寄生物可能触发召唤，需核对新目标"
                    if "顺走" in states:
                        return "目标倒下可能取回卡牌"
                    if "爪牙" not in states and any("爪牙" in _statuses(e) and hp
                                                 for hp, e in zip(self.health, self.enemies)):
                        return "请核对爪牙是否离场"
                if self.flutter[i] and effect.damage:
                    self.flutter[i] -= effect.hits
                    if self.flutter[i] <= 0:
                        return "振翅计数变化，需核对眩晕和意图"
            self.attacks += int(bool(effect.damage))
        if self.strength is not None:
            self.strength += effect.strength
        self.left.remove(slot)
        self.copy_gain += effect.copy_gain
        if effect.exhaust_self and self.exhaust_count is not None:
            self.exhaust_count += 1
        if threshold := step.get("stun_threshold"):
            # Finish paying for the hit, but keep the live plan at this boundary.
            # Only a private projection can use the conditional interruption.
            self.stun_energy = self.energy
            self.incoming = [0]
            return f"预计触及横冲直撞阈值 {threshold}，需核对眩晕、力量和意图"
        if not any(self.health):
            return "目标可能已清空"
        if effect.upgrade:
            return self._upgrade_hand(step, effect.upgrade)
        return ""

    def _upgrade_hand(self, step, mode):
        """Choose using the remaining energy. Change only this branch's copies."""
        candidates = {}
        uncertain = False
        for i in self.left:
            card, rule = self.cards[i], self.rules[i]
            if card.get("upgraded") is True or rule["unplayable"] or card.get("cost_marked") is False:
                continue
            text = self.texts.get(rule.get("card_source_id"), "")
            if (card.get("upgraded") is not False or type(card["cost"]) is not int or not text
                    or not card.get("name") or card["name"].endswith(("+", "＋"))):
                uncertain = True
                continue
            upgraded = dict(card, name=card["name"]+"+", upgraded=True)
            if change := re.search(r'^- 升级：\{"cost": (\d+)\}$', text, re.M):
                upgraded["cost"] = int(change[1])
            new = _effect(upgraded, rule, text)
            if (new.boundary and not (new.draw or new.random)) or (
                    new.per_exhaust and self.exhaust_count is None):
                uncertain = True
                continue
            if self.random_block:
                new = _on_block(new)
            if new.copy_to_discard and self.effects[i].copy_to_discard:
                new = replace(new, copy_gain=max(0, new.damage - self.effects[i].damage))
            candidates[i] = upgraded, replace(new, exhaust_self=self.effects[i].exhaust_self)
        if mode == "all":
            step["upgrade_all"] = True
            if uncertain:
                return "全手牌升级后需核对新效果和费用"
        elif not candidates and uncertain:
            return "可升级的牌或升级效果未读清，需核对选牌"
        if not candidates:
            return ""
        if mode == "one":
            index = self._upgrade_target(candidates)
            step["upgrade_index"] = index
            step["upgrade_source_id"] = self.rules[index]["card_source_id"]
            candidates = {index: candidates[index]}
        self._apply_upgrades(candidates)
        return ""

    def _apply_upgrades(self, candidates):
        self.cards, self.effects = self.cards.copy(), self.effects.copy()
        self.hand_reordered = True
        for i, (card, effect) in candidates.items():
            self.cards[i], self.effects[i] = card, effect

    def _upgrade_target(self, candidates):
        # Compare the next three plays, including cards that drop in cost.
        # Prefer a fixed action to a random one when the payoff is identical.
        best, chosen = None, None
        budget = [256]
        for i, (card, effect) in candidates.items():
            branch = self._branch()
            branch._apply_upgrades({i: (card, effect)})
            choices, _, _ = branch.choices()
            usable = branch.cost(i) <= branch.energy
            result = None
            if usable and choices and not any(branch.effects[j].upgrade for _, j, _ in choices):
                result = branch._compare(choices, 3, budget)
            damage = effect.damage + effect.per_exhaust * (self.exhaust_count or 0)
            score = (usable, result[0] if result else branch._score(), bool(result and effect.copy_gain),
                     bool(result and result[1][0] == i),
                     not effect.random, damage * effect.hits + effect.block, -i)
            if best is None or score > best:
                best, chosen = score, i
        return chosen

    def _block_gain(self, effect):
        if not effect.block:
            return 0
        dexterity = self.statuses.get("敏捷", 0)
        if dexterity is None:
            return None
        gained = max(0, effect.block + dexterity)
        return int(gained * .75) if "脆弱" in self.statuses else gained

    def choices(self):
        """Prioritize useful block, then resolve threats without recycling dead targets."""
        if "昏眩" in self.statuses and self.steps:
            return [], [], []
        incoming = self.incoming
        total = sum(n or 0 for hp, n in zip(self.health, incoming) if hp)
        pressure = max(0, total - self.block)
        choices, draws, boundaries = [], [], []
        for slot in self.left:
            rule, effect = self.rules[slot], self.effects[slot]
            if self.stun_energy is not None and (not effect.damage or effect.boundary
                                                 or effect.max_damage or effect.max_per_exhaust):
                # Only preview known attacks against the same surviving enemy.
                continue
            cost = self.cost(slot)
            if rule["unplayable"] or (type(cost) is int and cost > self.energy):
                continue
            if (not rule.get("card_source_id") or rule["requires_enemy_target"] is None
                    or self.cards[slot].get("cost_marked") is False
                    or (type(cost) is not int and not (effect.random and cost == "X" and self.energy > 0))):
                reason = effect.boundary or "费用、目标或资料不明"
                boundaries.append(f"原第{slot+1}张「{self.cards[slot]['name']}」{reason}")
                continue
            if effect.draw and not effect.random:
                # Drawing is an observable stopping point. Do not guess the new
                # card or project through any on-draw effects.
                target = None
                if rule["requires_enemy_target"]:
                    target = max((i for i, hp in enumerate(self.health) if hp),
                                 key=lambda i: (incoming[i] or 0, -self.health[i]))
                draws.append((slot, target))
                continue
            if effect.boundary and not effect.random:
                boundaries.append(f"原第{slot+1}张「{self.cards[slot]['name']}」{effect.boundary}")
                continue
            if effect.loss and self.hp <= effect.loss + pressure:
                boundaries.append(f"原第{slot+1}张有自损风险")
                continue
            # No need to spend energy on surplus pure block or pay HP for
            # energy without a new play. Self-damage is left to the model.
            if effect.energy or effect.loss:
                boundaries.append(f"原第{slot+1}张需权衡生命代价")
                continue
            if effect.plain_block and not pressure:
                continue
            if effect.random_exhaust and effect.block and not pressure and not self.random_block:
                # Do not pay a random exhaust for unnecessary block.
                continue
            targets = [i for i, hp in enumerate(self.health) if hp] if rule["requires_enemy_target"] else [None]
            for target in targets:
                victims = [target] if target is not None else [i for i, hp in enumerate(self.health) if hp]
                hits = [(i, self.damage(effect, i)) for i in victims]
                kills = [i for i, n in hits if n >= self.health[i]]
                damage = sum(min(n, self.health[i]) for i, n in hits)
                saved = min(pressure, (self._block_gain(effect) or 0) + sum(incoming[i] or 0 for i in kills))
                score = (len(kills) == sum(hp > 0 for hp in self.health), saved, len(kills),
                         not effect.random, bool(effect.strength), damage,
                         sum(incoming[i] or 0 for i in victims), effect.vulnerable,
                         -(self.energy if cost == "X" else cost), -slot)
                choices.append((score, slot, target))
        choices.sort(key=lambda entry: entry[0], reverse=True)
        return choices, draws, boundaries

    def _pressure(self, health, block_gain=0):
        pressure = sum(n or 0 for hp, n in zip(health, self.incoming) if hp)
        return max(0, pressure - self.block - block_gain)

    def _score(self, *, health=None, block_gain=0):
        health = self.health if health is None else health
        # Prefer a played upgrade that copies itself to discard. Count the
        # upgrade delta once for ranking only, never as actual damage or a kill.
        bonus = self.copy_gain if any(health) else 0
        return (not any(health), -self._pressure(health, block_gain), health.count(0),
                -sum(health) + bonus, bonus, self.strength or 0,
                self.stun_energy if self.stun_energy is not None else -1)

    def _last_score(self, effect, target):
        """Value only a known immediate hit or block. Never resolve a random outcome."""
        if effect.random_exhaust and not (effect.damage or effect.block):
            return None  # Missing growth history is not evidence for zero damage.
        gain = self._block_gain(effect)
        if gain is None:
            return None
        health = self.health.copy()
        if effect.damage and target is not None:
            if not self._can_project_hit(target, effect):
                return None
            health[target] = max(0, health[target] - self.damage(effect, target))
        return self._score(health=health, block_gain=gain)

    def _branch(self):
        branch = copy(self)
        for field in ("left", "health", "min_health", "vulnerable", "flutter", "steps"):
            setattr(branch, field, getattr(self, field).copy())
        return branch

    def _compare(self, choices, depth, budget, *, require_improvement=False):
        """Compare through known effects only, including fixed attacks after a stun."""
        best, worst, move = None, None, None
        seen = set()
        for _, slot, target in choices:
            effect = self.effects[slot]
            key = effect, self.cost(slot), self.rules[slot]["target"], target
            if key in seen:
                continue
            seen.add(key)
            if effect.max_damage or effect.max_per_exhaust or budget[0] <= 0:
                return None
            budget[0] -= 1
            if effect.random:
                score = self._last_score(effect, target)
                if score is None:
                    return None
            else:
                branch = self._branch()
                boundary = branch.advance(slot, target)
                stunned = branch.steps[-1].get("stun_threshold")
                if boundary and not stunned and any(branch.health):
                    return None
                score = branch._score()
                if (not boundary or stunned) and depth > 1:
                    children, draws, _ = branch.choices()
                    if draws:
                        return None
                    if children:
                        result = branch._compare(children, depth-1, budget)
                        if result is None:
                            return None
                        score = result[0]
            if best is None or score > best:
                best, move = score, (slot, target)
            if worst is None or score < worst:
                worst = score
        if require_improvement and best == worst:
            return None
        return best, move

    def next_move(self):
        choices, draws, boundaries = self.choices()
        if choices:
            _, slot, target = choices[0]
            if len(choices) > 1 and not draws:
                result = self._compare(choices, 4, [256])
                if result:
                    slot, target = result[1]
            return slot, target, ""
        if draws:
            slot, target = draws[0]
            return slot, target, ""
        return None, None, next(iter(boundaries), "")


def _one_card_options(context, effects):
    """Compare one payment only. Random exhaust does not undo printed block."""
    turn = _Turn(context, effects)
    focus = turn.tactics
    source = next((s["id"] for s in context["knowledge"] if s["title"] == "【昏眩】RINGING"), None)
    options = {"本回合出牌上限": 1}
    if source:
        options["出牌上限依据"] = source
    if focus.get("可单击解围的牌位"):
        options["建议先比较的牌位"] = focus["可单击解围的牌位"][0]
        return options
    if (not source or focus.get("allowed_actions") or focus.get("部分意图或攻击数字未知")
            or not turn.hp or turn.block is None or turn.energy is None
            or set(turn.statuses) - (_PLAYER & turn.known_statuses)):
        return options
    pressure = focus.get("已知攻击意图合计", 0) - turn.block
    if pressure < turn.hp:
        return options
    best = None
    for i, (rule, effect) in enumerate(zip(turn.rules, effects)):
        if effect.loss or effect.max_damage or effect.max_per_exhaust:
            continue
        for target in rule["allowed_target_indices"]:
            gain = turn._block_gain(effect)
            if gain is None:
                continue
            if gain and target is None and rule["target"] == "Self":
                # The hand may change after the block. Never simulate the draw/exhaust.
                saved = min(gain, pressure)
            elif effect.damage and not effect.boundary:
                trial = turn._branch()
                trial.advance(i, target)
                if i in trial.left:
                    continue
                saved = pressure - trial._pressure(trial.health)
            else:
                continue
            if saved <= 0:
                continue
            rank = (saved, bool(effect.damage), not effect.random, -turn.cost(i), -i)
            if best is None or rank > best:
                best = rank
                options["建议先比较的牌位"] = i
                options["单牌应对"] = dict(card_index=i, target_index=target, block=gain,
                                         card_source_id=rule["card_source_id"])
    if best and focus.get("攻击意图依据"):
        options["防守依据"] = {"提及攻击压力时请把此路径放在evidence首项": focus["攻击意图依据"][0]}
    return options


def turn_options(context):
    """Request a model sequence where effect timing needs a decision."""
    effects = _effects(context)
    options = _limits(context, effects)
    p = context["visual_observation"]
    focus = context["tactics"]
    if "昏眩" in _statuses(p["player"]):
        options.update(_one_card_options(context, effects))
        return options
    if focus.get("可单击解围的牌位"):
        # No continuation after the only enemy leaves. Avoid proposing a
        # different setup card or asking the model to spend the energy twice.
        return {"建议先比较的牌位": focus["可单击解围的牌位"][0]}
    # For ordinary hands retain the short first-action protocol. For
    # conditional or unresolved effects ask for timing and order in one call.
    playable = [(r["card_index"], e) for r, e in zip(context["public_target_rules"], effects)
                if r["allowed_target_indices"]]
    top = [i for i, e in playable if e.unresolved and context["public_target_rules"][i].get("id") == "HAVOC"]
    if top:
        options["可支付的未知顶牌效果"] = top
    if not options.get("allowed_actions") and not focus.get("allowed_actions") and any(
            e.per_exhaust or e.unresolved or e.random_exhaust or context["public_target_rules"][i]["target"] == "RandomEnemy"
            for i, e in playable):
        options["分段决策"] = {"可确定效果的牌位": [i for i, e in playable if not e.boundary],
                               "需要核对的牌位": [i for i, e in playable if e.boundary and not e.random]}
        if any(e.per_exhaust for _, e in playable):
            options["按消耗牌堆计伤"] = {"只读取张数的牌位": [i for i, e in playable if e.per_exhaust],
                                        "当前张数": p["player"].get("exhaust_count")}
    # With no incoming attack to block, compare which target benefits most
    # from a setup hit before a discounted attack against the entire group.
    group_discount = (len(p.get("enemies") or []) > 1 and not focus.get("已知攻击意图合计")
                      and any(e.discount and r["target"] == "AllEnemies"
                              for e, r in zip(effects, context["public_target_rules"])))
    compare_targets = group_discount or options.get("随机目标牌位") or any(e.random_exhaust for e in effects)
    free_interrupt = (len(p.get("enemies") or []) == 1 and "横冲直撞" in _statuses(p["enemies"][0])
                      and any(e.damage and not e.boundary and p["hand"][i]["cost"] == 0 for i, e in playable))
    if (not p.get("hand") or not p.get("enemies") or options.get("allowed_actions")
            or (len(p["enemies"]) != 1 and not compare_targets)
            or p["player"].get("block") is None or p["player"].get("energy") is None
            or not p["player"].get("hp") or any(not e.get("hp") for e in p["enemies"])
            or focus.get("部分意图或攻击数字未知") or focus.get("费用不明的牌位")
            or focus.get("自损牌") or not (free_interrupt or any(
                e.vulnerable or e.discount or e.strength or e.random or e.per_exhaust or e.upgrade for e in effects))):
        return options
    turn = _Turn(context, effects)
    choices, draws, _ = turn.choices()
    if not choices or draws:
        return options
    if len(choices) == 1:
        if not options.get("随机牌位") or not effects[choices[0][1]].damage:
            return options
        _, slot, target = choices[0]
    else:
        if (not group_discount and not options.get("随机牌位")
                and any(turn.damage(effects[i], 0) >= turn.health[0] for _, i, _ in choices)):
            return options
        upgrades = any(e.upgrade and not e.random for _, e in playable)
        if upgrades:
            choices.sort(key=lambda move: not effects[move[1]].upgrade)
        result = turn._compare(choices, 4, [256], require_improvement=not upgrades)
        if not result:
            return options
        _, (slot, target) = result
    options["建议先比较的牌位"] = slot
    if (effects[slot].block or free_interrupt) and (paths := focus.get("攻击意图依据")):
        options["防守依据"] = {"提及攻击压力时请把此路径放在evidence首项": paths[0]}
    if group_discount or options.get("随机牌位"):
        options["首步参考"] = {"牌名": turn.cards[slot]["name"],
                               "卡牌资料": turn.rules[slot]["card_source_id"],
                               "打出即触发随机": effects[slot].random}
        if effects[slot].strength:
            options["首步参考"]["用途"] = "先提升力量，增强后续攻击。此牌不提供格挡。"
        if target is not None and len(p["enemies"]) > 1:
            options["首步参考"]["target_index"] = target
    return options


def _model_move(turn, move):
    """Check the original slot and target again after every preceding play."""
    slot, target = move["card_index"], move["target_index"]
    if slot not in turn.left:
        return False
    if turn.effects[slot].unresolved:
        # The program cannot project this rule. Let the model nominate a
        # terminal play rather than guessing its result or its next target.
        rule = turn.rules[slot]
        cost = turn.cost(slot)
        return (move["settlement"] in ("random", "choice", "draw")
                and type(cost) is int and 0 <= cost <= turn.energy
                and target in rule["allowed_target_indices"]
                and (target is None or turn.health[target] > 0)
                and not turn.tactics.get("自损牌"))
    options, draws, _ = turn.choices()
    if (slot, target) in draws:
        return not options
    if not any((slot, target) == entry[1:] for entry in options):
        return False
    if len(options) > 1 and not draws:
        # Compare like-for-like, preferring the model on ties. A model can
        # list individually legal strikes that leave too little for a finisher.
        options.sort(key=lambda item: item[1:] != (slot, target))
        result = turn._compare(options, 4, [256])
        if result and result[1] != (slot, target):
            return False
    return True


def _discount_order(context, turn, plan, plays):
    """A one-energy hit can pay for itself before an attack-discounted finisher."""
    last = plays[-1]["card_index"]
    if (plan["boundary"] or not turn.effects[last].discount or not plays[-1]["cost"]
            or turn.rules[last]["target"] != "AllEnemies"
            or any(turn.effects[s["card_index"]].max_damage or turn.effects[s["card_index"]].max_per_exhaust
                   for s in plays)):
        return
    trial = _Turn(context)
    initial = sum(trial.health)
    for step in plays[:-1]:
        if trial.advance(step["card_index"], step["target_index"]):
            return
    original_cost = trial.cost(last)
    while trial.cost(last) > 0:
        choices, _, _ = trial.choices()
        hit = next(((i, t) for _, i, t in choices
                    if trial.cost(i) == 1 and trial.effects[i].damage
                    and trial.effects[i] == Effect(damage=trial.effects[i].damage)), None)
        if not hit:
            break
        if trial.advance(*hit):
            return
    if trial.cost(last) >= original_cost or trial.cost(last) > trial.energy:
        return
    boundary = trial.advance(last, None)
    if (trial.stun_energy is not None or last in trial.left or trial.energy != turn.energy
            or trial.hp != turn.hp or trial.block != turn.block
            or sum(trial.health) >= sum(turn.health) or any(a > b for a, b in zip(trial.health, turn.health))):
        return
    if any(trial.health):
        trial.steps.append(dict(action="end_turn"))
    else:
        plan.pop("note", None)
    plan.update(steps=trial.steps, boundary=boundary,
                order_check={"original_slots": [s["card_index"] for s in plays], "discount": True,
                             "before": initial - sum(turn.health), "after": initial - sum(trial.health)})
    plan.pop("model_steps", None)


def _block_alternative(turn, plan):
    """The terminal random block is still unpaid. Test a mutually exclusive last hit."""
    step = plan["steps"][-1]
    if step.get("wait_for") != "random" or step.get("energy_after_payment") != 0 or turn.random_block:
        return
    guard = turn.effects[step["card_index"]]
    gain = turn._block_gain(guard)
    if (not guard.random_exhaust or not gain
            or turn.block is None or not turn.hp or len(turn.enemies) != 1
            or turn.tactics.get("部分意图或攻击数字未知")
            or not turn.incoming[0] or not turn.block < turn.incoming[0] < turn.hp + turn.block
            or not any(turn.effects[i].discount for i in turn.left)):
        return
    choices, _, _ = turn.choices()
    for _, i, target in choices:
        if not turn.effects[i].discount or turn.cost(i) != step["cost"] or target is not None:
            continue
        trial = turn._branch()
        trial.steps.pop()
        if trial.advance(i, target) or trial.health[0] >= turn.health[0]:
            continue
        plan["alternative"] = dict(trial.steps[-1], damage=turn.health[0] - trial.health[0], forgone_block=gain)
        return


def _stun_preview(turn):
    """Only for comparing lines and showing a separate conditional follow-up."""
    if turn.stun_energy is None:
        return turn
    trial = turn._branch()
    while any(trial.health):
        slot, target, _ = trial.next_move()
        if slot is None:
            break
        if trial.advance(slot, target):
            if slot in trial.left:
                trial.steps.pop()
            break
    return trial


def _upgrade_order(context, turn, plan, plays):
    """Prefer a useful upgrade before spending its target. Keep a stronger stun or kill."""
    first = plays[0]["card_index"]
    if (not (turn.effects[first].damage or turn.effects[first].plain_block and turn.stun_energy is not None)
            or turn.effects[first].boundary or not any(turn.health)
            or (plan["boundary"] and not plays[-1].get("stun_threshold"))
            or any(turn.effects[s["card_index"]].max_damage or turn.effects[s["card_index"]].max_per_exhaust
                   for s in plays)):
        return
    trial = _Turn(context)
    for slot, effect in enumerate(trial.effects):
        if not effect.upgrade or effect.boundary or None not in trial.rules[slot]["allowed_target_indices"]:
            continue
        branch = trial._branch()
        if branch.advance(slot, None):
            continue
        opening = branch.steps[0]
        if not branch.hand_reordered:
            continue
        while True:
            i, target, boundary = branch.next_move()
            if i is None or (boundary := branch.advance(i, target)):
                break
        last = branch.steps[-1]
        if boundary and not last.get("stun_threshold") and (any(branch.health) or last["card_index"] in branch.left):
            continue
        projected = _stun_preview(branch)
        used = [s["card_index"] for s in projected.steps[1:]]
        if (opening.get("upgrade_index", first) not in used or branch.hp < turn.hp or branch.block < turn.block
                or any(branch.effects[i].max_damage or branch.effects[i].max_per_exhaust for i in used)):
            continue
        if plays[-1].get("stun_threshold") and any(branch.health) and not last.get("stun_threshold"):
            if ("upgrade_index" in opening and branch.hp + branch.block > (branch.incoming[0] or 0)
                    and branch.block > turn.block and not any(branch.effects[i].upgrade for i in used)):
                plan["upgrade_alternative"] = branch.steps
            return
        if turn.stun_energy is not None and branch.stun_energy is not None:
            original = _stun_preview(turn)
            # Only spend spare energy if the same attacks now deal more damage.
            attacks = {s["card_index"] for s in original.steps if turn.effects[s["card_index"]].damage}
            if not attacks.issubset(used) or projected.health[0] >= original.health[0]:
                continue
        elif branch.energy < turn.energy or any(a > b for a, b in zip(branch.health, turn.health)):
            continue
        if not boundary:
            branch.steps.append(dict(action="end_turn"))
        plan.update(steps=branch.steps, boundary=boundary,
                    order_check={"original_slots": [s["card_index"] for s in plays], "upgrade": True})
        plan.pop("note", None)
        plan.pop("model_steps", None)
        return branch


def _check_order(context, turn, plan):
    """Compare the selected plays in isolation, even if other targets are unreadable."""
    plays = [s for s in turn.steps if s["action"] == "play_card"]
    if turn.tactics.get("可单击解围的牌位"):
        return
    if any(e.upgrade for e in turn.effects):
        if upgraded := _upgrade_order(context, turn, plan, plays):
            return upgraded
        if any(turn.effects[s["card_index"]].upgrade for s in plays):
            return
    if turn.stun_energy is not None:
        return
    _discount_order(context, turn, plan, plays)
    if len(plays) < 2 or plan.get("order_check"):
        return
    # If the planned group hit ends the fight, try it on the original
    # board, before any discounts, setup damage or new status effects.
    last = plays[-1]["card_index"]
    rule = turn.rules[last]
    if (not any(turn.health) and last not in turn.left and len(turn.enemies) > 1
            and rule["target"] == "AllEnemies" and None in rule["allowed_target_indices"]):
        direct = _Turn(context)
        boundary = direct.advance(last, None)
        if last not in direct.left and not any(direct.health):
            plan.update(steps=direct.steps, boundary=boundary,
                        order_check={"original_slots": [s["card_index"] for s in plays], "direct_clear": True})
            plan.pop("model_steps", None)
            return
    # Keep a terminal draw or random play in place. Do not replay through
    # unknown triggers, uncertain upgrades or changing payment conditions.
    terminal = plays[-1].get("wait_for") in ("draw", "random")
    slots = [s["card_index"] for s in (plays[:-1] if terminal else plays)]
    if any(i in turn.left or turn.effects[i].max_damage or turn.effects[i].max_per_exhaust for i in slots):
        return
    best = turn
    comparison = None
    for i in range(1, min(4, len(slots))):
        effect = turn.effects[slots[i]]
        if not (effect.vulnerable or effect.strength):
            continue
        # Move a setup effect earlier, keeping each card bound to its target.
        for start in range(i):
            if not turn.effects[slots[start]].damage:
                continue
            trial = _Turn(context)
            initial = sum(trial.health)
            order = plays[:start] + [plays[i]] + plays[start:i] + plays[i+1:]
            for step in order:
                slot, target = step["card_index"], step["target_index"]
                if (trial.cost(slot) != step["cost"] or (type(step["cost"]) is int and step["cost"] > trial.energy)
                        or (target is not None and not trial.health[target])):
                    break
                boundary = trial.advance(slot, target)
                if boundary and (trial.stun_energy is not None or step is not order[-1]
                                 or (slot in trial.left and not terminal)):
                    break
            else:
                if (trial.energy == turn.energy and trial.block == turn.block and trial.hp == turn.hp
                        and trial.health != best.health and all(a <= b for a, b in zip(trial.health, best.health))):
                    best = trial
                    comparison = {"original_slots": [s["card_index"] for s in plays],
                                  "setup": "易伤" if effect.vulnerable else "力量",
                                  "before": initial - sum(turn.health), "after": initial - sum(best.health)}
                    if not any(best.health):
                        plan["boundary"] = boundary
    if not comparison:
        return
    plan["steps"] = best.steps
    if any(best.health):
        plan["steps"].extend(turn.steps[len(plays):])
    else:
        plan.pop("note", None)
    plan["order_check"] = comparison
    plan.pop("model_steps", None)


def build_turn(context, proposal):
    """Only called after validating the model's first action and citations."""
    if proposal["action"] == "abstain":
        return None
    if context["tactics"].get("本回合出牌上限") == 1:
        move = context["tactics"].get("单牌应对") or proposal
        if move["card_index"] is None:
            return None
        turn = _Turn(context)
        slot, target = move["card_index"], move["target_index"]
        boundary = turn.advance(slot, target)
        plan = dict(steps=turn.steps, boundary=boundary, play_limit=1)
        if move.get("block"):
            plan["block_gain"] = move["block"]
            pressure = turn.tactics["已知攻击意图合计"] - context["visual_observation"]["player"]["block"]
            if pressure - move["block"] >= turn.hp:
                plan["lethal_risk"] = True
        if (slot, target) != (proposal["card_index"], proposal["target_index"]):
            plan["order_check"] = dict(single_play=True, original_slots=[proposal["card_index"]])
        return plan
    if proposal["action"] != "play_card":
        return None
    turn = _Turn(context)
    slot, target = proposal["card_index"], proposal["target_index"]
    use_model = bool(context["tactics"].get("分段决策") and "settlement" in proposal)
    follow = iter(proposal["continuation"] if use_model else ())
    timing = proposal.get("settlement") if use_model else None
    model_steps = 0
    while True:
        boundary = turn.advance(slot, target)
        if timing:
            model_steps += 1
        if boundary:
            if slot in turn.tactics.get("可支付的未知顶牌效果", []):
                turn.steps[-1]["wait_for"] = "effect"
            elif timing and turn.effects[slot].unresolved:
                # For unmodelled text the model may flag a reason to wait,
                # never grant permission to skip an unverified state change.
                turn.steps[-1]["wait_for"] = "effect"
                boundary = {"random": "模型提示可能有随机结算", "draw": "模型提示可能有新牌",
                            "choice": "模型提示需另行选择"}.get(timing, "需核对实际结算")
            break
        # The model can misclassify a known fixed effect. A successful
        # projection is stronger evidence than a bare request to stop.
        move = next(follow, None)
        if move and _model_move(turn, move):
            slot, target, timing = move["card_index"], move["target_index"], move["settlement"]
            continue
        # A missing or invalid link invalidates all dependent model moves.
        # Use the existing checked search for any remaining ordinary actions.
        follow, timing = iter(()), None
        slot, target, boundary = turn.next_move()
        if slot is None:
            if not boundary:
                turn.steps.append(dict(action="end_turn"))
            break
    plan = {"steps": turn.steps, "boundary": boundary}
    if model_steps:
        plan["model_steps"] = model_steps
    if not boundary and turn.energy and any(turn.effects[i].plain_block and turn.cost(i) <= turn.energy
                                           and not turn.rules[i]["unplayable"] for i in turn.left):
        plan["note"] = f"余 {turn.energy} 能量，格挡已覆盖可见攻击。"
    turn = _check_order(context, turn, plan) or turn
    if turn.stun_energy is not None:
        preview = _stun_preview(turn)
        if follow := preview.steps[len(turn.steps):]:
            plan["if_stunned"] = follow
    if not plan.get("order_check") and not turn.hand_reordered:
        _block_alternative(turn, plan)
    return plan


def remaining_turn(previous, plan, current):
    """Match a deterministic prefix, then revalidate the existing suffix on fresh pixels.

    Only a match can suppress a decision request. Never consume the terminal
    action, fill an observation field, or treat a match as a reported play.
    """
    before, now = previous["visual_observation"], current["visual_observation"]
    if plan.get("play_limit") or current["tactics"].get("本回合出牌上限"):
        return None
    steps = plan["steps"]
    used = len(before["hand"]) - len(now["hand"])
    if (not 0 < used < len(steps) or not steps[-1].get("wait_for")
            or before["turn"] != now["turn"] or before["scene"] != now["scene"]):
        return None
    turn = _Turn(previous)
    for step in steps[:used]:
        slot, target = step["card_index"], step["target_index"]
        effect = turn.effects[slot]
        # Only ordinary hits and block have a fully comparable visible state.
        if (effect.boundary or effect.upgrade or effect.max_damage or effect.max_per_exhaust or effect.vulnerable or effect.strength
                or effect.grants_random_block or not (effect.block or effect.damage)
                or turn.advance(slot, target)):
            return None
    expected = dict(before["player"], energy=turn.energy, hp=turn.hp, block=turn.block)
    if "exhaust_count" in expected:
        expected["exhaust_count"] = turn.exhaust_count
    if expected != now["player"]:
        return None
    hand = [dict(turn.cards[i], cost=turn.cost(i)) for i in turn.left]
    if hand != now["hand"]:
        return None
    alive = [i for i, hp in enumerate(turn.health) if hp]
    enemies = []
    for i in alive:
        enemy, remaining = turn.enemies[i], turn.health[i]
        if enemy.get("block") is None or turn.flutter[i] != _statuses(enemy).get("振翅"):
            return None
        enemies.append(dict(enemy, hp=min(remaining, enemy["hp"]), block=max(0, remaining-enemy["hp"])))
    if enemies != now["enemies"]:
        return None

    fresh = _Turn(current)
    for step in steps[used:]:
        i, target = step["card_index"], step["target_index"]
        if i not in turn.left or (target is not None and target not in alive):
            return None
        slot = turn.left.index(i)
        target = alive.index(target) if target is not None else None
        if fresh.effects[slot] != turn.effects[i]:
            return None
        moves, draws, _ = fresh.choices()
        if not any((slot, target) == move[1:] for move in moves) and (slot, target) not in draws:
            return None
        boundary = fresh.advance(slot, target)
        actual = fresh.steps[-1]
        if (actual != dict(step, card_index=slot, target_index=target, source_id=actual["source_id"])
                or bool(boundary) != bool(step.get("wait_for"))):
            return None
    if boundary != plan["boundary"]:
        return None
    result = {"steps": fresh.steps, "boundary": boundary}
    _block_alternative(fresh, result)
    return result


def wait_reason(plan, payload):
    if plan.get("alternative"):
        card = payload["hand"][plan["steps"][-1]["card_index"]]
        return f'选「{card["name"]}」会{plan["boundary"]}'
    return "最后一步" + plan["boundary"]


def turn_lines(plan, payload, *, details=False, compact=False):
    lines = []
    for step in plan["steps"]:
        if step["action"] == "end_turn":
            lines.append("结束回合")
            continue
        i, target = step["card_index"], step["target_index"]
        label = step.get("play_by_name") or f'第 {step["hand_position"]} 张  {payload["hand"][i]["name"]}'
        if "upgrade_index" in step:
            upgrade = step["upgrade_index"]
            name = payload["hand"][upgrade]["name"]
            label += f"（升{name}）" if compact else f" → 升级「{name}」"
            if details:
                label += f'（原第{upgrade+1}张，{step["upgrade_source_id"]}）'
        elif step.get("upgrade_all"):
            label += " → 升级全部手牌"
        if target is not None and (not compact or len(payload["enemies"]) > 1):
            label += f" → 敌人 {target+1}"
            if details and payload["enemies"][target].get("name"):
                label += f'【{payload["enemies"][target]["name"]}】'
        if not compact:
            label += f'  ·  {step["cost"]} 费'
        if "base_damage" in step:
            label += f'  ·  牌面 {step["base_damage"]}'
        if "estimated_per_hit" in step:
            label += f'  ·  推测 {step["estimated_per_hit"]}×2'
        if details:
            label += f'（原第{i+1}张，{step["source_id"]}）'
            if "exhaust_count" in step:
                label += f' 消耗牌堆 {step["exhaust_count"]} 张'
            if "energy_after" in step:
                label += f' 余能量 {step["energy_after"]}'
            elif "energy_after_payment" in step:
                label += f' 付费后余 {step["energy_after_payment"]}，未计结算'
        lines.append(label)
    text = "\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))
    if compact:
        text = "\n".join(lines)
        if len(lines) == 2 and "upgrade_index" in plan["steps"][0] and len(" → ".join(lines)) < 25:
            text = " → ".join(lines)
    if follow := plan.get("if_stunned"):
        cards = [s.get("play_by_name") or payload["hand"][s["card_index"]]["name"] for s in follow]
        names = " → ".join(cards)
        if compact and len(cards) > 1 and len(set(cards)) == 1:
            names = f"{cards[0]} ×{len(cards)}"
        text += f"\n若已眩晕，再打 {names}"
    if compact:
        return text
    if alt := plan.get("alternative"):
        name = payload["hand"][alt["card_index"]]["name"]
        text += (f'\n末步可改用第{alt["hand_position"]}张 {name}（{alt["cost"]}费）'
                 f'，多约{alt["damage"]}伤害，少{alt["forgone_block"]}格挡。')
    if other := plan.get("upgrade_alternative"):
        setup = payload["hand"][other[0]["card_index"]]["name"]
        name = payload["hand"][other[0]["upgrade_index"]]["name"]
        follow = " → ".join(s["play_by_name"] for s in other[1:])
        text += f'\n备选（预计不眩晕）  {setup}升级「{name}」 → {follow}'
    return text
