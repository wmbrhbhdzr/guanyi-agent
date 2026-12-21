"""Build from one frame or recheck a pending sequence against a new observation."""

from copy import copy
from dataclasses import dataclass, replace
import re

from ..knowledge.sts2_cards import HELLRAISER_EFFECT, HOWL_HIT
from .sts2_damage import PILE_HIT, slow_damage, valid_slow
from .sts2_tactics import effect_text, held_damage

# Only project through known modifiers and passive effects. Unknown triggers
# end the projection instead of assuming a value.
_PLAYER = {"力量", "荆棘", "薪火之源", "敏捷", "易伤", "虚弱", "势不可当",
           "好勇斗狠", "乱战", "临时力量", "缩小", "脆弱", "昏眩", "惊逃", "地狱狂徒", "无惧疼痛"}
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
    exhausted_bonus: int = 0
    upgrade: str = ""
    plain_block: bool = False
    retaliate: int = 0
    strength: int = 0
    dexterity: int = 0
    vulnerable: int = 0
    loss: int = 0
    energy: int = 0
    energy_only: bool = False
    requires_exhaust: bool = False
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
    end_turn_attacks: int = 0
    on_draw_attack: bool = False
    block_on_exhaust: int = 0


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
    if held_damage(line) is not None:
        # A playable card with this sole effect no longer triggers after use.
        return Effect()
    if line == "打出抽牌堆顶部的牌并将其消耗。":
        return Effect(boundary="打出并消耗未知的牌堆顶牌", unresolved=True)
    # This is a play from hand. Pile size cannot prove a separate end-of-turn trigger.
    if rule.get("target") == "AllEnemies" and (match := HOWL_HIT.fullmatch(line)):
        return Effect(damage=int(match[1]))
    # This power only arms a future draw. Neither playing the power nor
    # playing a Strike already in hand draws a card or chooses a random target.
    if ("类型 能力" in text and rule.get("target") == "Self"
            and line == HELLRAISER_EFFECT):
        return Effect(on_draw_attack=True)
    if ("类型 能力" in text and rule.get("target") == "Self"
            and (match := re.fullmatch(r"每当有一张牌被消耗时，获得(\d+)点格挡。", line))):
        return Effect(block_on_exhaust=int(match[1]))
    # An end-of-turn power does not play a random card when deployed.
    if "类型 能力" in text and (match := re.fullmatch(
            r"在你的回合结束时，随机打出你手牌中的(\d+)张攻击牌攻击随机敌人。", line)):
        return Effect(end_turn_attacks=int(match[1]))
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
    if rule.get("target") == "Self" and (match := re.fullmatch(
            r"获得(\d+)点格挡。你在这个回合每受到一次攻击，都会对攻击者造成(\d+)点伤害。", line)):
        return Effect(block=int(match[1]), retaliate=int(match[2]))
    if rule.get("target") == "Self" and (match := re.fullmatch(
            r"获得(\d+)点格挡。如果你在本回合消耗过卡牌，则额外获得(\d+)点格挡。", line)):
        return Effect(block=int(match[1]), exhausted_bonus=int(match[2]), plain_block=True)
    if rule.get("target") == "Self" and (match := re.fullmatch(
            r"(如果你在本回合消耗过卡牌，则)?获得(\d+)点能量。", line)):
        return Effect(energy=int(match[2]), energy_only=True, requires_exhaust=bool(match[1]))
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
        elif rule.get("target") == "Self" and (match := re.fullmatch(r"获得(\d+)点敏捷", part)):
            values["dexterity"] = int(match[1])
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
        self.simulation = context.get("offline_simulation", False)
        self.hand_reordered = False
        self.tactics = context["tactics"]
        self.growth = self.tactics.get("同场推测", {}).get("痛殴")
        self.left = list(range(len(self.cards)))
        self.energy = player["energy"]
        self.hp = player["hp"]
        self.block = player.get("block")
        self.unread_player = player.get("statuses") is None
        self.statuses = _statuses(player)
        self.block_on_exhaust = self.statuses.get("无惧疼痛", 0)
        if "无惧疼痛" in self.statuses and (type(self.block_on_exhaust) is not int or self.block_on_exhaust <= 0):
            self.block_on_exhaust = None
        self.random_block = "势不可当" in self.statuses
        self.known_statuses = {s["title"].removeprefix("【").split("】", 1)[0]
                               for s in context["knowledge"] if s["section"] == "机制 · 关键词与状态"}
        self.strength = self.statuses.get("力量", 0)
        self.dexterity = self.statuses.get("敏捷", 0)
        self.attacks = 0
        self.stun_energy = None
        self.copy_gain = 0
        self.exhaust_count = player.get("exhaust_count")
        # The pile can contain previous turns' cards. A fresh frame alone
        # does not establish whether anything was exhausted this turn.
        self.exhausted_in_segment = False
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
        return max(0, current - self.attacks) if type(current) is int and self.effects[slot].discount else current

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

    def advance(self, slot, target, *, upgrade_index=None):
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
            if (effect.random_exhaust and effect.damage and effect.hits == 1 and target is not None
                    and "寄生物" in _statuses(self.enemies[target]) and self._can_project_hit(target, effect)
                    and self.health[target] and self.damage(effect, target) >= self.health[target]):
                return "随机消耗手牌，预计击倒目标后可能召唤新敌人"
            if effect.upgrade and self.block is not None and self.hp and not self.tactics.get("部分意图或攻击数字未知"):
                # A block-triggered random hit still ends this segment.
                # Identify a choice without propagating an imagined hit.
                trial = self._branch()
                trial.left.remove(slot)
                trial.energy -= cost
                trial._upgrade_hand(step, effect.upgrade, upgrade_index)
            return effect.boundary
        if effect.boundary:
            step["wait_for"] = "choice" if effect.needs_choice else "effect"
            return effect.boundary
        if effect.requires_exhaust and not self.exhausted_in_segment:
            # A nonempty pile may be from earlier turns. This card's own
            # exhaust occurs after its effect and cannot satisfy the condition.
            step.update(energy_after_payment=self.energy - cost, wait_for="effect")
            return "回能取决于本回合此前是否消耗过牌，需核对实际能量"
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
        if self.player_needs_check():
            return self.player_check_reason()
        if effect.block_on_exhaust and self.block_on_exhaust is not None:
            self.block_on_exhaust += effect.block_on_exhaust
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
        if self.dexterity is not None:
            self.dexterity += effect.dexterity
        self.left.remove(slot)
        self.copy_gain += effect.copy_gain
        if effect.exhaust_self:
            self.exhausted_in_segment = True
            if self.exhaust_count is not None:
                self.exhaust_count += 1
            if self.block_on_exhaust is None:
                return "消耗触发无惧疼痛，需核对实际格挡"
            if self.block_on_exhaust:
                self.block += self.block_on_exhaust
                if self.random_block:
                    step["wait_for"] = "random"
                    return "消耗获得格挡，触发随机攻击"
        if threshold := step.get("stun_threshold"):
            # Finish paying for the hit, but keep the live plan at this boundary.
            # Only a private projection can use the conditional interruption.
            self.stun_energy = self.energy
            self.incoming = [0]
            return f"预计触及横冲直撞阈值 {threshold}，需核对眩晕、力量和意图"
        if not any(self.health):
            return "目标可能已清空"
        if effect.upgrade:
            return self._upgrade_hand(step, effect.upgrade, upgrade_index)
        return ""

    def _upgrade_hand(self, step, mode, upgrade_index):
        """Apply an explicit choice to this projection only."""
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
            index = upgrade_index
            if index is None and self.simulation:
                index = self._upgrade_target(candidates)
            if index not in candidates:
                return "需手动选择升级目标"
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
        dexterity = self.dexterity
        if dexterity is None:
            return None
        # Keep only the guaranteed part if the earlier plays are unknown.
        bonus = effect.exhausted_bonus if self.exhausted_in_segment else 0
        gained = max(0, effect.block + dexterity + bonus)
        return int(gained * .75) if "脆弱" in self.statuses else gained

    def surplus_block(self, slot, pressure):
        """No useful block remains. Never skip a draw, choice or block-triggered attack."""
        effect = self.effects[slot]
        return not pressure and (effect.plain_block or (
            effect.random_exhaust and effect.block and not effect.damage and not self.random_block))

    def player_needs_check(self):
        return self.unread_player or bool(set(self.statuses) - (_PLAYER & self.known_statuses))

    def player_check_reason(self):
        names = [name for name in self.statuses if name and (name not in _PLAYER or name not in self.known_statuses)]
        if names:
            return f"程序暂不能核对玩家状态「{'、'.join(names)}」的结算"
        return "玩家状态需核对"

    def _known_triggers(self):
        if self.player_needs_check():
            return False
        for hp, enemy in zip(self.health, self.enemies):
            if hp and (enemy.get("statuses") is None or set(_statuses(enemy)) - (_TARGET & self.known_statuses)):
                return False
        return True

    def spare_energy_only(self):
        """Even a successful refund could only buy redundant plain block or more energy."""
        if (not any(self.effects[i].energy_only for i in self.left)
                or self.block is None or self.energy is None or self.tactics.get("部分意图或攻击数字未知")
                or not any(self.health) or not self._known_triggers()):
            return False
        pressure = self._pressure(self.health)
        payable_energy = False
        for i in self.left:
            rule, effect, cost = self.rules[i], self.effects[i], self.cost(i)
            if rule["unplayable"]:
                continue
            # Include currently unaffordable cards. A refund could enable
            # one of them, or an exhaust could improve a different effect.
            if (rule.get("target") != "Self" or not rule.get("card_source_id")
                    or type(cost) is not int or cost < 0 or self.cards[i].get("cost_marked") is False
                    or effect.boundary or not (effect.energy_only or effect.plain_block and not pressure)):
                return False
            if effect.energy_only and cost <= self.energy:
                payable_energy = True
        return payable_energy

    def empty_refund(self, slot):
        """Paying for a conditional refund cannot itself satisfy 'previously exhausted'.

        Keep exhaust payoffs available. Unknown piles and unmodelled triggers
        are not proof that the condition failed.
        """
        effect = self.effects[slot]
        if (not effect.requires_exhaust or self.exhausted_in_segment or self.exhaust_count != 0
                or not self._known_triggers()):
            return False
        for i in self.left:
            if i == slot or self.rules[i]["unplayable"]:
                continue
            other = self.effects[i]
            if (other.per_exhaust or other.exhausted_bonus or other.requires_exhaust
                    or other.unresolved or not self.rules[i].get("card_source_id")):
                return False
        return True

    def _funds_play(self, slot, pressure):
        """Only add a refund to a sequence for a concrete, otherwise unaffordable play."""
        after = self.energy - self.cost(slot) + self.effects[slot].energy
        for i in self.left:
            cost, rule, effect = self.cost(i), self.rules[i], self.effects[i]
            if (type(cost) is int and self.energy < cost <= after
                    and not rule["unplayable"] and rule.get("card_source_id")
                    and rule["requires_enemy_target"] is not None
                    and self.cards[i].get("cost_marked") is not False
                    and self.cards[i].get("upgraded") is not None
                    and not (effect.energy or effect.loss or effect.boundary or effect.upgrade)
                    and not self.surplus_block(i, pressure)):
                return True
        return False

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
                if effect.unresolved:
                    boundaries.append(f"暂不能推算原第{slot+1}张「{self.cards[slot]['name']}」的效果，请手动判断")
                else:
                    boundaries.append(f"原第{slot+1}张「{self.cards[slot]['name']}」{effect.boundary}")
                continue
            if effect.loss:
                reason = "有自损风险" if self.hp <= effect.loss + pressure else "需权衡生命代价"
                boundaries.append(f"原第{slot+1}张{reason}")
                continue
            if effect.energy:
                if self.empty_refund(slot) or effect.energy_only and self.spare_energy_only():
                    continue
                if effect.requires_exhaust and not self.exhausted_in_segment:
                    boundaries.append(f"原第{slot+1}张回能需要本回合此前消耗过牌")
                    continue
                if not effect.energy_only or not self._funds_play(slot, pressure):
                    boundaries.append(f"原第{slot+1}张回能后需确认后续用途")
                    continue
            if self.surplus_block(slot, pressure):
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

    def held_risks(self):
        return [row for row in self.tactics.get("回合末留手伤害", ()) if row["card_index"] in self.left]

    def _pressure(self, health, block_gain=0):
        if not any(health):
            return 0
        pressure = sum(n or 0 for hp, n in zip(health, self.incoming) if hp)
        pressure += sum(row["damage"] for row in self.held_risks())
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

    def _compare(self, choices, depth, budget):
        """Compare through known effects only, including fixed attacks after a stun."""
        best, move = None, None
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
        return best, move

    def next_move(self):
        choices, draws, boundaries = self.choices()
        if choices:
            _, slot, target = choices[0]
            # When the model has spent part of the turn, compare the last
            # chance to deploy a draw trigger with a nonlethal extra hit.
            # Keep attacks which can finish an enemy or enable a kill.
            power = self._draw_power_before_hit(choices)
            if power is not None:
                return power, None, ""
            if len(choices) > 1 and not draws:
                result = self._compare(choices, 4, [256])
                if result:
                    slot, target = result[1]
            return slot, target, ""
        if draws:
            slot, target = draws[0]
            return slot, target, ""
        return None, None, next(iter(boundaries), "")

    def _draw_power_before_hit(self, choices):
        if (not self.tactics.get("当前没有攻击意图") or not self.steps
                or not any(self.effects[i].on_draw_attack for _, i, _ in choices)):
            return None
        hits = set()
        power = None
        for _, i, k in choices:
            effect = self.effects[i]
            if effect.on_draw_attack:
                if power is None:
                    power = i
            elif (k is not None and effect.damage and effect == Effect(damage=effect.damage)
                  and self._can_project_hit(k, effect) and self.slow[k] is None):
                hits.add(i)
            else:
                return None
        if power is None or not hits:
            return None
        if any(hp and sum(self.damage(self.effects[i], k) for i in hits) >= hp
               for k, hp in enumerate(self.health)):
            return None
        return power


def guard_line(turn, depth=4):
    """Compare affordable, deterministic block, including upgrades in play order."""
    best = turn
    if (not depth or turn.random_block or turn.block is None or turn.dexterity is None
            or turn.unread_player or "昏眩" in turn.statuses or not turn._pressure(turn.health)):
        return best
    seen = set()
    for i in turn.left:
        e, rule = turn.effects[i], turn.rules[i]
        if (not (e.plain_block or e.upgrade == "all") or e.boundary or rule["unplayable"]
                or rule["target"] != "Self" or not rule.get("card_source_id")
                or turn.cards[i].get("cost_marked") is False or type(turn.cards[i].get("upgraded")) is not bool
                or type(turn.cost(i)) is not int or not 0 <= turn.cost(i) <= turn.energy):
            continue
        key = rule["id"], turn.cost(i), turn.cards[i]["upgraded"]
        if key in seen:
            continue
        seen.add(key)
        branch = turn._branch()
        if branch.advance(i, None):
            continue
        branch = guard_line(branch, depth-1)
        if (-branch._pressure(branch.health), branch.energy) > (-best._pressure(best.health), best.energy):
            best = branch
    return best


def _survival_check(context, turn, plan):
    """Only replace a finished, projected lethal line with a verified escape."""
    if (plan["boundary"] or not turn.hp or turn.block is None
            or plan["steps"][-1]["action"] != "end_turn"
            or turn.tactics.get("部分意图或攻击数字未知")
            or turn._pressure(turn.health) < turn.hp):
        return
    original = _Turn(context)
    defense = guard_line(original)
    if not defense.steps or defense._pressure(defense.health) >= defense.hp:
        plan["lethal_risk"] = True
        return
    # Never append a pass if the alternative leaves another payable card.
    # An upgrade will also be checked on the next actual hand by the executor.
    boundary = ""
    if any(not defense.rules[i]["unplayable"] and (type(defense.cost(i)) is not int
           or defense.cost(i) <= defense.energy) for i in defense.left):
        boundary = "格挡后需核对剩余手牌"
    else:
        defense.steps.append(dict(action="end_turn"))
    previous = [s["card_index"] for s in plan["steps"] if s["action"] == "play_card"]
    previous = plan.get("order_check", {}).get("original_slots", previous)
    plan.clear()
    plan.update(steps=defense.steps, boundary=boundary, order_check=dict(
        survival=True, original_slots=previous, hp=turn.hp, damage=turn._pressure(turn.health),
        block_after=defense.block, remaining=defense.hp-defense._pressure(defense.health)))
    return defense


def _draw_power_choices(context, effects):
    """Show the current price of a future draw trigger without forecasting the next draw."""
    turn = _Turn(context, effects)
    if (turn.unread_player or turn.block is None or turn.energy is None or "昏眩" in turn.statuses
            or turn.tactics.get("部分意图或攻击数字未知") or turn.random_block
            or set(turn.statuses) - (_PLAYER & turn.known_statuses)):
        return {}
    rows = []
    for i, effect in enumerate(effects):
        if not effect.on_draw_attack or not turn.rules[i]["allowed_target_indices"]:
            continue
        after = turn._branch()
        if after.advance(i, None):
            continue
        row = {"card_index": i, "付费后能量": after.energy}
        if turn._pressure(turn.health):
            for state, label in ((turn, "不部署先补防"), (after, "先部署再补防")):
                guard = guard_line(state)
                row[label+"仍需承受"] = guard._pressure(guard.health)
        else:
            row["当前无需补防"] = True
        for j, upgrade in enumerate(effects):
            if upgrade.upgrade != "all":
                continue
            setup = project_moves(turn, (j, None))
            if (not setup or not setup.effects[i].on_draw_attack or setup.cost(i) == turn.cost(i)
                    or not setup.cards[i].get("upgraded")):
                continue
            row["群体升级后"] = {"升级牌位": j, "能力费用": setup.cost(i), "剩余能量": setup.energy,
                                 "触发条件不变": True}
            break
        rows.append(row)
    return {"持续能力比较": rows} if rows else {}


def _payment_limit(turn):
    """A conservative count bound, never a preference for a particular card."""
    if not turn._known_triggers() or type(turn.energy) is not int:
        return None
    slots = [i for i in turn.left if not turn.rules[i]["unplayable"]]
    states = [turn]
    upgrades = [i for i in slots if turn.effects[i].upgrade]
    if upgrades:
        # Allow an optimistic cost bound only after verifying every edition.
        # Include the original hand too, since the model may skip the upgrade.
        if len(upgrades) != 1 or turn.effects[upgrades[0]].upgrade != "all":
            return None
        upgraded = project_moves(turn, (upgrades[0], None))
        if not upgraded or not any(upgraded.cost(i) != turn.cost(i) for i in slots):
            return None
        states.append(upgraded)
    costs = []
    for i in slots:
        for state in states:
            effect = state.effects[i]
            if (type(state.cost(i)) is not int or state.cost(i) < 0 or state.cards[i].get("cost_marked") is False
                    or type(state.cards[i].get("upgraded")) is not bool or not state.rules[i].get("card_source_id")
                    or effect.energy or effect.discount or effect.boundary or effect.needs_choice):
                return None
        costs.append(min(state.cost(i) for state in states))
    remaining = turn.energy
    for count, cost in enumerate(sorted(costs)):
        if cost > remaining:
            return count
        remaining -= cost
    return None


def turn_options(context):
    """Facts shared by both decision backends. No opener ranking or payoff filter."""
    effects = _effects(context)
    options = _limits(context, effects)
    turn = _Turn(context, effects)
    if limit := _payment_limit(turn):
        options["按当前费用最多可打张数"] = limit
    uncertain = turn.player_needs_check()
    fixed, review = [], []
    for rule, effect in zip(turn.rules, effects):
        if rule["allowed_target_indices"] and not effect.random:
            needs_check = (uncertain or effect.boundary or effect.requires_exhaust or effect.upgrade == "one"
                           or effect.exhaust_self and (turn.block_on_exhaust is None or
                                                       turn.block_on_exhaust and turn.random_block))
            (review if needs_check else fixed).append(rule["card_index"])
    options["分段决策"] = {"可确定效果的牌位": fixed, "需要核对的牌位": review}
    if uncertain:
        options["分段决策"]["结算提示"] = turn.player_check_reason() + "，出牌后需要新画面，finish 用 wait。"
    p = context["visual_observation"]
    focus = context["tactics"]
    if "昏眩" in _statuses(p["player"]):
        options["本回合出牌上限"] = 1
    if any(e.on_draw_attack for e in effects):
        options["抽牌时触发的能力牌位"] = [i for i, e in enumerate(effects) if e.on_draw_attack]
        options.update(_draw_power_choices(context, effects))
    if p["player"].get("exhaust_count") == 0 and any(e.requires_exhaust for e in effects):
        options["此前未消耗，首步不能回能的牌位"] = [i for i, e in enumerate(effects) if e.requires_exhaust]
    if any(e.per_exhaust for e in effects):
        options["按消耗牌堆计伤"] = {"只读取张数的牌位": [i for i, e in enumerate(effects) if e.per_exhaust],
                                    "当前张数": p["player"].get("exhaust_count")}
    if (focus.get("当前意图") and not focus.get("部分意图或攻击数字未知")
            and not focus.get("攻击意图依据") and any(focus["当前意图"])):
        options["当前没有攻击意图"] = True
    return options


def decision_rules(context):
    """Explain each card's effect boundary, without hiding low-payoff legal plays."""
    effects = _effects(context)
    turn = _Turn(context, effects)
    rules = []
    uncertain = turn.player_needs_check()
    for rule, effect in zip(context["public_target_rules"], effects):
        reason = effect.boundary
        if rule["unplayable"]:
            reason = "不能打出"
        elif not rule.get("card_source_id"):
            reason = "缺少规则或不可出牌"
        elif effect.upgrade == "one":
            reason = "需手动选择一张升级目标，只能作为本段末步，finish 用 wait"
        elif effect.draw and not effect.random:
            reason = f"{effect.boundary}，只能作为本段末步，finish 用 wait"
        elif effect.requires_exhaust:
            reason = "本回合此前有确定消耗才回能，否则出牌后需核对能量，finish 用 wait"
        elif uncertain and not reason:
            reason = turn.player_check_reason()
        elif effect.block_on_exhaust:
            reason = f"部署能力可继续，本次不加格挡。此后每消耗一张牌加{effect.block_on_exhaust}格挡，付费和弃牌不触发"
        elif not reason and effect.exhaust_self and turn.block_on_exhaust is None:
            reason = "消耗触发无惧疼痛，格挡数值待核对，finish 用 wait"
        elif not reason and effect.exhaust_self and turn.block_on_exhaust and turn.random_block:
            reason = "消耗获得格挡后触发随机攻击，finish 用 wait"
        elif not reason and effect.damage and rule.get("target") == "AllEnemies":
            reason = "立即群攻。若预计所有可见敌人离场，需等新画面，finish 用 wait"
        elif effect.on_draw_attack:
            reason = "仅部署能力，立即抽牌0张、自动打出0张、伤害0，可继续"
        elif effect.grants_random_block and any(e.block and not e.boundary for e in effects):
            # Draw/random cards already end the segment. Flag a change to
            # otherwise fixed block only when that interaction is in hand.
            reason = "部署本身可继续，生效后获得格挡会触发随机攻击，此时必须停在格挡牌，finish 用 wait"
        row = dict(rule, 当前费用=turn.cost(rule["card_index"]), 结算=reason or "确定，可继续")
        if effect.upgrade == "one":
            row["单张升级"] = True
            row["首步可升级的原索引"] = [
                j for j in turn.left if j != rule["card_index"] and turn.cards[j].get("upgraded") is False
                and not turn.rules[j]["unplayable"] and turn.rules[j].get("card_source_id")
                and turn.cards[j].get("cost_marked") is not False]
        if effect.discount:
            row["每打出一张攻击降费"] = 1
        rules.append(row)
    if uncertain:
        return rules
    # Dynamic enemy modifiers can change before this card resolves. Keep
    # those estimates in the ordered projection instead of a static table.
    simple = bool(turn.enemies) and all(enemy.get("statuses") == [] and enemy.get("hp")
               and turn._can_project_hit(i, Effect()) for i, enemy in enumerate(turn.enemies))
    result = []
    for i, (rule, effect) in enumerate(zip(rules, effects)):
        facts = {}
        if rule["allowed_target_indices"] and not effect.boundary:
            if effect.strength:
                facts["力量增加"] = effect.strength
            if effect.dexterity:
                facts["敏捷增加"] = effect.dexterity
            if effect.block and (gain := turn._block_gain(effect)) is not None:
                facts["当前格挡收益下限"] = gain
                if effect.exhausted_bonus:
                    facts["若本回合已消耗额外基础格挡"] = effect.exhausted_bonus
            if effect.discount:
                facts["此后每打出一张攻击再降费"] = 1
            if effect.vulnerable:
                facts["施加易伤"] = effect.vulnerable
            if effect.exhaust_self:
                facts["打出后消耗自身"] = True
            if simple and effect.damage and not (effect.max_damage or effect.max_per_exhaust):
                facts["当前各目标伤害估计"] = [turn.damage(effect, k) for k in range(len(turn.health))]
            if facts:
                facts["当前费用"] = turn.cost(i)
            if effect.upgrade:
                facts["升级剩余手牌"] = "一张" if effect.upgrade == "one" else "全部"
        result.append(dict(rule, 本帧单牌估算=facts) if facts else rule)
    return result


def _continuation_issue(turn, move):
    """Explain the first discarded model step, including program preferences."""
    slot, target = move["card_index"], move["target_index"]
    if type(slot) is not int or slot not in turn.left:
        return "原手牌中没有这个牌位，或这张牌已经用过"
    if target is not None and (type(target) is not int or not 0 <= target < len(turn.health)
                               or turn.health[target] <= 0):
        return "目标不存在或预计已离场"
    cost = turn.cost(slot)
    if type(cost) is int and cost > turn.energy:
        return f"这一步需要 {cost} 能量，预计只剩 {turn.energy}"
    if any(r["card_index"] == slot for r in turn.tactics.get("自损牌", [])):
        return "这一步有生命代价，模型的后续步骤没有单独说明风险"
    if turn.effects[slot].unresolved:
        # The program cannot project this rule. Let the model nominate a
        # terminal play rather than guessing its result or its next target.
        rule = turn.rules[slot]
        if type(cost) is not int or cost < 0 or target not in rule["allowed_target_indices"]:
            return "无法核对这张牌的费用或目标"
        return ""
    options, draws, _ = turn.choices()
    if (slot, target) in draws:
        return "程序优先安排了抽牌前可以确定的操作" if options else ""
    if not any((slot, target) == entry[1:] for entry in options):
        if turn.surplus_block(slot, turn._pressure(turn.health)):
            return "格挡已覆盖可见攻击，程序跳过了额外防守"
        return "按当前手牌、目标和结算规则，程序无法继续推算这一步"
    if len(options) > 1 and not draws:
        # Compare like-for-like, preferring the model on ties. A model can
        # list individually legal strikes that leave too little for a finisher.
        options.sort(key=lambda item: item[1:] != (slot, target))
        result = turn._compare(options, 4, [256])
        if result and result[1] != (slot, target):
            return "动作可用。程序按清场、剩余攻击压力和伤害等比较后选择了其他动作"
    return ""


def _discount_hit(turn, area):
    """Compare the proposed extra attack together with the group hit it discounts."""
    best, hit = None, None
    choices, _, _ = turn.choices()
    for _, slot, target in choices:
        effect = turn.effects[slot]
        if (turn.cost(slot) != 1 or not effect.damage or effect != Effect(damage=effect.damage)
                or target is not None and not turn.enemies[target].get("name")):
            continue
        # Scoring just the first attack would spend it on a low-HP enemy
        # that is already covered by the group hit.
        branch = turn._branch()
        if branch.advance(slot, target) or branch.cost(area) > branch.energy:
            continue
        branch.advance(area, None)
        if area in branch.left or branch.stun_energy is not None:
            continue
        score = branch._score()
        if best is None or score > best:
            best, hit = score, (slot, target)
    return hit


def _discount_order(context, turn, plan, plays):
    """Replay the same free hits before a paid area hit, then spend its savings."""
    if (plan["boundary"] or turn.hand_reordered
            or any(turn.effects[s["card_index"]].max_damage or turn.effects[s["card_index"]].max_per_exhaust
                   for s in plays)):
        return
    pos = len(plays) - 1
    while pos >= 0 and plays[pos]["cost"] == 0:
        effect = turn.effects[plays[pos]["card_index"]]
        if not effect.damage or effect != Effect(damage=effect.damage, copy_to_discard=effect.copy_to_discard):
            return
        pos -= 1
    if pos < 0:
        return
    last = plays[pos]["card_index"]
    if not turn.effects[last].discount or turn.rules[last]["target"] != "AllEnemies":
        return
    if any(turn.effects[i].discount for i in turn.left):
        # Moving the attack may make another area card payable as well.
        # Do not append a pass to a line with newly unlocked choices.
        return
    trial = _Turn(context)
    initial = sum(trial.health)
    for step in plays[:pos] + plays[pos+1:]:
        i, target = step["card_index"], step["target_index"]
        if (trial.cost(i) != step["cost"] or (target is not None and not trial.health[target])
                or trial.advance(i, target)):
            return
    original_cost = plays[pos]["cost"]
    while trial.cost(last) > 0:
        hit = _discount_hit(trial, last)
        if not hit:
            break
        if trial.advance(*hit):
            return
    if trial.cost(last) >= original_cost or trial.cost(last) > trial.energy:
        return
    boundary = trial.advance(last, None)
    if (trial.stun_energy is not None or last in trial.left or trial.energy < turn.energy
            or trial.hp != turn.hp or trial.block != turn.block
            or any(a > b for a, b in zip(trial.health, turn.health))):
        return
    # Only use newly freed energy for known, useful block. Do not introduce
    # a draw, a random exhaust, a choice or a triggered hit into a fixed line.
    while trial.energy > turn.energy and any(trial.health) and trial._pressure(trial.health):
        choices, _, _ = trial.choices()
        guard = next((i for _, i, target in choices if target is None and trial.effects[i].plain_block
                      and 0 < trial.cost(i) <= trial.energy - turn.energy), None)
        if guard is None:
            break
        if trial.advance(guard, None):
            return
    if (trial.energy != turn.energy
            or (trial.health == turn.health and trial.block <= turn.block)):
        return
    if any(trial.health):
        trial.steps.append(dict(action="end_turn"))
    else:
        plan.pop("note", None)
    plan.update(steps=trial.steps, boundary=boundary,
                order_check={"original_slots": [s["card_index"] for s in plays], "discount": True,
                             "discount_slot": last,
                             "before": initial - sum(turn.health), "after": initial - sum(trial.health)})
    if trial.block > turn.block:
        plan["order_check"].update(block_before=turn.block, block_after=trial.block)
    plan.pop("model_steps", None)
    return trial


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


def _exhaust_guards(turn):
    """A conditional block comparison, never a prediction of the exhausted slot."""
    if (turn.random_block or turn.block is None or turn.dexterity is None or not turn.hp
            or turn.unread_player or set(turn.statuses) - (_PLAYER & turn.known_statuses)
            or "昏眩" in turn.statuses or turn.tactics.get("部分意图或攻击数字未知")
            or turn.hp <= turn._pressure(turn.health) or len(turn.cards) < 3):
        return
    for i, first in enumerate(turn.effects):
        if (not first.random_exhaust or not first.block or None not in turn.rules[i]["allowed_target_indices"]
                or not re.search(r"随机消耗1张牌。$", effect_text(
                    turn.cards[i], turn.texts.get(turn.rules[i].get("card_source_id"), "")).strip())
                or turn.cards[i].get("upgraded") is None):
            continue
        for j, second in enumerate(turn.effects):
            if (not second.exhausted_bonus or second.boundary or None not in turn.rules[j]["allowed_target_indices"]
                    or turn.cards[j].get("upgraded") is None or turn.cost(i)+turn.cost(j) > turn.energy):
                continue
            base = turn._block_gain(first)
            fixed = base + turn._block_gain(second)
            if fixed >= turn._pressure(turn.health):
                continue
            trial = turn._branch()
            trial.exhausted_in_segment = True
            kept = base + trial._block_gain(second)
            if kept > fixed:
                return i, j, base, fixed, kept


def _retained_attacks(turn):
    return [turn.cards[i]["name"] for i in turn.left if not turn.rules[i]["unplayable"]
            and "类型 攻击" in turn.texts.get(turn.rules[i].get("card_source_id"), "")]


def _active_power_note(turn, plan):
    count = turn.statuses.get("惊逃")
    if (type(count) is int and count > 0 and "惊逃" in turn.known_statuses
            and not plan["boundary"] and plan["steps"][-1]["action"] == "end_turn"):
        attacks = _retained_attacks(turn)
        if attacks:
            plan["power_preview"] = (f"惊逃 ×{count}　回合末从{'、'.join(attacks)}中随机打出"
                                     f"至多 {min(count, len(attacks))} 张，目标随机。")


def _power_preview(turn, plan):
    """A delayed random attack is an alternative, never a guaranteed kill."""
    if (turn.block is None or not turn.hp or turn.tactics.get("部分意图或攻击数字未知")
            or turn._pressure(turn.health) >= turn.hp or plan["boundary"] or turn.random_block
            or "惊逃" in turn.statuses or "昏眩" in turn.statuses):
        return
    for i, effect in enumerate(turn.effects):
        if (not effect.end_turn_attacks or None not in turn.rules[i]["allowed_target_indices"]
                or any(s.get("card_index") == i for s in plan["steps"])):
            continue
        trial = turn._branch()
        if trial.advance(i, None):
            continue
        line = guard_line(trial)
        attacks = _retained_attacks(line)
        if not attacks:
            continue
        names = " → ".join(s.get("play_by_name") or turn.cards[s["card_index"]]["name"] for s in line.steps)
        count = min(effect.end_turn_attacks, len(attacks))
        plan["power_preview"] = (f"备选　{names}，留{'、'.join(attacks)}。回合末随机打出 {count} 张，目标随机。")
        return


def _exhaust_preview(context, plan):
    """Describe a conditional payoff separately. No step can be dispatched from it."""
    if not context["tactics"].get("随机牌位") or len(context["visual_observation"]["hand"]) < 3:
        return
    turn = _Turn(context)
    if pair := _exhaust_guards(turn):
        i, j, base, fixed, kept = pair
        first, second = turn.cards[i]["name"], turn.cards[j]["name"]
        free = next((k for k in turn.left if turn.cost(k) == 0 and turn.effects[k].damage
                     and not turn.effects[k].boundary and not turn.effects[k].loss and not turn.effects[k].block
                     and not turn.effects[k].max_damage and not turn.effects[k].max_per_exhaust
                     and turn.rules[k]["allowed_target_indices"]
                     and turn.rules[k]["target"] == "AnyEnemy"
                     and all(turn._can_project_hit(t, turn.effects[k])
                             and turn.damage(turn.effects[k], t) < turn.health[t]
                             for t in turn.rules[k]["allowed_target_indices"])), None)
        spare = turn.energy-turn.cost(i)-turn.cost(j)
        hits = [k for k in turn.left if k != free and turn.rules[k]["allowed_target_indices"]
                and turn.effects[k].damage and not turn.effects[k].boundary and turn.cost(k) <= spare]
        prefix = f'{turn.cards[free]["name"]} → ' if free is not None and len(turn.left) >= 4 else ""
        extra = ""
        if len(hits) >= 2:
            names = {turn.cards[k]["name"].rstrip("+＋") for k in hits}
            extra = f" → 剩余的{next(iter(names))}" if len(names) == 1 else " → 剩余攻击牌"
        plan["exhaust_preview"] = (f"{second} → {first}可得 {fixed} 格挡。"
                                   f"若{prefix}{first} → {second}{extra}，可得 {kept} 格挡。"
                                   f"若{second}被消耗，{first}只给 {base}。")
        return
    if (len(turn.health) != 1 or turn.random_block or turn.block is None
            or turn.tactics.get("部分意图或攻击数字未知") or not turn._pressure(turn.health)
            or turn.hp is None or turn.hp <= turn._pressure(turn.health) or plan["boundary"] == "目标可能已清空"
            or set(_statuses(turn.enemies[0])) - {"力量", "易伤", "虚弱", "领地意识"}):
        return
    first = plan["steps"][0]["card_index"]
    for i, effect in enumerate(turn.effects):
        if (not effect.random_exhaust or effect.hits != 1 or not turn.rules[i]["allowed_target_indices"]
                or turn.cards[i].get("upgraded") is None
                or not turn._can_project_hit(0, effect) or turn.damage(effect, 0) >= turn.health[0]):
            continue
        for k, other in enumerate(turn.effects):
            if (i == k or other.boundary or not (other.exhausted_bonus or other.per_exhaust)
                    or other.max_per_exhaust or not turn.rules[k]["allowed_target_indices"]
                    or turn.cost(i) + turn.cost(k) > turn.energy or turn.cards[k].get("upgraded") is None):
                continue
            start, follow = turn.cards[i]["name"], turn.cards[k]["name"]
            prefix = "若改为先出" if first != i else "先出"
            if other.exhausted_bonus and effect.damage:
                turn.exhausted_in_segment = True
                gain = turn._block_gain(other)
                if gain is None:
                    continue
                benefit = f"预计打 {turn.damage(effect, 0)} 伤害，若{follow}留下可挡 {gain} 点"
            elif other.per_exhaust and effect.block and first in (i, k):
                if turn.damage(other, 0) >= turn.health[0]:
                    continue
                benefit = f"若{follow}留下，基础伤害再加 {other.per_exhaust}"
            else:
                continue
            plan["exhaust_preview"] = f"{prefix}{start}，{benefit}。{follow}也可能被消耗。"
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


def _advance_mass_upgrade(context, turn, plan, plays):
    """Try the chosen whole-hand upgrade before spending its beneficiaries."""
    upgrades = [s for s in plays if s.get("upgrade_all")]
    if (len(upgrades) != 1 or upgrades[0] is plays[0] or plan["boundary"]
            or any(s.get("needs_choice") for s in plays)):
        return
    trial = _Turn(context)
    others = [s for s in plays if s is not upgrades[0]]
    # Keep attack targets and their relative order. Move plain block forward
    # only when the complete, deterministic replay is strictly better.
    others.sort(key=lambda s: not trial.effects[s["card_index"]].plain_block)
    for step in upgrades + others:
        i, target = step["card_index"], step["target_index"]
        if (trial.cost(i) != step["cost"] or trial.cost(i) > trial.energy
                or trial.effects[i].max_damage or trial.effects[i].max_per_exhaust
                or (target is not None and not trial.health[target]) or trial.advance(i, target)):
            return
    if (trial.energy != turn.energy or trial.hp != turn.hp or trial.block < turn.block
            or any(a > b for a, b in zip(trial.health, turn.health))
            or (trial.health == turn.health and trial.block == turn.block)):
        return
    trial.steps.append(dict(action="end_turn"))
    plan.update(steps=trial.steps, order_check=dict(
        upgrade=True, original_slots=[s["card_index"] for s in plays]))
    plan.pop("model_steps", None)
    plan.pop("note", None)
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


def _better_hit(context, turn, plan, plays):
    """Check a completed line for a wasted plain hit, keeping all other benefits."""
    if (plan["boundary"] or not plays or turn.hand_reordered or not any(turn.health)
            or turn.steps[-1]["action"] != "end_turn" or "昏眩" in turn.statuses):
        return
    first = plays[0]["card_index"]
    target = plays[0]["target_index"]
    opener = turn.effects[first]
    if (target is None or not opener.damage or opener != Effect(damage=opener.damage)
            or turn.rules[first]["target"] != "AnyEnemy"
            or not turn.enemies[target].get("name")):
        return
    initial = _Turn(context)
    if (initial.slow[target] is not None or initial.flutter[target] is not None
            or not initial._can_project_hit(target, opener)):
        return
    # Keep the target and the exact defensive suffix when a stronger
    # single hit fits the unused energy. No draw, upgrade or lost payoff.
    replacements = []
    if turn.energy > 0 and all(turn.effects[s["card_index"]].plain_block for s in plays[1:]):
        for i in turn.left:
            effect = initial.effects[i]
            if (effect.damage and effect == Effect(damage=effect.damage, vulnerable=effect.vulnerable)
                    and target in initial.rules[i]["allowed_target_indices"]
                    and initial.cost(first) < initial.cost(i) <= initial.cost(first) + turn.energy):
                replacements.append((i, None))
    # Two hits on one target: if the second can finish it alone, try the
    # first on every other live target. Never redirect to an unread enemy.
    if len(plays) == 2 and plays[1]["target_index"] == target and not turn.health[target]:
        i = plays[1]["card_index"]
        effect = initial.effects[i]
        if (effect.damage and effect == Effect(damage=effect.damage, vulnerable=effect.vulnerable)
                and target in initial.rules[i]["allowed_target_indices"]
                and initial.damage(effect, target) >= initial.health[target]):
            replacements.extend((i, k) for k in initial.rules[first]["allowed_target_indices"]
                                if k != target and initial.enemies[k].get("name"))
    best, redirected = turn, False
    for slot, other in replacements:
        trial = initial._branch()
        if trial.advance(slot, target):
            continue
        suffix = ([(first, other)] if other is not None else
                  [(s["card_index"], s["target_index"]) for s in plays[1:]])
        for i, k in suffix:
            if trial.cost(i) > trial.energy or trial.advance(i, k):
                break
        else:
            if (trial.block >= turn.block and trial.hp == turn.hp and trial.energy >= 0
                    and all(a <= b for a, b in zip(trial.health, turn.health))
                    and sum(trial.health) < sum(best.health)):
                best, redirected = trial, other is not None
    if best is turn:
        return
    best.steps.append(dict(action="end_turn"))
    plan.update(steps=best.steps, order_check=dict(
        original_slots=[s["card_index"] for s in plays], better_hit=True, redirect=redirected,
        before=sum(initial.health)-sum(turn.health), after=sum(initial.health)-sum(best.health)))
    plan.pop("model_steps", None)
    plan.pop("note", None)
    return best


def _check_order(context, turn, plan):
    """Compare the selected plays in isolation, even if other targets are unreadable."""
    plays = [s for s in turn.steps if s["action"] == "play_card"]
    if turn.tactics.get("可单击解围的牌位"):
        return
    if any(e.upgrade for e in turn.effects):
        if earlier := _advance_mass_upgrade(context, turn, plan, plays):
            return earlier
        if upgraded := _upgrade_order(context, turn, plan, plays):
            return upgraded
        if any(turn.effects[s["card_index"]].upgrade for s in plays):
            return
    if turn.stun_energy is not None:
        return
    if improved := _better_hit(context, turn, plan, plays):
        return improved
    if discounted := _discount_order(context, turn, plan, plays):
        return discounted
    if len(plays) < 2:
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
        if not (effect.vulnerable or effect.strength or effect.dexterity):
            continue
        # Move a setup effect earlier, keeping each card bound to its target.
        for start in range(i):
            earlier = turn.effects[slots[start]]
            if not (earlier.damage or effect.dexterity and earlier.block):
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
                if (trial.energy == turn.energy and trial.block >= best.block and trial.hp == turn.hp
                        and (trial.health != best.health or trial.block > best.block)
                        and all(a <= b for a, b in zip(trial.health, best.health))):
                    best = trial
                    comparison = {"original_slots": [s["card_index"] for s in plays],
                                  "setup": "易伤" if effect.vulnerable else "力量" if effect.strength else "敏捷",
                                  "before": initial - sum(turn.health), "after": initial - sum(best.health)}
                    if best.block > turn.block:
                        comparison.update(block_before=turn.block, block_after=best.block)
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


def _move_failure(turn, move):
    """Only check the nominated move, in the state reached by its actual prefix."""
    if (not isinstance(move, dict) or not {"card_index", "target_index"} <= move.keys()
            or move.keys() - {"card_index", "target_index", "upgrade_index"}):
        return "format", "动作缺少牌位、目标或包含未知字段"
    i, target, upgrade = move["card_index"], move["target_index"], move.get("upgrade_index")
    if type(i) is not int or i not in turn.left:
        return "slot", "原手牌没有这个牌位，或这张牌已经使用"
    if turn.steps and turn.tactics.get("本回合出牌上限") == 1:
        return "limit", "昏眩限制本回合只能打出一张牌"
    card, rule, effect = turn.cards[i], turn.rules[i], turn.effects[i]
    if rule["unplayable"] or card.get("cost_marked") is False:
        return "unplayable", "该牌不能打出或没有费用标记"
    if not rule.get("card_source_id") or rule.get("requires_enemy_target") is None:
        return "missing_rule", "缺少该牌的效果或目标规则"
    if rule["requires_enemy_target"]:
        if type(target) is not int or not 0 <= target < len(turn.health) or not turn.health[target]:
            return "target", "敌人目标缺失、血量未知或预计已离场"
    elif target is not None:
        return "target", "该牌不应指定敌人"
    cost = turn.cost(i)
    if type(cost) is not int or cost < 0:
        return "unknown_cost", "无法核实这一步的当前费用"
    if not card.get("name") or (card.get("upgraded") is False and card["name"].endswith(("+", "＋"))):
        return "identity", "牌名和升级标记不一致"
    if cost > turn.energy:
        return "energy", f"需要 {cost} 能量，预计只剩 {turn.energy}"
    if upgrade is not None:
        if (effect.upgrade != "one" or type(upgrade) is not int or upgrade == i
                or upgrade not in turn.left or turn.cards[upgrade].get("upgraded") is not False
                or not turn.rules[upgrade].get("card_source_id") or turn.rules[upgrade]["unplayable"]):
            return "upgrade", "升级目标不是可核对的剩余未升级手牌"
    risk = next((r for r in turn.tactics.get("自损牌", []) if r["card_index"] == i), {})
    if max(effect.loss, risk.get("自损", 0)) >= turn.hp:
        return "danger", "自损将耗尽当前生命"
    return None


def move_issue(turn, move):
    failure = _move_failure(turn, move)
    return failure[1] if failure else ""


def project_moves(turn, *moves):
    """Reject incomplete projections, including draws, death triggers and optional choices."""
    trial = turn._branch()
    for pos, (i, target) in enumerate(moves):
        if (move_issue(trial, dict(card_index=i, target_index=target))
                or type(trial.cards[i].get("upgraded")) is not bool
                or trial.effects[i].needs_choice or trial.effects[i].upgrade == "one"):
            return None
        boundary = trial.advance(i, target)
        if any(turn.health[k] and not hp and "幻象" in _statuses(trial.enemies[k])
               for k, hp in enumerate(trial.health)):
            return None
        if boundary and not (boundary == "目标可能已清空" and pos == len(moves)-1):
            return None
    return trial


def projected_hp(turn):
    # _Turn.health includes the current shield, which is not HP lost.
    return [min(h, enemy["hp"]) for h, enemy in zip(turn.health, turn.enemies)]


def projection_facts(start, end):
    hp = projected_hp(end)
    return dict(cards=[s["card_index"] for s in end.steps],
                targets=[s["target_index"] for s in end.steps],
                sources=[s["source_id"] for s in end.steps],
                costs=[s["cost"] for s in end.steps], energy_left=end.energy,
                hp_loss=[a-b for a, b in zip(projected_hp(start), hp)], hp_after=hp,
                block_gain=end.block-start.block, uncovered=end._pressure(end.health),
                boundary="确定" if any(end.health) else "目标可能已清空")


def end_issue(turn):
    """An explicit pass may leave playable cards and energy."""
    if not any(turn.health) or turn.hp <= 0:
        return "战斗可能已结束"
    for i in turn.left:
        if not turn.rules[i]["unplayable"] and (type(turn.cost(i)) is not int or turn.cost(i) < 0
                                               or turn.cards[i].get("cost_marked") is False):
            return f"原第 {i+1} 张手牌费用不明，不能确认结束回合"
    return ""


def build_turn(context, sequence):
    """Apply a prefix of the model response verbatim. Never fill in a missing action."""
    if "steps" not in sequence:
        from .sts2 import model_sequence
        sequence = model_sequence(sequence)
    if sequence["finish"] == "abstain":
        return None
    if sequence["finish"] not in ("end_turn", "wait") or not sequence["steps"] and sequence["finish"] != "end_turn":
        raise ValueError("缺少明确收尾或出牌动作")
    turn = _Turn(context)
    moves = sequence["steps"]
    plan = dict(steps=turn.steps, model_steps=0, boundary="", finish="wait", source="model")
    if turn.tactics.get("本回合出牌上限") == 1:
        plan["play_limit"] = 1

    def reject(number, reason, code="end_unverified"):
        plan["continuation_check"] = dict(first_unused=number, reason=reason, code=code,
                                          energy_before=turn.energy)
        plan["boundary"] = f"第 {number} 步未采用，{reason}"
        return plan

    for number, move in enumerate(moves, 1):
        if failure := _move_failure(turn, move):
            code, issue = failure
            return reject(number, issue, code)
        i, target, upgrade = move["card_index"], move["target_index"], move.get("upgrade_index")
        before = turn.effects[i]
        boundary = turn.advance(i, target, upgrade_index=upgrade)
        step = turn.steps[-1]
        if before.upgrade == "one" or before.needs_choice:
            if upgrade is not None:
                step.update(upgrade_index=upgrade, upgrade_source_id=turn.rules[upgrade]["card_source_id"])
            step["wait_for"] = "choice"
            boundary = "需手动选择升级目标" if before.upgrade == "one" else before.boundary
        plan["model_steps"] = number
        if boundary:
            step.setdefault("wait_for", "effect")
            plan["boundary"] = boundary
            if number < len(moves) or sequence["finish"] == "end_turn":
                plan["continuation_check"] = dict(first_unused=number + 1, reason=boundary)
            return plan
    if sequence["finish"] == "end_turn":
        if issue := end_issue(turn):
            return reject(len(moves) + 1, issue)
        turn.steps.append(dict(action="end_turn"))
        plan["finish"] = "end_turn"
        if turn.tactics.get("回合末留手伤害"):
            rows = turn.held_risks()
            damage = sum(row["damage"] for row in rows)
            incoming = sum(n or 0 for hp, n in zip(turn.health, turn.incoming) if hp)
            plan["end_damage"] = dict(cards=rows, damage=damage, block=turn.block, incoming=incoming,
                                      uncovered=max(0, damage-turn.block) if turn.block is not None else None,
                                      total_uncovered=turn._pressure(turn.health) if turn.block is not None else None)
        if turn.energy:
            plan["note"] = f"模型选择结束回合，尚有 {turn.energy} 能量未用。"
        if turn.block is not None and turn._pressure(turn.health) >= turn.hp:
            plan["lethal_risk"] = True
    else:
        plan["boundary"] = "模型选择结算后再看"
    return plan


def simulate_turn(context, proposal):
    """Offline comparator for the former program policy. Never publish or dispatch it."""
    context = dict(context, offline_simulation=True)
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
    issue = ""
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
        if move:
            issue = _continuation_issue(turn, move)
            if not issue:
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
    if boundary.startswith("暂不能推算"):
        plan["manual_reason"] = boundary
    if model_steps:
        plan["model_steps"] = model_steps
        if model_steps <= len(proposal["continuation"]):
            plan["continuation_check"] = dict(first_unused=model_steps + 1, reason=issue or boundary)
    if not boundary and turn.spare_energy_only():
        plan["note"] = f"余 {turn.energy} 能量，无需消耗回能牌。"
    elif not boundary and any(turn.empty_refund(i) and turn.cost(i) <= turn.energy for i in turn.left):
        plan["note"] = f"余 {turn.energy} 能量，消耗堆为空，跳过不能回能的牌。"
    elif not boundary and turn.energy and any(turn.effects[i].plain_block and turn.cost(i) <= turn.energy
                                             and not turn.rules[i]["unplayable"] for i in turn.left):
        plan["note"] = f"余 {turn.energy} 能量，格挡已覆盖可见攻击。"
    turn = _check_order(context, turn, plan) or turn
    turn = _survival_check(context, turn, plan) or turn
    if turn.stun_energy is not None:
        preview = _stun_preview(turn)
        if follow := preview.steps[len(turn.steps):]:
            plan["if_stunned"] = follow
    if not plan.get("order_check") and not turn.hand_reordered:
        _block_alternative(turn, plan)
    _exhaust_preview(context, plan)
    _active_power_note(turn, plan)
    if any(e.end_turn_attacks for e in turn.effects):
        _power_preview(_Turn(context), plan)
    return plan


def _rebind(current, plan, used, slots, targets):
    """Recheck only the adopted model suffix. The indices now refer to the fresh frame."""
    moves = []
    for step in plan["steps"][used:]:
        if step["action"] == "end_turn":
            break
        if step.get("needs_choice"):
            return None
        slot, target = step["card_index"], step["target_index"]
        if slot not in slots or target is not None and target not in targets:
            return None
        moves.append(dict(card_index=slots[slot], target_index=targets.get(target), upgrade_index=None))
    sequence = dict(steps=moves, finish=plan["finish"])
    checked = build_turn(current, sequence)
    if checked.get("continuation_check") or checked["finish"] != plan["finish"]:
        return None
    for old, fresh in zip(plan["steps"][used:], checked["steps"], strict=True):
        if any(old.get(k) != fresh.get(k) for k in ("cost", "energy_after", "energy_after_payment", "wait_for")):
            return None
    checked["rebound_sequence"] = sequence
    return checked


def _after_upgrade(previous, steps, current, plan):
    """Rebind a fully deterministic suffix only on an exact whole-hand match."""
    if (len(steps) < 3 or steps[-1]["action"] != "end_turn"
            or not steps[0].get("upgrade_all") or steps[0].get("target_index") is not None):
        return None
    original, now = previous["visual_observation"], current["visual_observation"]
    trial = _Turn(previous)
    opening = steps[0]["card_index"]
    if (trial.effects[opening].upgrade != "all" or trial.advance(opening, None)
            or trial.steps[0] != steps[0] or not trial.hand_reordered
            or any(c.get("upgraded") is None and c.get("cost_marked") is not False for c in now["hand"])
            or original["enemies"] != now["enemies"]
            or dict(original["player"], block=trial.block, energy=trial.energy) != now["player"]):
        return None
    # Match by the entire observed card, including duplicates, not a name
    # lookup. A fresh slot may only account for one original card.
    available = list(range(len(now["hand"])))
    mapping = {}
    fresh = _Turn(current)
    for i in trial.left:
        found = next((k for k in available if now["hand"][k] == trial.cards[i]
                      and fresh.effects[k] == trial.effects[i]), None)
        if found is None:
            return None
        mapping[i] = found
        available.remove(found)
    if available:
        return None
    if plan.get("source") == "model":
        return _rebind(current, plan, 1, mapping, {i: i for i in range(len(now["enemies"]))})
    for step in steps[1:-1]:
        slot = mapping.get(step.get("card_index"))
        target = step.get("target_index")
        if (slot not in fresh.left or step.get("play_by_name") != fresh.cards[slot]["name"]
                or not any(move[1:] == (slot, target) for move in fresh.choices()[0])
                or fresh.advance(slot, target)):
            return None
        expected = dict(step, card_index=slot, source_id=fresh.rules[slot]["card_source_id"],
                        hand_position=fresh.steps[-1]["hand_position"])
        expected.pop("play_by_name")
        if fresh.steps[-1] != expected:
            return None
    if any(fresh.choices()) or fresh._pressure(fresh.health) >= fresh.hp:
        return None
    result = {"steps": fresh.steps + [dict(action="end_turn")], "boundary": ""}
    _active_power_note(fresh, result)
    return result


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
    if (not 0 < used < len(steps)
            or before["turn"] != now["turn"] or before["scene"] != now["scene"]):
        return None
    if used == 1 and steps[0].get("upgrade_all") and not plan["boundary"]:
        return _after_upgrade(previous, steps, current, plan)
    if not steps[-1].get("wait_for"):
        return None
    turn = _Turn(previous)
    for step in steps[:used]:
        slot, target = step["card_index"], step["target_index"]
        effect = turn.effects[slot]
        # Only ordinary hits and block have a fully comparable visible state.
        if (effect.boundary or effect.upgrade or effect.max_damage or effect.max_per_exhaust or effect.vulnerable or effect.strength
                    or effect.dexterity or effect.exhausted_bonus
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

    if plan.get("source") == "model":
        return _rebind(current, plan, used, {i: k for k, i in enumerate(turn.left)},
                       {i: k for k, i in enumerate(alive)})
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
    _exhaust_preview(current, result)
    return result


def wait_reason(plan, payload):
    if plan.get("source") == "model":
        return plan["boundary"]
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
    if preview := plan.get("exhaust_preview"):
        text += "\n消耗收益（需重新识图）  " + preview
    if preview := plan.get("power_preview"):
        text += "\n" + preview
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
