"""Select a safe prefix of a checked STS2 decision, without acting on the game."""

from ..analysis.sts2 import Sts2AnalysisAdapter
from ..analysis.sts2_turn import _Turn, build_turn, end_issue
from ..core.errors import UnreadFrame


def _choice_slots(job):
    """Only an adopted part of a model sequence can label an extra choice."""
    model = job.get("model_sequence") or {}
    opener = job.get("candidate") or job.get("proposal") or {}
    plan = job.get("turn_plan") or {}
    tail = model.get("continuation", [])
    if "continuation_check" in plan:
        # An order check may remove model_steps, leaving a rejected suffix.
        tail = tail[:max(0, plan["continuation_check"]["first_unused"] - 2)]
    elif "model_steps" in plan:
        tail = tail[:max(0, plan["model_steps"] - 1)]
    slots = {s.get("card_index") for s in tail if s.get("settlement") == "choice"}
    if model.get("settlement") == "choice":
        slots.add(opener.get("card_index"))
    return slots


def manual_choice(job):
    """Explain an interactive step before consuming the only live frame."""
    steps = (job.get("turn_plan") or {}).get("steps") or [job.get("proposal") or {}]
    hand = job["input"]["payload"].get("hand") or []
    choices = _choice_slots(job)
    for pos, step in enumerate(steps):
        i = step.get("card_index")
        if type(i) is not int or not 0 <= i < len(hand):
            break
        if (step.get("needs_choice") or "upgrade_index" in step or i in choices
                or step.get("wait_for") == "choice"):
            name = hand[i]["name"]
            upgrade = step.get("upgrade_index")
            if type(upgrade) is int and 0 <= upgrade < len(hand):
                label = hand[upgrade]["name"]
                original = f"（原第 {upgrade+1} 张）" if sum(c["name"] == label for c in hand) > 1 else ""
                return pos, f'请手动出「{name}」并升级「{label}」{original}'
            return pos, f'请手动出「{name}」并完成选牌'
        if step.get("wait_for"):
            break
    return None


def _play(turn, step, choices, *, verified=False):
    i, target = step.get("card_index"), step.get("target_index")
    if (type(i) is not int or i not in turn.left or "target_index" not in step
            or target is not None and type(target) is not int):
        raise ValueError("牌位或敌人序号不正确。")
    card, rule, effect = turn.cards[i], turn.rules[i], turn.effects[i]
    if (i in choices or step.get("needs_choice") or "upgrade_index" in step
            or (step.get("play_by_name") and not verified) or step.get("wait_for") == "choice"
            or effect.needs_choice or effect.upgrade == "one"):
        raise ValueError(f'「{card["name"]}」需要手动选牌。')
    loss = next((r["自损"] for r in turn.tactics.get("自损牌", []) if r["card_index"] == i), 0)
    if max(loss, effect.loss) >= turn.hp:
        raise ValueError("自损将耗尽当前生命，已暂停自动出牌。")
    if (not rule.get("card_source_id") or rule["unplayable"] or rule["requires_enemy_target"] is None
            or (target is not None) != rule["requires_enemy_target"]
            or target is not None and not (0 <= target < len(turn.health) and turn.health[target] > 0)):
        raise ValueError("无法核对牌面规则或敌方目标。")
    cost = turn.cost(i)
    if cost is None or card.get("upgraded") is None:
        raise UnreadFrame("这张牌的费用或升级状态未读清。")
    if (type(cost) is not int or not 0 <= cost <= turn.energy or type(card.get("upgraded")) is not bool
            or card.get("cost_marked") is False):
        raise ValueError("费用不足或牌面信息不明确。")

    # Replay with exactly the sources used for the analysis. Recalculate the
    # current cost, slot, energy and surviving targets instead of trusting a suffix.
    boundary = turn.advance(i, target)
    play = turn.steps[-1]
    if (boundary in (turn.player_check_reason(), "攻击修正需核对", "目标状态或受击效果需核对")
            and effect.damage and not effect.block and turn.energy == 0 and turn.block is not None
            and turn._pressure(turn.health) >= turn.hp):
        raise UnreadFrame(f"{boundary}，无法确认耗尽能量后能否存活。")
    for key in ("cost", "hand_position", "energy_after", "energy_after_payment", "source_id"):
        if key in step and (type(step[key]) is not type(play.get(key)) or step[key] != play.get(key)):
            raise ValueError("建议的牌位、费用或结算与当前计划不符。")
    if turn.hand_reordered and verified:
        play["expected_card"] = {"name": card["name"], "upgraded": card["upgraded"]}
    if boundary or step.get("wait_for") or (play.get("upgrade_all") and not verified):
        play.setdefault("wait_for", "effect")
    return play


def automatic_actions(job):
    """Keep original zero-based card and enemy indices. A wait_for step ends the batch.

    Only a checked plan may contribute subsequent actions. The original model
    continuation, alternative lines and conditional previews cannot supply moves.
    """
    check = job.get("check") or {}
    if (job.get("game") != "sts2" or job.get("state") != "succeeded" or job.get("restored")
            or check.get("ok") is not True):
        raise ValueError("没有通过检查的当前回合建议。")
    payload = job["input"]["payload"]
    player, hand = payload["player"], payload.get("hand")
    if (payload.get("scene") != "combat" or type(payload.get("turn")) is not int or payload["turn"] < 1
            or not isinstance(hand, list) or type(player.get("hp")) is not int or player["hp"] < 1
            or type(player.get("energy")) is not int or player["energy"] < 0
            or (player.get("block") is not None and (type(player["block"]) is not int or player["block"] < 0))
            or not any(e.get("hp") for e in payload.get("enemies") or [])):
        raise ValueError("当前战斗或手牌尚未确认。")
    adapter = Sts2AnalysisAdapter()
    if reason := adapter.automatic_hold(payload, allow_empty=True):
        raise ValueError(reason)

    proposal = job.get("proposal")
    plan = job.get("turn_plan") or {}
    if check.get("scope") in ("empty_hand", "no_payable_cards"):
        expected_scope = "no_payable_cards" if hand else "empty_hand"
        if (check["scope"] != expected_scope or plan or not proposal or proposal.get("action") != "end_turn"
                or proposal.get("card_index") is not None or proposal.get("target_index") is not None
                or not adapter.no_payable_cards(payload)):
            raise ValueError("无法确认已无可用手牌，请核对局面。")
        return [{"action": "end_turn", "require_unplayable": True}] if hand else [{"action": "end_turn"}]
    if player.get("block") is None and not adapter.no_payable_cards(payload):
        raise ValueError("玩家格挡未读清，请核对局面。")
    steps = plan.get("steps") if plan else [proposal]
    if not steps or not isinstance(steps, list) or not isinstance(steps[0], dict):
        raise ValueError("没有可执行的建议。")
    if proposal:
        if any(type(proposal.get(k)) is not type(steps[0].get(k)) or proposal.get(k) != steps[0].get(k)
               for k in ("action", "card_index", "target_index")):
            raise ValueError("首步与已检查的建议不一致。")
    elif not (job.get("continued_from") and check.get("scope") == "verified_remaining_steps"):
        raise ValueError("未找到已检查的首步。")
    sources = job.get("sources") or []
    rules = adapter.context(payload, sources)
    tactics = job.get("tactics") or adapter.tactics(payload, sources, rules)
    if tactics.get("allowed_actions") and steps[0].get("action") not in tactics["allowed_actions"]:
        raise ValueError("当前建议不符合行动限制。")
    context = dict(visual_observation=payload, knowledge=sources, tactics=tactics, public_target_rules=rules)
    sequence = job.get("model_sequence") or {}
    verified = plan.get("source") == "model" or "finish" in sequence
    if verified:
        if "finish" not in sequence or "steps" not in sequence or build_turn(context, sequence) != plan:
            raise ValueError("采用的步骤或收尾与模型原序列不符，请重新分析。")
    turn = _Turn(context)
    choices = _choice_slots(job)
    limited = plan.get("play_limit") == 1 or tactics.get("本回合出牌上限") == 1 or "昏眩" in turn.statuses
    actions = []
    # Keep the original enemy slots. Only a completed, deterministic projection
    # can authorize missing enemies on the next card or the final pass.
    expected_alive = [True] * len(turn.enemies)

    def append(action):
        if not all(expected_alive):
            action = dict(action, expected_alive=expected_alive)
        actions.append(action)

    for pos, step in enumerate(steps):
        if isinstance(step, dict) and step.get("action") == "end_turn":
            if (pos == len(steps) - 1 and not plan.get("boundary") and step.get("card_index") is None
                    and step.get("target_index") is None and not end_issue(turn)):
                end = {"action": "end_turn"}
                if not pos and hand and adapter.no_payable_cards(payload):
                    end["require_unplayable"] = True
                elif turn.hand_reordered or any(turn.cost(i) != hand[i]["cost"] for i in turn.left):
                    end["expected_hand"] = [dict(c, cost=turn.cost(i)) for i, c in enumerate(turn.cards)]
                append(end)
            break
        if not isinstance(step, dict) or step.get("action") != "play_card" or limited and actions:
            break
        try:
            play = _play(turn, step, choices, verified=verified)
        except ValueError:
            if not actions:
                raise
            break
        append(play)
        if play.get("wait_for"):
            break
        expected_alive = [hp > 0 for hp in turn.health]
    if not actions:
        if steps[0].get("action") == "end_turn":
            raise ValueError("未核实结束指令、费用或战斗状态，无法自动结束回合。")
        raise ValueError("当前没有可安全执行的操作，请核对局面。")
    return actions
