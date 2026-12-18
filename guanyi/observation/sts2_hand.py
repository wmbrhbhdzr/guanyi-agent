"""Visual evidence only. No card rules, recommendations or game actions."""

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class _Hand:
    task_id: str
    turn: int
    energy: int
    count: int
    cards: Counter


def _snapshot(task_id, obs):
    player = obs.get("player") or {}
    count, energy = player.get("exhaust_count"), player.get("energy")
    if (not obs.get("turn") or obs.get("hand") is None
            or type(count) is not int or type(energy) is not int):
        return None
    cards = Counter()
    for card in obs["hand"]:
        name, upgraded = card.get("name"), card.get("upgraded")
        if card.get("cost_marked") is False:
            upgraded = False  # No printed cost or upgrade applies to this slot.
        if not name or type(upgraded) is not bool or (name.endswith(("+", "＋")) and not upgraded):
            return None
        cards[name.rstrip("+＋"), upgraded, card.get("cost")] += 1
    return _Hand(task_id, obs["turn"], energy, count, cards)


def _pair(before, now):
    """Two cards gone, no new cards, one exhaust and one compatible payment."""
    if (not before or before.turn != now.turn or now.count != before.count + 1
            or now.cards - before.cards):
        return None
    lost = list((before.cards - now.cards).elements())
    spent = before.energy - now.energy
    if len(lost) != 2 or spent <= 0 or not any(c[2] == spent for c in lost):
        return None
    return dict(before=before.task_id, after=now.task_id, turn=now.turn,
                energy=[before.energy, now.energy], exhaust=[before.count, now.count],
                removed=[dict(name=name, upgraded=up, cost=cost, copies=before.cards[name, up, cost])
                         for name, up, cost in lost])


class HandHistory:
    """Retain compact changes for this battle, never a history of full observations."""

    def __init__(self):
        self.previous = self.count = None
        self.events = []
        self.gap = False
        self.multiple = False

    def observe(self, task_id, obs):
        if sum((c.get("name") or "").rstrip("+＋") == "痛殴" for c in obs.get("hand") or []) > 1:
            self.multiple = True
        before, self.previous = self.previous, _snapshot(task_id, obs)
        now = self.previous
        if not now:
            return
        if self.count != now.count:
            event = _pair(before, now)
            if event:
                self.events.append(event)
                if len(self.events) > 16:
                    self.events.pop(0)
                    self.gap = True
            elif self.count is not None or now.count != 0:
                self.gap = True
        self.count = now.count

    def evidence(self):
        now = self.previous
        if not now:
            return None
        if any(name == "痛殴" for name, _, _ in now.cards):
            events = self.events
        elif self.events and self.events[-1]["after"] == now.task_id:
            events = self.events[-1:]
        else:
            return None
        return dict(events=events, gap=self.gap, multiple=self.multiple)
