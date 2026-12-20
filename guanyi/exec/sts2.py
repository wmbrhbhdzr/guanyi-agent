"""Check visible STS2 combat controls and wait for stable frames between plans."""

from functools import lru_cache
import time

import cv2
import numpy as np

from ..core.errors import UnreadFrame
from ..analysis.sts2 import Sts2AnalysisAdapter
from ..vision.hand_geometry import gray_badge_centers, red_badge_centers
from ..vision.sts2_icons import HEIGHT
from ..vision.sts2_idle import (_bar_layout, _moving_bar, choosing_card, covered_by_tooltip,
                                hand_changed, normal_layout, raised_card)


def _region(image, box):
    w, h = image.size
    return np.asarray(image.crop(tuple(round(n*s) for n, s in zip(box, (w, h, w, h)))))


def _button(image):
    # Player-turn button, including the turn number, not just blue scenery.
    # Compare the label interior. Pile counters and animated particles are
    # immediately above and below the button.
    area = _region(image, (.845, .78, .935, .833))
    red, _, blue = area.astype(np.int16).transpose(2, 0, 1)
    if (area.min(2) > 135).mean() < .01 or (blue > red + 14).mean() < .05:
        raise UnreadFrame("没有看清回合按钮，请等待发牌或选择结束。")
    return area


def _same_turn(before, after):
    # No affordable cards makes the button pulse cyan. Only the warm white
    # label carries the turn number, including in a letterboxed window.
    def label(image):
        area = _button(image)
        return (area.min(2) > 135) & (area[:, :, 0] >= area[:, :, 2])

    a, b = label(before), label(after)
    if min(a.mean(), b.mean()) < .01:
        return False
    return cv2.blur((a ^ b).astype(np.float32), (5, 5)).max() < .32


@lru_cache(maxsize=1)
def _rules():
    return Sts2AnalysisAdapter()


def _slots(picture, hand):
    # Match every priced slot, preserving the indices of unmarked curse cards.
    wide = len(hand) >= 6
    marks = red_badge_centers(picture, allow_orange=True, wide=wide)
    adapter = _rules()
    # A permanent "unplayable" keyword can explain an unmarked slot. A
    # temporarily disabled card may still have a printed cost badge.
    unmarked = {i for i, card in enumerate(hand)
                if (adapter.rule_for(card.get("name")) or {}).get("unplayable")}
    paid = [i for i, card in enumerate(hand) if type(card.get("cost")) is int and i not in unmarked]
    # A single disc can locate a slot if the rules explain every other
    # missing disc. A temporary disable or an unread cost is not evidence.
    single = len(paid) == 1 and len(unmarked) == len(hand) - 1
    check_extra = single and len(hand) > 1
    if len(marks) < len(paid) or check_extra:
        marks = sorted(marks + gray_badge_centers(picture, wide=wide))
    if (len(marks) < len(paid) and unmarked) or check_extra:
        extra = red_badge_centers(picture, allow_orange=True, saturated_only=True, wide=wide)
        marks = sorted(marks + [xy for xy in extra if all(abs(xy[0]-x) > .04*picture.height for x, _ in marks)])
    if not hand and not marks:
        return {}
    if len(hand) > 7:
        raise ValueError("超过 7 张手牌，暂时无法核对牌位。")
    if (len(paid) != len(marks) or not marks
            or (len(marks) == 1 and not single)
            or any(i not in paid and i not in unmarked
                   and c.get("playable") is not False and c.get("cost_marked") is not False
                   for i, c in enumerate(hand))):
        raise UnreadFrame("费用标与手牌数量不符，无法确定牌位。")
    w, h = picture.size
    xs, ys = zip(*marks)
    pitch = (xs[-1] - xs[0]) / (paid[-1] - paid[0]) if len(marks) > 1 else .16*h
    middle = xs[0] + ((len(hand)-1)/2 - paid[0])*pitch
    if (not .11*h <= pitch <= .19*h or abs(middle + .09*h - w/2) > .015*h
            or min(ys) < .75*h or max(ys) > .90*h or max(ys)-min(ys) > .11*h
            or any(abs(x - xs[0] - (i-paid[0])*pitch) > .012*h for i, x in zip(paid, xs))):
        raise UnreadFrame("手牌没有排齐，请移开鼠标并等待动画结束。")
    return dict(zip(paid, marks))


def _visible_edge(picture, xy):
    # The cyan outline pulses. Keep the width requirement even on dim frames.
    x, y = xy
    h = picture.height
    box = (x+round(.026*h), y-round(.034*h), x+round(.094*h), y+round(.018*h))
    r, g, b = np.asarray(picture.crop(box), dtype=np.int16).transpose(2, 0, 1)
    glow = (g > 112) & (b > 100) & (g-r > 55) & (b-r > 45)
    return glow.any(0).mean() > .8 and glow.mean() > .03


def _scale(picture, reading):
    size = (reading.get("image") or {}).get("submitted_size")
    if not size or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("缺少识图尺寸，无法核对画面坐标。")
    sx, sy = picture.width / size[0], picture.height / size[1]
    if abs(sx / sy - 1) > .01:
        raise ValueError("识图与窗口比例不符。")
    return sx, sy


class HandMotion(ValueError):
    """May be transient. Only a fresh match to the original frame can clear it."""


def check_before(reference, current, *, recognition=None):
    """Recheck the live HUD against the actual source frame, not a disk preview."""
    if not normal_layout(current) or reference.size != current.size:
        raise ValueError("窗口尺寸不支持或已变化，请重新采集。")
    if choosing_card(reference, current):
        raise ValueError("正在选牌，请先处理游戏画面。")
    if not _same_turn(reference, current):
        raise ValueError("回合按钮或回合数已变化，请核对当前回合。")
    if raised_card(current) or hand_changed(reference, current):
        raise HandMotion("手牌或能量已变化，原建议已失效。")
    if covered_by_tooltip(reference, current):
        raise UnreadFrame("提示挡住了局面，请移开鼠标。")
    if recognition is None:
        return
    obs = recognition.get("observation") or {}
    gallery = recognition.get("icon_gallery") or {}
    rows = gallery.get("rows") or []
    if obs.get("tooltips"):
        raise UnreadFrame("识图结果含悬浮提示或外部面板，请移开遮挡后重试。")
    if (obs.get("scene") != "combat" or gallery.get("enemy_alignment") == "ambiguous"
            or not obs.get("enemies") or len(rows) != 1 + len(obs["enemies"])
            or sum(row.get("owner") == "player" for row in rows) != 1
            or sum(row.get("owner") == "enemy" for row in rows) != len(obs["enemies"])):
        raise UnreadFrame("无法核对战斗双方的血条，请重新识图。")
    sx, sy = _scale(current, recognition)
    pad = round(.012 * current.height)
    for row in rows:
        if len(row.get("anchor") or []) != 2 or len(row.get("span") or []) != 2:
            raise UnreadFrame("缺少血条定位信息。")
        y = round(row["anchor"][1] * sy)
        left, right = (round(x * sx) for x in row["span"])
        if not (0 < left < right < current.width and pad < y < current.height - 4*pad):
            raise ValueError("血条位置超出画面。")
        box = (left-2*pad, y-pad, right, y+4*pad)
        a, b = (np.asarray(im.crop(box)) for im in (reference, current))
        if cv2.blur(cv2.absdiff(a, b).max(2), (5, 5)).max() >= 65:
            raise ValueError("血量、格挡或状态已变化，请重新识图。")


def _separate_rows(previous, current, reading):
    """Require two matching, vertically distinct HUD anchors for touching bar ends."""
    a, b = previous["span"], current["span"]
    width = min(a[1]-a[0], b[1]-b[0])
    if not 0 <= a[1]-b[0] <= .02*width or not a[0] < b[0] <= a[1] < b[1]:
        return False
    anchors = [row.get("anchor") for row in (previous, current)]
    if not all(isinstance(x, (list, tuple)) and len(x) == 2 and
               all(type(v) is int and v > 0 for v in x) for x in anchors):
        return False
    if abs(anchors[0][1] - anchors[1][1]) < .12 * width:
        return False
    bars = [r for r in (reading.get("icon_gallery") or {}).get("rows", []) if r.get("owner") == "enemy"]
    return all(row.get("applied") and (row.get("candidate") or {}).get("name")
               and any(bar.get("anchor") == row["anchor"] and bar.get("span") == row["span"]
                                         for bar in bars) for row in (previous, current))


def _target(enemies, target, reading):
    gallery = reading.get("monster_gallery") or {}
    rows = gallery.get("rows") or []
    if type(target) is not int or not 0 <= target < len(enemies) or (enemies[target].get("hp") or 0) <= 0:
        raise ValueError("目标与当前敌人不符。")
    if len(rows) != len(enemies) or gallery.get("alignment") == "ambiguous":
        raise UnreadFrame("敌人顺序或血条位置不明确。")
    previous = 0
    for i, row in enumerate(rows):
        span = row.get("span")
        if (row.get("index") != i or row.get("conflict") or not span or len(span) != 2
                or not 0 < span[0] < span[1]
                or (previous >= span[0] and not _separate_rows(rows[i-1], row, reading))):
            raise UnreadFrame("敌人顺序或血条位置不明确。")
        previous = span[1]
    row = rows[target]
    hit = row.get("candidate") or {}
    if not hit and len(enemies) == 1 and gallery.get("aligned_rows"):
        # A same-frame identity applied after recognition can name the only
        # enemy. Never use it to assign an order or resolve conflicting rows.
        late = row.get("post_candidate") or {}
        icons = reading.get("icon_gallery") or {}
        bars = [bar for bar in icons.get("rows", []) if bar.get("owner") == "enemy"]
        if (late.get("identity_only") and late.get("id") and icons.get("enemy_alignment") != "ambiguous"
                and len(bars) == 1 and row.get("anchor") and bars[0].get("anchor") == row["anchor"]
                and bars[0].get("span") == row["span"]):
            hit = late
    if not row.get("applied") or not hit.get("name") or hit["name"] != enemies[target].get("name"):
        raise UnreadFrame(f"未能核对敌人 {target+1} 的名称和血条。")


def locate(picture, payload, action, *, recognition=None, after_play=False):
    """Check a step against its original hand, even later in a fixed plan."""
    hand = payload.get("hand")
    index, target = action.get("card_index"), action.get("target_index")
    if (hand is None or payload.get("scene") != "combat" or payload.get("tooltips")
            or not normal_layout(picture) or raised_card(picture)):
        raise ValueError("没有清晰可操作的战斗手牌。")
    _button(picture)
    if action.get("action") == "end_turn" and index is None and target is None:
        return
    if (action.get("action") != "play_card" or "target_index" not in action
            or type(index) is not int or not 0 <= index < len(hand)):
        raise ValueError("动作或手牌下标不明确。")
    card = hand[index]
    xy = _slots(picture, hand).get(index)
    # A later card funded by a checked preceding play cannot have a
    # playable outline in the original frame. Still require its slot,
    # target, replayed cost and the Mod's live eligibility check.
    energy = (payload.get("player") or {}).get("energy")
    funded_later = (after_play and type(energy) is int and type(card.get("cost")) is int
                    and card["cost"] > energy >= 0 and type(action.get("cost")) is int
                    and 0 <= action["cost"] <= card["cost"])
    if not xy or card.get("playable") is False or not (funded_later or _visible_edge(picture, xy)):
        raise UnreadFrame("未看清这张牌的可用亮边，请手动检查。")
    if target is not None:
        _target(payload.get("enemies") or [], target, recognition or {})


def wait_ready(capture, before, cancel, *, next_turn=False):
    """Wait for two quiet intervals after the Mod confirms a play or a new player turn.

    Only an explicit 'ended' signal can identify combat exit. Missing controls,
    blank frames and modal choices must never be interpreted as a win.
    """
    deadline = time.monotonic() + (8 if next_turn else 5)
    previous = bars = None
    quiet = 0
    while time.monotonic() < deadline:
        if cancel.wait(.12):
            return "cancelled"
        current = capture()
        if cancel.is_set():
            return "cancelled"
        if current == "ended":
            return "ended"
        if current is None or current.size != before.size or not normal_layout(current):
            raise ValueError("无法确认游戏窗口或画面尺寸。")
        try:
            _button(current)
        except ValueError:
            previous = None
            quiet = 0
            continue
        if raised_card(current) or choosing_card(before, current):
            previous = None
            quiet = 0
            continue
        # A Mod-confirmed extra turn may display the same number. Compare only
        # adjacent new frames and never require observing the enemy phase.
        layout = _bar_layout(current)
        size = (round(current.width * HEIGHT / current.height), HEIGHT)
        if (previous is not None and bars == layout and _same_turn(previous, current)
                and not hand_changed(previous, current)
                and not _moving_bar(previous, current, layout, size)):
            quiet += 1
            if quiet >= 2 and not covered_by_tooltip(previous, current):
                return "cancelled" if cancel.is_set() else "ready"
        else:
            quiet = 0
        previous, bars = current, layout
    raise ValueError("等待手牌或战斗画面稳定超时，请检查是否需要手动选择。")
