"""Review STS2 upgrade marks using only same-frame hand pixels."""

import base64
import io
import re
import time

import cv2
import numpy as np

from ..agent.runtime import wait_call
from .hand_geometry import aligned_badges, red_badge_centers, title_panel
from .schema import load_unique_json

PLUS_SUFFIXES = ("+", "＋")


def _suffix(ink, red, height):
    """Return a separate cross or its two visible arms against an occluding badge."""
    boxes = cv2.connectedComponentsWithStats(ink.astype(np.uint8))[2]
    marks = sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, area in boxes[1:] if area >= 4)
    if len(marks) < 3:
        return None
    x, y, w, h = marks[-1]
    if .005 * height <= w <= .012 * height and .7 * w <= h <= 1.4 * w:
        glyph = ink[y:y+h, x:x+w]
        cols, rows = glyph.sum(0), glyph.sum(1)
        if (max(i + width for i, _, width, _ in marks[:-1]) < x
                and .2*w <= cols.argmax() <= .75*w and .2*h <= rows.argmax() <= .75*h
                and cols.max() >= .7*h and rows.max() >= .7*w and glyph.mean() < .55):
            return "cross", x, y + h/2, x + w
        return None
    # A short horizontal to the left and a stem below are insufficient on
    # their own. The red badge must actually cover their intersection.
    left, top, width, thick = marks[-2]
    if (max(i + size for i, _, size, _ in marks[:-2]) <= left
            and 2 <= thick < width <= .005 * height and 2 <= w <= h <= .005 * height
            and 0 <= x - left - width <= .002 * height and 0 <= y - top - thick <= .002 * height
            and top >= thick and red[top-thick:top+thick, x:].mean() >= .7
            and red[top:top+thick, x:x+w].any()):
        return "occluded", left, top + thick/2, x + w
    return None


def _overlap_mark(image, current, neighbour, length):
    """Check a Chinese title and its trailing mark between adjacent cost badges."""
    x, y = current
    nx, ny = neighbour
    height = image.height
    if not .10 * height <= nx - x <= .19 * height or abs(ny - y) > .05 * height:
        return None
    mid = round((y + ny) / 2 + .012 * height)
    left, right = x + round(.04 * height), nx - round(.008 * height)
    top, bottom = mid - round(.02 * height), mid + round(.02 * height)
    box = [left, top, right, bottom]
    rgb = np.asarray(image.crop(box), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    # Allow cyan glow to wash over part of the suffix, not the title itself.
    ink = (g > 190) & (g - r > 45) & (g - b > 45) & (r > 55)
    red = (r > 160) & (r - g > 65) & (r - b > 70)
    mark = _suffix(ink, red, height)
    if not mark:
        return None
    shape, start, cy, end = mark
    if not .014 * height <= np.hypot(nx - (left + end), ny - (top + cy)) <= .024 * height:
        return None
    # The preceding text must be a continuous band of character-sized green
    # strokes, not a glowing frame, digit, or the tail of the last character.
    ys, xs = np.where((ink & (g - b > 105))[:, :start])
    if not len(xs):
        return None
    step = (start - xs.min()) / length
    centre = left + (start + xs.min()) / 2
    if (not .07 * height <= centre - x <= .105 * height
            or not .014 * height <= step <= .020 * height or start - xs.max() > .3 * step):
        return None
    groups = (start - 1 - xs) * length // (start - xs.min())
    for index in range(length):
        strokes = ys[groups == index]
        if (not .1 * step**2 <= len(strokes) <= .7 * step**2
                or not .55 * step <= np.ptp(strokes) <= 1.4 * step):
            return None
        if index == 0 and abs(strokes.mean() - cy) > .22 * step:
            return None
    return {"box": box, "shape": shape}


def check_overlapping_upgrades(frame, observation):
    """Check missing suffixes against the same frame, without another model request."""
    hand = observation.get("hand") or []
    if observation.get("scene") != "combat" or observation.get("tooltips") or len(hand) < 3:
        return []
    candidates = {}
    for index, card in enumerate(hand[:-1]):
        name = (card.get("name") or "").strip()
        if (card.get("upgraded") is not True and re.fullmatch(r"[\u4e00-\u9fff]{2,}", name)
                and type(card.get("cost")) is int and type(hand[index+1].get("cost")) is int):
            candidates[index] = name
    if not candidates:
        return []
    changes = []
    with frame.native_image() as image:
        slots = aligned_badges(image, len(hand))
        if any(hand[i].get("cost") is None for i in slots):
            return []
        for index, name in candidates.items():
            if index not in slots or index+1 not in slots:
                continue
            evidence = _overlap_mark(image, slots[index], slots[index+1], len(name))
            if not evidence:
                continue
            card = hand[index]
            changes.append({"field": f"hand[{index}]", "hand_index": index, "previous": dict(card), **evidence,
                            "reason": "同帧原图核对相邻费用标与绿色牌名，末字外可辨升级加号"})
            card.update(name=name + "+", upgraded=True)
    return changes


def _contradictory_cards(observation):
    hand = observation.get("hand") or []
    targets = []
    for index, card in enumerate(hand):
        name = (card.get("name") or "").rstrip()
        if card.get("upgraded") is True and not name.endswith(PLUS_SUFFIXES):
            targets.append((index, card))
    return targets


def _upgrade_centers(source, hand):
    """Require a complete, centred row before extracting individual card titles."""
    if not 3 <= len(hand) <= 7 or any(type(card.get("cost")) is not int for card in hand):
        return None
    w, h = source.size
    centers = red_badge_centers(source, allow_orange=True)
    if len(centers) != len(hand):
        return None
    xs, ys = zip(*centers)
    pitch = (xs[-1] - xs[0]) / (len(xs) - 1)
    # A lifted card, missing badge or off-centre fan can shift the slot numbers.
    if (not .14 * h <= pitch <= .19 * h or max(ys) - min(ys) > .11 * h
            or abs((xs[0] + xs[-1]) / 2 + .095 * h - w / 2) > .15 * pitch
            or any(abs(x - xs[0] - i * pitch) > .08 * pitch for i, x in enumerate(xs))):
        return None
    return centers


def _crop_hand(source):
    w, h = source.size
    box = (0, int(h * 0.72), w, h)
    crop = source.crop(box)
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    return buf.getvalue(), list(box)


def _read_upgrades(client, pixels, items, deadline, cancel, *, panel=False):
    if panel:
        intro = "同帧手牌标题裁图，逐行独立读图。左侧 C 编号对应原手牌位置，不是牌费。只核对各行的牌名文字和末尾加号。"
    else:
        desc = "；".join(
            f"{key}=从左到右第{entry['hand_index'] + 1}张手牌（初读名：{entry['first_pass_name'] or '未知'}）"
            for key, entry in items.items()
        )
        intro = "这是同一帧原分辨率底部手牌截图，仅核对以下手牌的牌名栏文字与升级加号：" + desc + "。"
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(pixels).decode("ascii")}},
        {
            "type": "text",
            "text": (
                intro +
                "只看牌名文字本身和名称末尾：忽略金色稀有标题底、青色或绿色可打出外框、发光或选中高亮。"
                "对每个编号返回 visible_name（按画面原文抄写牌名，有+或＋必须保留，看不清填null）和 has_plus："
                "末尾清晰可见+或＋填yes；名称及末尾完整清晰且没有+或＋填no；末尾被遮挡、裁断或模糊无法核实填unclear。"
            ),
        },
    ]
    entry_schema = {
        "type": "object",
        "properties": {
            "visible_name": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "has_plus": {"type": "string", "enum": ["yes", "no", "unclear"]},
        },
        "required": ["visible_name", "has_plus"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {key: entry_schema for key in items},
        "required": list(items),
        "additionalProperties": False,
    }
    timeout = deadline - time.monotonic()
    return wait_call(
        lambda: client.chat(
            [{"role": "user", "content": content}],
            temperature=0,
            max_tokens=256,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "card_upgrade_check", "schema": schema, "strict": True},
            },
            timeout=timeout,
            deadline=deadline,
            cancel=cancel,
        ),
        timeout,
    )


def verify_card_upgrades(frame, observation, client, deadline, cancel, folder=None):
    """Recheck native hand pixels only when upgraded=True contradicts a name lacking '+'."""
    targets = _contradictory_cards(observation)
    report = {
        "source_sha256": frame.source_sha256,
        "checked": len(targets),
        "resolved": 0,
        "items": {},
    }
    changes = []
    if not targets:
        return report, changes

    with frame.native_image() as background:
        report["oriented_source_size"] = list(background.size)
        centers = _upgrade_centers(background, observation["hand"])
        boxes = {}
        if centers and all(card.get("name") for _, card in targets):
            slots = {index: centers[index] for index, _ in targets}
            pixels, boxes = title_panel(background, background.size, slots, include_suffix=True)
        if boxes:
            report.update(crop_layout="title_panel", boxes=boxes)
        else:
            pixels, crop_box = _crop_hand(background)
            report.update(crop_layout="full_hand", crop_box=crop_box)
    if folder is not None:
        path = folder / "card-upgrades.png"
        try:
            path.write_bytes(pixels)
            report["image_path"] = str(path)
        except OSError:
            report["storage_warning"] = "手牌复核图保存失败"

    items = {}
    for index, card in targets:
        key = f"C{index + 1}"
        items[key] = {
            "hand_index": index,
            "first_pass_name": card.get("name"),
            "first_pass_upgraded": card.get("upgraded"),
        }
    report["items"] = items

    def mark_unclear(reason):
        for index, card in targets:
            prev = card["upgraded"]
            card["upgraded"] = None
            items[f"C{index + 1}"]["resolved_upgraded"] = None
            changes.append({"field": f"hand[{index}].upgraded", "previous": prev, "reason": reason})

    if cancel is not None and cancel.is_set():
        report["error"] = "cancelled"
        return report, changes
    if deadline <= time.monotonic():
        report["error"] = "timeout"
        mark_unclear("升级字段与无加号牌名矛盾且复核超时，升级状态保留未知")
        return report, changes

    try:
        response = _read_upgrades(client, pixels, items, deadline, cancel, panel=bool(boxes))
        report.update(usage=response.usage, latency_ms=response.latency_ms, model=response.model)
        if not response.ok or response.finish_reason == "length":
            report["error"] = (response.error or {}).get("code", "incomplete")
            mark_unclear("升级字段与无加号牌名矛盾且复核未完成，升级状态保留未知")
            return report, changes
        result = load_unique_json(response.text)
        if (not isinstance(result, dict) or result.keys() != items.keys()
                or not all(isinstance(row, dict) for row in result.values())):
            raise ValueError("无效的手牌复核结果")
    except TimeoutError:
        report["error"] = "timeout"
        mark_unclear("升级字段与无加号牌名矛盾且复核超时，升级状态保留未知")
        return report, changes
    except (TypeError, ValueError, RecursionError):
        report["error"] = "invalid_upgrade_check"
        mark_unclear("升级字段与无加号牌名矛盾且复核返回无效，升级状态保留未知")
        return report, changes

    if cancel is not None and cancel.is_set():
        report["error"] = "cancelled"
        return report, changes

    for index, card in targets:
        key = f"C{index + 1}"
        verdict = result.get(key) or {}
        has_plus = verdict.get("has_plus")
        visible_name = verdict.get("visible_name")
        if isinstance(visible_name, str):
            visible_name = visible_name.strip() or None
        else:
            visible_name = None
        items[key]["visible_name"] = visible_name
        items[key]["has_plus"] = has_plus

        if boxes:
            # A nearby badge or a clipped suffix must not silently change a
            # different card. The independent crop must confirm both readings.
            suffix = bool(visible_name and visible_name.endswith(PLUS_SUFFIXES))
            base = visible_name[:-1].rstrip() if suffix else visible_name
            if base != card["name"].strip() or has_plus != ("yes" if suffix else "no"):
                items[key]["conflict"] = "name_or_suffix_unconfirmed"
                visible_name, has_plus = None, "unclear"

        if has_plus == "yes" or (visible_name and visible_name.endswith(PLUS_SUFFIXES)):
            card["upgraded"] = True
            items[key]["resolved_upgraded"] = True
            report["resolved"] += 1
            if visible_name and visible_name.endswith(PLUS_SUFFIXES):
                prev_name = card.get("name")
                if prev_name != visible_name:
                    card["name"] = visible_name
                    changes.append({
                        "field": f"hand[{index}].name",
                        "previous": prev_name,
                        "reason": "原图复核确认牌名末尾存在升级加号",
                    })
            elif card.get("name") and not card["name"].rstrip().endswith(PLUS_SUFFIXES):
                prev_name = card["name"]
                card["name"] = prev_name.rstrip() + "+"
                changes.append({
                    "field": f"hand[{index}].name",
                    "previous": prev_name,
                    "reason": "原图复核确认牌名末尾存在升级加号",
                })
        elif has_plus == "no":
            prev = card["upgraded"]
            card["upgraded"] = False
            items[key]["resolved_upgraded"] = False
            report["resolved"] += 1
            changes.append({
                "field": f"hand[{index}].upgraded",
                "previous": prev,
                "reason": "原图复核确认牌名完整且末尾无升级加号",
            })
        else:
            prev = card["upgraded"]
            card["upgraded"] = None
            items[key]["resolved_upgraded"] = None
            changes.append({
                "field": f"hand[{index}].upgraded",
                "previous": prev,
                "reason": "原图复核无法确认牌名或末尾加号，升级状态保留未知",
            })
    return report, changes
