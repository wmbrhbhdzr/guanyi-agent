"""Recheck a missing or extra duplicate in a regular STS2 hand, using only this frame."""

import base64
import time

from ..agent.runtime import wait_call
from .card_upgrades import PLUS_SUFFIXES
from .hand_geometry import red_badge_centers, title_panel
from .schema import load_unique_json


def _badge_slots(frame, hand):
    """Locate red cost badges. A gap is not a badge and can never supply a new card."""
    if not hand or not 2 <= len(hand) <= 7:
        return {}
    if any(c["cost"] == "X" or (c["cost"] is None and c.get("playable") is not False) for c in hand):
        return {}
    width, height = frame.size
    with frame.submitted_image() as image:
        centers = red_badge_centers(image)
    if len(centers) < 3:
        return {}
    start, end = centers[0][0], centers[-1][0]
    paid = sum(c["cost"] is not None for c in hand)
    if len(centers) == paid + 1:
        # A non-priced card can leave an internal gap.
        pitch = (end - start) / len(hand)
    elif len(centers) == len(hand) - 1 and paid == len(hand):
        # A colourless / obscured card can also leave a gap. Require a full,
        # centred fan with no gaps and an exact adjacent repeat in the reading.
        pitch = (end - start) / (len(centers) - 1)
        # Badges sit about half a card width left of the centred hand.
        if (abs((start + end) / 2 + .095 * height - width / 2) > .15 * pitch
                or not any(a == b and a.get("name") for a, b in zip(hand, hand[1:]))):
            return {}
    else:
        return {}
    if not .14 * height <= pitch <= .19 * height:
        return {}
    slots = {}
    for x, y in centers:
        index = round((x - start) / pitch)
        if index in slots or abs(x - start - index * pitch) > .08 * pitch:
            return {}
        slots[index] = (x, y)
    return slots


def _duplicate(hand, slots, result):
    """Removing one adjacent exact duplicate must reconstruct the shorter reading."""
    if not isinstance(result, dict) or set(result) != {f"C{i+1}" for i in slots}:
        return None
    cards = [None] * (max(slots) + 1)
    for index in slots:
        card = result[f"C{index+1}"]
        if (not isinstance(card, dict) or set(card) != {"name", "cost", "upgraded"}
                or not isinstance(card["name"], str) or not card["name"].strip()
                or type(card["cost"]) is not int or not 0 <= card["cost"] <= 1_000_000
                or card["upgraded"] is not card["name"].endswith(PLUS_SUFFIXES)):
            return None
        cards[index] = card
    original = [c if c["cost"] is not None else None for c in hand]
    longer, shorter = (cards, original) if len(cards) > len(original) else (original, cards)
    for i in range(len(longer)-1, 0, -1):
        if longer[i] and longer[i] == longer[i-1] and longer[:i] + longer[i+1:] == shorter:
            return i, longer[i], len(original) > len(cards)
    return None


def verify_hand_slots(frame, hand, client, deadline, cancel, folder=None):
    """Return a trace only for a count conflict. Never edit on an incomplete check."""
    slots = _badge_slots(frame, hand)
    if not slots:
        return None
    with frame.native_image() as image:
        pixels, boxes = title_panel(image, frame.size, slots)
    report = {"source_sha256": frame.source_sha256, "first_count": len(hand), "boxes": boxes}
    if folder is not None:
        path = folder / "hand-slots.png"
        try:
            path.write_bytes(pixels)
            report["image_path"] = str(path)
        except OSError:
            report["storage_warning"] = "手牌槽位复核图保存失败"
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(pixels).decode("ascii")}},
        {"type": "text", "text": "每行独立读图，允许多行相同。cost 是红色圆球里的白字数字，name 是右侧牌名原文。"
         "仅当名称末尾明确有加号，才保留加号并标为升级；普通白色牌名未升级。模糊填 null。"},
    ]
    fields = {"cost": {"type": ["integer", "null"], "minimum": 0, "maximum": 1_000_000},
              "name": {"type": ["string", "null"], "maxLength": 120},
              "upgraded": {"type": ["boolean", "null"]}}
    card = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    schema = {"type": "object", "properties": dict.fromkeys(boxes, card),
              "required": list(boxes), "additionalProperties": False}
    if cancel is not None and cancel.is_set():
        return dict(report, error="cancelled")
    timeout = deadline - time.monotonic()
    try:
        response = wait_call(lambda: client.chat(
            [{"role": "user", "content": content}], temperature=0, max_tokens=384,
            response_format={"type": "json_schema", "json_schema": {
                "name": "hand_slot_check", "schema": schema, "strict": True}},
            timeout=timeout, deadline=deadline, cancel=cancel), timeout)
        report.update(usage=response.usage, latency_ms=response.latency_ms, model=response.model)
        if cancel is not None and cancel.is_set():
            return dict(report, error="cancelled")
        if not response.ok or response.finish_reason == "length":
            return dict(report, error=(response.error or {}).get("code", "incomplete"))
        report["verdict"] = load_unique_json(response.text)
    except TimeoutError:
        return dict(report, error="timeout")
    except (TypeError, ValueError, RecursionError):
        return dict(report, error="invalid_hand_check")
    change = _duplicate(hand, slots, report["verdict"])
    if change is None:
        return dict(report, error="unconfirmed_duplicate")
    index, card, remove = change
    if remove:
        report["removed_index"] = index
        report["removed_card"] = hand.pop(index)
    else:
        hand.insert(index, card)
        report["inserted_index"] = index
    return report
