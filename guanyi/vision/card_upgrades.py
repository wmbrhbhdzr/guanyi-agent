"""Verify contradictory hand card upgrade flags against native hand pixels."""

import base64
import io
import json
import time

from ..agent.runtime import wait_call

PLUS_SUFFIXES = ("+", "＋")


def _contradictory_cards(observation):
    hand = observation.get("hand") or []
    targets = []
    for index, card in enumerate(hand):
        name = (card.get("name") or "").rstrip()
        if card.get("upgraded") is True and not name.endswith(PLUS_SUFFIXES):
            targets.append((index, card))
    return targets


def _crop_hand(source):
    w, h = source.size
    box = (0, int(h * 0.72), w, h)
    crop = source.crop(box)
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    return buf.getvalue(), list(box)


def _read_upgrades(client, pixels, items, deadline, cancel):
    desc = "；".join(
        f"{key}=从左到右第{entry['hand_index'] + 1}张手牌（初读名：{entry['first_pass_name'] or '未知'}）"
        for key, entry in items.items()
    )
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(pixels).decode("ascii")}},
        {
            "type": "text",
            "text": (
                "这是同一帧原分辨率底部手牌截图，仅核对以下手牌的牌名栏文字与升级加号：" + desc + "。"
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

    background = frame.native_image()
    report["oriented_source_size"] = list(background.size)
    pixels, crop_box = _crop_hand(background)
    report["crop_box"] = crop_box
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
        response = _read_upgrades(client, pixels, items, deadline, cancel)
        report.update(usage=response.usage, latency_ms=response.latency_ms, model=response.model)
        if not response.ok or response.finish_reason == "length":
            report["error"] = (response.error or {}).get("code", "incomplete")
            mark_unclear("升级字段与无加号牌名矛盾且复核未完成，升级状态保留未知")
            return report, changes
        result = json.loads(response.text)
        if not isinstance(result, dict) or set(result.keys()) != set(items.keys()):
            raise ValueError("无效的手牌复核结果")
    except TimeoutError:
        report["error"] = "timeout"
        mark_unclear("升级字段与无加号牌名矛盾且复核超时，升级状态保留未知")
        return report, changes
    except (TypeError, ValueError):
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
                "reason": "原图复核无法核实牌名末尾，升级状态保留未知",
            })
    return report, changes
