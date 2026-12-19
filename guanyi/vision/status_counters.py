"""Read matched status counters and shield numbers, using native pixels from the same capture."""

import base64
import io
import json
import time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ..agent.runtime import wait_call
from .sts2_icons import HEIGHT, SLOT_PITCH


def _targets(observation, gallery):
    for row in gallery["rows"]:
        owner = row["owner"]
        for hit in row["matches"]:
            # apply_icon_matches sets applied only after resolving owner and slot.
            if not hit.get("applied"):
                continue
            entity = observation["player"] if owner == "player" else observation["enemies"][row["index"]]
            status = entity["statuses"][hit["slot"]]
            yield row, hit, status
    for row, entity in _located_bars(observation, gallery):
        if row.get("blue_rim"):
            yield row, {"field": "block", "name": "格挡", "slot": None, "center": row["anchor"]}, entity


def _located_bars(observation, gallery):
    if observation.get("scene") != "combat":
        return
    enemies = observation.get("enemies") or []
    aligned = sum(r["owner"] == "enemy" for r in gallery["rows"]) == len(enemies)
    for row in gallery["rows"]:
        if "blue_rim" not in row:
            continue
        if row["owner"] == "player":
            yield row, observation["player"]
        elif aligned and gallery.get("enemy_alignment") != "ambiguous":
            yield row, enemies[row["index"]]


def block_warnings(observation, gallery, *, require_player_block=True):
    """A missing blue rim is not proof that an unobscured shield slot was empty."""
    for row, entity in _located_bars(observation, gallery):
        owner = "玩家" if row["owner"] == "player" else f"敌人{row['index'] + 1}"
        if entity.get("block") is None:
            if row["owner"] == "player" and not require_player_block:
                continue
            yield f"{owner}格挡未读清，请核对血条左端；遮挡时保留未知。"
        elif row["blue_rim"] and entity["block"] == 0:
            yield f"{owner}血条疑似有蓝框，但格挡读为 0，请核对盾牌内的数字。"


def _panel(source, frame_size, targets, icon_scale=1):
    sx = source.width / frame_size[0]
    sy = source.height / frame_size[1]
    bar_unit = frame_size[1] / HEIGHT / icon_scale

    def native_box(x, y, bounds, unit=bar_unit):
        left, top, right, bottom = bounds
        return (max(0, round((x + left*unit)*sx)), max(0, round((y + top*unit)*sy)),
                min(source.width, round((x + right*unit)*sx)), min(source.height, round((y + bottom*unit)*sy)))

    panel = Image.new("RGB", (680, 32 + 106*len(targets)), "white")
    draw = ImageDraw.Draw(panel)
    draw.text((36, 7), "OWNER / HP + STATUS BAR", fill="black")
    draw.text((365, 7), "ICON", fill="black")
    draw.text((530, 7), "READ THIS NUMBER", fill="black")
    digits = Image.new("RGB", (206, 100*len(targets)), "white")
    digit_draw = ImageDraw.Draw(digits)
    regions = {}
    for index, (row, hit, status) in enumerate(targets):
        key = chr(ord("A") + index)
        anchor_x, anchor_y = row["anchor"]
        x, y = hit["center"]
        # A dense row can have a different pitch from the bar and its shield.
        icon_unit = frame_size[1] / HEIGHT / row.get("icon_scale", icon_scale)
        right = max(128, (x-anchor_x + 20*icon_unit) / bar_unit)
        bar = native_box(anchor_x, anchor_y, (-5, -12, right, 32))
        icon = native_box(x, y, (-12, -11, SLOT_PITCH-2, 15), icon_unit)
        # A wide counter can extend left of the icon centre. Keep the
        # preceding slot out of the crop even when digits overlap the sprite.
        start = -7 if hit.get("counter_overlap") else 2
        digit = native_box(x, y, (start, 0, SLOT_PITCH-4, 15), icon_unit)
        field = hit.get("field", "amount")
        if field == "block":
            # Blue shield obscures the cap. Its number is centred slightly
            # outside the player's bar, slightly inside an enemy's bar.
            dx = -4 if row["owner"] == "player" else 3
            digit = icon = native_box(x, y, (dx-11, -10, dx+11, 10))
            bar = native_box(anchor_x, anchor_y, (-17, -12, right, 32))
        top = 32 + index*106
        draw.text((5, top+28), key, fill="black", font_size=24)
        for box, area in ((bar,(35,top,348,top+100)), (icon,(355,top,493,top+100))):
            crop = ImageOps.contain(source.crop(box), (area[2]-area[0], area[3]-area[1]), Image.Resampling.LANCZOS)
            panel.paste(crop, (area[0], area[1]+(area[3]-area[1]-crop.height)//2))
        number_crop = ImageOps.contain(source.crop(digit), (162, 100), Image.Resampling.LANCZOS)
        panel.paste(number_crop, (508, top + (100-number_crop.height)//2))
        digits.paste(number_crop, (42, index*100 + (100-number_crop.height)//2))
        digit_draw.text((5,index*100+30), key, fill="black", font_size=24)
        regions[key] = {"owner":row["owner"], "owner_index":row["index"], "slot":hit["slot"],
                        "name":hit["name"], "bar_box":bar, "icon_box":icon, "counter_box":digit,
                        "field":field, "first_pass_amount":status.get(field)}
    def png(image):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()
    return png(panel), png(digits), regions


def _glyph(mask):
    x, y, w, h = cv2.boundingRect(mask)
    return cv2.resize(mask[y:y+h, x:x+w].astype(np.float32), (8, 12), interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=1)
def _digit_templates():
    # Generic printed digits, not game assets or a table of expected status values.
    templates = []
    for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_COMPLEX):
        for digit in range(10):
            mask = np.zeros((100, 100), dtype=np.uint8)
            cv2.putText(mask, str(digit), (6, 76), font, 3, 1, 6)
            templates.append(_glyph(mask))
    return np.stack(templates).reshape(2, 10, 12, 8)


def _confirms_digit(source, region):
    """Only corroborate an existing single white digit. Never supply a new value."""
    if region.get("field") == "block":
        return False
    amount = region["first_pass_amount"]
    if type(amount) is not int or not 1 <= amount <= 9:
        return False
    rgb = np.asarray(source.crop(region["counter_box"]).convert("RGB"))
    height, width = rgb.shape[:2]
    if height < 24 or not 1.1 * height <= width <= 1.3 * height:
        return False
    light = rgb.min(axis=2)
    if light.max() < 210:
        return False
    mask = (light >= 150).astype(np.uint8)
    # A second component could be another digit, a minus sign or the next icon.
    if cv2.connectedComponents(mask)[0] != 2:
        return False
    x, y, w, h = cv2.boundingRect(mask)
    if not (0.14 <= w/width <= 0.25 and 0.36 <= h/height <= 0.5
            and 0.33 <= (x+w/2)/width <= 0.49 and 0.39 <= (y+h/2)/height <= 0.58):
        return False
    errors = np.abs(_digit_templates() - _glyph(mask)).mean(axis=(2, 3)).min(axis=0)
    best, second = np.argsort(errors)[:2]
    return best == amount and errors[best] <= 0.25 and errors[second] - errors[best] >= 0.03


def _confirms_cropped_pair(source, region, value):
    """A right-aligned reread can clip the tens digit. Require both on the original."""
    amount = region["first_pass_amount"]
    if (region["field"] != "amount" or type(amount) is not int or not 10 <= amount <= 99
            or value != amount % 10):
        return False
    x, y, u, v = region["counter_box"]
    h = v-y
    if h < 24 or not 1.1*h <= u-x <= 1.3*h:
        return False
    box = (x-round(.36*h), y-round(.32*h), u-round(.18*h), v-round(.18*h))
    mask = (np.asarray(source.crop(box).convert("RGB")).min(2) > 145).astype(np.uint8)
    parts = sorted(c for c in cv2.connectedComponentsWithStats(mask)[2][1:].tolist() if c[4] > h*h*.003)
    if len(parts) != 2 or not .18*h <= parts[1][0]-parts[0][0] <= .32*h:
        return False
    for (left, top, width, height, _), digit in zip(parts, str(amount)):
        if (not .15*h <= left <= .61*h or not .22*h <= top <= .45*h
                or not .14*h <= width <= .25*h or not .32*h <= height <= .5*h
                or abs(top-parts[0][1]) > .06*h):
            return False
        glyph = _glyph(mask[top:top+height, left:left+width])
        errors = np.abs(_digit_templates() - glyph).mean(axis=(2, 3)).min(axis=0)
        best, second = np.argsort(errors)[:2]
        if best != int(digit) or errors[best] > .20 or errors[second] - errors[best] < .05:
            return False
    if parts[0][0] + box[0] >= x:
        return False
    region["verification_box"] = list(box)
    return True


def _read(client, pixels, regions, deadline, cancel):
    content = [
        {"type":"image_url", "image_url":{"url":"data:image/png;base64," + base64.b64encode(pixels).decode("ascii")}},
        {"type":"text", "text":"这是多个独立的数字小图。每行左侧是行字母，右侧是需要抄写的数字。"
         "返回每个行字母对应的有符号整数，看不清、被裁断、只有图标或完全没有数字时填null；不要猜。"},
    ]
    number = {"anyOf":[{"type":"integer", "minimum":-1000000, "maximum":1000000}, {"type":"null"}]}
    schema = {"type":"object", "properties":{k:number for k in regions}, "required":list(regions),
              "additionalProperties":False}
    timeout = deadline - time.monotonic()
    response = wait_call(lambda: client.chat([{"role":"user","content":content}], temperature=0,
                         max_tokens=128, response_format={"type":"json_schema", "json_schema":{
                             "name":"visible_counters","schema":schema,"strict":True}},
                         timeout=timeout, deadline=deadline, cancel=cancel), timeout)
    return response


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("重复行号")
        result[key] = value
    return result


def read_status_counters(frame, observation, gallery, client, deadline, cancel, folder=None, *, verify_digits=False):
    targets = list(_targets(observation, gallery))
    report = {"source_sha256":frame.source_sha256, "batches":[], "read":0, "total":len(targets),
              "pixel_checks":[], "pixel_verified":0}
    if not targets:
        return report
    background = frame.native_image()
    report["oriented_source_size"] = list(background.size)
    batch_size = 12 if gallery.get("method") == "sts2-power-template-v3" else 8
    for start in range(0, len(targets), batch_size):
        batch = targets[start:start+batch_size]
        if (cancel is not None and cancel.is_set()) or deadline <= time.monotonic():
            report["batches"].append({"error":"cancelled" if cancel is not None and cancel.is_set() else "timeout",
                                      "remaining":len(targets)-start})
            for _, hit, status in targets[start:]:
                status[hit.get("field", "amount")] = None
            break
        context, pixels, regions = _panel(background, frame.size, batch, gallery.get("icon_scale", 1))
        record = {"regions":regions}
        if folder is not None:
            path = folder/f"status-counters-{start//batch_size+1}.png"
            try:
                path.write_bytes(context)
                record["image_path"] = str(path)
                digit_path = path.with_name(f"counter-digits-{start//batch_size+1}.png")
                digit_path.write_bytes(pixels)
                record["ocr_image_path"] = str(digit_path)
            except OSError:
                record["storage_warning"] = "局部图保存失败"
        # Keep the original row labels and context intact if even one item needs the model.
        if (verify_digits and all(_confirms_digit(background, r) for r in regions.values())
                and (cancel is None or not cancel.is_set()) and time.monotonic() < deadline):
            for region in regions.values():
                region["amount"] = region["first_pass_amount"]
            report["pixel_checks"].append(record)
            report["pixel_verified"] += len(batch)
            report["read"] += len(batch)
            continue
        report["batches"].append(record)
        for _, hit, status in batch:
            status[hit.get("field", "amount")] = None
        if cancel is not None and cancel.is_set():
            record["error"] = "cancelled"
            continue
        if deadline <= time.monotonic():
            record["error"] = "timeout"
            continue
        try:
            response = _read(client, pixels, regions, deadline, cancel)
            record.update(usage=response.usage, latency_ms=response.latency_ms, model=response.model)
            if not response.ok or response.finish_reason == "length":
                record["error"] = (response.error or {}).get("code", "incomplete")
                continue
            result = json.loads(response.text, object_pairs_hook=_unique)
            if not isinstance(result, dict) or result.keys() != regions.keys() or any(
                    v is not None and (type(v) is not int or abs(v)>1000000) for v in result.values()):
                raise ValueError("无效的行号或读数")
        except TimeoutError:
            record["error"] = "timeout"
            continue
        except (TypeError, ValueError):
            record["error"] = "invalid_counters"
            continue
        if cancel is not None and cancel.is_set():
            record["error"] = "cancelled"
            continue
        for key, (_, _, status) in zip(regions, batch):
            field = regions[key]["field"]
            value = result[key]
            if verify_digits and _confirms_cropped_pair(background, regions[key], value):
                regions[key]["cropped_amount"] = value
                value = regions[key]["first_pass_amount"]
            if field == "block" and value is not None and value <= 0:
                value = None  # a detected shield contradicts a non-positive value
            status[field] = value
            regions[key]["amount"] = value
            report["read"] += int(value is not None)
    return report
