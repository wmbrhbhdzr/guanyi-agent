"""Read only matched status counters, using native pixels from the same capture."""

import base64
import io
import json
import time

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


def _panel(source, frame_size, targets):
    sx = source.width / frame_size[0]
    sy = source.height / frame_size[1]
    unit = frame_size[1] / HEIGHT

    def native_box(x, y, bounds):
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
        right = max(128, (x-anchor_x)/unit + 20)
        bar = native_box(anchor_x, anchor_y, (-5, -12, right, 32))
        icon = native_box(x, y, (-12, -11, SLOT_PITCH-2, 15))
        digit = native_box(x, y, (2, 0, SLOT_PITCH-4, 15))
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
                        "first_pass_amount":status["amount"]}
    def png(image):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()
    return png(panel), png(digits), regions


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


def read_status_counters(frame, observation, gallery, client, deadline, cancel, folder=None):
    targets = list(_targets(observation, gallery))
    report = {"source_sha256":frame.source_sha256, "batches":[], "read":0, "total":len(targets)}
    if not targets:
        return report
    background = frame.native_image()
    report["oriented_source_size"] = list(background.size)
    for start in range(0, len(targets), 8):
        batch = targets[start:start+8]
        if (cancel is not None and cancel.is_set()) or deadline <= time.monotonic():
            report["batches"].append({"error":"cancelled" if cancel is not None and cancel.is_set() else "timeout",
                                      "remaining":len(targets)-start})
            for _, _, status in targets[start:]:
                status["amount"] = None
            break
        context, pixels, regions = _panel(background, frame.size, batch)
        record = {"regions":regions}
        report["batches"].append(record)
        if folder is not None:
            path = folder/f"status-counters-{start//8+1}.png"
            try:
                path.write_bytes(context)
                record["image_path"] = str(path)
                digit_path = path.with_name(f"counter-digits-{start//8+1}.png")
                digit_path.write_bytes(pixels)
                record["ocr_image_path"] = str(digit_path)
            except OSError:
                record["storage_warning"] = "局部图保存失败"
        for _, _, status in batch:
            status["amount"] = None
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
            status["amount"] = result[key]
            regions[key]["amount"] = result[key]
            report["read"] += int(result[key] is not None)
    return report
