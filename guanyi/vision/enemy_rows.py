"""Verify a possible omission among visually identical STS2 enemies."""

import base64
import io
import time

from ..agent.runtime import wait_call
from .schema import load_unique_json


def _eligible(observation, rows):
    first = observation.get("enemies") or []
    if (observation.get("scene") != "combat" or observation.get("tooltips")
            or not 0 < len(first) < len(rows) <= 5):
        return False
    names = {(r.get("candidate") or {}).get("name") for r in rows}
    if None in names or len(names) != 1:
        return False
    if any(not e.get("hp") or not e.get("max_hp") or e.get("block") not in (0, None)
           or (e.get("name") and e["name"] not in names)
           or any(s.get("source") in ("tooltip", "both") for s in e.get("statuses") or []) for e in first):
        return False
    # Require separate bars, bodies and intent crops before we can re-bind rows.
    end = 0
    for row in rows:
        span = row.get("span")
        center = row["candidate"].get("center")
        if (row.get("blue_rim") is not False or not span or not center or not row.get("intent_source_box")
                or not end < span[0] < center[0] < span[1]):
            return False
        end = span[1]
    return True


def _merge(first, bars, count):
    """Only add independently read rows. Preserve every original row and its order."""
    if not isinstance(bars, list) or len(bars) != count:
        return None
    keys = []
    for bar in bars:
        if (not isinstance(bar, dict) or set(bar) != {"hp", "max_hp", "block"}
                or any(type(n) is not int or not 0 <= n <= 1_000_000 for n in bar.values())
                or bar["block"] != 0 or not 0 < bar["hp"] <= bar["max_hp"]):
            return None
        keys.append((bar["hp"], bar["max_hp"]))
    # Identical fractions cannot prove which enemy was missed.
    if len(set(keys)) != count:
        return None
    merged = [dict(bar, name=None, intent=None, intent_damage=None, intent_hits=None, statuses=None)
              for bar in bars]
    last = -1
    for enemy in first:
        key = (enemy["hp"], enemy["max_hp"])
        if key not in keys:
            return None
        index = keys.index(key)
        if index <= last:
            return None
        merged[index] = enemy
        last = index
    return merged


def verify_enemy_rows(frame, observation, matches, client, deadline, cancel, folder=None):
    rows = matches["rows"]
    if not _eligible(observation, rows):
        return None
    first = observation["enemies"]
    report = {"source_sha256": frame.source_sha256, "first_count": len(first), "located": len(rows)}
    if cancel is not None and cancel.is_set():
        return dict(report, error="cancelled")
    if deadline <= time.monotonic():
        return dict(report, error="timeout")
    # One continuous strip, not a labelled grid. No previous answer, candidate
    # identities, suggested count or fixed-length schema goes to the model.
    with frame.native_image() as image:
        sx, sy = image.width / frame.size[0], image.height / frame.size[1]
        ys = [row["anchor"][1] * sy for row in rows]
        pad = image.height * .04
        box = [max(0, round(rows[0]["span"][0]*sx - pad)), max(0, round(min(ys) - pad)),
               min(image.width, round(rows[-1]["span"][1]*sx + pad)), min(image.height, round(max(ys) + pad))]
        data = io.BytesIO()
        image.crop(box).save(data, format="PNG")
    report["source_box"] = box
    if folder is not None:
        try:
            path = folder / "enemy-bars.png"
            path.write_bytes(data.getvalue())
            report["image_path"] = str(path)
        except OSError:
            report["storage_warning"] = "敌人血条复核图保存失败"
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()}},
        {"type": "text", "text": "从画面最左边开始，严格按血条的水平位置往右依次读，不按上下或数值大小排序。"
         "血条上的分数原样抄成hp和max_hp。block是另外的蓝盾数字，没有蓝盾填0，绝不能抄生命或下方图标数字。模糊填null。"},
    ]
    number = {"type": ["integer", "null"], "minimum": 0, "maximum": 1_000_000}
    fields = dict.fromkeys(("hp", "max_hp", "block"), number)
    bar = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    schema = {"type": "object", "properties": {"bars": {"type": "array", "items": bar, "maxItems": 20}},
              "required": ["bars"], "additionalProperties": False}
    timeout = deadline - time.monotonic()
    if cancel is not None and cancel.is_set():
        return dict(report, error="cancelled")
    if timeout <= 0:
        return dict(report, error="timeout")
    try:
        response = wait_call(lambda: client.chat(
            [{"role": "user", "content": content}], temperature=0, max_tokens=256,
            response_format={"type": "json_schema", "json_schema": {
                "name": "enemy_bar_check", "schema": schema, "strict": True}},
            timeout=timeout, deadline=deadline, cancel=cancel), timeout)
        report.update(usage=response.usage, latency_ms=response.latency_ms, model=response.model)
        if cancel is not None and cancel.is_set():
            return dict(report, error="cancelled")
        if not response.ok or response.finish_reason != "stop":
            return dict(report, error=(response.error or {}).get("code", "incomplete"))
        result = load_unique_json(response.text)
        if not isinstance(result, dict) or set(result) != {"bars"}:
            return dict(report, error="invalid_bar_check")
    except TimeoutError:
        return dict(report, error="timeout")
    except (TypeError, ValueError, RecursionError):
        return dict(report, error="invalid_bar_check")
    report["verdict"] = result
    merged = _merge(first, result["bars"], len(rows))
    if cancel is not None and cancel.is_set():
        return dict(report, error="cancelled")
    if merged is not None:
        report["inserted_indices"] = [i for i, e in enumerate(merged) if e not in first]
        for i in report["inserted_indices"]:
            rows[i]["recovered"] = True
        observation["enemies"] = merged
    return report
