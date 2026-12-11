"""Identify a creature by local sprite features and their geometry above its HP bar."""

import hashlib
import base64
import io
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .profiles import ROOT


CACHE = ROOT / "data/monster-gallery"
BUNDLED = ROOT / "knowledge/visual/sts2"


def _features(image, mask=None, limit=600):
    sift = cv2.SIFT_create(nfeatures=limit, contrastThreshold=.014)
    points, descriptors = sift.detectAndCompute(image, mask)
    xy = np.float32([p.pt for p in points]).reshape(-1, 2)
    return xy, descriptors


@lru_cache(maxsize=1)
def _load(index_file, stamp):
    if stamp:
        index = json.loads(index_file.read_text(encoding="utf-8"))
        entries = index["entries"]
        folder = index_file.parent / "assets"
        revision = index["revision"]
    else:
        entries = [r for r in json.loads((BUNDLED/"references.json").read_text(encoding="utf-8"))
                   if r.get("kind") != "power"]
        folder, revision = BUNDLED, "bundled"
    templates = []
    for entry in entries:
        if entry.get("status", "ready") != "ready":
            continue
        path = folder / Path(entry["file"]).name
        try:
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                continue
            with Image.open(io.BytesIO(data)) as image:
                rgba = image.convert("RGBA")
                rgba = rgba.crop(rgba.getbbox())
            variants = []
            for size in (160, 240):
                thumb = rgba.copy()
                thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
                alpha = np.asarray(thumb)[:, :, 3]
                mask = cv2.erode(np.uint8(alpha >= 220)*255, np.ones((5,5), np.uint8))
                points, desc = _features(np.asarray(thumb.convert("L")), mask, limit=220)
                if len(points) < 6:
                    # Some spirits and smoke effects are translucent throughout.
                    composite = Image.new("RGBA", thumb.size, (48,48,48,255))
                    composite.alpha_composite(thumb)
                    mask = np.uint8(alpha >= 64)*255
                    points, desc = _features(np.asarray(composite.convert("L")), mask, limit=220)
                if desc is not None and len(points) >= 6:
                    variants.append((entry["id"], entry["name"], thumb.size, points, desc))
        except (OSError, ValueError, cv2.error):
            continue
        if variants:
            templates.append(variants)
    return revision, templates


def _candidate(template, positions, descriptors, matcher, anchor, height, bar_right=None):
    mid, name, (w,h), points, desc = template
    pairs = matcher.knnMatch(desc, descriptors, k=2)
    good = sorted((a for a,b in pairs if a.distance < .76*b.distance), key=lambda m:m.distance)
    # Each screenshot feature casts at most one vote.
    distinct = {}
    for m in good:
        distinct.setdefault(m.trainIdx, m)
    if len(distinct) < 6:
        return None
    src = points[[m.queryIdx for m in distinct.values()]]
    dst = positions[list(distinct)]
    matrix, kept = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                ransacReprojThreshold=max(2.5, height*.004))
    if matrix is None:
        return None
    src = src[kept.ravel().astype(bool)]
    count = len(src)
    if count < 6 or count/len(distinct) < .45:
        return None
    scale = float(np.hypot(*matrix[:,0]))
    if scale <= 0 or matrix[0,0]/scale < .85 or not .035*height < h*scale < .7*height:
        return None
    coverage = cv2.contourArea(cv2.convexHull(src)) / (w*h)
    if coverage < .025 and not (count >= 12 and count / len(distinct) >= .6 and coverage >= .006):
        return None
    centre = matrix @ [w/2,h/2,1]
    bottom = matrix @ [w/2,h,1]
    ax, ay = anchor
    max_cx = max(ax + .18*height, (ax if bar_right is None else bar_right) + .02*height)
    if not (ax - .025*height < centre[0] < max_cx and
            -.17*height < bottom[1]-ay < .035*height and centre[1] < ay):
        return None
    head = matrix @ [w/2,0,1]
    return {"id":mid, "name":name, "inliers":count, "coverage":round(coverage,3),
            "top_center":[round(float(v)) for v in head],
            "center":[round(float(v)) for v in centre]}


def match_monsters(frame, gallery, index_file=None):
    rows = [r for r in gallery["rows"] if r["owner"] == "enemy"]
    result = {"method":"sift-affine-v1", "rows":[]}
    if not rows:
        return result
    index_file = index_file or CACHE/"manifest.json"
    revision, templates = _load(index_file, index_file.stat().st_mtime_ns if index_file.is_file() else 0)
    result.update(revision=revision, templates=len(templates))
    with Image.open(io.BytesIO(frame.png)) as image:
        gray = np.asarray(image.convert("L"))
    height,width = gray.shape
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for i,row in enumerate(rows):
        ax,ay = row["anchor"]
        span = row.get("span")
        bar_right = span[1] if isinstance(span, (list, tuple)) and len(span) >= 2 else ax
        # Enemy slots are ordered by the visible bars. Cover wide HP bars while excluding neighbours.
        left = max(0, int(ax-.09*height))
        right = min(width, int(max(ax+.25*height, bar_right+.09*height)))
        if i:
            prev_span = rows[i-1].get("span")
            prev_r = prev_span[1] if isinstance(prev_span, (list, tuple)) and len(prev_span) >= 2 else rows[i-1]["anchor"][0]
            left = max(left, int(max((rows[i-1]["anchor"][0]+ax)/2+.08*height, (prev_r+ax)/2)))
        if i+1 < len(rows):
            right = min(right, int((rows[i+1]["anchor"][0]+ax)/2+.08*height) if bar_right <= ax+.16*height
                        else int((bar_right+rows[i+1]["anchor"][0])/2+.02*height))
        top = max(0, int(ay-.55*height))
        entry = {"index":row["index"], "anchor":row["anchor"], "roi":[left,top,right,ay],
                 "candidate":None}
        if isinstance(span, (list, tuple)) and len(span) >= 2:
            entry["span"] = [int(span[0]), int(span[1])]
        result["rows"].append(entry)
        if right-left < 24 or ay-top < 24:
            continue
        points, desc = _features(gray[top:ay,left:right])
        if desc is None or len(points)<6:
            continue
        points += np.float32([left,top])
        hits = []
        for variants in templates:
            poses = [p for template in variants
                     if (p := _candidate(template, points, desc, matcher, (ax,ay), height, bar_right=bar_right)) is not None]
            if poses:
                hits.append(max(poses, key=lambda x:(x["inliers"], x["coverage"])))
        hits.sort(key=lambda x:(x["inliers"],x["coverage"]), reverse=True)
        if hits:
            runner = hits[1]["inliers"] if len(hits)>1 else 0
            entry["runner_up_inliers"] = runner
            if hits[0]["inliers"] >= max(6, runner+3, runner*1.4):
                entry["candidate"] = hits[0]
    return result


def apply_monster_names(obs, matches):
    if obs["scene"] != "combat":
        return
    enemies = obs["enemies"] or []
    if len(matches["rows"]) != len(enemies):
        matches["alignment"] = "ambiguous"
        return
    for enemy,row in zip(enemies, matches["rows"]):
        hit = row["candidate"]
        cur = enemy["name"]
        if isinstance(cur, str) and cur.strip().lower() in ("null", "none"):
            cur = None
            enemy["name"] = None
        if hit and (cur is None or cur == hit["name"]):
            enemy["name"] = hit["name"]
            row["applied"] = True
        elif hit:
            row["conflict"] = True


def monster_hint(matches):
    rows = [f"敌人{row['index']+1}：{row['candidate']['name']}"
            for row in matches["rows"] if row["candidate"]]
    if not rows:
        return ""
    return ("下列名称是本机用公开敌人外形图与当前截图比对的身份候选。"
            "按可见血条从左到右核对，仅用于敌人本名；不据此推断任何数值、意图或状态。"
            "与画面不符或归属不清时留空。\n" + "\n".join(rows))


def _fallback_intent_box(rgb_frame, row, sx, sy):
    """Locate overhead intent pixels above an unmatched enemy HP bar without matching blank backgrounds."""
    if "roi" not in row or "anchor" not in row:
        return None
    height, width = rgb_frame.shape[:2]
    left, top, right, bottom = row["roi"]
    ax, ay = row["anchor"]
    span = row.get("span")
    bar_right = span[1] if isinstance(span, (list, tuple)) and len(span) >= 2 else ax
    xl = max(left, int(ax - 0.03 * height))
    xr = min(right, int(max(ax + 0.23 * height, bar_right + 0.07 * height)))
    yt = max(top, int(0.10 * height), int(ay - 0.50 * height))
    yb = max(yt + 1, int(ay - 0.14 * height))
    if xr - xl < 16 or yb - yt < 16:
        return None
    sub_rgb = rgb_frame[yt:yb, xl:xr]
    if int(np.ptp(sub_rgb)) <= 40:
        return None
    hsv = cv2.cvtColor(sub_rgb, cv2.COLOR_RGB2HSV)
    vivid = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 140)) | ((hsv[:, :, 2] > 210) & (hsv[:, :, 1] < 60))
    num, _, stats, cents = cv2.connectedComponentsWithStats(vivid.astype(np.uint8))
    min_area = max(8, round(12 * (height / 1080.0) ** 2))
    max_span = max(16, round(0.075 * height))
    comps = []
    for ci in range(1, num):
        bx, by, bw, bh, area = (int(v) for v in stats[ci])
        if area >= min_area and bw <= max_span and bh <= max_span:
            cx_c, cy_c = float(cents[ci][0]) + xl, float(cents[ci][1]) + yt
            comps.append((by + yt, bx + xl, bx + bw + xl, by + bh + yt, cx_c, cy_c))
    if not comps:
        return None
    comps.sort(key=lambda item: item[0])
    _, x0, x1, y1, cx0, cy0 = comps[0]
    y0 = comps[0][0]
    for ty0, tx0, tx1, ty1, cxi, cyi in comps[1:]:
        if abs(cyi - cy0) <= 0.04 * height and abs(cxi - cx0) <= 0.11 * height:
            x0, y0, x1, y1 = min(x0, tx0), min(y0, ty0), max(x1, tx1), max(y1, ty1)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    box = (
        round(max(left, cx - 0.095 * height) * sx),
        round(max(int(0.095 * height), top, cy - 0.065 * height) * sy),
        round(min(right, cx + 0.10 * height) * sx),
        round(min(bottom, cy + 0.065 * height) * sy),
    )
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def _ensure_intent_boxes(frame, matches):
    rows = matches.get("rows") or []
    if not rows:
        return []
    need_frame = any(
        not r.get("intent_source_box")
        and not (r.get("candidate") or {}).get("top_center")
        and "roi" in r and "anchor" in r
        for r in rows
    )
    rgb_frame = None
    if need_frame:
        with Image.open(io.BytesIO(frame.png)) as im:
            rgb_frame = np.asarray(im.convert("RGB"))
    width, height = frame.size
    with frame.native_image() as native:
        sx, sy = native.width / width, native.height / height
    located = []
    for row in rows:
        box = row.get("intent_source_box")
        if not box:
            top_center = (row.get("candidate") or {}).get("top_center")
            if top_center and "roi" in row:
                x, y = top_center
                left, top, right, bottom = row["roi"]
                cand_box = (
                    round(max(left, x - 0.09 * height) * sx),
                    round(max(top, y - 0.10 * height) * sy),
                    round(min(right, x + 0.10 * height) * sx),
                    round(min(bottom, y + 0.035 * height) * sy),
                )
                if cand_box[2] > cand_box[0] and cand_box[3] > cand_box[1]:
                    row["intent_source_box"] = cand_box
                    box = cand_box
            elif rgb_frame is not None:
                fb_box = _fallback_intent_box(rgb_frame, row, sx, sy)
                if fb_box is not None:
                    row["intent_source_box"] = fb_box
                    row["intent_locator"] = "vivid_fallback"
                    box = fb_box
        if box and box[2] > box[0] and box[3] > box[1]:
            located.append(row)
    return located


def _analyze_intent_crop(contained_crop):
    """Check whether an intent crop contains a red icon, crisp white damage digits, or is a blank test canvas."""
    arr = np.asarray(contained_crop.convert("RGB"))
    is_blank = int(np.ptp(arr, axis=(0, 1)).max()) <= 20
    r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
    red = ((r - g > 65) & (r - b > 55) & (r > 145)).astype(np.uint8)
    n_red, _, rstats, _ = cv2.connectedComponentsWithStats(red)
    red_boxes = [rstats[i] for i in range(1, n_red) if rstats[i, cv2.CC_STAT_AREA] >= 18]
    dark = (np.minimum(np.minimum(r, g), b) < 85).astype(np.uint8)
    dark_near = cv2.dilate(dark, np.ones((5, 5), np.uint8)) > 0
    if not red_boxes:
        w_all = (
            (r >= 190)
            & (g >= 190)
            & (b >= 180)
            & (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b) <= 45)
            & dark_near
        )
        return False, int(w_all.sum()), is_blank
    white_digits = 0
    for rx, ry, rw, rh, _ in red_boxes:
        pad_x = max(18, round(max(rw, rh) * 0.85))
        pad_y = max(16, round(max(rw, rh) * 0.65))
        x0, x1 = max(0, int(rx) - pad_x), min(arr.shape[1], int(rx + rw) + 12)
        y0, y1 = max(0, int(ry) + int(rh) // 4), min(arr.shape[0], int(ry + rh) + pad_y)
        sr, sg, sb = r[y0:y1, x0:x1], g[y0:y1, x0:x1], b[y0:y1, x0:x1]
        w_mask = (
            (sr >= 190)
            & (sg >= 190)
            & (sb >= 180)
            & (np.maximum(np.maximum(sr, sg), sb) - np.minimum(np.minimum(sr, sg), sb) <= 45)
            & dark_near[y0:y1, x0:x1]
        )
        white_digits = max(white_digits, int(w_mask.sum()))
    return True, white_digits, is_blank


def intent_detail(frame, matches):
    """Inspect native pixels immediately above each located enemy sprite or HP bar column."""
    rows = _ensure_intent_boxes(frame, matches)
    if not rows:
        return []
    with frame.native_image() as image:
        panel = Image.new("RGB", (360, 144*len(rows)), "white")
        draw = ImageDraw.Draw(panel)
        for i,row in enumerate(rows):
            box = row["intent_source_box"]
            crop = ImageOps.contain(image.crop(box), (310,142), Image.Resampling.LANCZOS)
            panel.paste(crop,(45,144*i))
            draw.text((4,144*i+45), f'E{row["index"]+1}', fill="black", font_size=20)
    data = io.BytesIO()
    panel.save(data, format="PNG")
    return [{"type":"text","text":"同帧敌人头顶的意图放大图。E1 起按全图从左到右逐格独立核对，每格只填对应的 enemies[i]，不得把相邻敌人的意图复制过来："
             "若格内并排显示多个意图图标，必须从左到右用“+”合写进 intent（如红剑配数字加橙色卡牌图标写“攻击+卡牌减益”，红剑加盾牌写“攻击+防守”）；"
             "格内有直斜向红剑及白色数字时含“攻击”，D×N 填 intent_damage=D、intent_hits=N，单个白色数字 D 填 intent_damage=D、intent_hits=1；"
             "格内若是红色打圈弯箭头，或其从尾到头渐显动画中途的半截红色弧线/形似“6”的红色圆环（周围无任何白色数字），这是“懦弱（逃跑）”而非攻击，记 intent=\"逃跑\"，intent_damage=null，intent_hits=null；"
             "格内只有青蓝色向上箭头（无红剑、无数字）时记 intent=\"增益\"，intent_damage=null，intent_hits=null。"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(data.getvalue()).decode("ascii")}}]


def read_enemy_intents(frame, observation, matches, client, deadline, cancel, folder=None):
    """Verify located enemy intent crops directly from native pixels."""
    from ..agent.runtime import wait_call
    import time

    enemies = observation.get("enemies") or []
    rows = matches.get("rows") or []
    if observation.get("scene") != "combat" or len(rows) != len(enemies):
        return {"checked": 0, "updated": 0, "items": {}}

    _ensure_intent_boxes(frame, matches)
    targets = [
        (row, enemy)
        for row, enemy in zip(rows, enemies)
        if row.get("intent_source_box")
    ]

    report = {"source_sha256": frame.source_sha256, "checked": len(targets), "updated": 0, "items": {}}
    if not targets:
        return report

    crop_stats = {}
    with frame.native_image() as image:
        panel = Image.new("RGB", (360, 144 * len(targets)), "white")
        draw = ImageDraw.Draw(panel)
        items = {}
        for i, (row, enemy) in enumerate(targets):
            idx = row["index"]
            key = f"E{idx + 1}"
            crop = ImageOps.contain(image.crop(row["intent_source_box"]), (310, 142), Image.Resampling.LANCZOS)
            has_red, white_digits, is_blank = _analyze_intent_crop(crop)
            crop_stats[key] = (has_red, white_digits, is_blank)
            panel.paste(crop, (45, 144 * i))
            draw.text((4, 144 * i + 45), key, fill="black", font_size=20)
            items[key] = {
                "enemy_index": idx,
                "intent_source_box": list(row["intent_source_box"]),
                "first_pass": [enemy.get("intent"), enemy.get("intent_damage"), enemy.get("intent_hits")],
                "red_icon": has_red,
                "white_digit_pixels": white_digits,
            }
        buf = io.BytesIO()
        panel.save(buf, format="PNG")
        pixels = buf.getvalue()

    report["items"] = items
    if folder is not None:
        path = folder / "enemy-intents.png"
        try:
            path.write_bytes(pixels)
            report["image_path"] = str(path)
        except OSError:
            report["storage_warning"] = "意图复核图保存失败"

    if (cancel is not None and cancel.is_set()) or deadline <= time.monotonic():
        report["error"] = "cancelled" if cancel is not None and cancel.is_set() else "timeout"
        return report

    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(pixels).decode("ascii")}},
        {
            "type": "text",
            "text": (
                "这是敌人头顶意图局部图。逐行查看左侧编号对应的右侧全部并排图标与白色数字原文，按从左到右顺序填入 icons 数组（同一行可能有 1 个或 2 个并排图标，不要漏掉右侧图标）："
                "1) 直斜向红色剑配白色数字填 \"attack\"：只按画面原样抄写确实存在的白色描边数字文本到 raw_text（例如 \"8\"、\"17\" 或 \"3×3\"，保留乘号原文，绝不心算总伤害，也绝不把红色图形本身当数字）；"
                "2) 红色打圈弯箭头（“懦弱/逃跑”图标：完整帧是带圆环向右指的红色弯箭头；因该图标从尾到头循环渐显，中途帧可能只显示前半截红色弯弧或形似“6”/“e”的红色圆环、尚未显出箭头尖，但周围绝无白色伤害数字）填 \"escape\"，raw_text=null；"
                "3) 青蓝色向上箭头填 \"buff\"；"
                "4) 盾牌或格挡图标填 \"defend\"；"
                "5) 橙色发光矩形卡牌图标（常与红剑并排出现，表示对卡牌施加负面效果）填 \"card_debuff\"；"
                "6) 紫色/绿色漩涡、骷髅或向下负面箭头填 \"debuff\"；眩晕填 \"stun\"；睡眠填 \"sleep\"；仅当出现其他可见未知图标时填 \"other\" 并在 label 简述图形（已知图标不输出 label）；"
                "7) 若无白色攻击数字，raw_text=null；只有头顶区域确实空无一物或完全被遮挡看不清时 icons 才填 []。"
            ),
        },
    ]
    known = {"enum": ["attack", "buff", "defend", "card_debuff", "debuff", "escape", "stun", "sleep"]}
    any_icon = {"enum": [*known["enum"], "other"]}
    raw_text = {"anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}]}
    known_icons = {"type": "array", "items": known, "maxItems": 4}

    # Place the first unknown icon in any of the four slots. Only this branch needs a label.
    with_other = [
        {"type": "array", "prefixItems": [known] * i + [{"const": "other"}],
         "items": any_icon, "minItems": i + 1, "maxItems": 4}
        for i in range(4)
    ]
    def entry(icons, **extra):
        fields = {"icons": icons, "raw_text": raw_text, **extra}
        return {"type": "object", "properties": fields, "required": list(fields),
                "additionalProperties": False}

    entry_schema = {"anyOf": [
        entry(known_icons),
        entry({"anyOf": with_other}, label={"type": "string", "minLength": 1}),
    ]}
    schema = {
        "type": "object",
        "properties": {k: entry_schema for k in items},
        "required": list(items),
        "additionalProperties": False,
    }
    timeout = deadline - time.monotonic()
    try:
        response = wait_call(
            lambda: client.chat(
                [{"role": "user", "content": content}],
                temperature=0,
                max_tokens=256,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "enemy_intent_check", "schema": schema, "strict": True},
                },
                timeout=timeout,
                deadline=deadline,
                cancel=cancel,
            ),
            timeout,
        )
        report.update(usage=response.usage, latency_ms=response.latency_ms, model=response.model)
        if not response.ok or response.finish_reason == "length":
            report["error"] = (response.error or {}).get("code", "incomplete")
            return report
        result = json.loads(response.text)
        if not isinstance(result, dict) or set(result.keys()) != set(items.keys()):
            raise ValueError("无效的意图复核结果")
    except TimeoutError:
        report["error"] = "timeout"
        return report
    except (TypeError, ValueError):
        report["error"] = "invalid_intent_check"
        return report

    if cancel is not None and cancel.is_set():
        report["error"] = "cancelled"
        return report

    import re

    intent_labels = {
        "attack": "攻击",
        "buff": "增益",
        "defend": "防守",
        "card_debuff": "卡牌减益",
        "debuff": "减益",
        "escape": "逃跑",
        "stun": "眩晕",
        "sleep": "睡眠",
    }

    for row, enemy in targets:
        key = f"E{row['index'] + 1}"
        verdict = result.get(key) or {}
        if isinstance(verdict.get("icons"), list):
            raw_icons = [x for x in verdict["icons"] if isinstance(x, str) and x != "unknown"]
        elif isinstance(verdict.get("kind"), str) and verdict["kind"] != "unknown":
            raw_icons = [verdict["kind"]]
        else:
            raw_icons = []
        icons = list(dict.fromkeys(raw_icons))
        raw_text = verdict.get("raw_text")
        raw_text = raw_text.strip() if isinstance(raw_text, str) else ""
        dmg = verdict.get("damage") if type(verdict.get("damage")) is int else None
        hits = verdict.get("hits") if type(verdict.get("hits")) is int else None
        m_mul = re.fullmatch(r"(\d+)\s*[×xX*]\s*(\d+)", raw_text)
        m_single = re.fullmatch(r"(\d+)", raw_text)
        if m_mul:
            dmg, hits = int(m_mul.group(1)), int(m_mul.group(2))
        elif m_single:
            dmg, hits = int(m_single.group(1)), 1
        label = verdict.get("label")
        label = label.strip() if isinstance(label, str) and label.strip() else None
        items[key]["verdict"] = verdict
        before = (enemy.get("intent"), enemy.get("intent_damage"), enemy.get("intent_hits"))

        has_red, white_digits, is_blank = crop_stats.get(key, (False, 0, True))
        parts = []
        has_valid_attack = False
        for icon in icons:
            if icon == "attack":
                if has_red and white_digits < 8:
                    parts.append("逃跑")
                    items[key]["pixel_guard"] = "red_icon_without_digits->escape"
                    continue
                if not is_blank and not has_red and white_digits < 8:
                    items[key]["pixel_guard"] = "rejected_digitless_attack"
                    continue
                if dmg is not None:
                    parts.append("攻击")
                    has_valid_attack = True
                    if hits is None or hits < 1:
                        prev_hits = enemy.get("intent_hits")
                        hits = prev_hits if type(prev_hits) is int and prev_hits >= 1 else 1
            elif icon == "other":
                if label:
                    parts.append(label)
            elif icon in intent_labels:
                parts.append(intent_labels[icon])

        if parts:
            enemy["intent"] = "+".join(dict.fromkeys(parts))
            if has_valid_attack:
                enemy["intent_damage"] = dmg
                enemy["intent_hits"] = hits
            else:
                enemy["intent_damage"] = None
                enemy["intent_hits"] = None
        elif white_digits < 8 and (
            enemy.get("intent_damage") is not None or "攻击" in (enemy.get("intent") or "")
        ):
            if has_red:
                enemy["intent"] = "逃跑"
                items[key]["pixel_guard"] = "red_icon_without_digits->escape"
            else:
                enemy["intent"] = None
                items[key].setdefault("pixel_guard", "cleared_unbacked_attack")
            enemy["intent_damage"] = None
            enemy["intent_hits"] = None

        after = (enemy.get("intent"), enemy.get("intent_damage"), enemy.get("intent_hits"))
        items[key]["resolved"] = list(after)
        if after != before:
            report["updated"] += 1
    return report
