"""Identify a creature by local sprite features and their geometry above its HP bar."""

import base64
import io
import json
import struct
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .profiles import ROOT
from .schema import load_unique_json
from .template_cache import gallery_variants


CACHE = ROOT / "data/monster-gallery"
BUNDLED = ROOT / "knowledge/visual/sts2"
# Evidence threshold on a 310×142 contained crop, not a damage value.
MIN_WHITE_PIXELS = 8
# Smaller patches may identify a sprite, but are not enough for a terse first pass.
_NORMAL_COVERAGE = .025
_STRONG_INLIERS = 12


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
    cache = CACHE / "sift.bin" if stamp and index_file == CACHE / "manifest.json" else None
    # Only the numeric geometry is cached. Identity always comes from this manifest.
    rows = gallery_variants((e for e in entries if e.get("sha256")), folder, cache,
                            "sift-v1", _sprite_features, _pack_features, _unpack_features)
    templates = [[(entry["id"], entry["name"], *v) for v in variants] for entry, variants in rows]
    return revision, templates


def _sprite_features(data):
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
            variants.append((thumb.size, points, desc))
    return variants


def _pack_features(stream, variants):
    stream.write(bytes([len(variants)]))
    for (w, h), points, desc in variants:
        stream.write(struct.pack("<HHH", w, h, len(points)))
        stream.write(points.astype("<f4", copy=False).tobytes())
        stream.write(desc.astype("<f4", copy=False).tobytes())


def _unpack_features(stream):
    count, = struct.unpack("B", stream.read(1))
    if count > 2:
        raise ValueError("Unexpected SIFT scale count")
    variants = []
    for _ in range(count):
        w, h, n = struct.unpack("<HHH", stream.read(6))
        # SIFT may retain ties at the configured feature limit.
        if not (0 < w <= 240 and 0 < h <= 240 and 6 <= n <= 1024):
            raise ValueError("Invalid SIFT dimensions")
        points = np.frombuffer(stream.read(n * 8), "<f4").reshape(n, 2)
        desc = np.frombuffer(stream.read(n * 512), "<f4").reshape(n, 128)
        if not (np.isfinite(points).all() and np.isfinite(desc).all()):
            raise ValueError("Non-finite SIFT feature")
        variants.append(((w, h), points, desc))
    return variants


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
    if coverage < _NORMAL_COVERAGE and not (count >= _STRONG_INLIERS and count / len(distinct) >= .6 and coverage >= .006):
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
    if gallery.get("method") == "sts2-power-template-v3":
        result["anchored"] = True
    if gallery.get("aligned_rows"):
        result["aligned_rows"] = True
    if not rows:
        return result
    index_file = index_file or CACHE/"manifest.json"
    revision, templates = _load(index_file, index_file.stat().st_mtime_ns if index_file.is_file() else 0)
    result.update(revision=revision, templates=len(templates))
    with frame.submitted_image() as image:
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
        if "blue_rim" in row:
            entry["blue_rim"] = row["blue_rim"]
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
            # Shared sprite details can yield many points in one small patch.
            # Require a lead and broader spatial support for such a close vote.
            broad = (result.get("anchored") and runner >= 10 and hits[0]["inliers"] >= runner+2
                     and hits[0]["coverage"] >= max(.30, hits[1]["coverage"]*2.5))
            if broad or hits[0]["inliers"] >= max(6, runner+3, runner*1.4):
                entry["candidate"] = hits[0]
    return result


def _strong_candidate(row):
    candidate = row.get("candidate") or {}
    return (bool(candidate.get("name")) and candidate.get("coverage", 0) >= _NORMAL_COVERAGE
            and candidate.get("inliers", 0) >= _STRONG_INLIERS)


def supports_compact_rows(matches):
    """The tight v18 format additionally requires distinct identities."""
    rows = matches["rows"]
    return (bool(rows) and all(map(_strong_candidate, rows))
            and len({r["candidate"]["name"] for r in rows}) == len(rows))


def supports_inline_edges(matches):
    """Use the gentler layout only for well-located groups, including duplicates."""
    rows = matches["rows"]
    return len(rows) >= 2 and all(map(_strong_candidate, rows))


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
        suffix = hit["name"].removeprefix(cur) if hit and isinstance(cur, str) and cur else ""
        abbreviated = ((matches.get("anchored") or matches.get("aligned_rows"))
                       and suffix.startswith("（") and suffix.endswith("）")
                       and not obs.get("tooltips"))
        if hit and (cur is None or cur == hit["name"] or abbreviated):
            enemy["name"] = hit["name"]
            row["applied"] = True
        elif hit:
            row["conflict"] = True


def monster_hint(matches, *, keep_slots=False):
    rows = matches["rows"]
    if not any(row["candidate"] for row in rows):
        return ""
    # A missing identity between matches must not shift later enemies left.
    lines = [f"敌人{row['index']+1}：" + (row["candidate"]["name"] if row["candidate"] else "名称未知，填null")
             for row in rows if keep_slots or row["candidate"]]
    if keep_slots and not all(row["candidate"] for row in rows):
        lines.append("逐条核对上面的血条，名称未知也要单列该敌人，不能把血量和意图合并。")
    return ("下列名称是本机用公开敌人外形图与当前截图比对的身份候选。"
            "按可见血条从左到右核对，仅用于敌人本名；不据此推断任何数值、意图或状态。"
            "与画面不符或归属不清时留空。\n" + "\n".join(lines))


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
    extend = matches.get("anchored") or matches.get("aligned_rows")
    if need_frame or (extend and any(not r.get("intent_source_box") for r in rows)):
        with frame.submitted_image() as im:
            rgb_frame = np.asarray(im)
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
                    if extend:
                        # Extend only a clipped coloured icon at the top edge, not the adjacent column.
                        x0, y0, x1, y1 = cand_box
                        edge = rgb_frame[round(y0/sy):round(y0/sy)+3, round(x0/sx):round(x1/sx)]
                        if ((edge.max(2) > 145) & (np.ptp(edge, axis=2) > 50)).sum() >= 12:
                            cand_box = (x0, max(round(top*sy), y0-round(.05*height*sy)), x1, y1)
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


def _down_arrow(mask):
    """An outlined, centred shaft widens at the shoulders then tapers to a tip."""
    h, w = mask.shape
    if not (20 <= h <= 60 and .65*h <= w <= 1.15*h and .08 <= mask.mean() <= .33):
        return False
    left = mask.argmax(axis=1)
    right = mask[:, ::-1].argmax(axis=1)
    widths = (w - left - right) / w
    stem, shoulders, tip = (widths[h//5:2*h//5], widths[h//2:3*h//4], widths[5*h//6:])
    return (np.abs(left - right).mean() < .15*w and .45 < np.median(stem) < .8
            and np.median(shoulders) > .82 and np.median(tip) < .5)


def _analyze_intent_crop(contained_crop, *, anchored=False, check_arrows=False):
    """Return red evidence, nearby white pixels, blank frame and down-arrow candidate."""
    arr = np.asarray(contained_crop.convert("RGB"))
    is_blank = int(np.ptp(arr, axis=(0, 1)).max()) <= 20
    r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
    red = ((r - g > 65) & (r - b > 55) & (r > 145)).astype(np.uint8)
    n_red, labels, rstats, _ = cv2.connectedComponentsWithStats(red)
    red_boxes = []
    down = False
    for i in range(1, n_red):
        x, y, w, h, area = rstats[i]
        if area < 18 or (anchored and y >= arr.shape[0]*.80):
            continue
        if check_arrows and _down_arrow(labels[y:y+h, x:x+w] == i):
            down = True  # White sprite details near this arrow are not sword digits.
        else:
            red_boxes.append(rstats[i])
    dark = (np.minimum(np.minimum(r, g), b) < 85).astype(np.uint8)
    dark_near = cv2.dilate(dark, np.ones((5, 5), np.uint8)) > 0
    if not red_boxes and down:
        return True, 0, is_blank, down
    if not red_boxes:
        w_all = (
            (r >= 190)
            & (g >= 190)
            & (b >= 180)
            & (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b) <= 45)
            & dark_near
        )
        return False, int(w_all.sum()), is_blank, down
    white_digits = 0
    for rx, ry, rw, rh, _ in red_boxes:
        pad_x = max(18, round(max(rw, rh) * 0.85))
        pad_y = max(14, round(max(rw, rh) * .43)) if anchored else max(16, round(max(rw, rh) * .65))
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
    return True, white_digits, is_blank, down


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


def _confirms_single_icon(crop, first_pass, stats):
    """Corroborate only a lone up arrow or loop, never infer an intent from colour."""
    red, white, blank = stats
    if blank or white or first_pass != ["逃跑" if red else "增益", None, None]:
        return False
    rgb = np.asarray(crop.convert("RGB"), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    # Even a second coloured symbol with no damage text needs the compound-icon prompt.
    bright = (rgb.max(2) > 145) & (np.ptp(rgb, axis=2) > 45)
    if cv2.connectedComponents(bright.astype(np.uint8))[0] != 2:
        return False
    colour = ((r-g > 65) & (r-b > 55) & (r > 145) if red else
              (b-r > 65) & (g-r > 50) & (g > 155) & (b > 160))
    x, y, w, h = cv2.boundingRect(colour.astype(np.uint8))
    if not (24 <= w <= 50 and 24 <= h <= 50 and x > 0 and y > 0
            and x+w < crop.width and y+h < crop.height and colour.sum() >= 0.85 * bright.sum()):
        return False
    icon = colour[y:y+h, x:x+w]
    if red:
        # An enclosed loop on the left, with a rightward tail. A partial arc is uncertain.
        outside = np.pad(~icon, 1, constant_values=True).astype(np.uint8)
        n, _, boxes, _ = cv2.connectedComponentsWithStats(outside)
        return (n == 3 and boxes[2, cv2.CC_STAT_AREA] >= 8 and boxes[2, 0] < w/2
                and icon[h//2:, 3*w//4:].mean() > 0.25)
    # The tip widens towards the middle, then narrows into a centred stem.
    return (icon[:h//5].mean() < 0.35 and icon[2*h//5:h//2].mean() > 0.75
            and icon[2*h//3:, w//3:2*w//3].mean() > 0.85 and icon[2*h//3:].mean() < 0.65)


def _possible_card_count(crop):
    """Gate the card question on a compact purple patch, not a damage value."""
    r, g, b = np.asarray(crop.convert("RGB"), dtype=np.int16).transpose(2, 0, 1)
    purple = (b > 95) & (b - r > 15) & (r - g > 8)
    boxes = cv2.connectedComponentsWithStats(purple.astype(np.uint8))[2]
    return any(16 <= h <= 64 and .5*h <= w <= 1.25*h and area >= .35*w*h
               for x, y, w, h, area in boxes[1:])


def read_enemy_intents(frame, observation, matches, client, deadline, cancel, folder=None, *,
                       verify_icon=False, check_escape=False):
    """Verify located enemy intent crops directly from native pixels."""
    from ..agent.runtime import wait_call
    import time

    enemies = observation.get("enemies") or []
    rows = matches.get("rows") or []
    if observation.get("scene") != "combat" or len(rows) != len(enemies):
        return {"checked": 0, "updated": 0, "items": {}}

    if any(not row.get("intent_source_box") for row in rows):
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
    card_rows, arrows, compound = [], [], []
    conflicts = []
    disputed = {}
    confirmed_icon = False
    with frame.native_image() as image:
        panel = Image.new("RGB", (360, 144 * len(targets)), "white")
        draw = ImageDraw.Draw(panel)
        items = {}
        for i, (row, enemy) in enumerate(targets):
            idx = row["index"]
            key = f"E{idx + 1}"
            crop = ImageOps.contain(image.crop(row["intent_source_box"]), (310, 142), Image.Resampling.LANCZOS)
            has_red, white_digits, is_blank, down = _analyze_intent_crop(
                crop, anchored=matches.get("anchored"), check_arrows=check_escape)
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
            if down:
                items[key]["down_arrow_candidate"] = True
                if white_digits >= MIN_WHITE_PIXELS:
                    compound.append(key)
            if check_escape and not is_blank:
                if has_red and white_digits < MIN_WHITE_PIXELS:
                    arrows.append(key)
                elif not has_red and white_digits >= MIN_WHITE_PIXELS and _possible_card_count(crop):
                    items[key]["card_count_candidate"] = True
                    card_rows.append(key)
            intent = enemy.get("intent") or ""
            if row.get("recovered") and has_red and not down and white_digits >= MIN_WHITE_PIXELS:
                # This row has no initial intent reading to cross-check against.
                conflicts.append(key)
                disputed[key] = "unresolved_recovered_icon_with_digits"
            elif (check_escape and has_red and white_digits >= MIN_WHITE_PIXELS
                  and ("逃跑" in intent or "懦弱" in intent)):
                items[key]["escape_conflict"] = True
                conflicts.append(key)
                disputed[key] = "unresolved_escape_with_digits"
            elif key in card_rows and ("攻击" in intent or enemy.get("intent_damage") is not None):
                disputed[key] = "unresolved_card_or_attack"
            elif down and ("逃跑" in intent or "懦弱" in intent or "攻击" in intent):
                disputed[key] = "unresolved_down_arrow"
            if (verify_icon and not down and len(rows) == 1 and row.get("applied") and not row.get("conflict")
                    and not row.get("intent_locator") and matches.get("alignment") != "ambiguous"
                    and _confirms_single_icon(crop, items[key]["first_pass"], crop_stats[key])):
                confirmed_icon = True
                items[key]["resolved"] = items[key]["first_pass"][:]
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

    def failed_review(code):
        # A failed reread cannot justify keeping disputed damage or escape. Cancellation
        # discards the whole result instead, so leave the caller's input alone.
        if cancel is not None and cancel.is_set():
            return dict(report, error="cancelled")
        for key, reason in disputed.items():
            enemy = enemies[items[key]["enemy_index"]]
            enemy.update(intent=None, intent_damage=None, intent_hits=None)
            items[key].update(resolved=[None, None, None], pixel_guard=reason)
        return dict(report, error=code, updated=len(disputed))

    if cancel is not None and cancel.is_set():
        report["error"] = "cancelled"
        return report
    if deadline <= time.monotonic():
        return failed_review("timeout")

    if confirmed_icon:
        report["pixel_verified"] = 1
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
    if matches.get("anchored") or card_rows or (matches.get("aligned_rows") and len(rows) > 1):
        number_label = "白字" if card_rows else "攻击数字"
        content[-1]["text"] = (
            "逐行抄右侧的所有意图图标，按从左到右顺序，不要抄角色身体。先找白字。"
            "红剑（含波浪刃）带白字是 attack，raw_text 原样抄数字或乘式。"
            "旁边另有蓝色向上箭头时 icons 必须是 [\"attack\",\"buff\"]，不要拆分剑身和剑柄。"
            f"无{number_label}时 raw_text=null；蓝色上箭头 buff，红色向下箭头 debuff，盾牌 defend，"
            "橙色卡牌 card_debuff，Z字 sleep，眩晕 stun。只有无数字的红色打圈弯箭头才是 escape。"
            "其余图标 other 并填 label，看不清填 []。"
        )
    if card_rows:
        content[-1]["text"] += (f"重点看{'、'.join(card_rows)}：紫色竖卡片配白字是 status_card，"
                                "raw_text 只抄卡片左下角的张数。无红剑不要写 attack。")
    if arrows:
        content[-1]["text"] += (f"核对{'、'.join(arrows)}：红色直向下箭头是 debuff，"
                                "只有弯曲成环的箭头才是 escape。没有白字填 raw_text=null。")
    if conflicts:
        content[-1]["text"] += (
            f"特别核对 {'、'.join(conflicts)}：红色图形旁检测到疑似白字。先逐字读白色描边数字，再辨认图标；"
            "红剑的剑身也可能呈波浪形。只有没有白色伤害数字的弯箭头才是逃跑。"
        )
    if compound:
        content[-1]["text"] += (f"核对{'、'.join(compound)}：红剑和红色向下箭头是两个图标，"
                                '若两者并排，写 ["attack","debuff"]，只抄剑旁白字。')
    known = {"enum": ["attack", "buff", "defend", "card_debuff", "debuff", "escape", "stun", "sleep"]}
    if card_rows:
        known["enum"].append("status_card")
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
            return failed_review((response.error or {}).get("code", "incomplete"))
        result = load_unique_json(response.text)
        if (not isinstance(result, dict) or result.keys() != items.keys()
                or not all(isinstance(v, dict) for v in result.values())):
            raise ValueError("无效的意图复核结果")
    except TimeoutError:
        return failed_review("timeout")
    except (TypeError, ValueError, RecursionError):
        return failed_review("invalid_intent_check")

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
        m_mul = re.fullmatch(r"(\d{1,7})\s*[×xX*]\s*(\d{1,7})", raw_text)
        m_single = re.fullmatch(r"(\d{1,7})", raw_text)
        if m_mul and "attack" in icons:
            dmg, hits = int(m_mul.group(1)), int(m_mul.group(2))
        elif m_single and "attack" in icons:
            dmg, hits = int(m_single.group(1)), 1
        label = verdict.get("label")
        label = label.strip() if isinstance(label, str) and label.strip() else None
        items[key]["verdict"] = verdict
        before = (enemy.get("intent"), enemy.get("intent_damage"), enemy.get("intent_hits"))

        has_red, white_digits, is_blank = crop_stats.get(key, (False, 0, True))
        readable_attack = "attack" in icons and (m_mul or m_single) and dmg <= 1_000_000 and 1 <= hits <= 1_000_000
        # One raw number cannot describe both a sword and a card count. Never
        # borrow it from the next row or reuse a first-pass damage guess.
        disputed_count = ((key in card_rows and (not icons or "attack" in icons))
                          or ("status_card" in icons and key not in card_rows))
        parts = []
        has_valid_attack = False
        for icon in icons:
            if icon == "attack":
                if has_red and white_digits < MIN_WHITE_PIXELS:
                    if check_escape or matches.get("anchored"):
                        items[key]["pixel_guard"] = "rejected_digitless_attack"
                        continue
                    parts.append("逃跑")
                    items[key]["pixel_guard"] = "red_icon_without_digits->escape"
                    continue
                if not is_blank and not has_red and white_digits < MIN_WHITE_PIXELS:
                    items[key]["pixel_guard"] = "rejected_digitless_attack"
                    continue
                if dmg is not None:
                    parts.append("攻击")
                    has_valid_attack = True
                    if hits is None or hits < 1:
                        prev_hits = enemy.get("intent_hits")
                        hits = prev_hits if type(prev_hits) is int and prev_hits >= 1 else 1
            elif icon == "status_card":
                count = int(raw_text) if m_single else 0
                if not 1 <= count <= 1_000_000:
                    items[key]["pixel_guard"] = "unreadable_card_count"
                    parts.append("添加状态牌")
                else:
                    parts.append(f"添加状态牌×{count}")
            elif icon == "other":
                if label:
                    parts.append(label)
            elif icon in intent_labels:
                parts.append(intent_labels[icon])

        # White pixels flag a conflict; they do not identify the icon or read its value.
        disputed_escape = check_escape and has_red and white_digits >= MIN_WHITE_PIXELS and "escape" in icons
        if disputed_count:
            enemy.update(intent=None, intent_damage=None, intent_hits=None)
            items[key]["pixel_guard"] = "unresolved_card_or_attack"
        elif items[key].get("down_arrow_candidate") and ("escape" in icons or not parts):
            enemy.update(intent=None, intent_damage=None, intent_hits=None)
            items[key]["pixel_guard"] = "unresolved_down_arrow"
        elif disputed_escape or (key in conflicts and not (has_valid_attack and readable_attack)):
            enemy.update(intent=None, intent_damage=None, intent_hits=None)
            items[key]["pixel_guard"] = disputed.get(key, "unresolved_escape_with_digits")
        elif parts:
            enemy["intent"] = "+".join(dict.fromkeys(parts))
            if has_valid_attack:
                enemy["intent_damage"] = dmg
                enemy["intent_hits"] = hits
            else:
                enemy["intent_damage"] = None
                enemy["intent_hits"] = None
        elif white_digits < MIN_WHITE_PIXELS and (
            enemy.get("intent_damage") is not None or "攻击" in (enemy.get("intent") or "")
        ):
            if has_red and not check_escape and not matches.get("anchored"):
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
