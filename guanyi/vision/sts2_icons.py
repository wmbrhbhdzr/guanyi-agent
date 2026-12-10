"""Match public power sprites against pixels under STS2 combat health bars."""

import base64
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .profiles import ROOT


CACHE = ROOT / "data/power-gallery"
BUNDLED = ROOT / "knowledge/visual/sts2"

# Work in 540-pixel-high screen coordinates. Bar locations come from this frame.
HEIGHT = 540
SLOT_PITCH = 24
MAX_ERROR = 26
MIN_MARGIN = 9
MIN_BG_GAIN = 15

_COARSE_DY, _COARSE_DX = np.mgrid[-2:3:2, -4:5:2].reshape(2, -1)
_FINE_DY, _FINE_DX = np.mgrid[-3:4, -4:5].reshape(2, -1)
_RING_Y, _RING_X = np.mgrid[-10:11, -10:11]
_OUTER_MASK = (np.maximum(np.abs(_RING_Y), np.abs(_RING_X)) >= 9) & (_RING_Y < 7)
_OUTER_Y, _OUTER_X = _RING_Y[_OUTER_MASK], _RING_X[_OUTER_MASK]
_COARSE_CACHE = {}


def _build_variants(rgba):
    bbox = rgba.getbbox()
    if not bbox:
        return []
    icon = rgba.crop(bbox)
    variants = []
    for size in (15, 16, 17, 18, 19, 20):
        thumb = icon.copy()
        thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
        padded = np.zeros((thumb.height + 4, thumb.width + 4, 4), dtype=np.uint8)
        padded[2 : 2 + thumb.height, 2 : 2 + thumb.width] = np.asarray(thumb)
        ph, pw = padded.shape[:2]
        alpha = padded[:, :, 3]
        # Include >=65% opaque features (e.g. potion steam) while skipping faint edge anti-aliasing.
        yy, xx = np.where(alpha > 165)
        # Exclude the bottom edge where a game-drawn counter can cover the sprite.
        sample = (yy < 2 + thumb.height * 0.85) & ((xx + yy) % 2 == 0)
        yy, xx = yy[sample], xx[sample]
        occupied = np.uint8(alpha > 48)
        ring = (cv2.dilate(occupied, np.ones((5, 5), np.uint8)) > 0) & (alpha < 16)
        by, bx = np.where(ring)
        bsample = by < 2 + thumb.height * 0.75
        by, bx = by[bsample], bx[bsample]
        if len(xx) >= 16 and len(bx) >= 8:
            af = alpha[yy, xx, None].astype(np.float32) / 255.0
            fg_rgb = padded[yy, xx, :3].astype(np.float32)
            variants.append((yy - ph // 2, xx - pw // 2, fg_rgb, af, by - ph // 2, bx - pw // 2))
    return variants


@lru_cache(maxsize=2)
def _load(index_file, stamp):
    if stamp:
        manifest = json.loads(index_file.read_text(encoding="utf-8"))
        entries = manifest["entries"]
        folder = index_file.parent / "assets"
        revision = manifest["revision"]
    else:
        entries = [
            r
            for r in json.loads((BUNDLED / "references.json").read_text(encoding="utf-8"))
            if r.get("kind") == "power"
        ]
        folder, revision = BUNDLED, "bundled"
    templates = {}
    for entry in entries:
        if entry.get("status", "ready") != "ready":
            continue
        path = folder / Path(entry["file"]).name
        try:
            data = path.read_bytes()
            if entry.get("sha256") and hashlib.sha256(data).hexdigest() != entry["sha256"]:
                continue
            with Image.open(io.BytesIO(data)) as src:
                variants = _build_variants(src.convert("RGBA"))
        except (OSError, ValueError):
            continue
        if variants:
            key = entry["name"] if entry["name"] not in templates else (entry["name"], entry["id"])
            templates[key] = (entry["id"], variants)
    return revision, templates


def _templates(index_file=None):
    path = Path(index_file) if index_file is not None else CACHE / "manifest.json"
    _, templates = _load(path, path.stat().st_mtime_ns if path.is_file() else 0)
    return templates


def _coarse_index(templates):
    cache_key = (id(templates), len(templates))
    cached = _COARSE_CACHE.get(cache_key)
    if cached is not None and cached[0] is templates:
        return cached[1]
    items = []
    coarse_rows = []
    coarse_owner = []
    for key, (rule_id, variants) in templates.items():
        if not variants or len(variants[0]) != 6:
            return None
        label = key[0] if isinstance(key, tuple) else key
        ti = len(items)
        items.append((label, rule_id, variants))
        picks = {min(1, len(variants) - 1), min(4, len(variants) - 1)}
        for vi in sorted(picks):
            coarse_rows.append(variants[vi])
            coarse_owner.append(ti)
    if not coarse_rows:
        return None
    m = len(coarse_rows)
    k_max = max(len(v[0]) for v in coarse_rows)
    cy_arr = np.zeros((m, k_max), dtype=np.int32)
    cx_arr = np.zeros((m, k_max), dtype=np.int32)
    crgb_arr = np.zeros((m, k_max, 3), dtype=np.float32)
    caf_arr = np.zeros((m, k_max, 1), dtype=np.float32)
    cw_arr = np.zeros((m, k_max), dtype=np.float32)
    for i, (ys, xs, fg_rgb, af, _, _) in enumerate(coarse_rows):
        n = len(ys)
        cy_arr[i, :n] = ys
        cx_arr[i, :n] = xs
        crgb_arr[i, :n] = fg_rgb
        caf_arr[i, :n] = af
        cw_arr[i, :n] = 1.0 / (n * 3.0)
    owner_arr = np.array(coarse_owner, dtype=np.int32)
    built = (items, cy_arr, cx_arr, crgb_arr, caf_arr, cw_arr, owner_arr)
    if len(_COARSE_CACHE) >= 2:
        _COARSE_CACHE.clear()
    _COARSE_CACHE[cache_key] = (templates, built)
    return built


def _score_template(px_f, cx, cy, variants):
    best_err = float("inf")
    best_gain = float("inf")
    for variant in variants:
        if len(variant) == 3:
            ys, xs, ref = variant
            areas = px_f[(cy + _FINE_DY[:, None]) + ys, (cx + _FINE_DX[:, None]) + xs]
            err = float(np.abs(areas - ref).mean(axis=(1, 2)).min())
            if err < best_err:
                best_err = err
            continue
        ys, xs, fg_rgb, af, by, bx = variant
        bg0 = np.median(px_f[cy + by, cx + bx], axis=0)
        fg = px_f[(cy + _FINE_DY[:, None]) + ys, (cx + _FINE_DX[:, None]) + xs]
        for boost in (0.0, 22.0, 42.0):
            fg_b = fg_rgb if boost == 0.0 else np.minimum(255.0, fg_rgb + boost)
            expected = af * fg_b + (1.0 - af) * bg0
            errs = np.abs(fg - expected).mean(axis=(1, 2))
            idx = int(errs.argmin())
            if float(errs[idx]) < best_err + 2.0:
                bg = np.median(px_f[(cy + _FINE_DY[idx]) + by, (cx + _FINE_DX[idx]) + bx], axis=0)
                exp2 = af * fg_b + (1.0 - af) * bg
                err2 = float(np.abs(fg[idx] - exp2).mean())
                if err2 < best_err:
                    best_err = err2
                    best_gain = float(np.abs(exp2 - bg).mean()) - err2
    return best_err, best_gain


def _health_bars(pixels):
    height, width = pixels.shape[:2]
    # The flat red fill is broken by the hp text. Merge collinear runs on either side.
    fill_color = np.array((241, 55, 62), dtype=np.int16)
    red = np.max(np.abs(pixels - fill_color), axis=2) <= 18
    segments = []
    for y in range(int(height*.32), int(height*.79)):
        edges = np.flatnonzero(np.diff(red[y], prepend=False, append=False))
        for x, end in edges.reshape(-1, 2):
            if 5 <= end - x <= 220:
                segments.append((int(x), y, int(end)))
    bars = []
    for x, y, end in sorted(segments):
        for bar in bars:
            if abs(y - bar[1]) <= 4 and x - bar[2] <= 56:
                bar[1] = min(bar[1], y)
                bar[2] = max(bar[2], end)
                bar[3] = max(bar[3], y)
                break
        else:
            bars.append([x, y, end, y])
    candidates = [
        (x, top, end, bottom)
        for x, top, end, bottom in bars
        if top < bottom and bottom - top <= 6 and x > 10 and end < width - 4
    ]
    anchors = []
    for x, top, end, bottom in candidates:
        y = (top + bottom) // 2
        next_x = min(
            (ox - 4 for ox, otop, _, obot in candidates if ox > x and abs((otop + obot) // 2 - y) <= 18),
            default=width,
        )
        search_r = min(width, max(end, min(next_x, x + 165)))
        if search_r <= x:
            continue
        # HP text sits centered on the full bar, drawn in cream with a deep-red outline.
        label = pixels[max(0, top-5):bottom+6, x:search_r]
        cream = np.max(np.abs(label-(255, 246, 226)), axis=2) <= 33
        outline = np.max(np.abs(label-(144, 0, 0)), axis=2) <= 24
        if cream.sum() >= 4 and outline.sum() >= 5:
            near_outline = cv2.dilate(outline.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            c_xs = np.where((cream & near_outline).any(axis=0))[0]
            if not len(c_xs):
                c_xs = np.where(cream.any(axis=0))[0]
            bar_end = end
            if len(c_xs):
                gaps = np.where(np.diff(c_xs) > 14)[0]
                cluster = c_xs[:gaps[0] + 1] if len(gaps) else c_xs
                txt_cx = x + float(cluster[0] + cluster[-1]) / 2.0
                bar_end = min(next_x, max(end, round(2 * txt_cx - x)))
            anchors.append((x, y, bar_end))
    return anchors


def _match(pixels, cx, cy, templates, *, px_f=None):
    # Search alignment and size independently for each candidate icon.
    if cx < 16 or cx + 16 >= pixels.shape[1] or cy < 16 or cy + 16 >= pixels.shape[0]:
        return None
    if px_f is None:
        px_f = pixels.astype(np.float32, copy=False)
    coarse = _coarse_index(templates) if len(templates) > 32 else None
    scores = []
    if coarse is not None:
        items, cy_arr, cx_arr, crgb_arr, caf_arr, cw_arr, owner_arr = coarse
        bg_est = np.median(px_f[cy + _OUTER_Y, cx + _OUTER_X], axis=0)
        sampled = px_f[cy + _COARSE_DY[:, None, None] + cy_arr[None], cx + _COARSE_DX[:, None, None] + cx_arr[None]]
        exp_c0 = caf_arr * crgb_arr + (1.0 - caf_arr) * bg_est
        exp_c1 = caf_arr * np.minimum(255.0, crgb_arr + 36.0) + (1.0 - caf_arr) * bg_est
        errs0 = (np.abs(sampled - exp_c0[None]).sum(axis=3) * cw_arr[None]).sum(axis=2).min(axis=0)
        errs1 = (np.abs(sampled - exp_c1[None]).sum(axis=3) * cw_arr[None]).sum(axis=2).min(axis=0)
        row_errs = np.minimum(errs0, errs1)
        t_errs = np.full(len(items), 999.0, dtype=np.float32)
        np.minimum.at(t_errs, owner_arr, row_errs)
        top_k = min(24, len(items))
        cand_idx = np.argpartition(t_errs, top_k - 1)[:top_k] if top_k < len(items) else range(len(items))
        for idx_t in cand_idx:
            label, rule_id, variants = items[int(idx_t)]
            best, gain = _score_template(px_f, cx, cy, variants)
            scores.append((best, gain, label, rule_id))
    else:
        for key, (rule_id, variants) in templates.items():
            label = key[0] if isinstance(key, tuple) else key
            best, gain = _score_template(px_f, cx, cy, variants)
            scores.append((best, gain, label, rule_id))
    scores.sort()
    if len(scores) < 2:
        return None
    err, gain, name, rule_id = scores[0]
    margin = scores[1][0] - err
    if err <= MAX_ERROR and margin >= MIN_MARGIN and gain >= MIN_BG_GAIN:
        return {"name": name, "id": rule_id, "error": round(err, 2), "margin": round(margin, 2)}
    return None


def _looks_empty(pixels, cx, cy):
    """Only accept a quiet slot centre with no bright counter in view."""
    if cx-6 < 0 or cy-6 < 0 or cx+18 > pixels.shape[1] or cy+15 > pixels.shape[0]:
        return False
    centre = pixels[cy-6:cy+7, cx-6:cx+7]
    counter = pixels[cy+2:cy+15, cx+4:cx+18]
    return np.ptp(centre, axis=(0, 1)).max() <= 32 and counter.min(axis=2).max() < 90


def match_status_icons(frame, index_file=None):
    if index_file is None:
        templates = _templates()
        manifest_path = CACHE / "manifest.json"
        revision = _load(manifest_path, manifest_path.stat().st_mtime_ns)[0] if manifest_path.is_file() else "bundled"
    else:
        path = Path(index_file)
        revision, templates = _load(path, path.stat().st_mtime_ns if path.is_file() else 0)
    with Image.open(io.BytesIO(frame.png)) as im:
        width, height = im.size
        scale = height / HEIGHT
        result = {
            "method": "sts2-power-template-v2",
            "revision": revision,
            "gallery_size": len(templates),
            "rows": [],
        }
        # Skip small/portrait crops that do not contain the normal combat layout.
        if height < 480 or not 1.4 <= width/height <= 2.5:
            return result
        pixels = np.asarray(im.convert("RGB").resize((round(width/scale), HEIGHT),
                            Image.Resampling.LANCZOS)).astype(np.int16)
    px_f = pixels.astype(np.float32)
    bars = _health_bars(pixels)
    mid = pixels.shape[1] * .43
    for owner, anchors in (("player", [b for b in bars if b[0] < mid]),
                           ("enemy", [b for b in bars if b[0] >= mid])):
        if owner == "player" and len(anchors) != 1:
            continue
        for index, (x, y, bar_end) in enumerate(anchors):
            matches = []
            quiet_slots = []
            for slot in range(12):
                cx = x + (7 if owner == "player" else 13) + SLOT_PITCH*slot
                cy = y + 16
                if any(abs(other_y-y) < 22 and x < other_x <= cx+8 for other_x, other_y, *_ in bars):
                    break
                wide = pixels[max(0, cy-10):cy+11, max(0, cx-10):cx+11]
                if wide.size and np.ptp(wide, axis=(0, 1)).max() <= 32 and _looks_empty(pixels, cx, cy):
                    quiet_slots.append(slot)
                    continue
                hit = _match(pixels, cx, cy, templates, px_f=px_f)
                if hit:
                    matches.append({**hit, "slot":slot, "center":[round(cx*scale), round(cy*scale)]})
                elif _looks_empty(pixels, cx, cy):
                    quiet_slots.append(slot)
            result["rows"].append({"owner":owner, "index":index, "anchor":[round(x*scale), round(y*scale)],
                                   "span":[round(x*scale), round(bar_end*scale)],
                                   "matches":matches, "quiet_slots":quiet_slots})
    return result


def apply_icon_matches(observation, gallery):
    if observation["scene"] != "combat":
        return
    enemies = observation["enemies"] or []
    enemy_rows = sum(row["owner"] == "enemy" for row in gallery["rows"])
    if enemy_rows and enemy_rows != len(enemies):
        gallery["enemy_alignment"] = "ambiguous"
        for enemy in enemies:
            for status in enemy.get("statuses") or []:
                if status.get("source") not in ("tooltip", "both"):
                    status["name"] = None
    for row in gallery["rows"]:
        hits = row["matches"]
        if row["owner"] == "enemy" and enemy_rows != len(enemies):
            continue
        owner = observation["player"] if row["owner"] == "player" else enemies[row["index"]]
        statuses = owner.get("statuses") or []
        # A quiet player row can be misread as a zero-cost hand card.
        if row["owner"] == "player" and not hits and statuses:
            quiet = set(row.get("quiet_slots", []))
            cards = {c["name"] for c in observation.get("hand") or []}
            if (set(range(len(statuses)+1)) <= quiet and
                all(s.get("amount") == 0 and (s.get("name") is None or s.get("name") in cards)
                    and not s.get("description") and s.get("source") not in ("tooltip","both")
                    for s in statuses)):
                row["discarded_empty_slots"] = list(range(len(statuses)))
                owner["statuses"] = []
                continue
        # Trim only a contiguous trailing run with matching raw values AND quiet pixels.
        if hits:
            end = hits[-1]["slot"] + 1
            if len(statuses) > end:
                last = statuses[end-1]
                tail = statuses[end:]
                quiet = set(row.get("quiet_slots", []))
                if (last.get("name") in (None, hits[-1]["name"]) and
                    all(i in quiet and s.get("name") is None and s.get("amount") == last.get("amount")
                        and not s.get("source") and not s.get("description")
                        for i, s in enumerate(tail, end))):
                    row["discarded_duplicate_slots"] = list(range(end, len(statuses)))
                    del statuses[end:]
        matched_slots = {hit["slot"] for hit in hits}
        for slot, status in enumerate(owner.get("statuses") or []):
            if slot not in matched_slots and status.get("source") not in ("tooltip", "both"):
                status["name"] = None
        if not hits:
            continue
        statuses = owner.get("statuses") or []
        # A model can omit icons. Only carry over a count on compatible aligned rows.
        aligned = len(statuses) == hits[-1]["slot"] + 1
        for hit in hits:
            slot, name = hit["slot"], hit["name"]
            if slot > len(statuses):
                break  # An unmatched gap makes subsequent new indices ambiguous.
            if slot == len(statuses):
                statuses.append({"name":None, "amount":None})
            status = statuses[slot]
            if status.get("source") in ("tooltip", "both"):
                continue
            if not aligned or status["name"] not in (None, name):
                status["amount"] = None
            status.update(name=name, source="icon", rule_id=hit["id"])
            hit["applied"] = True
        owner["statuses"] = statuses


def icon_hint(gallery):
    """Only pixel-backed identities and positions are given to the VLM."""
    lines = []
    for row in gallery["rows"]:
        owner = "玩家" if row["owner"] == "player" else f'从左数第{row["index"]+1}条敌人血条'
        hints = [f'第{hit["slot"]+1}个={hit["name"]}' for hit in row["matches"]]
        if hints:
            lines.append(owner + "：" + "，".join(hints))
    if not lines:
        return ""
    return ("以下匹配名称仅属于对应生物的statuses字段，不表示生物名称。每行只描述一条血条；"
            "这一行的每个图标只记一次，不把其他敌人的图标加到本行。"
            "图标旁的数值只从当前截图读取，看不清填null。未匹配且无悬停名称的图标，名称填null。\n"
            + "\n".join(lines))


def status_detail(frame, gallery):
    """Enlarge matched screenshot rows so counters can be read from source pixels."""
    rows = [r for r in gallery["rows"] if r["matches"]]
    if not rows:
        return []
    with frame.native_image() as image:
        scale = image.height / HEIGHT
        sx, sy = image.width / frame.size[0], image.height / frame.size[1]
        strips = []
        for row in rows:
            x, y = round(row["anchor"][0]*sx/scale), round(row["anchor"][1]*sy/scale)
            last_x = row["matches"][-1]["center"][0]*sx / scale
            box = (max(0, round((x-5)*scale)), max(0, round((y-9)*scale)),
                   min(image.width, round(max(x+108, last_x+20)*scale)),
                   min(image.height, round((y+31)*scale)))
            crop = image.crop(box)
            strips.append(crop.resize((round(3*crop.width/scale), round(3*crop.height/scale)),
                                      Image.Resampling.LANCZOS))
    panel = Image.new("RGB", (40+max(s.width for s in strips), sum(s.height for s in strips)), "white")
    draw, top = ImageDraw.Draw(panel), 0
    for row, strip in zip(rows, strips):
        draw.text((4, top+8), "P" if row["owner"] == "player" else f'E{row["index"]+1}', fill="black")
        panel.paste(strip, (40, top))
        top += strip.height
    data = io.BytesIO()
    panel.save(data, format="PNG")
    return [{"type":"text","text":"同一截图血条和状态栏的放大图。P=玩家，E=从左到右的敌人。每条敌人血条只算一个敌人。血量是血条内的分数；状态数值只抄下方相应图标旁的数字。"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(data.getvalue()).decode("ascii")}}]
