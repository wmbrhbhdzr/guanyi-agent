"""Match public power sprites against pixels under STS2 combat health bars."""

import base64
import io
import json
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from .profiles import ROOT


# Work in 540-pixel-high screen coordinates. Bar locations come from this frame.
HEIGHT = 540
SLOT_PITCH = 24
MAX_ERROR = 26
MIN_MARGIN = 9


@lru_cache(maxsize=1)
def _templates():
    folder = ROOT / "knowledge/visual/sts2"
    manifest = json.loads((folder / "references.json").read_text(encoding="utf-8"))
    templates = {}
    for entry in manifest:
        if entry.get("kind") != "power":
            continue
        with Image.open(folder / entry["file"]) as src:
            rgba = src.convert("RGBA")
            icon = rgba.crop(rgba.getbbox())
        variants = []
        for size in (15, 16, 17, 18, 19, 20):
            thumb = icon.copy()
            thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
            arr = np.asarray(thumb)
            yy, xx = np.where(arr[:, :, 3] > 220)
            # Exclude the bottom edge where a game-drawn counter can cover the sprite.
            sample = (yy < thumb.height * .85) & ((xx + yy) % 2 == 0)
            yy, xx = yy[sample], xx[sample]
            if len(xx) >= 16:
                variants.append((yy - thumb.height//2, xx - thumb.width//2,
                                 arr[yy, xx, :3].astype(np.int16)))
        if variants:
            templates[entry["name"]] = (entry["id"], variants)
    return templates


def _health_bars(pixels):
    height, width = pixels.shape[:2]
    # The flat red fill is broken by the hp text. Merge collinear runs on either side.
    fill_color = np.array((241, 55, 62), dtype=np.int16)
    red = np.max(np.abs(pixels - fill_color), axis=2) <= 18
    segments = []
    for y in range(int(height*.32), int(height*.79)):
        edges = np.flatnonzero(np.diff(red[y], prepend=False, append=False))
        for x, end in edges.reshape(-1, 2):
            if 5 <= end - x <= 140:
                segments.append((int(x), y, int(end)))
    bars = []
    for x, y, end in sorted(segments):
        for bar in bars:
            if abs(y - bar[1]) <= 4 and x - bar[2] <= 48:
                bar[1] = min(bar[1], y)
                bar[2] = max(bar[2], end)
                bar[3] = max(bar[3], y)
                break
        else:
            bars.append([x, y, end, y])
    anchors = []
    for x, top, end, bottom in bars:
        if bottom <= top or bottom-top > 6 or x <= 10 or end >= width-4:
            continue
        # HP text sits on the bar, drawn in cream with a deep-red outline.
        label = pixels[max(0, top-5):bottom+6, x:min(width, x+128)]
        if (np.max(np.abs(label-(255, 246, 226)), axis=2) <= 33).sum() >= 4 and (
                np.max(np.abs(label-(144, 0, 0)), axis=2) <= 24).sum() >= 5:
            anchors.append((x, (top+bottom)//2))
    return anchors


def _match(pixels, cx, cy, templates):
    # Search alignment and size independently for each candidate icon.
    if cx < 15 or cx+15 >= pixels.shape[1] or cy < 15 or cy+15 >= pixels.shape[0]:
        return None
    dy, dx = np.mgrid[-3:4, -4:5].reshape(2, -1)
    scores = []
    for name, (rule_id, variants) in templates.items():
        best = float("inf")
        for ys, xs, ref in variants:
            areas = pixels[(cy + dy[:, None]) + ys, (cx + dx[:, None]) + xs]
            best = min(best, float(np.abs(areas - ref).mean(axis=(1, 2)).min()))
        scores.append((best, name, rule_id))
    scores.sort()
    if len(scores) < 2:
        return None
    err, name, rule_id = scores[0]
    margin = scores[1][0] - err
    if err <= MAX_ERROR and margin >= MIN_MARGIN:
        return {"name":name, "id":rule_id, "error":round(err, 2), "margin":round(margin, 2)}
    return None


def _looks_empty(pixels, cx, cy):
    """Only accept a quiet slot centre with no bright counter in view."""
    if cx-6 < 0 or cy-6 < 0 or cx+18 > pixels.shape[1] or cy+15 > pixels.shape[0]:
        return False
    centre = pixels[cy-6:cy+7, cx-6:cx+7]
    counter = pixels[cy+2:cy+15, cx+4:cx+18]
    return np.ptp(centre, axis=(0, 1)).max() <= 32 and counter.min(axis=2).max() < 90


def match_status_icons(frame):
    templates = _templates()
    with Image.open(io.BytesIO(frame.png)) as im:
        width, height = im.size
        scale = height / HEIGHT
        result = {"method":"sts2-power-template-v2", "gallery_size":len(templates), "rows":[]}
        # Skip small/portrait crops that do not contain the normal combat layout.
        if height < 480 or not 1.4 <= width/height <= 2.5:
            return result
        pixels = np.asarray(im.convert("RGB").resize((round(width/scale), HEIGHT),
                            Image.Resampling.LANCZOS)).astype(np.int16)
    bars = _health_bars(pixels)
    mid = pixels.shape[1] * .43
    for owner, anchors in (("player", [b for b in bars if b[0] < mid]),
                           ("enemy", [b for b in bars if b[0] >= mid])):
        if owner == "player" and len(anchors) != 1:
            continue
        for index, (x, y) in enumerate(anchors):
            matches = []
            quiet_slots = []
            for slot in range(10):
                cx = x + (7 if owner == "player" else 13) + SLOT_PITCH*slot
                cy = y + 16
                if any(abs(other_y-y) < 22 and x < other_x <= cx+8 for other_x, other_y in bars):
                    break
                hit = _match(pixels, cx, cy, templates)
                if hit:
                    matches.append({**hit, "slot":slot, "center":[round(cx*scale), round(cy*scale)]})
                elif _looks_empty(pixels, cx, cy):
                    quiet_slots.append(slot)
            result["rows"].append({"owner":owner, "index":index, "anchor":[round(x*scale), round(y*scale)],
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
            status.update(name=name, source="icon")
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
