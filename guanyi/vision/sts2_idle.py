"""Conservative, local comparison of two STS2 window captures before inference."""

import cv2
import numpy as np
from PIL import Image

from .hand_geometry import red_badge_centers
from .sts2_icons import HEIGHT, _health_bars
from .sts2_intents import intent_parts
from .sts2_stun import intent_crop, stun_icon
from .sts2_sleep import sleep_icon
from .sts2_summon import summon_icon


def normal_layout(picture):
    return picture.height >= 720 and 1.5 <= picture.width / picture.height <= 2


def _bar_layout(picture):
    size = round(picture.width * HEIGHT / picture.height), HEIGHT
    pixels = np.asarray(picture.resize(size, Image.Resampling.LANCZOS), dtype=np.int16)
    return _health_bars(pixels, anchored=True)


def combat_ready(picture):
    """Local wake-up check after a known exit. No card names or values inferred."""
    if not normal_layout(picture):
        return True  # Let the chosen reader handle layouts outside our calibration.
    if len(red_badge_centers(picture, allow_orange=True)) >= 2:
        return True
    width = round(picture.width * HEIGHT / picture.height)
    return any(x >= .43 * width for x, _, _ in _bar_layout(picture))


def dealing(picture):
    """The hand is already arriving but the player-turn control has not appeared."""
    if not normal_layout(picture) or len(red_badge_centers(picture, allow_orange=True)) < 2:
        return False
    w, h = picture.size
    box = round(.837*w), round(.754*h), round(.951*w), round(.871*h)
    patch = np.asarray(picture.crop(box).convert("RGB"), dtype=np.int16)
    # Do not try to OCR the turn. Both the light label and the blue button
    # background must be absent. A manual refresh can bypass this wait.
    return bool((patch.min(2) > 135).mean() < .005
                and (patch[:, :, 2] > patch[:, :, 0] + 14).mean() < .05)


def raised_card(picture):
    """A raised playable card may hide an enemy even without any tooltip."""
    if not normal_layout(picture):
        return False
    w, h = picture.size
    box = round(.08*w), round(.46*h), round(.92*w), round(.76*h)
    r, g, b = np.asarray(picture.crop(box).convert("RGB"), dtype=np.int16).transpose(2, 0, 1)
    # A wide glowing top edge with a red energy badge near the left corner.
    # Require both so a horizontal line in scenery can't hide a decision.
    glow = (g > 160) & (b > 140) & (g-r > 65) & (b-r > 55)
    boxes = cv2.connectedComponentsWithStats(glow.astype(np.uint8))[2][1:]
    for x, y, width, height, area in boxes:
        if not (.145*h <= width <= .41*h and height >= .02*h and area >= .00045*h*h):
            continue
        if glow[y:y+height, x:x+width].sum(1).max() < .7*width:
            continue
        side = round(.065*h)
        region = np.s_[y:y+side, max(0, x-side):x+side]
        if ((r[region] > 160) & (r[region]-g[region] > 65) & (r[region]-b[region] > 70)).mean() > .08:
            return True
    return False


def _moving_trim(a, b, unit):
    """Find the same rippling gold border in both hand crops, not the whole card."""
    def strands(rgb):
        gold = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (18, 96, 138), (28, 225, 229))
        gap = (unit//2) | 1
        joined = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8))
        count, labels, boxes, _ = cv2.connectedComponentsWithStats(joined)
        keep = np.zeros(count, np.uint8)
        for i, (x, _, width, height, area) in enumerate(boxes[1:], 1):
            length = max(width, height)
            if (x > .16*rgb.shape[1] and length > 7*unit
                    and .4*unit*length < area < 4*unit*length):
                keep[i] = 255
        return gold & keep[labels]

    old, new = strands(a), strands(b)
    near = np.ones((unit, unit), np.uint8)
    return (old & cv2.dilate(new, near)) | (new & cv2.dilate(old, near))


def hand_changed(previous, picture):
    """Detect a moving/dealt/reordered hand and changed energy without reading the cards."""
    if previous.size != picture.size:
        return True
    w, h = picture.size
    if not normal_layout(picture):
        return False
    first, second = (red_badge_centers(im, allow_orange=True) for im in (previous, picture))
    if len(first) != len(second) or any(max(abs(x-u), abs(y-v)) > .008*h
                                         for (x, y), (u, v) in zip(first, second)):
        return True
    # Include unpriced cards and the energy counter. Ignore the pulsing
    # playable outline and sparse particles, not a changed card illustration.
    area = (0, round(.755*h), round(.825*w), round(.95*h))
    a, b = (np.asarray(im.crop(area).convert("RGB")) for im in (previous, picture))
    delta = cv2.absdiff(a, b).max(2)
    unit = round(.012*h)
    if (delta > 90).mean() > .025:
        return True
    # A cost or energy digit can change while the fan geometry stays fixed.
    energy = delta[:round(.11*h), round(.058*w):round(.105*w)]
    if cv2.blur(energy, (5, 5)).max() >= 100:
        return True
    for x, y in first:
        y -= area[1]
        if unit <= y < len(delta)-unit and x+unit <= delta.shape[1]:
            if cv2.blur(delta[y-unit:y+unit, x-unit:x+unit], (5, 5)).max() >= 100:
                return True
    if cv2.blur(delta, (unit, unit)).max() <= 80:
        return False
    # Only reconsider a local peak. Never mask the energy/cost checks above
    # or discount widespread changes, shifted slots or a newly appearing rim.
    delta[_moving_trim(a, b, unit) != 0] = 0
    return bool(cv2.blur(delta, (unit, unit)).max() > 80)


def _moving_bar(previous, picture, bars, size):
    for left, baseline, end in bars:
        x, right = (round(v*picture.width/size[0]) for v in (left, end))
        y = round(baseline*picture.height/size[1])
        if not 0 <= x < right <= picture.width or not 0 < y < picture.height:
            return True
        pad = round(.012*picture.height)
        box = (max(0, x-2*pad), max(0, y-pad), right, min(picture.height, y+pad))
        a, b = (np.asarray(im.crop(box).convert("RGB")) for im in (previous, picture))
        if _changed(cv2.absdiff(a, b)):
            return True
    return False


def bars_changed(previous, picture, reading):
    """Compare fresh samples. A summon's sprite may now occupy an old HP bar."""
    if previous.size != picture.size:
        return True
    size = (reading.get("image") or {}).get("submitted_size")
    if not size or not all(size):
        return False
    bars = [(r["span"][0], r["anchor"][1], r["span"][1])
            for r in (reading.get("icon_gallery") or {}).get("rows") or []
            if r.get("anchor") and r.get("span") and 0 <= r["span"][0] < r["span"][1] <= size[0]
            and 0 < r["anchor"][1] < size[1]]
    # A split can happen outside the old bar. Require stable locations for
    # newly detected bars even if nothing moved in the original region.
    current = _bar_layout(picture)
    if len(current) > len(bars):
        layout_size = (round(picture.width * HEIGHT / picture.height), HEIGHT)
        return current != _bar_layout(previous) or _moving_bar(previous, picture, current, layout_size)
    return _moving_bar(previous, picture, bars, size)


def _changed(region):
    """Ignore sparse glow and subpixel noise, while keeping small digit changes."""
    peak = cv2.norm(region, cv2.NORM_INF)
    return peak >= 115 or (peak >= 65 and cv2.blur(region.max(2), (5, 5)).max() >= 52)


def _turn_button(a, b, delta):
    """Allow a short vertical hover motion only when the full label still matches."""
    h, w = delta.shape[:2]
    x, y, right, bottom = round(.83*w), round(.755*h), round(.958*w), round(.878*h)
    old = a[y:bottom, x:right]
    if cv2.countNonZero(cv2.inRange(old, (170, 170, 150), (255, 255, 255))) < old.shape[0]*old.shape[1]*.01:
        return False
    margin = round(.012*h)
    region = b[y-margin:bottom+margin, x:right]
    error, _, (_, dy), _ = cv2.minMaxLoc(cv2.matchTemplate(region, old, cv2.TM_SQDIFF_NORMED))
    if error >= .055:
        return False
    aligned = cv2.absdiff(old, region[dy:dy+len(old)])
    if _changed(aligned):
        return False
    delta[y:bottom, x:right] = 0
    return True


def _same_hand(previous, picture, a, b, cards):
    # Check each cost numeral separately so a single changed digit cannot
    # disappear in a large card crop. Allow a slight fan wobble after a play.
    anchors = red_badge_centers(previous, allow_orange=True)
    current = red_badge_centers(picture, allow_orange=True)
    paid = [i for i, c in enumerate(cards) if type(c.get("cost")) is int]
    if (anchors == current or len(anchors) < 2 or len(anchors) != len(current) or len(anchors) != len(paid)
            or any(i not in paid and c.get("playable") is not False for i, c in enumerate(cards))):
        return False
    unit = picture.height / 1080
    for (x, y), (u, v) in zip(anchors, current):
        if abs(x-u) > 6*unit or abs(y-v) > 12*unit:
            return False
        rx, ry = round(10*unit), round(13*unit)
        old = a[y-ry:y+ry, x-rx:x+rx]
        new = b[v-ry:v+ry, u-rx:u+rx]
        if cv2.norm(old, new, cv2.NORM_INF) > 110:
            return False
    # Check all slots, including cards with no energy badge, and both ends
    # of the fan. Match small patches rather than one rigid translation.
    h, w = a.shape[:2]
    r, pad = round(.02*h), round(.012*h)
    gray, other = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (a, b))
    delta = cv2.absdiff(a, b)
    for y in range(round(.74*h), h - pad - r, r):
        for x in range(round(.14*w), round(.86*w), r):
            if cv2.norm(delta[y:y+r, x:x+r], cv2.NORM_INF) < 125:
                continue
            template = gray[y:y+r, x:x+r]
            region = other[y-pad:y+r+pad, x-pad:x+r+pad]
            _, _, (u, v), _ = cv2.minMaxLoc(cv2.matchTemplate(region, template, cv2.TM_SQDIFF))
            aligned = b[y-pad+v:y-pad+v+r, x-pad+u:x-pad+u+r]
            if cv2.norm(a[y:y+r, x:x+r], aligned, cv2.NORM_L1) / aligned.size > 32:
                return False
    return True


def choosing_card(previous, picture):
    """During card selection both combat controls dim behind a bright hand."""
    if previous.size != picture.size or not normal_layout(picture):
        return False
    w, h = picture.size
    for left, right in ((0, .13), (.83, .98)):
        box = round(left*w), round(.74*h), round(right*w), round(.88*h)
        before, now = (np.asarray(im.crop(box).convert("RGB")) for im in (previous, picture))
        bright = before.max(2) > 150
        if bright.mean() < .005 or (now.max(2)[bright] < 95).mean() < .95:
            return False
    hand = np.asarray(picture.crop((round(.3*w), round(.66*h), round(.7*w), round(.94*h))).convert("RGB"))
    return bool((hand.max(2) > 160).mean() > .05 and red_badge_centers(picture, allow_orange=True))


def covered_by_tooltip(previous, picture):
    """A lifted card with stacked tooltip panels obscures the battlefield.

    Only defer a continuous check while the player HUD stays stable. Never
    treat an occlusion as proof of an unchanged hand.
    """
    if previous.size != picture.size or picture.height < 720:
        return False
    w, h = picture.size
    y = round(.45*h)
    crop = (0, y, w, round(.91*h))
    a, b = (np.asarray(im.crop(crop).convert("RGB")) for im in (previous, picture))
    left = round(.14*w)
    # A raised left card can cover the player's HP. Require the energy
    # display and draw pile to stay put, never use this as a positive match.
    hud = (slice(round(.25*h), None), slice(0, round(.1*w)))
    if cv2.norm(a[hud], b[hud], cv2.NORM_INF) > 95:
        return False
    edges = cv2.Canny(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), 50, 100)
    lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((1, left), np.uint8))
    boxes = cv2.connectedComponentsWithStats(lines)[2][1:]
    for x, top, width, _, _ in boxes:
        if not .14*w <= width <= .29*w or top >= .26*h:
            continue
        stack = [row for row in boxes if abs(row[0]-x) < .012*w and abs(row[2]-width) < .02*w]
        if len(stack) >= 4 and max(row[1] for row in stack) - top >= .065*h:
            return True
    return False


def _same_intent(before, after, box):
    # Intent icons bob independently of the enemy sprite. Align the bright
    # counter inside the previous intent crop, then check the coloured icon too.
    x, y, right, bottom = box
    h, w = bottom - y, right - x
    margin = round(.21 * h)
    left, right = x + round(.12*w), right - round(.12*w)
    top, bottom = y + margin, y + round(.75*h)
    if not (0 <= left < right <= before.shape[1] and 0 <= y < top < bottom < bottom + margin <= before.shape[0]):
        return False
    reference = before[top:bottom, left:right]
    region = after[top-margin:bottom+margin, left:right]

    def digits(image):
        return cv2.inRange(image, (170, 170, 170), (255, 255, 255))

    template = digits(reference)
    if cv2.countNonZero(template) < 12:
        # Non-attacks often have only a coloured glyph. Require a distinct
        # foreground and a strong colour match before allowing vertical motion.
        bright = cv2.inRange(reference.max(axis=2), 150, 255)
        if cv2.countNonZero(bright) < 12:
            return False
        distances = cv2.matchTemplate(region, reference, cv2.TM_SQDIFF_NORMED)
        if cv2.minMaxLoc(distances)[0] >= .06:
            return False
    else:
        distances = cv2.matchTemplate(digits(region), template, cv2.TM_SQDIFF_NORMED)
    error, _, (_, dy), _ = cv2.minMaxLoc(distances)
    aligned = region[dy:dy + len(reference)]
    # A small attack icon can change colour without changing the digit or
    # moving the crop-wide average. Check local contrast at icon scale too.
    unit = max(3, round(.105*h))
    # The top of an animated character can intrude below the number.
    # Keep the whole digit and glyph, excluding only the strip underneath.
    if cv2.countNonZero(template) >= 12:
        _, y0, _, height = cv2.boundingRect(template)
        end = max(round(.8*len(reference)), y0 + height + 2)
        if end < len(aligned) and cv2.countNonZero(digits(aligned[end:])):
            return False
        reference, aligned = reference[:end], aligned[:end]
    local = cv2.blur(cv2.absdiff(reference, aligned).max(axis=2), (unit, unit))
    return (error < .32 and local.max() < 85
            and cv2.norm(reference, aligned, cv2.NORM_L1) / reference.size < 9)


def _hovered_name(a, b, delta, row, size, enemy):
    """Check a name fading in below one bar without masking icon or counter edits."""
    hits = row.get("matches") or []
    if (not hits or len(hits) != len(enemy.get("statuses") or []) or not row.get("span")
            or not all(m.get("applied") and m["slot"] == i and m.get("center") for i, m in enumerate(hits))):
        return None
    h, w = delta.shape[:2]
    sx, sy = w / size[0], h / size[1]
    y = round(row["anchor"][1]*sy)
    left, right = (round(x*sx) for x in row["span"])
    unit = h/HEIGHT / row.get("icon_scale", 1)
    top, bottom = y+round(4*unit), y+round(25*unit)
    after_icons = round(hits[-1]["center"][0]*sx + 16*unit)
    if not (0 < top < bottom <= h and 0 < left < after_icons < (left+right)/2 < right <= w):
        return None
    # Require a new, neutral, text-height label centred under the bar.
    change = delta[top:bottom, after_icons:right].max(2) > 60
    x, _, width, height = cv2.boundingRect(change.astype(np.uint8))
    if (not 6*unit < height < 12*unit or width < 2*height
            or abs(after_icons+x+width/2 - (left+right)/2) > 4*unit):
        return None
    name = b[top:bottom, after_icons:right][change]
    if name.min() < 60 or np.ptp(name, axis=1).max() > 36 or name.max() > 210:
        return None
    old_strip = a[top:bottom, left:after_icons].astype(np.float32)
    new_strip = b[top:bottom, left:after_icons]
    if np.abs(.7*old_strip - new_strip).max() > 50:
        return None
    # Both the icon AND the small number must independently retain their
    # shape. Require a fade, not just a similar new shade or changed digit.
    for hit in hits:
        x, cy = round(hit["center"][0]*sx), round(hit["center"][1]*sy)
        for x1, y1, x2, y2 in ((-9, -11, 9, 0), (5, -1, 16, 8)):
            area = np.s_[cy+round(y1*unit):cy+round(y2*unit), x+round(x1*unit):x+round(x2*unit)]
            old, new = a[area], b[area]
            if (not old.size or old.max() < 150 or np.ptp(old, axis=(0, 1)).max() < 75
                    or not .45 < new.max()/old.max() < .9
                    or cv2.matchTemplate(old, new, cv2.TM_CCOEFF_NORMED)[0, 0] < .98):
                return None
    return top, bottom, left, right


def same_combat_view(previous, picture, reading):
    """Positive match only. Never propagate readings or adjust the reference incrementally."""
    obs = reading.get("observation") or {}
    actors = (reading.get("icon_gallery") or {}).get("rows") or []
    enemies = (reading.get("monster_gallery") or {}).get("rows") or []
    size = (reading.get("image") or {}).get("submitted_size")
    width, height = picture.size
    if (reading.get("game_profile") != "sts2" or obs.get("scene") != "combat" or not obs.get("hand")
            or obs.get("tooltips") or previous.size != picture.size or height < 720
            or not 1.5 <= width / height <= 2 or not size or not all(size)
            or not enemies or len(enemies) != len(obs.get("enemies") or [])
            or len(actors) != len(enemies) + 1 or not all(r.get("anchor") for r in actors)
            or not all(r.get("intent_source_box") for r in enemies)):
        return False
    a, b = np.asarray(previous.convert("RGB")), np.asarray(picture.convert("RGB"))
    delta = cv2.absdiff(a, b)
    if max(cv2.mean(delta)[:3]) > 6:
        return False
    # A wide viewport can place the exhaust counter above the hand strip.
    pile = reading.get("exhaust_pile")
    if pile and pile.get("box"):
        left, top, right, bottom = pile["box"]
        if (not 0 <= left < right <= width or not 0 <= top < bottom <= height
                or _changed(delta[top:bottom, left:right])):
            return False
    # Include the full hand and pile counts. The playable outline pulses, but
    # card text, cost digits, energy and the end-turn button have stable edges.
    hand = delta[round(.74 * height):]
    side = round(.14*width)
    spinning = [row.get("intent_hint") == "stun" and e.get("intent") == "眩晕"
                and row.get("applied") and not row.get("conflict")
                for row, e in zip(enemies, obs["enemies"])]
    has_stars = any(spinning)
    top_bar = delta[:round(.14*height)]
    # Isolated particles can cross the top margin while the stars rotate.
    top_changed = _changed(top_bar)
    if top_changed and has_stars:
        peak = top_bar.max(2)
        top_changed = (peak.max() >= 125 or (peak >= 115).sum() > 2
                       or cv2.blur(peak, (5, 5)).max() >= 52)
    if top_changed:
        return False
    if cv2.norm(hand[:, :side], cv2.NORM_INF) >= 95:
        # Wisps at the extreme left are outside the energy orb and above
        # the draw pile. Keep full sensitivity on both counters.
        edge = round(.027*width)
        top = round(.14*height)
        margin = hand[:top, :edge].max(2)
        if (cv2.norm(hand[:, edge:side], cv2.NORM_INF) >= 95
                or cv2.norm(hand[top:, :edge], cv2.NORM_INF) >= 95
                or margin.max() >= 150 or cv2.blur(margin, (5, 5)).max() >= 85):
            return False
    if cv2.norm(hand[:, -side:], cv2.NORM_INF) >= 95 and (
            not _turn_button(a, b, delta) or cv2.norm(hand[:, -side:], cv2.NORM_INF) >= 95):
        return False
    # A name may fade in beneath a stationary enemy. Compare this once,
    # before checking overlapping player and enemy bar regions.
    if len(enemies) == 1:
        enemy_row = next((r for r in actors if r.get("owner") == "enemy"), None)
        if enemy_row:
            faded = _hovered_name(a, b, delta, enemy_row, size, obs["enemies"][0])
            if faded:
                top, bottom, left, right = faded
                delta[top:bottom, left:right] = 0
    for row in actors:
        y = round(row["anchor"][1] * height / size[1])
        top, bottom = y - round(.012 * height), y + round(.055 * height)
        if not 0 < top < bottom < height:
            return False
        region = delta[top:bottom]
        if has_stars and row.get("span"):
            # Adjacent enemies may stand at different heights. A foot above
            # one bar isn't part of another actor's counter on the same line.
            left, right = (round(x*width/size[0]) for x in row["span"])
            if not 0 <= left < right <= width:
                return False
            pad = round(.04*height)
            # The status row can extend beyond the bar, so keep its full width.
            if _changed(delta[y+round(.012*height):bottom]):
                return False
            region = region[:, max(0, left-pad):right+pad]
        if _changed(region):
            return False
    peak = cv2.norm(hand, cv2.NORM_INF)
    if (peak >= 125 and (peak >= 150 or cv2.blur(hand.max(2), (5, 5)).max() > 85)
            and not _same_hand(previous, picture, a, b, obs["hand"])):
        return False
    for rotating, row, enemy in zip(spinning, enemies, obs["enemies"]):
        if rotating:
            if not stun_icon(intent_crop(picture, row)):
                return False
        elif ((row.get("intent_hint"), enemy.get("intent")) in (("sleep", "睡眠"), ("summon", "召唤"))
              and row.get("applied") and not row.get("conflict")
              and enemy.get("intent_damage") is None and enemy.get("intent_hits") is None):
            check_icon = sleep_icon if row["intent_hint"] == "sleep" else summon_icon
            if not check_icon(intent_crop(picture, row)):
                return False
        elif not _same_intent(a, b, row["intent_source_box"]):
            return False
    # A summoned enemy may have a bar above or below all previously
    # checked strips, even while the original icon is still animating.
    summoning = any(p["kind"] == "summon" for enemy in obs["enemies"] for p in intent_parts(enemy))
    if summoning and len(_bar_layout(picture)) > len(actors):
        return False
    return True
