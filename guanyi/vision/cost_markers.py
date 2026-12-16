"""Positive evidence for an exposed STS2 title ribbon, not just a missing digit."""

import numpy as np
from PIL import Image

from .hand_geometry import red_badge_centers


def _ribbon(image, x):
    # Normalize to a 1080-line view. Probe from inside the normal fee circle
    # towards the title, before the first character. A badge (even grey) hides
    # the left end. A blank patch has no distinct upper and lower seams.
    scale = image.height / 1080
    box = [round(x - 15 * scale), round(790 * scale), round(x + 60 * scale), round(1020 * scale)]
    if box[0] < 0 or box[2] > image.width:
        return None
    crop = image.crop(box).resize((75, 230), Image.Resampling.BILINEAR)
    rgb = np.asarray(crop, dtype=np.int16)
    stripe = rgb[:, 53]
    edges = np.flatnonzero(np.abs(np.diff(stripe, axis=0)).max(axis=1) > 10) + 1
    for top, bottom in zip(edges, edges[1:]):
        if not 18 <= bottom - top <= 31:
            continue
        colour = stripe[(top + bottom) // 2]
        if colour.min() < 75 or colour.mean() < 120:
            continue
        centre = (top + bottom) // 2
        if centre < 25 or centre + 35 > len(rgb):
            continue
        corner = rgb[centre-24:centre+2, 6:24]
        r, g, b = corner.transpose(2, 0, 1)
        red = (r > 160) & (r - g > 65) & (r - b > 70)
        if red.mean() > .1 or (corner.min(2) > 185).mean() > .04:
            continue
        # Trace the continuous centre of the ribbon back to the would-be
        # badge. Allow the fan to tilt, but require both seams along the way.
        same = np.abs(rgb - colour).max(axis=2) <= 20
        # A straight strip of UI or scenery lacks the taper at the left end.
        thickness = same[centre-17:centre+27].sum(0)
        if not (thickness[15:19].mean() + 5 < thickness[29:34].mean()
                and thickness[21:26].mean() >= 7):
            continue
        band = same[:, 27:67]
        for slope in (-.45, -.3, -.15, 0, .15):
            y = centre + np.rint(slope * (np.arange(40) - 26)).astype(int)
            if y.min() < 20 or y.max() + 20 >= len(band):
                continue
            profile = band[y + np.arange(-20, 21)[:, None], np.arange(40)]
            if (profile[15:26].mean() >= .98 and profile[15:26].sum(0).min() >= 7
                    and profile[:3].mean() < .1 and profile[-3:].mean() < .1):
                return [box[0], box[1] + round((centre - 25) * scale), box[2], box[1] + round((centre + 35) * scale)]
    return None


def check_cost_markers(frame, observation):
    """Require both a registered fan and the ribbon itself, never a card name."""
    hand = observation.get("hand") or []
    paid = [i for i, c in enumerate(hand) if c.get("cost") is not None]
    if (observation.get("scene") != "combat" or observation.get("tooltips")
            or not 2 <= len(paid) < len(hand)):
        return []
    changes = []
    with frame.native_image() as image:
        if image.height < 720:
            return []
        centers = red_badge_centers(image, allow_orange=True)
        if len(centers) != len(paid):
            return []
        # Two anchors can span several unmarked slots. Match the indices
        # of *all* reported costs, rather than treating a gap as a card.
        xs, ys = zip(*centers)
        pitch, origin = np.polyfit(paid, xs, 1)
        middle = origin + (len(hand) - 1) * pitch / 2
        h = image.height
        residual = max(abs(origin + i * pitch - x) for i, x in zip(paid, xs))
        if (not .11 * h <= pitch <= .19 * h or abs(middle + .09 * h - image.width / 2) > .015 * h
                or max(ys) - min(ys) > .11 * h or residual > .008 * h):
            return []
        for i, card in enumerate(hand):
            if (i in paid or card.get("cost_marked") is False or card.get("upgraded") is True
                    or (card.get("name") or "").rstrip().endswith(("+", "＋"))):
                continue
            box = _ribbon(image, origin + i * pitch)
            if box:
                changes.append({"field": f"hand[{i}]", "hand_index": i, "previous": dict(card), "box": box,
                                "reason": "同帧牌位对齐，标题带连续穿过费用标位置：无费用标记，升级不适用"})
                card.update(cost_marked=False, upgraded=None)
    return changes
