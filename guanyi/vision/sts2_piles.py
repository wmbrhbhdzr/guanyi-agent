"""Read anchored STS2 combat counters on the original window image."""

import cv2
import numpy as np
from PIL import Image

from .status_counters import _digit_templates, _glyph


def energy_orb(image):
    """Verify both sides of a one-digit energy fraction, including the slash."""
    w, h = image.size
    if h < 720 or not 1.5 <= w/h <= 2:
        return None
    s = min(w/1920, h/1080)
    box = [round(100*s), round(h/2+297*s), round(216*s), round(h/2+404*s)]
    region = image.crop(box).resize((116, 107), Image.Resampling.LANCZOS)
    rgb = np.asarray(region.convert("RGB"), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    if (r-g > 35).mean() < .65:
        return None
    mask = rgb.min(2) > 170
    if not mask.any():
        # The depleted orb dims and changes the entire fraction to red.
        mask = (r >= 190) & (b >= 41) & (b <= 110) & (g >= 32) & (g < 101) & (r-g > 110) & (b > g-8)
    mask = mask.astype(np.uint8)
    boxes = sorted(cv2.connectedComponentsWithStats(mask)[2][1:].tolist())
    if len(boxes) != 3:
        return None
    x, y, width, height, area = boxes[1]
    if not (55 <= x <= 59 and 34 <= y <= 40 and 11 <= width <= 17 and 32 <= height <= 39
            and 40 <= area <= 105):
        return None
    ys, xs = np.nonzero(mask[y:y+height, x:x+width])
    if np.corrcoef(ys, xs)[0, 1] > -.95:
        return None
    digits = []
    for (x, y, width, height, area), center in zip(boxes[::2], (46, 82)):
        if not (abs(x+width/2-center) <= 2 and 38 <= y <= 44 and 10 <= width <= 18
                and 23 <= height <= 29 and 75 <= area <= 230):
            return None
        glyph = _glyph(mask[y:y+height, x:x+width])
        errors = np.abs(_digit_templates() - glyph).mean(axis=(2, 3)).min(axis=0)
        best, other = np.argsort(errors)[:2]
        if errors[best] > .205 or errors[other] - errors[best] < .035:
            return None
        digits.append(int(best))
    if not digits[1]:
        return None
    return {"energy": digits[0], "max_energy": digits[1], "box": box}


def _read_badge(tile):
    r, g, b = tile.transpose(2, 0, 1)
    purple = (b-g > 15) & (r-g > 12) & (r > 52) & (b > 60)
    if not .47 < purple.mean() < .83:
        return None
    mask = ((r > 155) & (g > 110) & (b > 125)).astype(np.uint8)
    boxes = cv2.connectedComponentsWithStats(mask)[2][1:]
    if not 1 <= len(boxes) <= 2:
        return None
    digits = []
    for x, y, w, h, area in sorted(boxes.tolist()):
        if not (9 <= w <= 17 and 19 <= h <= 26 and 15 <= y <= 20 and 55 <= area < 225):
            return None
        glyph = _glyph(mask[y:y+h, x:x+w])
        errors = np.abs(_digit_templates() - glyph).mean(axis=(2, 3)).min(axis=0)
        best, other = np.argsort(errors)[:2]
        # Both enclosed holes must be present to tell an 8 from a 3.
        if best == 8:
            holes = cv2.findContours(mask[y:y+h, x:x+w], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[1]
            if holes is None or np.count_nonzero(holes[0, :, 3] >= 0) != 2:
                return None
        if errors[best] > .22 or errors[other] - errors[best] < (.04 if best == 8 else .05):
            return None
        digits.append(str(best))
    left, _, width, _ = cv2.boundingRect(mask)
    if abs(left + width/2 - 28) > 2 or (len(digits) > 1 and digits[0] == "0"):
        return None
    return int("".join(digits))


def exhaust_pile(image):
    """No badge is evidence of zero only on an unobstructed, anchored HUD."""
    w, h = image.size
    if h < 720 or not 1.5 <= w/h <= 2:
        return None
    scale = min(w/1920, h/1080)
    x, y = w - 360*scale, h/2 + 220*scale
    region = image.crop((x, y, w, y + 306*scale)).resize((360, 306), Image.Resampling.LANCZOS)
    rgb = np.asarray(region.convert("RGB"), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    # Verify the blue discard pile, its red count, the turn button and its
    # label independently. Never interpret a missing HUD or crop as zero.
    if ((b-r > 32)[228:268, 301:325].mean() < .65
            or (r-g > 65)[273:299, 255:290].mean() < .50
            or (b-r > 12)[110:140, 82:227].mean() < .42
            or (rgb[110:153, 81:226].min(2) > 140).mean() < .06):
        return None
    tile = rgb[42:98, 282:338]
    count = _read_badge(tile)
    method = "digit"
    if count is None:
        # A quiet patch of scenery at the known badge position, excluding
        # black masks, flat overlays, fragments of a badge and high contrast.
        if (tile.max() >= 105 or tile.max() < 20 or not 5 <= np.ptp(tile, axis=(0, 1)).max() <= 48
                or (tile[:, :, 2] - tile[:, :, 1] > 12).mean() > .05):
            return None
        count, method = 0, "empty_slot"
    return {"count": count, "method": method,
            "box": [round(x+282*scale), round(y+42*scale), round(x+338*scale), round(y+98*scale)]}
