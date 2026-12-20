"""Locate STS2 cost badges for same-frame hand crops, without reading costs."""

import io

import cv2
import numpy as np
from PIL import Image, ImageDraw


def _badge_region(image, *, wide):
    width, height = image.size
    # A seven-card fan can put the first disc across the usual crop edge.
    left, top = round(width * (.10 if wide else .15)), round(height * .745)
    rgb = np.asarray(image.crop((left, top, width - left, round(height * .955))), dtype=np.int16)
    return left, top, rgb


def gray_badge_centers(image, *, wide=False):
    """Locate neutral fee discs with a cream numeral and a dark warm outline.

    Only used to check reported, priced slots. Never add cards to recognition
    or infer costs from gray scenery, an empty gap or the colour of a card.
    """
    left, top, rgb = _badge_region(image, wide=wide)
    r, g, b = rgb.transpose(2, 0, 1)
    gray = (abs(r-g) < 10) & (abs(b-g) < 10) & (abs(r-b) < 10) & (g > 120) & (g < 230)
    _, _, boxes, _ = cv2.connectedComponentsWithStats(gray.astype(np.uint8))
    centers = []
    for x, y, w, h, area in boxes[1:]:
        if not (.032 * image.height <= w <= .046 * image.height and .9*w <= h <= 1.1*w
                and .46*w*h <= area <= .78*w*h):
            continue
        mid = rgb[y+h//4:y+3*h//4, x+w//4:x+3*w//4]
        red, green, blue = mid.transpose(2, 0, 1)
        light = (red > 215) & (blue > 160) & (red-blue > 15) & (green > blue)
        dark = (red > 55) & (red < 130) & (red-blue > 16) & (green > blue)
        if light.mean() >= .04 and dark.mean() >= .10:
            centers.append((int(left + x + w/2), int(top + y + h/2)))
    return sorted(centers)


def red_badge_centers(image, *, allow_orange=False, saturated_only=False, wide=False):
    height = image.height
    left, top, rgb = _badge_region(image, wide=wide)
    r, g, b = rgb.transpose(2, 0, 1)
    red = (r > 160) & (r - g > 65) & (r - b > 70)
    if saturated_only:
        # An adjacent orange banner can merge with an existing badge. A
        # stronger red mask separates it without relaxing shape/digit checks.
        red &= (r - g > 110) & (r - b > 110)
    _, _, boxes, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    centers = []
    for x, y, w, h, area in boxes[1:]:
        # A compact, nearly round red surround with light text in its middle.
        if not (.035 * height <= w <= .052 * height and .9 * w <= h <= 1.1 * w
                and .5 * w * h <= area <= .8 * w * h):
            continue
        middle = rgb[y+h//4:y+3*h//4, x+w//4:x+3*w//4]
        white = (middle.min(axis=2) > 175).mean() >= .04
        # Orange numerals can locate a title, but are not evidence for
        # adding/removing cards. The hand count check still requires white.
        if white or (allow_orange and ((middle[:, :, 0] > 215) & (middle[:, :, 1] > 110)
                                       & (middle[:, :, 2] < 120)).mean() >= .04):
            centers.append((int(left + x + w/2), int(top + y + h/2)))
    return sorted(centers)


def aligned_badges(image, count):
    """Map only visible badges to a regular, centred fan of the reported size.

    Unpriced or differently coloured cards may leave gaps. Never infer a
    card from a gap, or number the hand just by counting red badges.
    """
    width, height = image.size
    # An orange badge interior can survive even when the numeral is hidden.
    # Require the stricter light-text locator for automatic corrections.
    centers = red_badge_centers(image)
    if not max(3, (count + 1) // 2) <= len(centers) <= count:
        return {}
    xs, ys = zip(*centers)
    pitch = float(np.median(np.diff(xs)))
    if not .11 * height <= pitch <= .19 * height or max(ys) - min(ys) > .11 * height:
        return {}
    # A cost badge is about half a card width left of its title centre.
    middle = width / 2 - .09 * height
    slots = {}
    for x, y in centers:
        position = (x - middle) / pitch + (count - 1) / 2
        index = round(position)
        if not 0 <= index < count or index in slots or abs(position - index) > .15:
            return {}
        slots[index] = (x, y)
    # At least one end must be visible. A lifted title leaves the regular
    # arc even if its horizontal coordinate happens to be near a slot.
    if 0 not in slots and count - 1 not in slots:
        return {}
    for i, (_, y) in slots.items():
        if (i - 1 in slots and i + 1 in slots
                and abs(2 * y - slots[i-1][1] - slots[i+1][1]) > .04 * height):
            return {}
    return slots


def title_panel(image, size, slots, *, include_suffix=False):
    """Label native crops by their original hand index, not their panel row."""
    # Long names on the right of the fan can slope past the normal slot crop.
    right, bottom = (180, 65) if include_suffix else (150, 40)
    width, height = 2 * (right + 27), 2 * (bottom + 35)
    panel = Image.new("RGB", (width + 56, height * len(slots)), "white")
    draw = ImageDraw.Draw(panel)
    boxes = {}
    sx, sy = image.width / size[0], image.height / size[1]
    unit = image.height / 1080
    for row, (index, (x, y)) in enumerate(slots.items()):
        key = f"C{index + 1}"
        box = [round(x*sx - 27*unit), round(y*sy - 35*unit),
               round(x*sx + right*unit), round(y*sy + bottom*unit)]
        if include_suffix and (box[0] < 0 or box[1] < 0 or box[2] > image.width or box[3] > image.height):
            return None, {}
        boxes[key] = box
        crop = image.crop(box).resize((width, height), Image.Resampling.LANCZOS)
        panel.paste(crop, (50, row * height))
        draw.text((5, row * height + 50), key, fill="black", font_size=20)
    data = io.BytesIO()
    panel.save(data, format="PNG")
    return data.getvalue(), boxes
