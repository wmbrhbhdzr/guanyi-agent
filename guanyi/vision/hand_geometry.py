"""Locate STS2 cost badges for same-frame hand crops, without reading costs."""

import io

import cv2
import numpy as np
from PIL import Image, ImageDraw


def red_badge_centers(image, *, allow_orange=False):
    width, height = image.size
    left, top = round(width * .15), round(height * .745)
    rgb = np.asarray(image.crop((left, top, width - left, round(height * .955))), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    red = (r > 160) & (r - g > 65) & (r - b > 70)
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
