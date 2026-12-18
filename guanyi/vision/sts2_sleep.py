"""The paired gold Z glyphs in one enemy's overhead intent region."""

import cv2
import numpy as np


def _z(mask, *, tilted):
    # The smaller glyph leans left. Straighten it before looking for the
    # horizontal caps and a single descending diagonal between them.
    glyph = mask.astype(np.uint8)
    if tilted:
        glyph = np.pad(glyph, 4)
        h, w = glyph.shape
        matrix = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), -17, 1)
        glyph = cv2.warpAffine(glyph, matrix, (w, h), flags=cv2.INTER_NEAREST)
        x, y, w, h = cv2.boundingRect(glyph)
        glyph = glyph[y:y+h, x:x+w]
    grid = cv2.resize(glyph.astype(np.float32), (12, 12), interpolation=cv2.INTER_AREA)
    caps = np.array([grid[:3].mean(1).max(), grid[-3:].mean(1).max()])
    body = grid[3:9]
    mass = body.sum(1)
    if caps.min() < .72 or mass.min() < 1 or mass.max() > 7:
        return False
    centers = body @ np.arange(12) / mass
    # The short serifs can touch the outer two rows of the middle band.
    return (centers[1] - centers[-2] > (1.5 if tilted else 2.3) and np.max(np.diff(centers[1:-1])) < .6
            and np.abs(centers - np.arange(8, 2, -1)).mean() < 1.15
            and body[1:3, :3].mean() < .16 and body[-3:-1, -3:].mean() < .16)


def sleep_icon(crop):
    """Require two separate Zs of different sizes with no other icon or number."""
    rgb = np.asarray(crop.convert("RGB"), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    gold = (r > 183) & (g > 145) & (b < 160) & (g-b > 40) & (r > g)
    if gold.sum() < 75:
        return False
    _, labels, boxes, centers = cv2.connectedComponentsWithStats(gold.astype(np.uint8))
    candidates = [i for i, (_, _, w, h, area) in enumerate(boxes[1:], 1)
                  if 10 <= h <= 29 and .68*h <= w <= 1.22*h and .27*w*h < area < .69*w*h]
    if len(candidates) != 2:
        return False
    big, small = sorted(candidates, key=lambda i: -boxes[i, 4])
    scale = boxes[big, 3]
    dx, dy = centers[big] - centers[small]
    if (not .25 < boxes[small, 4] / boxes[big, 4] < .7
            or not .52*scale < dx < 1.45*scale or not .52*scale < -dy < 1.45*scale
            or abs(centers[candidates, 0].mean() - crop.width/2) > 1.2*scale):
        return False
    for i in candidates:
        x, y, w, h = boxes[i, :4]
        if not _z(labels[y:y+h, x:x+w] == i, tilted=i == small):
            return False
    top = round(boxes[big, 1] - .4*scale)
    bottom = round(sum(boxes[small, [1, 3]]) + .45*scale)
    if top < 0 or bottom > crop.height or ((rgb.min(2) > 175) & (np.ptp(rgb, axis=2) <= 32)).sum() >= 6:
        return False
    # Include both sides of the symbol to reject compound intentions.
    other = (rgb.max(2) > 155) & (labels != big) & (labels != small)
    extra = cv2.connectedComponentsWithStats(other[top:bottom].astype(np.uint8))[2][1:]
    return not any(area >= max(7, .04*scale**2) for area in extra[:, 4])
