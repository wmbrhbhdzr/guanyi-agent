"""The purple summon glyph in one enemy's overhead intent crop."""

import cv2
import numpy as np


def _eyes(mask, brightness):
    """Two enclosed, dark eyes slope inward. The animated upper outline varies."""
    h, w = mask.shape
    # A card or rectangular badge lacks the rounded lower outline.
    if mask[-round(.1*h):].mean() > .73:
        return False
    holes = (~np.pad(mask, 1)).astype(np.uint8)
    _, labels, boxes, centers = cv2.connectedComponentsWithStats(holes)
    # Component 1 is the outside of the silhouette.
    pair = [i for i in range(2, len(boxes)) if boxes[i, 4] >= .009*w*h]
    if len(pair) != 2:
        return False
    left, right = sorted(pair, key=lambda i: centers[i, 0])
    dx, dy = centers[right] - centers[left]
    cx, cy = centers[pair].mean(0) - 1
    if (not .26*w < dx < .53*w or abs(dy) > .08*h
            or not .37*w < cx < .63*w or not .45*h < cy < .78*h
            or min(boxes[pair, 4]) < .55*max(boxes[pair, 4])):
        return False
    for i, direction in ((left, 1), (right, -1)):
        _, _, ew, eh, area = boxes[i]
        if not (.12*w <= ew <= .34*w and .13*h <= eh <= .36*h and .015*w*h < area < .07*w*h):
            return False
        y, x = np.where(labels[1:-1, 1:-1] == i)
        if np.median(brightness[y, x]) > 100 or direction*np.corrcoef(x, y)[0, 1] < .3:
            return False
    return True


def summon_shape(crop):
    """Distinguish a lone face from one needing a check for adjacent icons or digits."""
    rgb = np.asarray(crop.convert("RGB"), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    purple = (b > 110) & (b-r > 23) & (r-g > 15) & (g > 55)
    if purple.sum() < 150:
        return None
    _, labels, boxes, centers = cv2.connectedComponentsWithStats(purple.astype(np.uint8))
    faces = [i for i, (_, _, w, h, area) in enumerate(boxes[1:], 1)
             if 20 <= h <= 52 and .62*h < w < 1.3*h and .46*w*h < area < .86*w*h]
    if len(faces) != 1:
        return None
    face = faces[0]
    x, y, w, h, _ = boxes[face]
    offset = abs(centers[face, 0] - crop.width/2)
    if offset > 1.75*w or x < w or x+2*w > crop.width:
        return None
    brightness = rgb.max(2)
    if not _eyes(labels[y:y+h, x:x+w] == face, brightness[y:y+h, x:x+w]):
        return None
    top, bottom = round(y-.28*h), round(y+1.32*h)
    if top < 0 or bottom > crop.height:
        return None
    if ((rgb.min(2) > 175) & (np.ptp(rgb, axis=2) <= 32)).sum() >= 6:
        return "summon_mixed"
    # Look across the entire icon row, excluding the sprite below. Only
    # small purple bubbles immediately above the face may detach from it.
    other = (brightness > 140) & (labels != face)
    crown = np.s_[top:y+round(.2*h), x:x+w]
    other[crown] &= ~purple[crown]
    extra = cv2.connectedComponentsWithStats(other[top:bottom].astype(np.uint8))[2][1:]
    if any(area >= max(7, .03*w*h) or max(ew, eh) >= .32*h for _, _, ew, eh, area in extra):
        return "summon_mixed"
    return "summon" if offset <= w else None


def summon_icon(crop):
    """Only a lone face is sufficient to validate a non-attacking intent."""
    return summon_shape(crop) == "summon"
