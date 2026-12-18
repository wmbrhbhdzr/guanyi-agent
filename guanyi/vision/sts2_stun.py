"""Recognize the rotating pair of stars in one overhead intent crop."""

import cv2
import numpy as np
from PIL import Image, ImageOps


def intent_crop(image, row):
    return ImageOps.contain(image.crop(row["intent_source_box"]), (310, 142), Image.Resampling.LANCZOS)


def _star(mask):
    """Five tips separated by deep notches, independent of the angle of rotation."""
    h, w = mask.shape
    if not (.75*h <= w <= 1.3*h and .32 <= mask.mean() <= .65):
        return False
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if len(contours) != 1:
        return False
    contour = contours[0]
    hull = cv2.convexHull(contour, returnPoints=False)
    area = cv2.contourArea(contour[hull[:, 0]])
    if not area or not .45 <= cv2.contourArea(contour)/area <= .81:
        return False
    # A self-intersecting outline may have non-monotone hull indices.
    order = np.diff(hull[:, 0])
    if not (np.all(order > 0) or np.all(order < 0)):
        return False
    defects = cv2.convexityDefects(contour, hull)
    # OpenCV stores the depth in 1/256 pixel units.
    return defects is not None and np.count_nonzero(defects[:, 0, 3] >= .075*256*max(w, h)) == 5


def stun_icon(crop):
    """Require two separate yellow stars, pale trails and no competing icon or digit."""
    rgb = np.asarray(crop.convert("RGB"), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    yellow = (r > 190) & (g > 170) & (b < 95) & (g-b > 108)
    if yellow.sum() < 60:
        return False
    _, labels, stats, centers = cv2.connectedComponentsWithStats(yellow.astype(np.uint8))
    stars = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 30 or not 10 <= max(w, h) <= 30:
            continue
        if _star(labels[y:y+h, x:x+w] == i):
            stars.append(i)
    if len(stars) != 2:
        return False
    first, second = stars
    sizes = stats[stars, 2:4].max(axis=1)
    scale = sizes.mean()
    mid = centers[stars].mean(axis=0)
    if (min(sizes) < .75*max(sizes) or min(stats[stars, 4]) < .65*max(stats[stars, 4])
            or not .95*scale < np.linalg.norm(centers[first]-centers[second]) < 2.8*scale
            or abs(mid[0]-crop.width/2) > 1.35*scale):
        return False
    # Keep the full width beside the stars, excluding the sprite below.
    top = int(stats[stars, 1].min() - .35*scale)
    end = round((stats[stars, 1]+stats[stars, 3]).max() + .28*scale)
    if top < 0 or end > crop.height:
        return False
    trails = (r >= 120) & (g >= 105) & (b > 65) & (r-b > 12) & (abs(r-g) < 44) & (g-b < 108)
    _, _, boxes, points = cv2.connectedComponentsWithStats(trails[top:end].astype(np.uint8))
    arcs = [point + (0, top) for (_, _, w, h, area), point in zip(boxes[1:], points[1:])
            if .36*scale <= max(w, h) <= 1.4*scale and .025*scale**2 <= area <= .23*scale**2]
    if (len(arcs) != 2 or np.linalg.norm(np.mean(arcs, axis=0)-mid) > .42*scale
            or not .75*scale < np.linalg.norm(arcs[0]-arcs[1]) < 2.6*scale):
        return False
    # Isolated particles are harmless. A sword, number or adjacent glyph is not.
    if ((rgb.min(2) > 175) & (np.ptp(rgb, axis=2) <= 32)).sum() >= 6:
        return False
    foreign = (rgb.max(2) > 150) & ~trails & (labels != first) & (labels != second)
    extra = cv2.connectedComponentsWithStats(foreign[top:end].astype(np.uint8))[2][1:]
    return not any(area >= max(6, .035*scale**2) for area in extra[:, 4])
