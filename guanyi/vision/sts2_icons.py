"""Match public power sprites against pixels under STS2 combat health bars."""

import base64
import io
import json
import re
import struct
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .hand_geometry import red_badge_centers
from .profiles import ROOT
from .template_cache import gallery_variants


CACHE = ROOT / "data/power-gallery"
BUNDLED = ROOT / "knowledge/visual/sts2"

# Work in 540-pixel-high screen coordinates. Bar locations come from this frame.
HEIGHT = 540
SLOT_PITCH = 24
_COMPACT_SCALE = 1.2
_STATUS_Y = 16
_ENEMY_OFFSET = 13
_MAX_SLOTS = 12
MAX_ERROR = 26
MIN_MARGIN = 9
MIN_BG_GAIN = 15
_STRONG_GAIN = 40

_COARSE_DY, _COARSE_DX = np.mgrid[-2:3:2, -4:5:2].reshape(2, -1)
_FINE_DY, _FINE_DX = np.mgrid[-3:4, -4:5].reshape(2, -1)
_RING_Y, _RING_X = np.mgrid[-10:11, -10:11]
_OUTER_MASK = (np.maximum(np.abs(_RING_Y), np.abs(_RING_X)) >= 9) & (_RING_Y < 7)
_OUTER_Y, _OUTER_X = _RING_Y[_OUTER_MASK], _RING_X[_OUTER_MASK]
# Foreground samples of the largest (20 px) icon fit inside this tile.
_COARSE_RADIUS = 12
_COARSE_CACHE = {}
# A 20 px sprite, its two-pixel background ring and the largest fine shift.
_FINE_RADIUS = 16
_FINE_WIDTH = 2 * _FINE_RADIUS + 1
_FINE_OFFSETS = _FINE_DY * _FINE_WIDTH + _FINE_DX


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
    cache = CACHE / "samples.bin" if stamp and index_file == CACHE / "manifest.json" else None
    rows = gallery_variants(entries, folder, cache, "power-v1", _icon_samples, _pack_samples, _unpack_samples)
    templates = {}
    for entry, variants in rows:
        key = entry["name"] if entry["name"] not in templates else (entry["name"], entry["id"])
        templates[key] = (entry["id"], variants)
    return revision, templates


def _icon_samples(data):
    with Image.open(io.BytesIO(data)) as src:
        return _build_variants(src.convert("RGBA"))


def _pack_samples(stream, variants):
    stream.write(bytes([len(variants)]))
    for y, x, rgb, alpha, by, bx in variants:
        stream.write(struct.pack("<HH", len(y), len(by)))
        stream.write(np.stack((y, x)).astype(np.int8).tobytes())
        stream.write(rgb.astype("<f4", copy=False).tobytes())
        stream.write(alpha.astype("<f4", copy=False).tobytes())
        stream.write(np.stack((by, bx)).astype(np.int8).tobytes())


def _unpack_samples(stream):
    count, = struct.unpack("B", stream.read(1))
    if count > 6:
        raise ValueError("Unexpected icon scale count")
    variants = []
    for _ in range(count):
        n, m = struct.unpack("<HH", stream.read(4))
        if not (16 <= n <= 400 and 8 <= m <= 576):
            raise ValueError("Invalid icon sample count")
        # Restore native-width offsets before adding tile positions.
        y, x = np.frombuffer(stream.read(2*n), np.int8).reshape(2, n).astype(np.intp)
        rgb = np.frombuffer(stream.read(12*n), "<f4").reshape(n, 3)
        alpha = np.frombuffer(stream.read(4*n), "<f4").reshape(n, 1)
        by, bx = np.frombuffer(stream.read(2*m), np.int8).reshape(2, m).astype(np.intp)
        if any(np.abs(coords).max() > 12 for coords in (y, x, by, bx)):
            raise ValueError("Invalid icon sample offset")
        if not (0 <= rgb.min() <= rgb.max() <= 255 and 0 <= alpha.min() <= alpha.max() <= 1):
            raise ValueError("Invalid icon colors")
        variants.append((y, x, rgb, alpha, by, bx))
    return variants


def _templates(index_file=None):
    path = Path(index_file) if index_file is not None else CACHE / "manifest.json"
    _, templates = _load(path, path.stat().st_mtime_ns if path.is_file() else 0)
    return templates


def _fine_index(variants):
    """Cache template geometry and brightness, never the screenshot or its background."""
    r = _FINE_RADIUS
    samples = []
    for variant in variants:
        ys, xs, rgb = variant[:3]
        foreground = (ys + r) * _FINE_WIDTH + xs + r
        if len(variant) == 3:  # Opaque reference without a background ring.
            samples.append((foreground, None, rgb, None))
            continue
        alpha, by, bx = variant[3:]
        ring = (by + r) * _FINE_WIDTH + bx + r
        colors = np.stack([alpha * rgb, alpha * np.minimum(255., rgb + 22.),
                           alpha * np.minimum(255., rgb + 42.)])
        samples.append((foreground, ring, colors, 1. - alpha))
    return samples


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
        items.append((label, rule_id, _fine_index(variants)))
        picks = {min(1, len(variants) - 1), min(4, len(variants) - 1)}
        for vi in sorted(picks):
            coarse_rows.append(variants[vi])
            coarse_owner.append(ti)
    if not coarse_rows:
        return None
    # Variants have different silhouettes. Gather only actual foreground pixels,
    # not the padding of the largest variant (about half the full gallery).
    lengths = np.array([len(v[0]) for v in coarse_rows], dtype=np.intp)
    ys, xs, rgb, alpha = (np.concatenate([v[i] for v in coarse_rows]) for i in range(4))
    r = _COARSE_RADIUS
    indices = ((ys + r) * (2*r + 1) + xs + r).astype(np.intp)
    colors = tuple(alpha * np.minimum(255., rgb + boost) for boost in (0., 36.))
    weights = np.repeat((1. / (lengths * 3.)).astype(np.float32), lengths)
    # Restore the original summation order, including trailing zeros, before ranking.
    width = int(lengths.max())
    slots = np.flatnonzero(np.arange(width) < lengths[:, None])
    layout = (indices, weights, slots, (len(lengths), width))
    built = (items, layout, colors, 1. - alpha, np.asarray(coarse_owner, dtype=np.int32))
    if len(_COARSE_CACHE) >= 2:
        _COARSE_CACHE.clear()
    _COARSE_CACHE[cache_key] = (templates, built)
    return built


def _coarse_errors(px_f, cx, cy, layout, expected):
    """Score both brightness levels against the same compact RGB gather per shift."""
    indices, weights, slots, shape = layout
    best = np.full(shape[0], np.inf, dtype=np.float32)
    padded = np.zeros(shape, dtype=np.float32)
    rgb_sum = np.ones((1, 3), dtype=np.float32)
    references = [color[None, :, :] for color in expected]
    r = _COARSE_RADIUS
    for dy, dx in zip(_COARSE_DY, _COARSE_DX):
        y, x = cy + dy, cx + dx
        tile = px_f[y-r:y+r+1, x-r:x+r+1].reshape(-1, 3)
        samples = tile.take(indices, axis=0)[None, :, :]
        for ref in references:
            # OpenCV treats the last dimension as RGB, not three separate images.
            errors = cv2.transform(cv2.absdiff(samples, ref), rgb_sum)
            padded.ravel()[slots] = errors.ravel() * weights
            np.minimum(best, padded.sum(axis=1), out=best)
    return best


def _background(tile, ring):
    """Per-channel median of a fresh gather; partition never changes the tile."""
    pixels = tile.take(ring, axis=0)
    mid = len(pixels) // 2
    if len(pixels) % 2:
        pixels.partition(mid, axis=0)
        return pixels[mid]
    pixels.partition((mid - 1, mid), axis=0)
    return (pixels[mid - 1] + pixels[mid]) * .5


def _score_template(tile, samples):
    best_err = float("inf")
    best_gain = float("inf")
    for foreground, ring, colors, transparency in samples:
        fg = tile.take(_FINE_OFFSETS[:, None] + foreground, axis=0)
        if ring is None:
            best_err = min(best_err, float(np.abs(fg - colors).mean(axis=(1, 2)).min()))
            continue
        expected = colors + transparency * _background(tile, ring)
        # Score all three brightness levels at once. Refine in the original
        # order: the running best determines which alignments get rechecked.
        errors = np.abs(fg - expected[:, None]).mean(axis=(2, 3))
        for color, errs in zip(colors, errors):
            idx = int(errs.argmin())
            if float(errs[idx]) < best_err + 2.0:
                bg = _background(tile, ring + _FINE_OFFSETS[idx])
                exp2 = color + transparency * bg
                err2 = float(np.abs(fg[idx] - exp2).mean())
                if err2 < best_err:
                    best_err = err2
                    best_gain = float(np.abs(exp2 - bg).mean()) - err2
    return best_err, best_gain


def _shield_bars(pixels, top, bottom):
    """Two parallel light blue strokes, interrupted by the centred HP label.

    Look at both edges, not the amount of blue fill: even a nearly empty
    blocked bar keeps its outline. Coordinates are in the 540-high frame.
    """
    r, g, b = pixels[top:bottom].transpose(2, 0, 1)
    rim = (b-r >= 24) & (g-r >= 19) & (g >= 140) & (r > 104) & (b+10 >= g)
    rim = cv2.morphologyEx(rim.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 12), np.uint8))
    bars = []
    for gap in (6, 5, 7):
        paired = rim[:-gap] & rim[gap:]
        for row in np.flatnonzero(paired.any(axis=1)):
            spans = np.flatnonzero(np.diff(paired[row], prepend=0, append=0)).reshape(-1, 2)
            for (left, a), (b0, right) in zip(spans, spans[1:]):
                if not (14 <= b0-a <= 48 and min(a-left, right-b0) >= 10
                        and abs((a-left)-(right-b0)) <= 19):
                    continue
                # A solid light-blue surface also matches two parallel scans.
                # A real outline has a distinct interior on both sides of the digits.
                middle = rim[row + gap//2]
                if middle[left:a].mean() >= .5 or middle[b0:right].mean() >= .5:
                    continue
                y = int(top+row+gap//2)
                label = pixels[y-5:y+6, a:b0]
                if (label.min(2) >= 176).sum() < 5:
                    continue
                # The shield covers the left cap. The first status sits below it.
                x = int(left) - (7 if left < pixels.shape[1]*.43 else 12)
                if x > 10 and not any(abs(x-bx) < 8 and abs(y-by) < 6 for bx, by, _ in bars):
                    bars.append((x, y, int(right)))
    return bars


def _hp_label_columns(strip, *, anchored):
    """Cream HP digits with a deep red outline, in coordinates of this strip."""
    cream = np.max(np.abs(strip - (255, 246, 226)), axis=2) <= (58 if anchored else 33)
    outline = np.max(np.abs(strip - (144, 0, 0)), axis=2) <= 24
    if cream.sum() < 4 or outline.sum() < 5:
        return None
    near = cv2.dilate(outline.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    columns = np.flatnonzero((cream & near).any(axis=0))
    if anchored and len(columns) < 2:
        return None
    return columns if len(columns) else np.flatnonzero(cream.any(axis=0))


def _separate_fills(strip, left, end, x):
    """Join fill across the label, not across the gap between two labelled bars."""
    if (strip[:, end:x].min(2) >= 165).sum() >= 3:
        return False
    if x - end > 9:
        return True
    # A tiny interruption can just be a crack in one fill. Require a distinct
    # HP label on each side before splitting. Use the same search as below.
    return (_hp_label_columns(strip[:, left:end], anchored=True) is not None
            and _hp_label_columns(strip[:, x:x+165], anchored=True) is not None)


def _exclude_hand_badges(pixels, bars, shields):
    """A curved cost badge edge plus one light digit can resemble a short red HP bar."""
    h = pixels.shape[0]
    if not any(y >= .72*h and end-x <= .055*h for x, y, end in bars):
        return bars
    centers = red_badge_centers(Image.fromarray(pixels.astype(np.uint8)), allow_orange=True)
    radius = .027*h
    return [(x, y, end) for x, y, end in bars if (x, y) in shields or not any(
        abs(y-cy) <= radius and cx-radius <= x <= end <= cx+radius for cx, cy in centers)]


def _short_health_bars(pixels, red, anchors):
    """Check tiny red caps separately so they cannot join or split normal bars."""
    height, width = pixels.shape[:2]
    top, bottom = int(height*.32), int(height*.79)
    components = cv2.connectedComponentsWithStats(red[top:bottom].astype(np.uint8))[2]
    for x, y, w, h, area in components[1:]:
        if not (1 <= w <= 6 and 2 <= h <= 4 and area >= 4 and x > 10):
            continue
        x, y = int(x), int(y) + top + (int(h)-1)//2
        if any(left-10 <= x < right and abs(by-y) < 20 for left, by, right in anchors):
            continue
        # An isolated red speck is not sufficient. Look for a centred HP
        # label with room for the dark empty rail on both sides of it.
        limit = min((left-4 for left, by, _ in anchors if left > x and abs(by-y) <= 6), default=width)
        columns = _hp_label_columns(pixels[y-5:y+7, x:min(x+150, limit)], anchored=True)
        if columns is None:
            continue
        gaps = np.flatnonzero(np.diff(columns) > 14)
        last = int(columns[gaps[0]] if len(gaps) else columns[-1])
        first = int(columns[0])
        span = first + last
        if not (7 <= last-first <= 44 and 54 <= span <= 220 and x+span <= limit):
            continue
        rail = pixels[y:y+2, x:x+span]
        for side in (rail[:, 7:first-3], rail[:, last+4:span-6]):
            if side.shape[1] < 6 or (np.max(np.abs(side - (16, 26, 16)), axis=2) <= 12).mean() < .8:
                break
        else:
            yield x, y, x+span


def _health_bars(pixels, *, anchored=False, shields=None):
    height, width = pixels.shape[:2]
    # The flat red fill is broken by the hp text. Merge collinear runs on either side.
    fill_color = np.array((241, 55, 62), dtype=np.int16)
    red = np.max(np.abs(pixels - fill_color), axis=2) <= (34 if anchored else 18)
    segments = []
    for y in range(int(height*.32), int(height*.79)):
        edges = np.flatnonzero(np.diff(red[y], prepend=False, append=False))
        for x, end in edges.reshape(-1, 2):
            if 5 <= end - x <= 220:
                segments.append((int(x), y, int(end)))
    bars = []
    for x, y, end in sorted(segments):
        # Work from the nearest run. Once a boundary is proven, never bridge
        # back over that bar using its label as evidence to join an older one.
        nearby = reversed(bars) if anchored else bars
        bar = next((b for b in nearby if abs(y - b[1]) <= 4 and x - b[2] <= 56), None)
        if bar is None or (anchored and x - bar[2] >= 3
                           and _separate_fills(pixels[y-5:y+6], bar[0], bar[2], x)):
            bars.append([x, y, end, y])
            continue
        bar[1] = min(bar[1], y)
        bar[2] = max(bar[2], end)
        bar[3] = max(bar[3], y)
    candidates = [
        (x, top, end, bottom)
        for x, top, end, bottom in bars
        if top < bottom and bottom - top <= (3 if anchored else 6) and x > 10 and end < width - 4
    ]
    anchors = _shield_bars(pixels, int(height*.32), int(height*.79)) if anchored else []
    blue = {(x, y) for x, y, _ in anchors}
    if shields is not None:
        shields.update(blue)
    for x, top, end, bottom in candidates:
        y = (top + bottom) // 2
        if anchored and any(left-10 <= x <= right and abs(by-y) < 20 for left, by, right in anchors):
            continue  # e.g. a red status icon below a blue bar
        next_x = min(
            (ox - 4 for ox, otop, _, obot in candidates if ox > (end if anchored else x) and abs((otop + obot) // 2 - y) <= (6 if anchored else 18)),
            default=width,
        )
        search_r = min(width, max(end, min(next_x, x + 165)))
        if search_r <= x:
            continue
        label = pixels[max(0, top-5):bottom+6, x:search_r]
        columns = _hp_label_columns(label, anchored=anchored)
        if columns is not None:
            gaps = np.flatnonzero(np.diff(columns) > 14)
            cluster = columns[:gaps[0] + 1] if len(gaps) else columns
            # HP text is centered on the full bar, including the empty part.
            bar_end = min(next_x, max(end, round(x + float(cluster[0] + cluster[-1]))))
            anchors.append((x, y, bar_end))
    if anchored:
        anchors.extend(_short_health_bars(pixels, red, anchors))
        anchors = _exclude_hand_badges(pixels, anchors, blue)
    return sorted(anchors)


def _label_height(pixels, bar):
    x, y, right = bar
    r, g, b = pixels[y-10:y+11, x:right].transpose(2, 0, 1)
    outline = (r >= 104) & (r < 195) & (g <= 36) & (b < 45)
    rows = np.flatnonzero(outline.sum(axis=1) > 2)
    return int(rows[-1] - rows[0] + 1) if len(rows) >= 8 else 0


def _compact_layout(pixels, bars):
    """HP text scales with the combat sprites; HUD and screen height do not."""
    heights = [h for bar in bars if (h := _label_height(pixels, bar))]
    return len(heights) >= 2 and np.median(heights) <= 12


def _refine_alignment(source, size, cx, cy, scores, *, candidate=0):
    """Recheck a borderline foreground match on the same frame before downsampling."""
    err, gain, _, _, samples = scores[candidate]
    if gain < _STRONG_GAIN or err > MAX_ERROR + MIN_MARGIN or scores[0][0] >= scores[1][0]:
        return None
    # Only a background-like leader permits reconsidering the second result.
    # A tie among plausible foreground identities must still remain unknown.
    if candidate and (scores[0][1] >= 0 or (len(scores) > 2 and scores[2][0] <= err)):
        return None
    sx, sy = source.width / size[0], source.height / size[1]
    if min(sx, sy) <= 1:
        return None
    # A thin stroke may fall between samples on the working grid.
    # Try the eight neighbouring thirds of a pixel on one template only.
    best, chosen = err, None
    for dy in (-1/3, 0, 1/3):
        for dx in (-1/3, 0, 1/3):
            if not dx and not dy:
                continue
            x, y = cx - _FINE_RADIUS + dx, cy - _FINE_RADIUS + dy
            if x < 0 or y < 0 or x + _FINE_WIDTH > size[0] or y + _FINE_WIDTH > size[1]:
                continue
            box = (x*sx, y*sy, (x+_FINE_WIDTH)*sx, (y+_FINE_WIDTH)*sy)
            patch = source.resize((_FINE_WIDTH, _FINE_WIDTH), Image.Resampling.LANCZOS, box=box)
            tile = np.asarray(patch, dtype=np.float32).reshape(-1, 3)
            error, contrast = _score_template(tile, samples)
            if error < best and contrast >= _STRONG_GAIN:
                best, chosen = error, tile
    # Retrying the runner-up requires twice the ordinary precision and
    # at least a 50% error drop. All rivals, including the original winner,
    # still have to lose on both the old grid and the exact same new pixels.
    runner = scores[1 - candidate][0]
    limit = min(MAX_ERROR / 2, err / 2) if candidate else min(MAX_ERROR, .75 * err)
    if chosen is None or best > limit or runner - best < MIN_MARGIN:
        return None
    for index, (_, _, _, _, other) in enumerate(scores):
        if index == candidate:
            continue
        runner = min(runner, _score_template(chosen, other)[0])
        if runner - best < MIN_MARGIN:
            return None
    return best, runner - best


def _above_counter(samples):
    """Keep enough independent template samples above an overlapping counter."""
    for fg, ring, colors, transparency in samples:
        if ring is None:
            continue
        keep = fg // _FINE_WIDTH < _FINE_RADIUS - 1
        if keep.sum() >= 12:
            yield fg[keep], ring, colors[:, keep], transparency[keep]


def _match(pixels, cx, cy, templates, *, px_f=None, anchored=False, source=None):
    # Search alignment and size independently for each candidate icon.
    r = _FINE_RADIUS
    if cx < r or cx + r >= pixels.shape[1] or cy < r or cy + r >= pixels.shape[0]:
        return None
    if px_f is None:
        px_f = pixels.astype(np.float32, copy=False)
    tile = px_f[cy-r:cy+r+1, cx-r:cx+r+1].reshape(-1, 3)
    coarse = _coarse_index(templates) if len(templates) > 32 else None
    scores = []
    if coarse is not None:
        items, layout, colors, transparency, owner_arr = coarse
        bg_est = np.median(px_f[cy + _OUTER_Y, cx + _OUTER_X], axis=0)
        background = transparency * bg_est
        expected = tuple(color + background for color in colors)
        row_errs = _coarse_errors(px_f, cx, cy, layout, expected)
        t_errs = np.full(len(items), 999.0, dtype=np.float32)
        np.minimum.at(t_errs, owner_arr, row_errs)
        top_k = min(24, len(items))
        cand_idx = np.argpartition(t_errs, top_k - 1)[:top_k] if top_k < len(items) else range(len(items))
        candidates = (items[int(idx_t)] for idx_t in cand_idx)
    else:
        candidates = ((key[0] if isinstance(key, tuple) else key, rule_id, _fine_index(variants))
                      for key, (rule_id, variants) in templates.items())
    for label, rule_id, samples in candidates:
        best, gain = _score_template(tile, samples)
        scores.append((best, gain, label, rule_id, samples))
    scores.sort(key=lambda score: score[:4])
    if len(scores) < 2:
        return None
    err, gain, name, rule_id, _ = scores[0]
    margin = scores[1][0] - err
    accept = err <= MAX_ERROR and margin >= MIN_MARGIN and gain >= MIN_BG_GAIN
    if anchored and gain >= _STRONG_GAIN and margin >= 4 and margin >= .20 * err:
        # A high contrast icon must beat its runner by both an absolute and
        # relative margin. Never accept a tie or a background-coloured patch.
        accept |= err <= MAX_ERROR or (err <= 28 and margin >= MIN_MARGIN and scores[1][1] < 0)
    extra = {}
    if not accept and source is not None:
        candidate = 1 if gain < 0 else 0
        refined = _refine_alignment(source, (pixels.shape[1], pixels.shape[0]), cx, cy, scores,
                                    candidate=candidate)
        # A wide red counter can hide the lower half. The background can
        # rank on either side of the real sprite, but cannot be a rival glyph.
        if (not refined and scores[1-candidate][1] < 0
                and scores[candidate][1] >= _STRONG_GAIN and scores[candidate][0] <= MAX_ERROR):
            r, g, b = pixels[cy:cy+9, cx-5:cx+10].transpose(2, 0, 1)
            ink = (r > 115) & (r-g > 45) & (r-b > 40)
            if ink.any(0).sum() >= 8 and ink.any(1).sum() >= 5:
                upper = [(*s[:4], list(_above_counter(s[4])) or s[4]) for s in scores]
                refined = _refine_alignment(source, (pixels.shape[1], pixels.shape[0]), cx, cy, upper,
                                            candidate=candidate)
                if refined and refined[0] <= MAX_ERROR / 2:
                    extra["counter_overlap"] = True
                else:
                    refined = None
        if refined:
            if candidate:
                err, _, name, rule_id, _ = scores[candidate]
                extra["background_rejected"] = True
                margin = -margin
            extra.update(initial_error=round(err, 2), initial_margin=round(margin, 2))
            err, margin = refined
            accept = True
    if accept:
        if anchored and name == "Temporary Strength":
            name = "临时力量"
        return {"name": name, "id": rule_id, "error": round(err, 2), "margin": round(margin, 2), **extra}
    return None


def _looks_empty(pixels, cx, cy):
    """Only accept a quiet slot centre with no bright counter in view."""
    if cx-6 < 0 or cy-6 < 0 or cx+18 > pixels.shape[1] or cy+15 > pixels.shape[0]:
        return False
    centre = pixels[cy-6:cy+7, cx-6:cx+7]
    counter = pixels[cy+2:cy+15, cx+4:cx+18]
    return np.ptp(centre, axis=(0, 1)).max() <= 32 and counter.min(axis=2).max() < 90


def match_status_icons(frame, index_file=None, *, anchored=False, align_rows=False):
    """Share bar geometry without opting the default into all precision heuristics."""
    if index_file is None:
        templates = _templates()
        manifest_path = CACHE / "manifest.json"
        revision = _load(manifest_path, manifest_path.stat().st_mtime_ns)[0] if manifest_path.is_file() else "bundled"
    else:
        path = Path(index_file)
        revision, templates = _load(path, path.stat().st_mtime_ns if path.is_file() else 0)
    with frame.submitted_image() as im:
        width, height = im.size
        scale = height / HEIGHT
        result = {
            "method": "sts2-power-template-v3" if anchored else "sts2-power-template-v2",
            "revision": revision,
            "gallery_size": len(templates),
            "rows": [],
        }
        # Skip small/portrait crops that do not contain the normal combat layout.
        if height < 480 or not 1.4 <= width/height <= 2.5:
            return result
        pixels = np.asarray(im.resize((round(width/scale), HEIGHT),
                            Image.Resampling.LANCZOS)).astype(np.int16)
        shields = set()
        align_rows = anchored or align_rows
        if align_rows:
            result["aligned_rows"] = True
        bars = _health_bars(pixels, anchored=align_rows, shields=shields)
        # A small player label plus a single enemy is not enough to change
        # the ordinary icon pitch. Confirm the crowded layout on the enemy side.
        crowded = sum(x >= pixels.shape[1] * .43 for x, _, _ in bars) >= 2
        compact = align_rows and (anchored or crowded) and _compact_layout(pixels, bars)
        if compact:
            # Sample the original frame once at the icon template scale.
            factor = _COMPACT_SCALE
            result["icon_scale"] = factor
            scale /= factor
            pixels = np.asarray(im.resize((round(width/scale), round(height/scale)),
                                Image.Resampling.LANCZOS)).astype(np.int16)
            bars = [tuple(round(coord * factor) for coord in bar) for bar in bars]
            shields = {(round(x*factor), round(y*factor)) for x, y in shields}
        _match_rows(result, im, pixels, scale, bars, shields, templates, anchored)
    return result


def _foreground(tile):
    bg = np.median(tile, axis=(0, 1))
    return (tile.max(2) > 118) & ((tile - bg).max(2) > 50)


def _row_offset(pixels, cx, cy, slots):
    """Estimate the common horizontal displacement of a continuous foreground strip."""
    offsets = []
    half = SLOT_PITCH // 2
    for slot in range(slots):
        mid = cx + SLOT_PITCH * slot
        tile = pixels[cy-10:cy+9, mid-half:mid+half]
        if tile.shape[:2] != (19, SLOT_PITCH):
            break
        columns = np.nonzero(_foreground(tile))[1]
        if len(columns) < 2 * SLOT_PITCH:  # At least two rows worth of foreground.
            break
        offsets.append(float(columns.mean()) - half)
    # Two foreground patches may justify a small translation on the same
    # grid, but never a change of pitch without a third independent icon.
    if len(offsets) >= 2:
        return len(offsets), round(np.clip(np.median(offsets), -4, 4))
    return 0, 0


def _consistent_strip(before, after, unit):
    """Require independent, consecutive names and keep all previously matched identities."""
    if len(after) == 2:
        # A short strip needs a reliable first anchor, a blank third slot
        # (checked by the caller), and two strong hits after recentering.
        if (len(before) != 1 or before[0]["slot"] != 0 or before[0]["id"] != after[0]["id"]
                or any(h["error"] > .75 * MAX_ERROR or h["margin"] < MIN_MARGIN
                       for h in [*before, *after])):
            return False
    elif len(after) < max(3, len(before) + 1):
        return False
    if len({h["id"] for h in after}) != len(after):
        return False
    if any(h["slot"] != i for i, h in enumerate(after)):
        return False
    if any(h["error"] > MAX_ERROR or h["margin"] < MIN_MARGIN for h in after):
        return False
    # A spacing change may move a known identity by one slot, but never across
    # a different identity or away from its physical icon on the screenshot.
    position = {h["id"]: i for i, h in enumerate(after)}
    last_slot = -1
    for hit in before:
        slot = position.get(hit["id"], -1)
        if slot <= last_slot or abs(slot - hit["slot"]) > 1:
            return False
        if abs(hit["center"][0] - after[slot]["center"][0]) > unit * SLOT_PITCH / 2:
            return False
        last_slot = slot
    return True


def _row_grid(grids, image, factor):
    if factor not in grids:
        if image.height < HEIGHT * factor:
            return None
        scale = image.height / HEIGHT / factor
        pixels = np.asarray(image.resize((round(image.width / scale), round(image.height / scale)),
                                         Image.Resampling.LANCZOS)).astype(np.int16)
        grids[factor] = (pixels, pixels.astype(np.float32))
    return grids[factor]


def _edge_strip(row, grids, image, templates, right, default, previous):
    """An unmatched strip can start across the left cap instead of inside it."""
    if row["owner"] != "enemy" or row["blue_rim"] or 0 in row["quiet_slots"]:
        return
    ax, ay = row["anchor"]
    scale = image.height / HEIGHT / default
    x, y = round(ax / scale), round(ay / scale)
    pixels = grids[default][0]
    # Avoid a second grid for bare bars or a mark wholly inside a normal slot.
    half = SLOT_PITCH // 2
    if x < half:
        return
    left = pixels[y+5:y+23, x-half:x]
    if left.shape[:2] != (18, half) or _foreground(left).sum() < half:
        return
    # A neighbour may have already claimed the same physical icon. Do not
    # transfer it to this row or count it twice, even across different scales.
    if any(abs(hit["center"][0] - ax) < half * scale
           and abs(hit["center"][1] - ay - _STATUS_Y * scale) < half * scale
           for other in previous for hit in other["matches"]):
        return
    factor = default
    if default == 1 and 0 < _label_height(pixels, (x, y, round(row["span"][1] / scale))) <= 12:
        factor = _COMPACT_SCALE
    grid = _row_grid(grids, image, factor)
    if grid is None:
        return
    pixels, px_f = grid
    scale = image.height / HEIGHT / factor
    x, y = round(ax / scale), round(ay / scale)
    # Centre each box on its own visible foreground. Validate the *whole*
    # sequence at a single pitch; don't combine guesses across grids.
    found = []
    first = None
    for slot in range(_MAX_SLOTS):
        # One 20 px sprite centred near the cap, plus its gap to the next.
        start = x + slot * SLOT_PITCH - 10
        if start < 0 or start + SLOT_PITCH > right / scale:
            return
        tile = pixels[y+5:y+25, start:start+SLOT_PITCH]
        if tile.shape[:2] != (20, SLOT_PITCH):
            return
        by, bx = np.where(_foreground(tile))
        # A few bright pixels confined to the top rim can be the HP label,
        # not the start of another status. Never skip a gap to add a later icon.
        if not len(bx) or by.max() < 3:
            break
        if len(bx) < 2 * SLOT_PITCH or np.ptp(bx) < half or np.ptp(by) < half:
            return
        cx, cy = round(start + float(bx.mean())), round(y + 5 + float(by.mean()))
        if first is None:
            if bx.min() == 0 or not start + bx.min() < x < start + bx.max() or abs(cx - x) > half // 2:
                return
            first = cx
        elif abs(cx - first - slot * SLOT_PITCH) > 3:
            return
        if cx + half > right / scale:
            return
        hit = _match(pixels, cx, cy, templates, px_f=px_f, source=image)
        if not hit or hit["error"] > MAX_ERROR * .75 or hit["margin"] < MIN_MARGIN:
            return
        found.append({**hit, "slot": slot, "center": [round(cx*scale), round(cy*scale)]})
    if found and len({h["id"] for h in found}) == len(found):
        row.update(matches=found, quiet_slots=[], icon_scale=factor,
                   realignment={"offset": first - x - _ENEMY_OFFSET, "prior_slots": [], "edge": True})


def _dim_strip(row, pixels, image, templates, cx, cy, slots, dx, scale):
    """The name under a hovered enemy may fade its icons and resemble another icon."""
    hits = row["matches"]
    if row["owner"] != "enemy" or abs(dx) != 4:
        return
    offset = dx + (2 if dx > 0 else -2)
    sx, sy = image.width / pixels.shape[1], image.height / pixels.shape[0]
    found = []
    for slot in range(slots):
        mid = cx + offset + slot*SLOT_PITCH
        tile = pixels[cy-9:cy+9, mid-10:mid+10]
        if (tile.shape[:2] != (18, 20) or _foreground(tile).sum() < 2*SLOT_PITCH
                or not 125 <= np.percentile(tile.max(2), 97) <= 205):
            return
        radius = _FINE_RADIUS + 4
        size = 2*radius+1
        if mid < radius or cy < radius or mid+radius >= pixels.shape[1] or cy+radius >= pixels.shape[0]:
            return
        box = ((mid-radius)*sx, (cy-radius)*sy, (mid+radius+1)*sx, (cy+radius+1)*sy)
        patch = image.resize((round(size*sx), round(size*sy)), Image.Resampling.LANCZOS, box=box)
        # Require two independent brightness settings to agree for every
        # visible slot. No borrowing identities or counters from another frame.
        matches = []
        for gain in (2.1, 2.2):
            brighter = patch.point(lambda v: min(255, round(v*gain)))
            grid = np.asarray(brighter.resize((size, size), Image.Resampling.LANCZOS), dtype=np.int16)
            hit = _match(grid, radius, radius, templates, source=brighter)
            if not hit or hit["error"] > .60*MAX_ERROR or hit["margin"] < MIN_MARGIN:
                return
            matches.append(hit)
        if matches[0]["id"] != matches[1]["id"]:
            return
        found.append({**matches[0], "slot": slot, "center": [round(mid*scale), round(cy*scale)]})
    if len({hit["id"] for hit in found}) == slots:
        row.update(matches=found, quiet_slots=[],
                   realignment={"offset": offset, "prior_slots": [h["slot"] for h in hits], "dim": True})


def _realign_strip(row, grids, image, templates, right, default):
    """Resample a continuous row as a whole. Never merge individual guesses."""
    hits = row["matches"]
    if 0 in row["quiet_slots"] or 1 in row["quiet_slots"]:
        return
    ax, ay = row["anchor"]
    for factor in (default, _COMPACT_SCALE if default == 1 else 1):
        scale = image.height / HEIGHT / factor
        cx = round(ax / scale) + (7 if row["owner"] == "player" else _ENEMY_OFFSET)
        cy = round(ay / scale) + _STATUS_Y
        limit = min(_MAX_SLOTS, int((right / scale - cx - SLOT_PITCH // 2) // SLOT_PITCH) + 1)
        if limit < 3:
            return
        grid = _row_grid(grids, image, factor)
        if grid is None:
            return
        pixels, px_f = grid
        slots, dx = _row_offset(pixels, cx, cy, limit)
        if factor == default and slots >= 2 and (not hits or hits[0]["slot"] > slots):
            _dim_strip(row, pixels, image, templates, cx, cy, slots, dx, scale)
            if row.get("realignment"):
                return
        if factor == default and (slots < 2 or len(hits) >= slots):
            return
        if slots == 2:
            if factor != default or len(hits) != 1 or hits[0]["slot"] != 0 or not dx:
                return
            if 2 not in row["quiet_slots"]:
                # A dim particle can change the local background range.
                # A real third glyph or a counter must still prevent the retry.
                third = cx + 2*SLOT_PITCH
                patch = pixels[cy-8:cy+16, third-10:third+18]
                if patch.shape[:2] != (24, 28) or patch.max() >= 110:
                    return
        if slots <= len(hits):
            continue
        # A clipped foreground offset on a short strip can leave a thin
        # second icon outside the fine search. Move both icons together by
        # one more coarse grid step, keeping the same strong identity checks.
        grids_to_try = [(dx, SLOT_PITCH)] if dx or factor != default else []
        if slots == 2 and abs(dx) == 4:
            grids_to_try.append((dx + (2 if dx > 0 else -2), SLOT_PITCH))
        # A wide first counter biases the row centroid. Anchor on the
        # verified first sprite and estimate spacing from the last one.
        anchors = {0: hits[0]} if factor == default and hits and hits[0]["slot"] == 0 else {}
        if factor == default and not hits and dx:
            anchors[dx] = _match(pixels, cx+dx, cy, templates, px_f=px_f, source=image)
        # A small pitch error can accumulate past the search radius at the
        # final icon. Only respace an otherwise consecutive strip, and still
        # require every identity to agree under the new grid.
        prefix = (slots >= 3 and factor == default
                  and [hit["slot"] for hit in hits] == list(range(slots-1)))
        for shift, first in anchors.items():
            if first and (first.get("counter_overlap") or prefix):
                end = cx + (slots-1)*SLOT_PITCH
                half = SLOT_PITCH // 2
                columns = np.nonzero(_foreground(pixels[cy-10:cy+9, end-half:end+half]))[1]
                spacing = SLOT_PITCH + round((columns.mean()-half-shift)/(slots-1))
                if spacing < SLOT_PITCH:
                    grids_to_try.insert(0, (shift, max(round(SLOT_PITCH/_COMPACT_SCALE), spacing)))
        for offset, pitch in grids_to_try:
            found = []
            for slot in range(slots):
                mid = cx + offset + pitch * slot
                hit = (anchors[offset] if not slot and offset in anchors else
                       _match(pixels, mid, cy, templates, px_f=px_f, source=image))
                if not hit or mid + SLOT_PITCH // 2 > right / scale:
                    break
                found.append({**hit, "slot": slot, "center": [round(mid*scale), round(cy*scale)]})
            if len(found) == slots and _consistent_strip(hits, found, scale):
                # Do not reuse empty-slot evidence from the abandoned grid.
                row.update(matches=found, quiet_slots=[], icon_scale=factor,
                           realignment={"offset": offset, "prior_slots": [h["slot"] for h in hits]})
                if pitch != SLOT_PITCH:
                    row["realignment"]["pitch"] = pitch
                return
        if slots == 2:
            return


def _match_rows(result, image, pixels, scale, bars, shields, templates, anchored):
    # Legacy unaligned replays keep the original single-grid search.
    source = image if result.get("aligned_rows") else None
    compact = "icon_scale" in result
    px_f = pixels.astype(np.float32)
    default = result.get("icon_scale", 1)
    grids = {default: (pixels, px_f)}
    mid = pixels.shape[1] * .43
    for owner, anchors in (("player", [b for b in bars if b[0] < mid]),
                           ("enemy", [b for b in bars if b[0] >= mid])):
        if owner == "player" and len(anchors) != 1:
            continue
        for index, (x, y, bar_end) in enumerate(anchors):
            shielded = (x, y) in shields
            matches = []
            quiet_slots = []
            # A lower neighbour's body can overlap the current status strip
            # even if the HP labels themselves are on different baselines.
            below = _STATUS_Y + SLOT_PITCH if source is not None else 22
            right = min((ox for ox, oy, _ in bars if x < ox and -22 < oy-y < below), default=pixels.shape[1])
            for slot in range(_MAX_SLOTS):
                cx = x + (7 if owner == "player" else _ENEMY_OFFSET) + SLOT_PITCH*slot
                cy = y + _STATUS_Y
                if right <= cx + 8:
                    break
                wide = pixels[max(0, cy-10):cy+11, max(0, cx-10):cx+11]
                if wide.size and np.ptp(wide, axis=(0, 1)).max() <= 32 and _looks_empty(pixels, cx, cy):
                    quiet_slots.append(slot)
                    continue
                hit = _match(pixels, cx, cy, templates, px_f=px_f, anchored=anchored or shielded or compact,
                             source=source)
                if hit:
                    matches.append({**hit, "slot":slot, "center":[round(cx*scale), round(cy*scale)]})
                elif _looks_empty(pixels, cx, cy) or (anchored and wide.shape[:2] == (21, 21)
                                                      and wide[4:19].max() < 85):
                    quiet_slots.append(slot)
            result["rows"].append({"owner":owner, "index":index, "anchor":[round(x*scale), round(y*scale)],
                                   "span":[round(x*scale), round(bar_end*scale)],
                                   "matches":matches, "quiet_slots":quiet_slots})
            if result.get("aligned_rows"):
                row = result["rows"][-1]
                row["blue_rim"] = shielded
                _realign_strip(row, grids, image, templates, right * scale, default)
                if not row["matches"]:
                    _edge_strip(row, grids, image, templates, right * scale, default, result["rows"][:-1])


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
        # On a dark, empty row a neighbouring row may have been copied in full.
        # Require both the same ordered identities elsewhere and quiet local slots.
        if (gallery.get("method") == "sts2-power-template-v3" and not hits and statuses
                and row["owner"] == "enemy" and set(range(len(statuses))) <= set(row["quiet_slots"])
                and all(s.get("name") and not s.get("source") and not s.get("description") for s in statuses)):
            labels = list(enumerate(s["name"] for s in statuses))
            if any(other["owner"] == "enemy" and labels == [(h["slot"], h["name"]) for h in other["matches"]]
                   for other in gallery["rows"]):
                row["discarded_copied_slots"] = list(range(len(statuses)))
                owner["statuses"] = []
                continue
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
        # Compare the raw names before clearing unmatched identities below.
        # A trailing unknown icon need not erase the counts of a complete,
        # explicitly named prefix. Never transfer a number between slots.
        prefix_aligned = (len(statuses) > len(hits) >= 2
                          and all(h["slot"] == i and statuses[i].get("name") == h["name"]
                                  for i, h in enumerate(hits))
                          and all(i not in row.get("quiet_slots", []) and s.get("name") is None
                                  for i, s in enumerate(statuses[len(hits):], len(hits))))
        for slot, status in enumerate(owner.get("statuses") or []):
            if slot not in matched_slots and status.get("source") not in ("tooltip", "both"):
                # A known icon transcribed in the wrong position must not leave
                # its number behind on the adjacent, unidentified icon.
                if (gallery.get("method") == "sts2-power-template-v3" and hits
                        and len(statuses) <= hits[-1]["slot"]
                        and any(status.get("name") == hit["name"] for hit in hits)):
                    status["amount"] = None
                status["name"] = None
        if not hits:
            continue
        statuses = owner.get("statuses") or []
        # A model can omit icons. Only carry over a count on compatible aligned rows.
        aligned = prefix_aligned or len(statuses) == hits[-1]["slot"] + 1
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


def clear_resolved_status_notes(observation, gallery):
    """Only discard obsolete name warnings backed by the matching strip."""
    player = [row for row in gallery["rows"] if row["owner"] == "player"]
    if len(player) == 1 and not observation.get("tooltips"):
        statuses = observation["player"].get("statuses") or []
        hits = player[0].get("matches", [])
        if hits and len(hits) == len(statuses) and all(hit.get("applied") and hit["slot"] == i
                and hit["name"] == statuses[i].get("name") for i, hit in enumerate(hits)):
            def resolved_player(note):
                m = re.fullmatch(r"玩家血条下第([1-9]\d?)个图标名称未匹配，仅记录可见数值(-?\d+)。?", note)
                return m and int(m[1]) <= len(hits) and statuses[int(m[1])-1].get("amount") == int(m[2])

            observation["uncertainties"] = [n for n in observation.get("uncertainties", []) if not resolved_player(n)]
    enemies = observation.get("enemies") or []
    rows = [r for r in gallery["rows"] if r["owner"] == "enemy"]
    if (len(enemies) != 1 or len(rows) != 1 or observation.get("tooltips")
            or gallery.get("enemy_alignment") == "ambiguous"):
        return
    statuses = enemies[0].get("statuses") or []
    hits = rows[0]["matches"]
    if (len(statuses) != len(hits) or len(hits) < 2
            or not all(hit.get("applied") and hit["slot"] == i and hit["name"] == statuses[i].get("name")
                       for i, hit in enumerate(hits))):
        return

    def resolved(note):
        single = re.fullmatch(r"敌人第([一二三四五六七八九十])个状态图标名称未知"
                              r"(?:，仅(?:记录可见数值|可见数值|可见[^，。；\d]{0,10}图标及数字)(\d+))?。?", note)
        if single:
            i = "一二三四五六七八九十".index(single[1])
            return i < len(statuses) and (not single[2] or str(statuses[i].get("amount")) == single[2])
        if len(hits) == 2:
            pair = re.fullmatch(r"敌人血条下[两二]个状态图标(?:的具体)?名称无法确[定认]；"
                                r"左侧图标旁可见数字(-?\d+)，右侧图标旁可见数字(-?\d+)。?", note)
            if pair:
                return all(status.get("amount") == int(value) for status, value in zip(statuses, pair.groups()))
            shape = r"为[红黄蓝绿紫白黑橙金]色[\u4e00-\u9fff]{1,8}图标"
            if re.fullmatch(rf"敌人血条下[两二]个状态图标(?:的具体)?名称无法确[定认]；左侧{shape}，右侧{shape}。?", note):
                return True
        group = re.fullmatch(r"敌人血条下([两二三四五六七八九十])个状态图标(?:的具体)?名称"
                             r"(?:未显示，无法确认|无法从画面确认|无法确[定认])(?:，仅记录可见数值([\d、]*))?。?", note)
        if group and "一二三四五六七八九十".index(group[1].replace("两", "二"))+1 == len(hits):
            return not group[2] or group[2] == "、".join(str(s.get("amount")) for s in statuses)
        return False

    observation["uncertainties"] = [n for n in observation["uncertainties"] if not resolved(n)]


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
    rows = [r for r in gallery["rows"] if r["matches"] or r.get("blue_rim")]
    if not rows:
        return []
    with frame.native_image() as image:
        scale = image.height / HEIGHT
        sx, sy = image.width / frame.size[0], image.height / frame.size[1]
        strips = []
        for row in rows:
            x, y = round(row["anchor"][0]*sx/scale), round(row["anchor"][1]*sy/scale)
            last_x = row["matches"][-1]["center"][0]*sx / scale if row["matches"] else x
            right = max(x+108, last_x+20)
            left = x-5
            if gallery.get("aligned_rows") or gallery.get("method") == "sts2-power-template-v3":
                left = x-19  # include any shield and its count, not only the HP fraction
                right = max(right, min(row["span"][1]*sx/scale+3, x+170))
                for other in gallery["rows"]:
                    ox, oy = other["anchor"]
                    if ox > row["anchor"][0] and abs(oy*sy/scale-y) < 32:
                        right = min(right, ox*sx/scale-5)
            box = (max(0, round(left*scale)), max(0, round((y-9)*scale)),
                   min(image.width, round(right*scale)),
                   min(image.height, round((y+31)*scale)))
            crop = image.crop(box)
            strips.append(crop.resize((round(3*crop.width/scale), round(3*crop.height/scale)),
                                      Image.Resampling.LANCZOS))
        # Keep the energy fraction separate from small enemy attack counts.
        energy = None
        if any(row.get("blue_rim") and row["owner"] == "player" for row in rows):
            energy = image.crop((0, round(.735*image.height), round(.24*image.height), round(.89*image.height)))
            energy.thumbnail((220, 130), Image.Resampling.LANCZOS)
    top = energy.height if energy else 0
    panel = Image.new("RGB", (40+max(s.width for s in strips), top+sum(s.height for s in strips)), "white")
    draw = ImageDraw.Draw(panel)
    if energy:
        draw.text((4, 10), "ENERGY", fill="black")
        panel.paste(energy, (45, 0))
    for row, strip in zip(rows, strips):
        draw.text((4, top+8), "P" if row["owner"] == "player" else f'E{row["index"]+1}', fill="black")
        panel.paste(strip, (40, top))
        top += strip.height
    data = io.BytesIO()
    panel.save(data, format="PNG")
    hint = "同一截图血条和状态栏的放大图。P=玩家，E=从左到右的敌人。每条敌人血条只算一个敌人。血量是血条内的分数；状态数值只抄下方相应图标旁的数字。"
    if gallery.get("method") == "sts2-power-template-v3" or any(r.get("blue_rim") for r in rows):
        hint += "格挡只读血条左端盾牌内的数字，盾牌下方状态旁数字绝非格挡。"
        if energy:
            hint += "首行 ENERGY 是玩家左下能量球，抄斜杠两侧数字，包括零。"
        shielded = ["P" if r["owner"] == "player" else f'E{r["index"]+1}' for r in rows if r.get("blue_rim")]
        if shielded:
            hint += "请放大核对蓝框血条左端的格挡数字：" + "、".join(shielded) + "。"
    return [{"type":"text","text":hint},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(data.getvalue()).decode("ascii")}}]
