"""Match public power sprites against pixels under STS2 combat health bars."""

import base64
import io
import json
import struct
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .profiles import ROOT
from .template_cache import gallery_variants


CACHE = ROOT / "data/power-gallery"
BUNDLED = ROOT / "knowledge/visual/sts2"

# Work in 540-pixel-high screen coordinates. Bar locations come from this frame.
HEIGHT = 540
SLOT_PITCH = 24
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
                y = int(top+row+gap//2)
                label = pixels[y-5:y+6, a:b0]
                if (label.min(2) >= 176).sum() < 5:
                    continue
                # The shield covers the left cap. The first status sits below it.
                x = int(left) - (7 if left < pixels.shape[1]*.43 else 12)
                if x > 10 and not any(abs(x-bx) < 8 and abs(y-by) < 6 for bx, by, _ in bars):
                    bars.append((x, y, int(right)))
    return bars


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
        for bar in bars:
            if abs(y - bar[1]) <= 4 and x - bar[2] <= 56:
                if anchored and x - bar[2] > 9:
                    # Adjacent creatures can be level. Join broken fill only
                    # across the bright digits of one HP label, not dark floor.
                    between = pixels[y-5:y+6, bar[2]:x]
                    if (between.min(2) >= 165).sum() < 3:
                        continue
                bar[1] = min(bar[1], y)
                bar[2] = max(bar[2], end)
                bar[3] = max(bar[3], y)
                break
        else:
            bars.append([x, y, end, y])
    candidates = [
        (x, top, end, bottom)
        for x, top, end, bottom in bars
        if top < bottom and bottom - top <= (3 if anchored else 6) and x > 10 and end < width - 4
    ]
    anchors = _shield_bars(pixels, int(height*.32), int(height*.79)) if anchored else []
    if shields is not None:
        shields.update((x, y) for x, y, _ in anchors)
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
        # HP text sits centered on the full bar, drawn in cream with a deep-red outline.
        label = pixels[max(0, top-5):bottom+6, x:search_r]
        cream = np.max(np.abs(label-(255, 246, 226)), axis=2) <= (58 if anchored else 33)
        outline = np.max(np.abs(label-(144, 0, 0)), axis=2) <= 24
        if cream.sum() >= 4 and outline.sum() >= 5:
            near_outline = cv2.dilate(outline.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            c_xs = np.where((cream & near_outline).any(axis=0))[0]
            if anchored and len(c_xs) < 2:
                continue
            if not len(c_xs):
                c_xs = np.where(cream.any(axis=0))[0]
            bar_end = end
            if len(c_xs):
                gaps = np.where(np.diff(c_xs) > 14)[0]
                cluster = c_xs[:gaps[0] + 1] if len(gaps) else c_xs
                txt_cx = x + float(cluster[0] + cluster[-1]) / 2.0
                bar_end = min(next_x, max(end, round(2 * txt_cx - x)))
            anchors.append((x, y, bar_end))
    return sorted(anchors)


def _compact_layout(pixels, bars):
    """HP text scales with the combat sprites; HUD and screen height do not."""
    heights = []
    for x, y, right in bars:
        r, g, b = pixels[y-10:y+11, x:right].transpose(2, 0, 1)
        outline = (r >= 104) & (r < 195) & (g <= 36) & (b < 45)
        rows = np.flatnonzero(outline.sum(axis=1) > 2)
        if len(rows) >= 8:
            heights.append(rows[-1] - rows[0] + 1)
    return len(heights) >= 2 and np.median(heights) <= 12


def _refine_alignment(source, size, cx, cy, scores):
    """Recheck a borderline foreground match on the same frame before downsampling."""
    err, gain, _, _, samples = scores[0]
    if gain < _STRONG_GAIN or err > MAX_ERROR + MIN_MARGIN or scores[1][0] <= err:
        return None
    sx, sy = source.width / size[0], source.height / size[1]
    if min(sx, sy) <= 1:
        return None
    # A thin stroke may fall between samples on the working grid.
    # Try the eight neighbouring thirds of a pixel on the leading template only.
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
    # Require a substantial (>=25%) improvement, not just rounding noise.
    # Compare with both the original runner-up and every shortlisted rival
    # on the exact same new pixels. Never swap identities on a retry.
    if (chosen is None or best > MAX_ERROR or best > .75 * err
            or scores[1][0] - best < MIN_MARGIN):
        return None
    runner = scores[1][0]
    for _, _, _, _, other in scores[1:]:
        runner = min(runner, _score_template(chosen, other)[0])
        if runner - best < MIN_MARGIN:
            return None
    return best, runner - best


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
        refined = _refine_alignment(source, (pixels.shape[1], pixels.shape[0]), cx, cy, scores)
        if refined:
            extra = {"initial_error": round(err, 2), "initial_margin": round(margin, 2)}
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
            factor = 1.2
            result["icon_scale"] = factor
            scale /= factor
            pixels = np.asarray(im.resize((round(width/scale), round(height/scale)),
                                Image.Resampling.LANCZOS)).astype(np.int16)
            bars = [tuple(round(coord * factor) for coord in bar) for bar in bars]
            shields = {(round(x*factor), round(y*factor)) for x, y in shields}
        _match_rows(result, im, pixels, scale, bars, shields, templates, anchored)
    return result


def _match_rows(result, image, pixels, scale, bars, shields, templates, anchored):
    # Legacy unaligned replays keep the original single-grid search.
    source = image if result.get("aligned_rows") else None
    compact = "icon_scale" in result
    px_f = pixels.astype(np.float32)
    mid = pixels.shape[1] * .43
    for owner, anchors in (("player", [b for b in bars if b[0] < mid]),
                           ("enemy", [b for b in bars if b[0] >= mid])):
        if owner == "player" and len(anchors) != 1:
            continue
        for index, (x, y, bar_end) in enumerate(anchors):
            shielded = (x, y) in shields
            matches = []
            quiet_slots = []
            for slot in range(12):
                cx = x + (7 if owner == "player" else 13) + SLOT_PITCH*slot
                cy = y + 16
                if any(abs(other_y-y) < 22 and x < other_x <= cx+8 for other_x, other_y, *_ in bars):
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
                result["rows"][-1]["blue_rim"] = shielded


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
            status.update(name=name, source="icon", rule_id=hit["id"])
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
