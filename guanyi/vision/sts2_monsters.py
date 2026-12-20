"""Identify a creature by local sprite features and their geometry above its HP bar."""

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

from .profiles import ROOT
from .schema import load_unique_json
from .sts2_intents import ICON_LABELS, intent_parts
from .sts2_stun import intent_crop as _intent_crop, stun_icon
from .sts2_sleep import sleep_icon
from .sts2_summon import summon_shape
from .template_cache import gallery_variants


CACHE = ROOT / "data/monster-gallery"
BUNDLED = ROOT / "knowledge/visual/sts2"
# Evidence threshold on a 310×142 contained crop, not a damage value.
MIN_WHITE_PIXELS = 8
# Smaller patches may identify a sprite, but are not enough for a terse first pass.
_NORMAL_COVERAGE = .025
_STRONG_INLIERS = 12
# A two-part fit has more freedom than a rigid one; demand more independent votes.
_PART_SUPPORT = 20


def _features(image, mask=None, limit=600):
    sift = cv2.SIFT_create(nfeatures=limit, contrastThreshold=.014)
    points, descriptors = sift.detectAndCompute(image, mask)
    xy = np.float32([p.pt for p in points]).reshape(-1, 2)
    return xy, descriptors


def _catalog(index_file, stamp):
    if stamp:
        index = json.loads(index_file.read_text(encoding="utf-8"))
        entries = index["entries"]
        folder = index_file.parent / "assets"
        revision = index["revision"]
    else:
        entries = [r for r in json.loads((BUNDLED/"references.json").read_text(encoding="utf-8"))
                   if r.get("kind") != "power"]
        folder, revision = BUNDLED, "bundled"
    return revision, folder, entries


@lru_cache(maxsize=1)
def _load(index_file, stamp):
    revision, folder, entries = _catalog(index_file, stamp)
    cache = CACHE / "sift.bin" if stamp and index_file == CACHE / "manifest.json" else None
    # Only the numeric geometry is cached. Identity always comes from this manifest.
    rows = gallery_variants((e for e in entries if e.get("sha256")), folder, cache,
                            "sift-v1", _sprite_features, _pack_features, _unpack_features)
    templates = [[(entry["id"], entry["name"], *v) for v in variants] for entry, variants in rows]
    return revision, templates


def _composite_features(thumb, shade):
    composite = Image.new("RGBA", thumb.size, (shade, shade, shade, 255))
    composite.alpha_composite(thumb)
    mask = np.uint8(np.asarray(thumb)[:, :, 3] >= 64) * 255
    return _features(np.asarray(composite.convert("L")), mask, limit=220)


def _trim_sprite(data):
    with Image.open(io.BytesIO(data)) as image:
        rgba = image.convert("RGBA")
        return rgba.crop(rgba.getbbox())


def _sprite_features(data):
    rgba = _trim_sprite(data)
    variants = []
    for size in (160, 240):
        thumb = rgba.copy()
        thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
        alpha = np.asarray(thumb)[:, :, 3]
        mask = cv2.erode(np.uint8(alpha >= 220)*255, np.ones((5,5), np.uint8))
        points, desc = _features(np.asarray(thumb.convert("L")), mask, limit=220)
        if len(points) < 6:
            # Some spirits and smoke effects are translucent throughout.
            points, desc = _composite_features(thumb, 48)
        if desc is not None and len(points) >= 6:
            variants.append((thumb.size, points, desc))
    return variants


@lru_cache(maxsize=16)
def _outline_features(data):
    """Include translucent edges only for shortlisted, verified gallery sprites."""
    rgba = _trim_sprite(data)
    rgba.thumbnail((360, 360), Image.Resampling.LANCZOS)
    points, desc = _composite_features(rgba, 32)
    return [(rgba.size, points, desc)] if len(points) >= 6 else []


def _pack_features(stream, variants):
    stream.write(bytes([len(variants)]))
    for (w, h), points, desc in variants:
        stream.write(struct.pack("<HHH", w, h, len(points)))
        stream.write(points.astype("<f4", copy=False).tobytes())
        stream.write(desc.astype("<f4", copy=False).tobytes())


def _unpack_features(stream):
    count, = struct.unpack("B", stream.read(1))
    if count > 2:
        raise ValueError("Unexpected SIFT scale count")
    variants = []
    for _ in range(count):
        w, h, n = struct.unpack("<HHH", stream.read(6))
        # SIFT may retain ties at the configured feature limit.
        if not (0 < w <= 240 and 0 < h <= 240 and 6 <= n <= 1024):
            raise ValueError("Invalid SIFT dimensions")
        points = np.frombuffer(stream.read(n * 8), "<f4").reshape(n, 2)
        desc = np.frombuffer(stream.read(n * 512), "<f4").reshape(n, 128)
        if not (np.isfinite(points).all() and np.isfinite(desc).all()):
            raise ValueError("Non-finite SIFT feature")
        variants.append(((w, h), points, desc))
    return variants


def _neighbors(queries, descriptors):
    """Find two nearest points in one enemy ROI for every gallery descriptor."""
    distances, indices = cv2.batchDistance(queries, descriptors, cv2.CV_32F, normType=cv2.NORM_L2, K=2)
    # Match the original Python-float comparison, even right at the ratio boundary.
    keep = distances[:, 0] < .76 * distances[:, 1].astype(np.float64)
    return distances[:, 0], indices[:, 0], keep


def _candidate(template, positions, neighbors, anchor, height, bar_right=None,
               *, offset=0, support=None, outline_width=None):
    mid, name, (w,h), points, desc = template
    distances, indices, keep = neighbors
    # Split before voting: unrelated templates may use the same screenshot point.
    good = np.flatnonzero(keep[offset:offset + len(desc)])
    if len(good) < (3 if support is not None else 6):
        return None
    distinct = {}
    for i in good[np.argsort(distances[offset + good], kind="stable")]:
        distinct.setdefault(indices[offset + i], i)
    if support is not None and len(distinct) >= 3:
        # The third closest distinct point only ranks proposals, never assigns a name.
        distance = float(distances[offset + list(distinct.values())[2]])
        support[mid] = min(distance, support.get(mid, distance))
    if len(distinct) < 6:
        return None
    src = points[list(distinct.values())]
    dst = positions[list(distinct)]
    matrix, kept = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                ransacReprojThreshold=max(2.5, height*.004))
    if matrix is None:
        return None
    src = src[kept.ravel().astype(bool)]
    count = len(src)
    if count < 6 or count/len(distinct) < .45:
        return None
    scale = float(np.hypot(*matrix[:,0]))
    if scale <= 0 or matrix[0,0]/scale < .85 or not .035*height < h*scale < .7*height:
        return None
    hull = cv2.convexHull(src)
    if outline_width is not None:
        # A shared fragment can fit a much larger sprite, or just one side of it.
        if w * scale > outline_width or cv2.pointPolygonTest(hull, (w/2, h/2), False) < 0:
            return None
    coverage = cv2.contourArea(hull) / (w*h)
    if coverage < _NORMAL_COVERAGE and not (count >= _STRONG_INLIERS and count / len(distinct) >= .6 and coverage >= .006):
        return None
    centre = matrix @ [w/2,h/2,1]
    bottom = matrix @ [w/2,h,1]
    ax, ay = anchor
    max_cx = max(ax + .18*height, (ax if bar_right is None else bar_right) + .02*height)
    if not (ax - .025*height < centre[0] < max_cx and
            -.17*height < bottom[1]-ay < .035*height and centre[1] < ay):
        return None
    head = matrix @ [w/2,0,1]
    return {"id":mid, "name":name, "inliers":count, "coverage":round(coverage,3),
            "top_center":[round(float(v)) for v in head],
            "center":[round(float(v)) for v in centre]}


def _mutual_features(query, other, index, keep):
    """Keep only unambiguous descriptor pairs which agree in both directions."""
    _, back, clear = _neighbors(other, query)
    return keep & clear[index] & (back[index] == np.arange(len(query)))


@lru_cache(maxsize=16)
def _distinct_sprite(index_file, stamp, identity):
    """An animated fragment must not stand for a family of near-identical sprites."""
    if not stamp:
        return False  # Bundled examples are too few to rule out shared artwork.
    try:
        _, _, entries = _catalog(index_file, stamp)
        _, gallery = _load(index_file, stamp)
        if index_file.stat().st_mtime_ns != stamp:
            return False
    except (OSError, ValueError, KeyError):
        return False
    variants = {group[-1][0]: group[-1][4] for group in gallery if group}
    # Never make a partial match more convincing because a rival failed to load.
    expected = {e["id"] for e in entries if e.get("status", "ready") == "ready"}
    if variants.keys() != expected:
        return False
    target = variants.pop(identity, None)
    if target is None or not variants:
        return False
    for other in variants.values():
        _, index, keep = _neighbors(target, other)
        if keep.sum() < _STRONG_INLIERS:
            continue
        if _mutual_features(target, other, index, keep).sum() >= _STRONG_INLIERS:
            return False
    return True


def _articulated_identity(template, positions, desc, row, height, neighbors):
    """Two distinct moving parts may agree on identity but not a single rigid pose."""
    mid, name, (w, h), points, features = template
    distances, observed, forward = neighbors
    if forward.sum() < _PART_SUPPORT:
        return None
    mutual = _mutual_features(features, desc, observed, forward)
    src, dst = points[mutual], positions[observed[mutual]]
    if len(src) < _PART_SUPPORT:
        return None
    distances = distances[mutual] / np.maximum(1., np.linalg.norm(features[mutual], axis=1))
    left, top, right, bottom = row["roi"]
    ax, ay = row["anchor"]
    bar_end = row["span"][1]
    parts = []
    for _ in range(2):
        if len(src) < 6:
            return None
        matrix, mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=max(2.5, height*.004))
        if matrix is None:
            return None
        keep = mask.ravel().astype(bool)
        scale = float(np.hypot(*matrix[:, 0]))
        cx, cy = matrix @ [w/2, h/2, 1]
        if not (.035*height < h*scale < .7*height and matrix[0, 0] > .7*scale
                and w*scale <= right-left and ax <= cx <= bar_end and top < cy < bottom
                and 0 < ay-cy <= h*scale and len(np.unique(dst[keep].round(), axis=0)) >= 6):
            return None
        # Parts must belong to this bar, even where the broader search region
        # overlaps its neighbours. A projected centre alone is not sufficient.
        if not ((dst[keep, 0] >= ax) & (dst[keep, 0] <= bar_end)).all():
            return None
        # Require close matches in both parts, not just a favourable runner-up ratio.
        close = distances[keep] <= .2
        near = int(close.sum())
        if near < 2:
            return None
        parts.append((scale, np.array([cx, cy]), src[keep], near))
        distances = distances[~keep]
        src, dst = src[~keep], dst[~keep]
    (s1, c1, p1, near1), (s2, c2, p2, near2) = parts
    support = np.concatenate([p1, p2])
    coverage = cv2.contourArea(cv2.convexHull(support)) / (w*h)
    # Do not combine two transforms of a tiny shared patch or adjacent creatures.
    if (len(support) < max(_PART_SUPPORT, .6 * mutual.sum()) or coverage < .09 or near1 + near2 < .5 * len(support)
            or min(s1, s2) < .85 * max(s1, s2)
            or np.linalg.norm((c1-c2) / (w, h)) > .25 * min(s1, s2)
            or np.linalg.norm((p1.mean(0)-p2.mean(0)) / (w, h)) < .25):
        return None
    return {"id": mid, "name": name, "inliers": len(support), "coverage": round(coverage, 3),
            "identity_only": True, "part_inliers": [len(p1), len(p2)]}


def _refine_identity(index_file, stamp, support, hits, points, desc, row, height):
    """Recheck an unresolved identity, without using the extra fit to locate intent."""
    ranked = sorted(support, key=support.get)
    leader = ranked[0]
    if hits and hits[0]["id"] != leader:
        return None
    if len(ranked) > 1 and support[leader] >= .8 * support[ranked[1]]:
        return None
    # Retain the original rival and its votes even if another descriptor is closer.
    rival = hits[1] if len(hits) > 1 else None
    try:
        _, folder, entries = _catalog(index_file, stamp)
        if stamp and index_file.stat().st_mtime_ns != stamp:
            return None
    except (OSError, ValueError, KeyError):
        return None  # The optional second pass must survive a concurrent gallery refresh.
    wanted = {leader, rival["id"]} if rival else set(ranked[:2])
    shortlist = [e for e in entries if e.get("id") in wanted and e.get("sha256")]
    rows = gallery_variants(shortlist, folder, None, "outline-v1", _outline_features, None, None)
    if {entry["id"] for entry, _ in rows} != wanted:
        return None  # Never remove a rival because its source failed verification.
    anchor = row["anchor"]
    bar_right = row["span"][1] if "span" in row else anchor[0]
    width = row["roi"][2] - row["roi"][0]
    winner = None
    runner = rival["inliers"] if rival else 0
    shortlist_votes = []
    for entry, variants in rows:
        template = (entry["id"], entry["name"], *variants[0])
        neighbors = _neighbors(template[4], desc)
        shortlist_votes.append((template, neighbors))
        hit = _candidate(template, points, neighbors, anchor, height, bar_right,
                         outline_width=width if entry["id"] == leader else None)
        if hit and hit["id"] == leader:
            winner = hit
        elif hit:
            runner = max(runner, hit["inliers"])
    if not winner and not hits and not runner and len(shortlist_votes) == 2 and row.get("span") and stamp:
        # Only a clear shortlist with no competing rigid pose can use this path.
        fits = (_articulated_identity(t, points, desc, row, height, votes) for t, votes in shortlist_votes)
        agreed = [hit for hit in fits if hit]
        if (len(agreed) == 1 and agreed[0]["id"] == leader
                and _distinct_sprite(index_file, stamp, leader)):
            return agreed[0], runner
    if (not winner or winner["coverage"] < _NORMAL_COVERAGE
            or winner["inliers"] < max(10, runner + 3, runner * 1.4)):
        return None
    return {"id": leader, "name": winner["name"], "inliers": winner["inliers"],
            "coverage": winner["coverage"], "identity_only": True}, runner


@lru_cache(maxsize=24)
def _rim_template(data, shade):
    """Preserve outline features against a background close to this crop's brightness."""
    thumb = _trim_sprite(data)
    thumb.thumbnail((240, 240), Image.Resampling.LANCZOS)
    points, desc = _composite_features(thumb, shade)
    return np.asarray(thumb), points, desc


def _surface_match(sprite, matrix, image, row):
    """Test the proposed pose on pixels beyond its keypoints, within this bar's column."""
    h, w = sprite.shape[:2]
    left, top, right, bottom = row["roi"]
    # Sample only the body, excluding the HP label and adjacent columns.
    bottom -= round(image.height * .01)
    if bottom <= top:
        return None
    crop = np.asarray(image.crop((left, top, right, bottom)))
    local = matrix.copy()
    local[:, 2] -= (left, top)
    # Do not insert black padding that looks like a dark sprite.
    seen = cv2.warpAffine(crop, local, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    alpha = sprite[:, :, 3]
    solid = cv2.erode(np.uint8(alpha > 232), np.ones((5, 5), np.uint8)) > 0
    gray = cv2.cvtColor(sprite, cv2.COLOR_RGBA2GRAY)
    if solid.sum() < 400 or gray[solid].std() < 20:
        return None
    # Every opaque body sample must come from this column, not the border.
    ys, xs = np.nonzero(solid)
    px, py = local[:, :2] @ np.stack((xs, ys)) + local[:, 2:]
    if px.min() < 0 or py.min() < 0 or px.max() >= crop.shape[1]-1 or py.max() >= crop.shape[0]-1:
        return None
    close = cv2.absdiff(sprite[:, :, :3], seen).mean(axis=2) < 24
    # A dark body on dark scenery can match by area alone. Require both its
    # bright and dark regions, and edges in all four quarters of the sprite.
    bright = gray > gray[solid].mean()
    if any(close[solid & side].mean() < .65 for side in (bright, ~bright)):
        return None
    outline = cv2.Canny(alpha, 36, 90) > 0
    if not outline.any():
        return None
    edges = outline | (solid & (cv2.Canny(gray, 36, 90) > 0))
    observed = cv2.Canny(cv2.cvtColor(seen, cv2.COLOR_RGB2GRAY), 24, 55)
    distance = cv2.distanceTransform(255 - observed, cv2.DIST_L2, 3)
    # Allow a little more motion locally than for the whole sprite.
    for quarter in (np.s_[:h//2, :w//2], np.s_[:h//2, w//2:],
                    np.s_[h//2:, :w//2], np.s_[h//2:, w//2:]):
        offsets = distance[quarter][edges[quarter]]
        if len(offsets) < 32 or (offsets <= 4).mean() < .5:
            return None
    near = distance <= 3
    return float(close[solid].mean()), float(near[edges].mean()), float(near[outline].mean())


def _rim_fit(template, points, desc, row, image):
    sprite, src, features = template
    if len(src) < 4:
        return None
    h, w = sprite.shape[:2]
    _, index, clear = _neighbors(features, desc)
    if clear.sum() < 4:
        return None
    _, back, _ = _neighbors(desc, features)
    use = clear & (back[index] == np.arange(len(features)))
    src, dst = src[use], points[index[use]]
    # Different gradient directions on the same corner are not extra votes.
    unique = np.unique(dst.round(), axis=0, return_index=True)[1]
    if len(unique) < 4:
        return None
    src, dst = src[unique], dst[unique]
    height = image.height
    ax, end = row["span"]
    # An animated outline can move more than an inner texture. Scale the fit
    # tolerance with the bar, but never let a wide bar swallow a second pose.
    tolerance = max(2.5, min(.015 * height, .04 * (end - ax)))
    matrix, kept = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                               ransacReprojThreshold=tolerance)
    if matrix is None:
        return None
    use = kept.ravel().astype(bool)
    count = int(use.sum())
    if count < max(4, .6 * len(src)):
        return None
    coverage = cv2.contourArea(cv2.convexHull(src[use])) / (w*h)
    scale = np.linalg.norm(matrix[:, 0])
    cx, cy = matrix @ [w/2, h/2, 1]
    left, top, right, bottom = row["roi"]
    if not (coverage >= 3 * _NORMAL_COVERAGE and .05*height < h*scale < .6*height
            and matrix[0, 0] > .90*scale and ax <= cx <= end and top < cy < bottom
            and 0 < bottom-cy < h*scale and (dst[use, 1] < bottom - .01*height).all()
            and left <= cx - w*scale/2 and cx + w*scale/2 <= right
            and ((dst[use, 0] >= ax) & (dst[use, 0] <= end)).all()):
        return None
    scores = _surface_match(sprite, matrix, image, row)
    if not scores:
        return None
    color, edges, outline = scores
    # A sparse fit is only a location proposal. Demand near-complete agreement
    # on silhouette and surface; a well-supported pose tolerates moving limbs.
    if count < _STRONG_INLIERS:
        if color < .90 or edges < .80 or outline < .80:
            return None
    elif color < .75 or edges < .75 or outline < .50:
        return None
    return {"inliers": count, "coverage": round(coverage, 3), "identity_only": True,
            "surface": {"color": round(color, 3), "edges": round(edges, 3), "outline": round(outline, 3)}}


def _rim_identity(index_file, stamp, templates, support, points, desc, row, image, gray):
    """Recover sparse sprites and animated poses only after ordinary matching abstains."""
    if not stamp or not row.get("span"):
        return None
    # Reuse a clear shortlist. Without one, consider only sprites whose
    # eroded interiors contain too few keypoints to rank reliably.
    ranked = sorted(support, key=support.get)
    clear = len(ranked) >= 2 and support[ranked[0]] < .8 * support[ranked[1]]
    if clear:
        wanted = set(ranked[:2])
    else:
        wanted = {g[-1][0] for g in templates if g and max(len(t[4]) for t in g) < 32}
    # Bound cold-start cost; never remove a rival to fit the limit.
    if not wanted or len(wanted) > 6:
        return None
    try:
        _, folder, entries = _catalog(index_file, stamp)
        if index_file.stat().st_mtime_ns != stamp:
            return None
    except (OSError, ValueError, KeyError):
        return None
    x, y, right, bottom = row["roi"]
    # Quantize the background for reuse; cache sprite data, never frame pixels.
    median = np.median(gray[y:bottom:4, x:right:4])
    shade = max(32, min(224, 32 * round(median / 32)))
    candidates = [e for e in entries if e.get("id") in wanted and e.get("sha256")]
    rows = gallery_variants(candidates, folder, None, "rim-v1",
                            lambda data: _rim_template(data, shade), None, None)
    if len(rows) != len(wanted) or {e["id"] for e, _ in rows} != wanted:
        return None
    found = []
    for entry, template in rows:
        fit = _rim_fit(template, points, desc, row, image)
        if fit:
            found.append({"id": entry["id"], "name": entry["name"], **fit})
    if len(found) != 1:
        return None
    winner = found[0]
    if clear and winner["id"] != ranked[0]:
        return None
    if not _distinct_sprite(index_file, stamp, winner["id"]):
        return None
    return winner


def match_monsters(frame, gallery, index_file=None):
    rows = [r for r in gallery["rows"] if r["owner"] == "enemy"]
    result = {"method":"sift-affine-v1", "rows":[]}
    if gallery.get("method") == "sts2-power-template-v3":
        result["anchored"] = True
    if gallery.get("aligned_rows"):
        result["aligned_rows"] = True
    if not rows:
        return result
    index_file = index_file or CACHE/"manifest.json"
    stamp = index_file.stat().st_mtime_ns if index_file.is_file() else 0
    revision, templates = _load(index_file, stamp)
    result.update(revision=revision, templates=len(templates))
    with frame.submitted_image() as image:
        _match_bodies(image, rows, result, templates, index_file, stamp)
        if stamp and result.get("aligned_rows") and len(rows) == 1:
            _retry_single_identity(image, result["rows"][0], templates, index_file, stamp)
    return result


def _retry_single_identity(image, row, templates, index_file, stamp):
    """Retry a complete miss at a smaller scale, never a contested match."""
    if (row.get("candidate") or row.get("post_candidate") or "runner_up_inliers" in row
            or not row.get("span") or row.get("index") != 0):
        return
    # Scaling the same frame can recover distributed features on an animated
    # body. Keep the original bar and intent geometry in submitted pixels.
    width, height = round(image.width * 2/3), round(image.height * 2/3)
    sx, sy = width / image.width, height / image.height
    x, y = row["anchor"]
    bar = dict(index=0, anchor=[round(x*sx), round(y*sy)], span=[round(v*sx) for v in row["span"]])
    retry = {"rows": []}
    with image.resize((width, height), Image.Resampling.LANCZOS) as smaller:
        _match_bodies(smaller, [bar], retry, templates, index_file, stamp)
    found = retry["rows"][0]
    hit = found["candidate"]
    if (not _strong_candidate(found) or found.get("runner_up_inliers") != 0
            or hit["coverage"] < 3 * _NORMAL_COVERAGE
            or not bar["span"][0] <= hit["center"][0] <= bar["span"][1]
            or not _distinct_sprite(index_file, stamp, hit["id"])):
        return
    # Like a surface match, only fill a missing name after the model replies.
    row["post_candidate"] = {key: hit[key] for key in ("id", "name", "inliers", "coverage")}
    row["post_candidate"].update(identity_only=True, matched_size=[width, height])


def _match_bodies(image, rows, result, templates, index_file, stamp):
    gray = np.asarray(image.convert("L"))
    height,width = gray.shape
    queries = None
    for i,row in enumerate(rows):
        ax,ay = row["anchor"]
        span = row.get("span")
        bar_right = span[1] if isinstance(span, (list, tuple)) and len(span) >= 2 else ax
        # Enemy slots are ordered by the visible bars. Cover wide HP bars while excluding neighbours.
        left = max(0, int(ax-.09*height))
        right = min(width, int(max(ax+.25*height, bar_right+.09*height)))
        if i:
            prev_span = rows[i-1].get("span")
            prev_r = prev_span[1] if isinstance(prev_span, (list, tuple)) and len(prev_span) >= 2 else rows[i-1]["anchor"][0]
            left = max(left, int(max((rows[i-1]["anchor"][0]+ax)/2+.08*height, (prev_r+ax)/2)))
        if i+1 < len(rows):
            right = min(right, int((rows[i+1]["anchor"][0]+ax)/2+.08*height) if bar_right <= ax+.16*height
                        else int((bar_right+rows[i+1]["anchor"][0])/2+.02*height))
        top = max(0, int(ay-.55*height))
        entry = {"index":row["index"], "anchor":row["anchor"], "roi":[left,top,right,ay],
                 "candidate":None}
        if "blue_rim" in row:
            entry["blue_rim"] = row["blue_rim"]
        if isinstance(span, (list, tuple)) and len(span) >= 2:
            entry["span"] = [int(span[0]), int(span[1])]
        result["rows"].append(entry)
        if right-left < 24 or ay-top < 24:
            continue
        points, desc = _features(gray[top:ay,left:right])
        if not templates or desc is None or len(points)<6:
            continue
        points += np.float32([left,top])
        if queries is None:
            queries = np.concatenate([t[4] for variants in templates for t in variants])
        neighbors = _neighbors(queries, desc)
        offset = 0
        hits = []
        support = {} if result.get("aligned_rows") else None
        for variants in templates:
            poses = []
            for template in variants:
                pose = _candidate(template, points, neighbors, (ax, ay), height, bar_right,
                                  offset=offset, support=support)
                offset += len(template[4])
                if pose is not None:
                    poses.append(pose)
            if poses:
                hits.append(max(poses, key=lambda x:(x["inliers"], x["coverage"])))
        hits.sort(key=lambda x:(x["inliers"],x["coverage"]), reverse=True)
        if hits:
            runner = hits[1]["inliers"] if len(hits)>1 else 0
            entry["runner_up_inliers"] = runner
            # Shared sprite details can yield many points in one small patch.
            # Require a lead and broader spatial support for such a close vote.
            broad = (result.get("anchored") and runner >= 10 and hits[0]["inliers"] >= runner+2
                     and hits[0]["coverage"] >= max(.30, hits[1]["coverage"]*2.5))
            if broad or hits[0]["inliers"] >= max(6, runner+3, runner*1.4):
                entry["candidate"] = hits[0]
        if support and not entry["candidate"]:
            refined = _refine_identity(index_file, stamp, support, hits, points, desc, entry, height)
            if refined:
                candidate, entry["runner_up_inliers"] = refined
                # Do not let a partial pose prime the model, locate an intent, or
                # switch a local output grammar. Only consult it on a missing name.
                if candidate.get("part_inliers"):
                    entry["post_candidate"] = candidate
                else:
                    entry["candidate"] = candidate
        # A contested ordinary pose is not a miss. Never break its tie here.
        if support is not None and not hits and not entry["candidate"] and not entry.get("post_candidate"):
            fit = _rim_identity(index_file, stamp, templates, support, points, desc, entry, image, gray)
            if fit:
                entry["post_candidate"] = fit


def _strong_candidate(row):
    candidate = row.get("candidate") or {}
    return (bool(candidate.get("name")) and not candidate.get("identity_only")
            and candidate.get("coverage", 0) >= _NORMAL_COVERAGE
            and candidate.get("inliers", 0) >= _STRONG_INLIERS)


def supports_compact_rows(matches):
    """The tight v18 format additionally requires distinct identities."""
    rows = matches["rows"]
    return (bool(rows) and all(map(_strong_candidate, rows))
            and len({r["candidate"]["name"] for r in rows}) == len(rows))


def supports_inline_edges(matches):
    """Use the gentler layout only for well-located groups, including duplicates."""
    rows = matches["rows"]
    return len(rows) >= 2 and all(map(_strong_candidate, rows))


def apply_monster_names(obs, matches):
    if obs["scene"] != "combat":
        return
    enemies = obs["enemies"] or []
    if len(matches["rows"]) != len(enemies):
        matches["alignment"] = "ambiguous"
        return
    aligned = (matches.get("alignment") != "ambiguous" and not obs.get("tooltips")
               and all(r.get("index") == i for i, r in enumerate(matches["rows"])))
    for enemy, row in zip(enemies, matches["rows"]):
        hit = row["candidate"]
        cur = enemy["name"]
        if isinstance(cur, str) and cur.strip().lower() in ("null", "none"):
            cur = None
            enemy["name"] = None
        if not hit and row.get("post_candidate"):
            if aligned and cur is None and not row.get("conflict"):
                enemy["name"] = row["post_candidate"]["name"]
                row["applied"] = True
            elif cur and cur != row["post_candidate"]["name"]:
                row["conflict"] = True
            continue
        suffix = hit["name"].removeprefix(cur) if hit and isinstance(cur, str) and cur else ""
        abbreviated = ((matches.get("anchored") or matches.get("aligned_rows"))
                       and suffix.startswith("（") and suffix.endswith("）")
                       and not obs.get("tooltips"))
        if hit and (cur is None or cur == hit["name"] or abbreviated):
            enemy["name"] = hit["name"]
            row["applied"] = True
        elif hit:
            row["conflict"] = True


def monster_hint(matches, *, keep_slots=False):
    rows = matches["rows"]
    if not any(row["candidate"] for row in rows):
        return ""
    # A missing identity between matches must not shift later enemies left.
    lines = [f"敌人{row['index']+1}：" + (row["candidate"]["name"] if row["candidate"] else "名称未知，填null")
             for row in rows if keep_slots or row["candidate"]]
    if keep_slots and not all(row["candidate"] for row in rows):
        lines.append("逐条核对上面的血条，名称未知也要单列该敌人，不能把血量和意图合并。")
    return ("下列名称是本机用公开敌人外形图与当前截图比对的身份候选。"
            "按可见血条从左到右核对，仅用于敌人本名；不据此推断任何数值、意图或状态。"
            "与画面不符或归属不清时留空。\n" + "\n".join(lines))


def _fallback_intent_box(rgb_frame, row, sx, sy):
    """Locate overhead intent pixels above an unmatched enemy HP bar without matching blank backgrounds."""
    if "roi" not in row or "anchor" not in row:
        return None
    height, width = rgb_frame.shape[:2]
    left, top, right, bottom = row["roi"]
    ax, ay = row["anchor"]
    span = row.get("span")
    bar_right = span[1] if isinstance(span, (list, tuple)) and len(span) >= 2 else ax
    xl = max(left, int(ax - 0.03 * height))
    xr = min(right, int(max(ax + 0.23 * height, bar_right + 0.07 * height)))
    yt = max(top, int(0.10 * height), int(ay - 0.50 * height))
    yb = max(yt + 1, int(ay - 0.14 * height))
    if xr - xl < 16 or yb - yt < 16:
        return None
    sub_rgb = rgb_frame[yt:yb, xl:xr]
    if int(np.ptp(sub_rgb)) <= 40:
        return None
    hsv = cv2.cvtColor(sub_rgb, cv2.COLOR_RGB2HSV)
    vivid = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 140)) | ((hsv[:, :, 2] > 210) & (hsv[:, :, 1] < 60))
    num, _, stats, cents = cv2.connectedComponentsWithStats(vivid.astype(np.uint8))
    min_area = max(8, round(12 * (height / 1080.0) ** 2))
    max_span = max(16, round(0.075 * height))
    comps = []
    for ci in range(1, num):
        bx, by, bw, bh, area = (int(v) for v in stats[ci])
        if area >= min_area and bw <= max_span and bh <= max_span:
            cx_c, cy_c = float(cents[ci][0]) + xl, float(cents[ci][1]) + yt
            comps.append((by + yt, bx + xl, bx + bw + xl, by + bh + yt, cx_c, cy_c))
    if not comps:
        return None
    comps.sort(key=lambda item: item[0])
    _, x0, x1, y1, cx0, cy0 = comps[0]
    y0 = comps[0][0]
    for ty0, tx0, tx1, ty1, cxi, cyi in comps[1:]:
        if abs(cyi - cy0) <= 0.04 * height and abs(cxi - cx0) <= 0.11 * height:
            x0, y0, x1, y1 = min(x0, tx0), min(y0, ty0), max(x1, tx1), max(y1, ty1)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    box = (
        round(max(left, cx - 0.095 * height) * sx),
        round(max(int(0.095 * height), top, cy - 0.065 * height) * sy),
        round(min(right, cx + 0.10 * height) * sx),
        round(min(bottom, cy + 0.065 * height) * sy),
    )
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def _ensure_intent_boxes(frame, matches):
    rows = matches.get("rows") or []
    if not rows:
        return []
    need_frame = any(
        not r.get("intent_source_box")
        and not (r.get("candidate") or {}).get("top_center")
        and "roi" in r and "anchor" in r
        for r in rows
    )
    rgb_frame = None
    extend = matches.get("anchored") or matches.get("aligned_rows")
    if need_frame or (extend and any(not r.get("intent_source_box") for r in rows)):
        with frame.submitted_image() as im:
            rgb_frame = np.asarray(im)
    width, height = frame.size
    with frame.native_image() as native:
        sx, sy = native.width / width, native.height / height
    located = []
    for row in rows:
        box = row.get("intent_source_box")
        if not box:
            top_center = (row.get("candidate") or {}).get("top_center")
            if top_center and "roi" in row:
                x, y = top_center
                left, top, right, bottom = row["roi"]
                cand_box = (
                    round(max(left, x - 0.09 * height) * sx),
                    round(max(top, y - 0.10 * height) * sy),
                    round(min(right, x + 0.10 * height) * sx),
                    round(min(bottom, y + 0.035 * height) * sy),
                )
                if cand_box[2] > cand_box[0] and cand_box[3] > cand_box[1]:
                    if extend:
                        # Extend clipped icons within this enemy's column.
                        x0, y0, x1, y1 = cand_box
                        patch = rgb_frame[round(y0/sy):round(y1/sy), round(x0/sx):round(x1/sx)]
                        vivid = (patch.max(2) > 145) & (np.ptp(patch, axis=2) > 50)
                        if vivid[:3].sum() >= 12:
                            y0 = max(round(top*sy), y0-round(.05*height*sy))
                        # A wide sprite can put the symbol on a side edge.
                        # Ignore the body below and keep the original crop intact.
                        above = vivid[:2*len(vivid)//3]
                        third = above.shape[1]//3
                        wider_left = max(round(left*sx), x0-round(.09*height*sx))
                        # An icon near the left edge can have a neighbouring
                        # sword or digits entirely outside the nominal crop.
                        edge = max(3, round(.10 * above.shape[1]))
                        strip = rgb_frame[round(y0/sy):round(y1/sy), round(wider_left/sx):round(x0/sx)+3]
                        if ((above[:, :3].sum() >= 12 and not above[:, third:].any())
                                or (above[:, :edge].sum() >= 12 and (strip.min(2) > 180).sum() >= 6)):
                            x0 = wider_left
                        elif above[:, -3:].sum() >= 12 and not above[:, :2*third].any():
                            x1 = min(round(right*sx), x1+round(.09*height*sx))
                        cand_box = (x0, y0, x1, y1)
                    row["intent_source_box"] = cand_box
                    box = cand_box
            elif rgb_frame is not None:
                fb_box = _fallback_intent_box(rgb_frame, row, sx, sy)
                if fb_box is not None:
                    row["intent_source_box"] = fb_box
                    row["intent_locator"] = "vivid_fallback"
                    box = fb_box
        if box and box[2] > box[0] and box[3] > box[1]:
            located.append(row)
    return located


def _down_arrow(mask):
    """An outlined, centred shaft widens at the shoulders then tapers to a tip."""
    h, w = mask.shape
    if not (20 <= h <= 60 and .65*h <= w <= 1.15*h and .08 <= mask.mean() <= .33):
        return False
    left = mask.argmax(axis=1)
    right = mask[:, ::-1].argmax(axis=1)
    widths = (w - left - right) / w
    stem, shoulders, tip = (widths[h//5:2*h//5], widths[h//2:3*h//4], widths[5*h//6:])
    return (np.abs(left - right).mean() < .15*w and .45 < np.median(stem) < .8
            and np.median(shoulders) > .82 and np.median(tip) < .5)


def _analyze_intent_crop(contained_crop, *, anchored=False, check_arrows=False):
    """Return red evidence, nearby white pixels, blank frame and down-arrow candidate."""
    arr = np.asarray(contained_crop.convert("RGB"))
    is_blank = int(np.ptp(arr, axis=(0, 1)).max()) <= 20
    r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
    red = ((r - g > 65) & (r - b > 55) & (r > 145)).astype(np.uint8)
    n_red, labels, rstats, _ = cv2.connectedComponentsWithStats(red)
    red_boxes = []
    down = False
    for i in range(1, n_red):
        x, y, w, h, area = rstats[i]
        if area < 18 or (anchored and y >= arr.shape[0]*.80):
            continue
        if check_arrows and _down_arrow(labels[y:y+h, x:x+w] == i):
            down = True  # White sprite details near this arrow are not sword digits.
        else:
            red_boxes.append(rstats[i])
    dark = (np.minimum(np.minimum(r, g), b) < 85).astype(np.uint8)
    dark_near = cv2.dilate(dark, np.ones((5, 5), np.uint8)) > 0
    if not red_boxes and down:
        return True, 0, is_blank, down
    if not red_boxes:
        w_all = (
            (r >= 190)
            & (g >= 190)
            & (b >= 180)
            & (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b) <= 45)
            & dark_near
        )
        return False, int(w_all.sum()), is_blank, down
    white_digits = 0
    for rx, ry, rw, rh, _ in red_boxes:
        pad_x = max(18, round(max(rw, rh) * 0.85))
        pad_y = max(14, round(max(rw, rh) * .43)) if anchored else max(16, round(max(rw, rh) * .65))
        x0, x1 = max(0, int(rx) - pad_x), min(arr.shape[1], int(rx + rw) + 12)
        y0, y1 = max(0, int(ry) + int(rh) // 4), min(arr.shape[0], int(ry + rh) + pad_y)
        sr, sg, sb = r[y0:y1, x0:x1], g[y0:y1, x0:x1], b[y0:y1, x0:x1]
        w_mask = (
            (sr >= 190)
            & (sg >= 190)
            & (sb >= 180)
            & (np.maximum(np.maximum(sr, sg), sb) - np.minimum(np.minimum(sr, sg), sb) <= 45)
            & dark_near[y0:y1, x0:x1]
        )
        white_digits = max(white_digits, int(w_mask.sum()))
    return True, white_digits, is_blank, down


_SLEEP_HINT = "若只有一大一小两个金色Z，睡眠符号本身就是意图，intent填睡眠，伤害和次数都填null。"
_SUMMON_HINT = ('若只有一张紫色小脸，两眼向内倾斜，这是召唤图标。下方怪物身体不算图标。'
                '没有红剑和白字时，填 "intent":"召唤","intent_damage":null,"intent_hits":null。')


def _summon_candidate(crop, row):
    # The bottom of the crop can contain a red sprite. Check the icon band
    # itself for adjacent symbols, independently of the full crop's red flag.
    if (not row.get("candidate") or row.get("intent_locator") or row.get("post_candidate")
            or row["candidate"].get("identity_only") or row.get("conflict")):
        return None
    return summon_shape(crop)


def intent_detail(frame, matches):
    """Inspect native pixels immediately above each located enemy sprite or HP bar column."""
    rows = _ensure_intent_boxes(frame, matches)
    if not rows:
        return []
    with frame.native_image() as image:
        panel = Image.new("RGB", (360, 144*len(rows)), "white")
        draw = ImageDraw.Draw(panel)
        for i,row in enumerate(rows):
            crop = _intent_crop(image, row)
            panel.paste(crop,(45,144*i))
            draw.text((4,144*i+45), f'E{row["index"]+1}', fill="black", font_size=20)
    data = io.BytesIO()
    panel.save(data, format="PNG")
    single = (len(rows) == len(matches["rows"]) == 1 and rows[0].get("index") == 0
              and matches.get("alignment") != "ambiguous")
    face = _summon_candidate(crop, rows[0]) if single else None
    if face:
        rows[0]["intent_hint"] = face
        prompt = _hint_lines({face: ["1"]})
    elif (single and rows[0].get("candidate")
            and not rows[0].get("intent_locator") and not rows[0].get("post_candidate")
            and not rows[0]["candidate"].get("identity_only") and not rows[0].get("conflict")
            and sleep_icon(crop) and not _analyze_intent_crop(crop, check_arrows=True)[0]):
        # Don't prime the reader with unrelated swords and escape arrows.
        rows[0]["intent_hint"] = "sleep"
        prompt = _hint_lines({"sleep": ["1"]})
    else:
        prompt = ("同帧敌人头顶的意图放大图。E1 起按全图从左到右逐格独立核对，每格只填对应的 enemies[i]，不得把相邻敌人的意图复制过来："
             "若格内并排显示多个意图图标，必须从左到右用“+”合写进 intent（如红剑配数字加橙色卡牌图标写“攻击+卡牌减益”，红剑加盾牌写“攻击+防守”）；"
             "格内有直斜向红剑及白色数字时含“攻击”，D×N 填 intent_damage=D、intent_hits=N，单个白色数字 D 填 intent_damage=D、intent_hits=1；"
             "格内若是红色打圈弯箭头，或其从尾到头渐显动画中途的半截红色弧线/形似“6”的红色圆环（周围无任何白色数字），这是“懦弱（逃跑）”而非攻击，记 intent=\"逃跑\"，intent_damage=null，intent_hits=null；"
             "格内只有青蓝色向上箭头（无红剑、无数字）时记 intent=\"增益\"，intent_damage=null，intent_hits=null。")
    return [{"type": "text", "text": prompt},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(data.getvalue()).decode("ascii")}}]


def _confirms_single_icon(crop, first_pass, stats):
    """Corroborate only a lone up arrow or loop, never infer an intent from colour."""
    red, white, blank = stats
    return (not blank and not white and first_pass == ["逃跑" if red else "增益", None, None]
            and _single_icon_shape(crop, "loop" if red else "up_arrow"))


def _single_icon_shape(crop, shape, *, above_sprite=False):
    """Check a lone icon's outline, never decide by colour alone."""
    rgb = np.asarray(crop.convert("RGB"), dtype=np.int16)
    bright = (rgb.max(2) > 145) & (np.ptp(rgb, axis=2) > 45)
    if above_sprite:
        # Keep the full width through the first symbol and a margin below it.
        # Ignore the sprite lower down, not a neighbouring icon, edge or number.
        boxes = cv2.connectedComponentsWithStats(bright.astype(np.uint8))[2][1:]
        if not len(boxes):
            return False
        _, top, _, height, _ = boxes[boxes[:, 1].argmin()]
        bottom = top + height + height//3
        if bottom > crop.height or (boxes[:, 1] < bottom).sum() != 1:
            return False
        rgb, bright = rgb[:bottom], bright[:bottom]
        if ((rgb.min(2) >= 180) & (np.ptp(rgb, axis=2) <= 45)).any():
            return False
    elif cv2.connectedComponents(bright.astype(np.uint8))[0] != 2:
        return False
    r, g, b = rgb.transpose(2, 0, 1)
    if shape in ("loop", "down_arrow"):
        colour = (r-g > 65) & (r-b > 55) & (r > 145)
    elif above_sprite:
        # When an independent reading also says blue arrow, check relative
        # colour rather than absolute channel levels. Reject green and deep blue.
        colour = bright & (b-r > 65) & (g-r > 50) & (b > g) & (g*3 > b*2)
    else:
        colour = (b-r > 65) & (g-r > 50) & (g > 155) & (b > 160)
    x, y, w, h = cv2.boundingRect(colour.astype(np.uint8))
    if not (24 <= w <= 50 and 24 <= h <= 50 and x > 0 and y > 0
            and x+w < crop.width and y+h < len(rgb) and colour.sum() >= 0.85 * bright.sum()):
        return False
    icon = colour[y:y+h, x:x+w]
    if shape == "down_arrow":
        return cv2.connectedComponents(icon.astype(np.uint8))[0] == 2 and _down_arrow(icon)
    if shape == "loop":
        # An enclosed loop on the left, with a rightward tail. A partial arc is uncertain.
        outside = np.pad(~icon, 1, constant_values=True).astype(np.uint8)
        n, _, boxes, _ = cv2.connectedComponentsWithStats(outside)
        return (n == 3 and boxes[2, cv2.CC_STAT_AREA] >= 8 and boxes[2, 0] < w/2
                and icon[h//2:, 3*w//4:].mean() > 0.25)
    # The tip widens towards the middle, then narrows into a centred stem.
    return (shape == "up_arrow" and icon[:h//5].mean() < 0.35 and icon[2*h//5:h//2].mean() > 0.75
            and icon[2*h//3:, w//3:2*w//3].mean() > 0.85 and icon[2*h//3:].mean() < 0.65)


def _possible_card_count(crop, has_red, white_digits, *, allow_mixed=False):
    """Suggest checking a count, never infer its value. Local reviews still reject mixed rows."""
    if (has_red and not allow_mixed) or (not has_red and white_digits < MIN_WHITE_PIXELS):
        return False
    rgb = np.asarray(crop.convert("RGB"), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    purple = (b > 95) & (b - r > 15) & (r - g > 8)
    boxes = cv2.connectedComponentsWithStats(purple.astype(np.uint8))[2]
    for x, y, w, h, area in boxes[1:]:
        if not (16 <= h <= 64 and .5*h <= w <= 1.25*h and area >= .35*w*h):
            continue
        if not has_red:
            return True
        # Red can be a sword or part of the sprite. White near a sword is not
        # evidence for a card count: require its own compact glyph at lower left.
        white = (rgb.min(2) >= 180) & (np.ptp(rgb, axis=2) <= 45)
        glyphs = cv2.connectedComponentsWithStats(white.astype(np.uint8))[2]
        for gx, gy, gw, gh, size in glyphs[1:]:
            if (size >= MIN_WHITE_PIXELS and .2*h <= gh <= .55*h and .18*gh <= gw <= gh
                    and x - .4*w <= gx + gw/2 <= x + .05*w and y + .8*h <= gy + gh/2 <= y + 1.22*h):
                return True
    return False


def intent_hint(frame, matches):
    """Ask for a visual check in the existing request. Never supply a reading or overwrite one."""
    if matches.get("alignment") == "ambiguous":
        return ""
    rows = _ensure_intent_boxes(frame, matches)
    if not rows:
        return ""
    groups = {}
    with frame.native_image() as image:
        for row in rows:
            crop = _intent_crop(image, row)
            red, white, blank, down = _analyze_intent_crop(crop, check_arrows=True)
            if blank:
                continue
            if not red and not row.get("intent_locator") and stun_icon(crop):
                shape = "stun"
            elif not red and not row.get("intent_locator") and sleep_icon(crop):
                shape = "sleep"
            elif (face := _summon_candidate(crop, row)):
                shape = face
            elif _possible_card_count(crop, red, white, allow_mixed=True):
                shape = "card_count"
            elif down and not white:
                shape = "down_arrow"
            elif red and not white and _single_icon_shape(crop, "loop"):
                shape = "loop"
            else:
                continue
            row["intent_hint"] = shape
            groups.setdefault(shape, []).append(str(row["index"] + 1))
    return _hint_lines(groups) if groups else ""


def _hint_lines(groups):
    checks = {
        "stun": "若只有两颗黄色五角星和浅色弧线，记眩晕，伤害和次数都填null。星星不是数字。",
        "sleep": _SLEEP_HINT,
        "summon": _SUMMON_HINT,
        "summon_mixed": "若有双眼向内倾斜的紫色小脸，记召唤。另有红剑和白字时保留攻击和数字，按顺序用+合写。",
        "card_count": "若是紫色竖卡片，左下白字N是张数，intent写添加状态牌×N，张数不清只写添加状态牌。不是伤害或次数。",
        "down_arrow": "若是红色直向下箭头，记减益，不是逃跑。",
        "loop": "若是无白字的红色打圈弯箭头，记逃跑，不是卡牌。",
    }
    lines = ["头顶图标外形候选，按血条从左到右逐只核对，不符则忽略。只用红剑旁的白字填攻击数字，勿跨图标借数。"]
    for shape, indices in groups.items():
        lines.append(f"敌人{'、'.join(indices)}：{checks[shape]}")
    return "\n".join(lines)


_STARS = (r"(?:两颗|双|两个|一对)?(?:黄色?|金色?)?(?:五角星|星星|星形|星型|星状|星)"
          r"(?:(?:和|与|带|加)(?:弯箭头|弧线|圆弧|弯曲箭头))?(?:图标|符号)?")
_STAR_DESCRIPTION = re.compile(_STARS + r"(?:[，,]\s*(?:减益|眩晕))?")
_UNKNOWN_STARS = re.compile(r"(?:敌人)?头顶" + _STARS + r"(?:意图)?的?(?:具体)?(?:意图|效果|意图效果)(?:未知|不明|不确定)。?")


_SLEEP_DESCRIPTION = re.compile(r"(?:金色?|黄色?)?(?:[Zz]{1,3}字?(?:睡眠|沉睡)?|沉睡|睡眠)(?:图标|符号)?")
_UNKNOWN_SLEEP = re.compile(r"(?:敌人)?头顶(?:仅见|为)(?:[Zz]{1,3})?(?:睡眠|沉睡)(?:符号|图标)"
                            r"[，,]无明确意图图标(?:[，,]intent留null)?。?")
_PURPLE_FACE = r"紫色?(?:(?:小?恶魔|小?怪物|小)?脸(?:形|型)?)?(?:图标|符号)?"
_SUMMON_DESCRIPTION = re.compile(_PURPLE_FACE + r"(?:[，,]\s*(?:减益|召唤))?|减益")
_UNKNOWN_SUMMON = re.compile(r"(?:敌人)?头顶" + _PURPLE_FACE + r"的?(?:具体)?(?:意图|效果)"
                             r"(?:未显示|未知|不明|不确定)(?:[，,]仅记录可见图形)?。?")


def clear_resolved_icon_notes(observation, matches):
    """A group note is obsolete only when every row has matching, unambiguous evidence."""
    rows, enemies = matches["rows"], observation.get("enemies") or []
    if (not enemies or observation.get("scene") != "combat" or observation.get("tooltips")
            or len(rows) != len(enemies) or matches.get("alignment") == "ambiguous"):
        return
    if all(row.get("index") == i and row.get("applied") and not row.get("conflict")
           and _strong_candidate(row) and row["candidate"]["name"] == enemy.get("name")
           for i, (row, enemy) in enumerate(zip(rows, enemies))):
        observation["uncertainties"] = [
            n for n in observation.get("uncertainties", [])
            if not re.fullmatch(r"敌人名称未显示，(?:无法确[定认]|外形无法明确匹配)。?", n)]
    shape = rows[0].get("intent_hint")
    unresolved = {"stun": _UNKNOWN_STARS, "sleep": _UNKNOWN_SLEEP, "summon": _UNKNOWN_SUMMON}.get(shape)
    if not unresolved:
        return
    for i, (row, enemy) in enumerate(zip(rows, enemies)):
        if (row.get("index") != i or row.get("intent_hint") != shape or not row.get("applied")
                or row.get("conflict") or row.get("intent_locator") or row.get("post_candidate")
                or (row.get("candidate") or {}).get("identity_only")
                or enemy.get("intent") != ICON_LABELS[shape] or enemy.get("intent_damage") is not None
                or enemy.get("intent_hits") is not None):
            return
    observation["uncertainties"] = [n for n in observation["uncertainties"] if not unresolved.fullmatch(n)]


def _isolated_buff(crop):
    """Resolve a contradictory arrow description only with a complete, solitary icon."""
    rgb = np.asarray(crop.convert("RGB"), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    cyan = (b > 145) & (b-r > 65) & (g-r > 50) & (b > g) & (g*3 > b*2)
    x, y, w, h = cv2.boundingRect(cyan.astype(np.uint8))
    if not (24 <= h <= 50 and 24 <= w <= 50 and .25*crop.width < x+w/2 < .75*crop.width):
        return False
    # Keep the entire row, including both margins for adjacent swords and
    # numbers. Exclude only scenery well above and the sprite below.
    top, bottom = y - h//2, y + h + h//3
    if top < 0 or bottom >= crop.height:
        return False
    band = crop.crop((0, top, crop.width, bottom))
    red, white, blank, _ = _analyze_intent_crop(band)
    return not (red or white or blank) and _single_icon_shape(band, "up_arrow", above_sprite=True)


def check_first_pass_intents(frame, observation, matches):
    """Check a single-pass answer against its own pixels, never infer a number."""
    rows, enemies = matches.get("rows") or [], observation.get("enemies") or []
    if (observation.get("scene") != "combat" or observation.get("tooltips")
            or matches.get("alignment") == "ambiguous" or len(rows) != len(enemies)
            or any(row["index"] != i for i, row in enumerate(rows))):
        return []
    candidates = []
    for row, enemy in zip(rows, enemies):
        text = (enemy.get("intent") or "").strip()
        hint = row.get("intent_hint")
        if ((not text and hint not in ("stun", "sleep", "summon"))
                or not row.get("intent_source_box") or row.get("conflict")):
            continue
        numbered = enemy.get("intent_damage") is not None or enemy.get("intent_hits") is not None
        # A locator or colour candidate alone warrants a question, not a correction.
        if hint == "card_count":
            parts = intent_parts(enemy)
            if not any(p.get("count") for p in parts) or (numbered and not any(p["kind"] == "attack" for p in parts)):
                row["intent_warning"] = "疑似紫色牌形旁有白字，请核对状态牌张数与攻击数字的归属。"
        elif hint == "loop" and (numbered or ("逃跑" not in text and "懦弱" not in text)):
            row["intent_warning"] = "疑似无白字的红色弯箭头，请核对是否为逃跑。"
        elif hint == "down_arrow" and (numbered or any(word in text for word in ("逃跑", "攻击", "增益", "向上箭头"))):
            row["intent_warning"] = "疑似红色向下直箭头，请核对减益和相邻意图。"
        if (not row.get("applied") or row.get("post_candidate") or row.get("intent_locator")
                or (row.get("candidate") or {}).get("identity_only")):
            continue
        if numbered:
            # Only a singular overhead description can be attributed to this
            # enemy. Don't erase mixed attacks or a number based on colour.
            if (len(rows) == 1 and not hint and text == "攻击" and enemy.get("intent_hits") == 1
                    and _strong_candidate(row) and any(
                        re.fullmatch(r"(?:敌人)?头顶青?蓝色向上箭头(?:意图)?的?具体效果未(?:显示|展示)。?", note)
                        for note in observation.get("uncertainties") or [])):
                candidates.append((row, enemy, "buff_conflict", "增益"))
            continue
        # A single icon description can carry a guessed category. Never
        # collapse a compound icon, independent label or attack reading.
        if hint == "down_arrow" and re.fullmatch(r"红色?向下箭头", text):
            candidates.append((row, enemy, "down_arrow", "减益"))
        elif hint is None and re.fullmatch(r"青?蓝色?向上箭头", text):
            candidates.append((row, enemy, "up_arrow", "增益"))
        elif hint == "stun" and (not text or _STAR_DESCRIPTION.fullmatch(text)):
            candidates.append((row, enemy, "stun", "眩晕"))
        elif hint == "sleep" and text != "睡眠" and (not text or _SLEEP_DESCRIPTION.fullmatch(text)):
            candidates.append((row, enemy, "sleep", "睡眠"))
        elif hint == "summon" and (not text or _SUMMON_DESCRIPTION.fullmatch(text)):
            candidates.append((row, enemy, "summon", "召唤"))
        elif hint == "summon_mixed" and text in ("召唤", "减益"):
            candidates.append((row, enemy, "summon_mixed", None))
    if not candidates:
        return []
    changes = []
    with frame.native_image() as image:
        for row, enemy, shape, label in candidates:
            crop = _intent_crop(image, row)
            if shape == "buff_conflict":
                if not _isolated_buff(crop):
                    continue
                reason = "初读另记有头顶蓝色向上箭头，同帧仅有独立上箭头，无红剑和伤害数字"
                for key in ("intent_damage", "intent_hits"):
                    changes.append({"field": f"enemies[{row['index']}].{key}", "previous": enemy.get(key),
                                    "reason": reason})
                    enemy[key] = None
            elif shape == "stun":
                if not stun_icon(crop):
                    continue
                reason = "同帧头顶有两颗黄色五角星和配对弧线，无并排图标或数字，核对为眩晕"
            elif shape == "sleep":
                if not sleep_icon(crop):
                    continue
                reason = "同帧头顶有一大一小两个金色Z，无并排图标或数字，核对为睡眠"
            elif shape == "summon":
                if _summon_candidate(crop, row) != "summon":
                    continue
                reason = "同帧头顶有紫色小脸和向内倾斜的双眼，无并排图标或数字，核对为召唤"
            elif shape == "summon_mixed":
                red, white, _, _ = _analyze_intent_crop(crop, check_arrows=True)
                if not red or white < MIN_WHITE_PIXELS or _summon_candidate(crop, row) != "summon_mixed":
                    continue
                reason = "紫色小脸旁另有红色图形和白字，初读未记录攻击，请核对并排意图和数字"
                row["intent_warning"] = reason
            else:
                if not _single_icon_shape(crop, shape, above_sprite=True):
                    continue
                reason = "初读仅描述箭头，原图同一血条上方确认单个同色同向箭头，无并排图标或数字"
            changes.append({"field": f"enemies[{row['index']}].intent", "previous": enemy.get("intent"),
                            "reason": reason})
            enemy["intent"] = label
    return changes


def read_enemy_intents(frame, observation, matches, client, deadline, cancel, folder=None, *,
                       verify_icon=False, check_escape=False):
    """Verify located enemy intent crops directly from native pixels."""
    from ..agent.runtime import wait_call
    import time

    enemies = observation.get("enemies") or []
    rows = matches.get("rows") or []
    if observation.get("scene") != "combat" or len(rows) != len(enemies):
        return {"checked": 0, "updated": 0, "items": {}}

    if any(not row.get("intent_source_box") for row in rows):
        _ensure_intent_boxes(frame, matches)
    targets = [
        (row, enemy)
        for row, enemy in zip(rows, enemies)
        if row.get("intent_source_box")
    ]

    report = {"source_sha256": frame.source_sha256, "checked": len(targets), "updated": 0, "items": {}}
    if not targets:
        return report

    crop_stats = {}
    card_rows, arrows, compound = [], [], []
    stars, sleeping, summons, mixed_faces = [], [], [], []
    conflicts = []
    disputed = {}
    confirmed_icon = False
    with frame.native_image() as image:
        panel = Image.new("RGB", (360, 144 * len(targets)), "white")
        draw = ImageDraw.Draw(panel)
        items = {}
        for i, (row, enemy) in enumerate(targets):
            idx = row["index"]
            key = f"E{idx + 1}"
            crop = _intent_crop(image, row)
            has_red, white_digits, is_blank, down = _analyze_intent_crop(
                crop, anchored=matches.get("anchored"), check_arrows=check_escape)
            crop_stats[key] = (has_red, white_digits, is_blank)
            panel.paste(crop, (45, 144 * i))
            draw.text((4, 144 * i + 45), key, fill="black", font_size=20)
            items[key] = {
                "enemy_index": idx,
                "intent_source_box": list(row["intent_source_box"]),
                "first_pass": [enemy.get("intent"), enemy.get("intent_damage"), enemy.get("intent_hits")],
                "red_icon": has_red,
                "white_digit_pixels": white_digits,
            }
            if (not has_red and matches.get("alignment") != "ambiguous" and not row.get("conflict")
                    and not row.get("intent_locator") and not observation.get("tooltips")):
                if stun_icon(crop):
                    row["intent_hint"] = "stun"
                    stars.append(key)
                elif (0 <= idx < len(rows) and rows[idx] is row and not row.get("post_candidate")
                      and not (row.get("candidate") or {}).get("identity_only") and sleep_icon(crop)):
                    row["intent_hint"] = "sleep"
                    sleeping.append(key)
            if (matches.get("alignment") != "ambiguous" and not observation.get("tooltips")
                    and 0 <= idx < len(rows) and rows[idx] is row and (face := _summon_candidate(crop, row))):
                row["intent_hint"] = face
                if face == "summon" and not white_digits:
                    summons.append(key)
                else:
                    mixed_faces.append(key)
            if down:
                items[key]["down_arrow_candidate"] = True
                if white_digits >= MIN_WHITE_PIXELS:
                    compound.append(key)
            if check_escape and not is_blank and key not in summons and key not in mixed_faces:
                if has_red and white_digits < MIN_WHITE_PIXELS:
                    arrows.append(key)
                elif _possible_card_count(crop, has_red, white_digits):
                    items[key]["card_count_candidate"] = True
                    card_rows.append(key)
            intent = enemy.get("intent") or ""
            has_attack = any(p["kind"] == "attack" for p in intent_parts(enemy))
            if row.get("recovered") and has_red and not down and white_digits >= MIN_WHITE_PIXELS:
                # This row has no initial intent reading to cross-check against.
                conflicts.append(key)
                disputed[key] = "unresolved_recovered_icon_with_digits"
            elif key in mixed_faces and has_red and white_digits >= MIN_WHITE_PIXELS and not has_attack:
                disputed[key] = "unresolved_summon_with_digits"
            elif (check_escape and has_red and white_digits >= MIN_WHITE_PIXELS
                  and ("逃跑" in intent or "懦弱" in intent)):
                items[key]["escape_conflict"] = True
                conflicts.append(key)
                disputed[key] = "unresolved_escape_with_digits"
            elif key in card_rows and (has_attack or enemy.get("intent_damage") is not None):
                disputed[key] = "unresolved_card_or_attack"
            elif down and ("逃跑" in intent or "懦弱" in intent or has_attack):
                disputed[key] = "unresolved_down_arrow"
            if (verify_icon and not down and len(rows) == 1 and row.get("applied") and not row.get("conflict")
                    and not row.get("post_candidate")
                    and not row.get("intent_locator") and matches.get("alignment") != "ambiguous"
                    and (_confirms_single_icon(crop, items[key]["first_pass"], crop_stats[key])
                         or (key in summons and items[key]["first_pass"] == ["召唤", None, None])
                         or (key in sleeping and items[key]["first_pass"] == ["睡眠", None, None]
                             and not white_digits and not (row.get("candidate") or {}).get("identity_only")))):
                confirmed_icon = True
                items[key]["resolved"] = items[key]["first_pass"][:]
        buf = io.BytesIO()
        panel.save(buf, format="PNG")
        pixels = buf.getvalue()

    report["items"] = items
    if folder is not None:
        path = folder / "enemy-intents.png"
        try:
            path.write_bytes(pixels)
            report["image_path"] = str(path)
        except OSError:
            report["storage_warning"] = "意图复核图保存失败"

    def failed_review(code):
        # A failed reread cannot justify keeping disputed damage or escape. Cancellation
        # discards the whole result instead, so leave the caller's input alone.
        if cancel is not None and cancel.is_set():
            return dict(report, error="cancelled")
        for key, reason in disputed.items():
            enemy = enemies[items[key]["enemy_index"]]
            enemy.update(intent=None, intent_damage=None, intent_hits=None)
            items[key].update(resolved=[None, None, None], pixel_guard=reason)
        return dict(report, error=code, updated=len(disputed))

    if cancel is not None and cancel.is_set():
        report["error"] = "cancelled"
        return report
    if deadline <= time.monotonic():
        return failed_review("timeout")

    if confirmed_icon:
        report["pixel_verified"] = 1
        return report

    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(pixels).decode("ascii")}},
        {
            "type": "text",
            "text": (
                "这是敌人头顶意图局部图。逐行查看左侧编号对应的右侧全部并排图标与白色数字原文，按从左到右顺序填入 icons 数组（同一行可能有 1 个或 2 个并排图标，不要漏掉右侧图标）："
                "1) 直斜向红色剑配白色数字填 \"attack\"：只按画面原样抄写确实存在的白色描边数字文本到 raw_text（例如 \"8\"、\"17\" 或 \"3×3\"，保留乘号原文，绝不心算总伤害，也绝不把红色图形本身当数字）；"
                "2) 红色打圈弯箭头（“懦弱/逃跑”图标：完整帧是带圆环向右指的红色弯箭头；因该图标从尾到头循环渐显，中途帧可能只显示前半截红色弯弧或形似“6”/“e”的红色圆环、尚未显出箭头尖，但周围绝无白色伤害数字）填 \"escape\"，raw_text=null；"
                "3) 青蓝色向上箭头填 \"buff\"；"
                "4) 盾牌或格挡图标填 \"defend\"；"
                "5) 橙色发光矩形卡牌图标（常与红剑并排出现，表示对卡牌施加负面效果）填 \"card_debuff\"；"
                "6) 紫色/绿色漩涡、骷髅或向下负面箭头填 \"debuff\"；眩晕填 \"stun\"；睡眠填 \"sleep\"；仅当出现其他可见未知图标时填 \"other\" 并在 label 简述图形（已知图标不输出 label）；"
                "7) 若无白色攻击数字，raw_text=null；只有头顶区域确实空无一物或完全被遮挡看不清时 icons 才填 []。"
            ),
        },
    ]
    sword_text = any(item["red_icon"] and item["white_digit_pixels"] >= MIN_WHITE_PIXELS for item in items.values())
    if matches.get("anchored") or card_rows or (matches.get("aligned_rows") and (len(rows) > 1 or sword_text)):
        number_label = "白字" if card_rows else "攻击数字"
        content[-1]["text"] = (
            "逐行抄右侧的所有意图图标，按从左到右顺序，不要抄角色身体。先找白字。"
            "红剑（含波浪刃）带白字是 attack，raw_text 原样抄数字或乘式。"
            "旁边另有蓝色向上箭头时 icons 必须是 [\"attack\",\"buff\"]，不要拆分剑身和剑柄。"
            f"无{number_label}时 raw_text=null；蓝色上箭头 buff，红色向下箭头 debuff，盾牌 defend，"
            "橙色卡牌 card_debuff，Z字 sleep，眩晕 stun。只有无数字的红色打圈弯箭头才是 escape。"
            "其余图标 other 并填 label，看不清填 []。"
        )
    if stars:
        content[-1]["text"] += (f"核对{'、'.join(stars)}：若只有两颗黄色五角星和浅色弧线，"
                                '填 icons=["stun"]，raw_text=null。星星不是数字。')
    if sleeping:
        content[-1]["text"] += (f"核对{'、'.join(sleeping)}：若只有一大一小两个金色Z，"
                                '填 icons=["sleep"]，raw_text=null。')
    if summons:
        content[-1]["text"] += (f"核对{'、'.join(summons)}：若只有紫色小脸、两只深色眼睛向内倾斜，"
                                '填 icons=["summon"]，raw_text=null。忽略下方的角色身体。')
    if mixed_faces:
        content[-1]["text"] += (f"核对{'、'.join(mixed_faces)}：双眼向内倾斜的紫色小脸是 summon。"
                                '若红剑和小脸并排，按顺序填入 attack 和 summon，raw_text 抄红剑旁的白字。')
    if card_rows:
        content[-1]["text"] += (f"重点看{'、'.join(card_rows)}：紫色竖卡片配白字是 status_card，"
                                "raw_text 只抄卡片左下角的张数。无红剑不要写 attack。")
    if arrows:
        content[-1]["text"] += (f"核对{'、'.join(arrows)}：红色直向下箭头是 debuff，"
                                "只有弯曲成环的箭头才是 escape。没有白字填 raw_text=null。")
    if conflicts:
        content[-1]["text"] += (
            f"特别核对 {'、'.join(conflicts)}：红色图形旁检测到疑似白字。先逐字读白色描边数字，再辨认图标；"
            "红剑的剑身也可能呈波浪形。只有没有白色伤害数字的弯箭头才是逃跑。"
        )
    if compound:
        content[-1]["text"] += (f"核对{'、'.join(compound)}：红剑和红色向下箭头是两个图标，"
                                '若两者并排，写 ["attack","debuff"]，只抄剑旁白字。')
    # Keep the existing grammar for unrelated rows and crops.
    known = {"enum": list(ICON_LABELS)}
    if not summons and not mixed_faces:
        known["enum"].remove("summon")
    if card_rows:
        known["enum"].append("status_card")
    any_icon = {"enum": [*known["enum"], "other"]}
    raw_text = {"anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}]}
    known_icons = {"type": "array", "items": known, "maxItems": 4}

    # Place the first unknown icon in any of the four slots. Only this branch needs a label.
    with_other = [
        {"type": "array", "prefixItems": [known] * i + [{"const": "other"}],
         "items": any_icon, "minItems": i + 1, "maxItems": 4}
        for i in range(4)
    ]
    def entry(icons, **extra):
        fields = {"icons": icons, "raw_text": raw_text, **extra}
        return {"type": "object", "properties": fields, "required": list(fields),
                "additionalProperties": False}

    entry_schema = {"anyOf": [
        entry(known_icons),
        entry({"anyOf": with_other}, label={"type": "string", "minLength": 1}),
    ]}
    schema = {
        "type": "object",
        "properties": {k: entry_schema for k in items},
        "required": list(items),
        "additionalProperties": False,
    }
    timeout = deadline - time.monotonic()
    try:
        response = wait_call(
            lambda: client.chat(
                [{"role": "user", "content": content}],
                temperature=0,
                max_tokens=256,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "enemy_intent_check", "schema": schema, "strict": True},
                },
                timeout=timeout,
                deadline=deadline,
                cancel=cancel,
            ),
            timeout,
        )
        report.update(usage=response.usage, latency_ms=response.latency_ms, model=response.model)
        if not response.ok or response.finish_reason == "length":
            return failed_review((response.error or {}).get("code", "incomplete"))
        result = load_unique_json(response.text)
        if (not isinstance(result, dict) or result.keys() != items.keys()
                or not all(isinstance(v, dict) for v in result.values())):
            raise ValueError("无效的意图复核结果")
    except TimeoutError:
        return failed_review("timeout")
    except (TypeError, ValueError, RecursionError):
        return failed_review("invalid_intent_check")

    if cancel is not None and cancel.is_set():
        report["error"] = "cancelled"
        return report

    for row, enemy in targets:
        key = f"E{row['index'] + 1}"
        verdict = result.get(key) or {}
        if isinstance(verdict.get("icons"), list):
            icons = [x for x in verdict["icons"] if isinstance(x, str) and x != "unknown"]
        elif isinstance(verdict.get("kind"), str) and verdict["kind"] != "unknown":
            icons = [verdict["kind"]]
        else:
            icons = []
        raw_text = verdict.get("raw_text")
        raw_text = raw_text.strip() if isinstance(raw_text, str) else ""
        dmg = verdict.get("damage") if type(verdict.get("damage")) is int else None
        hits = verdict.get("hits") if type(verdict.get("hits")) is int else None
        m_mul = re.fullmatch(r"(\d{1,7})\s*[×xX*]\s*(\d{1,7})", raw_text)
        m_single = re.fullmatch(r"(\d{1,7})", raw_text)
        if m_mul and "attack" in icons:
            dmg, hits = int(m_mul.group(1)), int(m_mul.group(2))
        elif m_single and "attack" in icons:
            dmg, hits = int(m_single.group(1)), 1
        label = verdict.get("label")
        label = label.strip() if isinstance(label, str) and label.strip() else None
        items[key]["verdict"] = verdict
        before = (enemy.get("intent"), enemy.get("intent_damage"), enemy.get("intent_hits"))

        has_red, white_digits, is_blank = crop_stats.get(key, (False, 0, True))
        readable_attack = "attack" in icons and (m_mul or m_single) and dmg <= 1_000_000 and 1 <= hits <= 1_000_000
        # One raw number cannot describe both a sword and a card count. Never
        # borrow it from the next row or reuse a first-pass damage guess.
        disputed_count = ((key in card_rows and (not icons or "attack" in icons))
                          or ("status_card" in icons and key not in card_rows))
        parts = []
        has_valid_attack = False
        for icon in icons:
            if icon == "attack":
                if has_red and white_digits < MIN_WHITE_PIXELS:
                    if check_escape or matches.get("anchored") or key in summons:
                        items[key]["pixel_guard"] = "rejected_digitless_attack"
                        continue
                    parts.append("逃跑")
                    items[key]["pixel_guard"] = "red_icon_without_digits->escape"
                    continue
                if not is_blank and not has_red and white_digits < MIN_WHITE_PIXELS:
                    items[key]["pixel_guard"] = "rejected_digitless_attack"
                    continue
                if dmg is not None:
                    parts.append("攻击")
                    has_valid_attack = True
                    if hits is None or hits < 1:
                        prev_hits = enemy.get("intent_hits")
                        hits = prev_hits if type(prev_hits) is int and prev_hits >= 1 else 1
            elif icon == "status_card":
                count = int(raw_text) if m_single and icons.count("status_card") == 1 else 0
                if not 1 <= count <= 1_000_000:
                    items[key]["pixel_guard"] = "unreadable_card_count"
                    parts.append("添加状态牌")
                else:
                    parts.append(f"添加状态牌×{count}")
            elif icon == "other":
                if label:
                    parts.append(label)
            elif icon == "summon" and key not in summons and key not in mixed_faces:
                # The schema is shared across rows. A neighbour's face cannot
                # substantiate a new summon here. Retain independent readings.
                items[key]["pixel_guard"] = "unconfirmed_summon"
            elif icon in ICON_LABELS:
                parts.append(ICON_LABELS[icon])

        # White pixels flag a conflict; they do not identify the icon or read its value.
        disputed_escape = check_escape and has_red and white_digits >= MIN_WHITE_PIXELS and "escape" in icons
        missing_sword = key in mixed_faces and not readable_attack
        if ((missing_sword or icons in (["stun"], ["sleep"], ["summon"]))
                and has_red and white_digits >= MIN_WHITE_PIXELS):
            # A neighbouring icon hint is not evidence against this row's sword.
            # Keep an independently transcribed attack, otherwise ask for review.
            if not any(p["kind"] == "attack" for p in intent_parts(enemy)):
                enemy.update(intent=None, intent_damage=None, intent_hits=None)
            items[key]["pixel_guard"] = ("unresolved_summon_with_digits" if missing_sword
                                         else icons[0] + "_conflicts_with_sword")
        elif disputed_count:
            enemy.update(intent=None, intent_damage=None, intent_hits=None)
            items[key]["pixel_guard"] = "unresolved_card_or_attack"
        elif items[key].get("down_arrow_candidate") and ("escape" in icons or not parts):
            enemy.update(intent=None, intent_damage=None, intent_hits=None)
            items[key]["pixel_guard"] = "unresolved_down_arrow"
        elif disputed_escape or (key in conflicts and not (has_valid_attack and readable_attack)):
            enemy.update(intent=None, intent_damage=None, intent_hits=None)
            items[key]["pixel_guard"] = disputed.get(key, "unresolved_escape_with_digits")
        elif parts:
            enemy["intent"] = "+".join(parts)
            if has_valid_attack:
                enemy["intent_damage"] = dmg
                enemy["intent_hits"] = hits
            else:
                enemy["intent_damage"] = None
                enemy["intent_hits"] = None
        elif white_digits < MIN_WHITE_PIXELS and (
            enemy.get("intent_damage") is not None or any(p["kind"] == "attack" for p in intent_parts(enemy))
        ):
            if has_red and not check_escape and not matches.get("anchored") and key not in summons:
                enemy["intent"] = "逃跑"
                items[key]["pixel_guard"] = "red_icon_without_digits->escape"
            else:
                enemy["intent"] = None
                items[key].setdefault("pixel_guard", "cleared_unbacked_attack")
            enemy["intent_damage"] = None
            enemy["intent_hits"] = None

        shape = None
        if key in stars:
            shape, description = "stun", _STAR_DESCRIPTION
        elif key in sleeping:
            shape, description = "sleep", _SLEEP_DESCRIPTION
        elif key in summons:
            shape, description = "summon", _SUMMON_DESCRIPTION
        if (shape and not disputed_count and len(icons) <= 1
                and row.get("applied") and not row.get("post_candidate")
                and not (row.get("candidate") or {}).get("identity_only")
                and enemy.get("intent_damage") is None and enemy.get("intent_hits") is None
                and (not enemy.get("intent") or (enemy["intent"] != ICON_LABELS[shape]
                                                and description.fullmatch(enemy["intent"])))):
            # Only replace an unresolved reading after the digit guard ran.
            enemy["intent"] = ICON_LABELS[shape]
            items[key]["shape_check"] = shape
        after = (enemy.get("intent"), enemy.get("intent_damage"), enemy.get("intent_hits"))
        items[key]["resolved"] = list(after)
        if after != before:
            report["updated"] += 1
    return report
