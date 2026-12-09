"""Identify a creature by local sprite features and their geometry above its HP bar."""

import hashlib
import base64
import io
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .profiles import ROOT


CACHE = ROOT / "data/monster-gallery"
BUNDLED = ROOT / "knowledge/visual/sts2"


def _features(image, mask=None, limit=600):
    sift = cv2.SIFT_create(nfeatures=limit, contrastThreshold=.014)
    points, descriptors = sift.detectAndCompute(image, mask)
    xy = np.float32([p.pt for p in points]).reshape(-1, 2)
    return xy, descriptors


@lru_cache(maxsize=1)
def _load(index_file, stamp):
    if stamp:
        index = json.loads(index_file.read_text(encoding="utf-8"))
        entries = index["entries"]
        folder = index_file.parent / "assets"
        revision = index["revision"]
    else:
        entries = [r for r in json.loads((BUNDLED/"references.json").read_text(encoding="utf-8"))
                   if r.get("kind") != "power"]
        folder, revision = BUNDLED, "bundled"
    templates = []
    for entry in entries:
        if entry.get("status", "ready") != "ready":
            continue
        path = folder / Path(entry["file"]).name
        try:
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                continue
            with Image.open(io.BytesIO(data)) as image:
                rgba = image.convert("RGBA")
                rgba = rgba.crop(rgba.getbbox())
            variants = []
            for size in (160, 240):
                thumb = rgba.copy()
                thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
                alpha = np.asarray(thumb)[:, :, 3]
                mask = cv2.erode(np.uint8(alpha >= 220)*255, np.ones((5,5), np.uint8))
                points, desc = _features(np.asarray(thumb.convert("L")), mask, limit=220)
                if len(points) < 6:
                    # Some spirits and smoke effects are translucent throughout.
                    composite = Image.new("RGBA", thumb.size, (48,48,48,255))
                    composite.alpha_composite(thumb)
                    mask = np.uint8(alpha >= 64)*255
                    points, desc = _features(np.asarray(composite.convert("L")), mask, limit=220)
                if desc is not None and len(points) >= 6:
                    variants.append((entry["id"], entry["name"], thumb.size, points, desc))
        except (OSError, ValueError, cv2.error):
            continue
        if variants:
            templates.append(variants)
    return revision, templates


def _candidate(template, positions, descriptors, matcher, anchor, height):
    mid, name, (w,h), points, desc = template
    pairs = matcher.knnMatch(desc, descriptors, k=2)
    good = sorted((a for a,b in pairs if a.distance < .76*b.distance), key=lambda m:m.distance)
    # Each screenshot feature casts at most one vote.
    distinct = {}
    for m in good:
        distinct.setdefault(m.trainIdx, m)
    if len(distinct) < 6:
        return None
    src = points[[m.queryIdx for m in distinct.values()]]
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
    coverage = cv2.contourArea(cv2.convexHull(src)) / (w*h)
    if coverage < .025:
        return None
    centre = matrix @ [w/2,h/2,1]
    bottom = matrix @ [w/2,h,1]
    ax, ay = anchor
    if not (-.025*height < centre[0]-ax < .18*height and
            -.17*height < bottom[1]-ay < .035*height and centre[1] < ay):
        return None
    head = matrix @ [w/2,0,1]
    return {"id":mid, "name":name, "inliers":count, "coverage":round(coverage,3),
            "top_center":[round(float(v)) for v in head],
            "center":[round(float(v)) for v in centre]}


def match_monsters(frame, gallery, index_file=None):
    rows = [r for r in gallery["rows"] if r["owner"] == "enemy"]
    result = {"method":"sift-affine-v1", "rows":[]}
    if not rows:
        return result
    index_file = index_file or CACHE/"manifest.json"
    revision, templates = _load(index_file, index_file.stat().st_mtime_ns if index_file.is_file() else 0)
    result.update(revision=revision, templates=len(templates))
    with Image.open(io.BytesIO(frame.png)) as image:
        gray = np.asarray(image.convert("L"))
    height,width = gray.shape
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for i,row in enumerate(rows):
        ax,ay = row["anchor"]
        # Enemy slots are ordered by the visible bars. Exclude neighbouring bodies.
        left = max(0, int(ax-.09*height))
        right = min(width, int(ax+.25*height))
        if i:
            left = max(left, int((rows[i-1]["anchor"][0]+ax)/2+.08*height))
        if i+1 < len(rows):
            right = min(right, int((rows[i+1]["anchor"][0]+ax)/2+.08*height))
        top = max(0, int(ay-.55*height))
        entry = {"index":row["index"], "anchor":row["anchor"], "roi":[left,top,right,ay],
                 "candidate":None}
        result["rows"].append(entry)
        if right-left < 24 or ay-top < 24:
            continue
        points, desc = _features(gray[top:ay,left:right])
        if desc is None or len(points)<6:
            continue
        points += np.float32([left,top])
        hits = []
        for variants in templates:
            poses = [p for template in variants
                     if (p := _candidate(template, points, desc, matcher, (ax,ay), height)) is not None]
            if poses:
                hits.append(max(poses, key=lambda x:(x["inliers"], x["coverage"])))
        hits.sort(key=lambda x:(x["inliers"],x["coverage"]), reverse=True)
        if hits:
            runner = hits[1]["inliers"] if len(hits)>1 else 0
            entry["runner_up_inliers"] = runner
            if hits[0]["inliers"] >= max(6, runner+3, runner*1.4):
                entry["candidate"] = hits[0]
    return result


def apply_monster_names(obs, matches):
    if obs["scene"] != "combat":
        return
    enemies = obs["enemies"] or []
    if len(matches["rows"]) != len(enemies):
        matches["alignment"] = "ambiguous"
        return
    for enemy,row in zip(enemies, matches["rows"]):
        hit = row["candidate"]
        if hit and (enemy["name"] is None or enemy["name"] == hit["name"]):
            enemy["name"] = hit["name"]
            row["applied"] = True
        elif hit:
            row["conflict"] = True


def monster_hint(matches):
    rows = [f"敌人{row['index']+1}：{row['candidate']['name']}"
            for row in matches["rows"] if row["candidate"]]
    if not rows:
        return ""
    return ("下列名称是本机用公开敌人外形图与当前截图比对的身份候选。"
            "按可见血条从左到右核对，仅用于敌人本名；不据此推断任何数值、意图或状态。"
            "与画面不符或归属不清时留空。\n" + "\n".join(rows))


def intent_detail(frame, matches):
    """Inspect native pixels immediately above each located enemy sprite."""
    rows = [r for r in matches["rows"] if (r.get("candidate") or {}).get("top_center")]
    if not rows:
        return []
    with frame.native_image() as image:
        width,height = frame.size
        sx,sy = image.width/width,image.height/height
        panel = Image.new("RGB", (360, 144*len(rows)), "white")
        draw = ImageDraw.Draw(panel)
        for i,row in enumerate(rows):
            x,y = row["candidate"]["top_center"]
            left,top,right,bottom = row["roi"]
            box = (round(max(left,x-.075*height)*sx),round(max(top,y-.10*height)*sy),
                   round(min(right,x+.075*height)*sx),round(min(bottom,y+.035*height)*sy))
            if box[2]<=box[0] or box[3]<=box[1]:
                continue
            row["intent_source_box"] = box
            crop = ImageOps.contain(image.crop(box), (310,142), Image.Resampling.LANCZOS)
            panel.paste(crop,(45,144*i))
            draw.text((4,144*i+45), f'E{row["index"]+1}', fill="black", font_size=20)
    data = io.BytesIO()
    panel.save(data, format="PNG")
    return [{"type":"text","text":"同帧敌人头顶的意图放大图。E1 起按全图从左到右编号。分别抄图标和数字到对应的 intent、intent_damage、intent_hits；蓝色上箭头只记增益。"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(data.getvalue()).decode("ascii")}}]
