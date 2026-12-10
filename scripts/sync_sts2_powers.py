"""Populate the local STS2 power icon cache from a pinned public catalog."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
REVISION = "198a4ea1446c6e4e62a39aba46baa9a8c8776519"
ORIGIN = "https://spire-codex.com"


def fetch(url):
    req = Request(url, headers={"User-Agent": "GuanYi/1.0 (local educational reference gallery)"})
    with urlopen(req, timeout=30) as response:
        body = response.read(12 * 1024 * 1024 + 1)
    if len(body) > 12 * 1024 * 1024:
        raise ValueError("asset is too large")
    return body


def inspect_image(data):
    with Image.open(io.BytesIO(data)) as im:
        if im.format not in ("WEBP", "PNG") or im.width * im.height > 10000000:
            raise ValueError("unexpected image")
        im.load()
        return list(im.size)


def _is_cjk_name(name):
    return bool(name) and bool(re.search(r"[\u4e00-\u9fff]", name)) and not re.fullmatch(r"[A-Za-z0-9 _-]+", name)


def sync(records, revision, folder, refresh=False):
    assets = folder / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    entries, fetched = [], {}
    for index, row in enumerate(records):
        entry = {
            "id": row["id"],
            "name": row["name"],
            "effect_type": row.get("type"),
            "stack_type": row.get("stack_type"),
            "allow_negative": row.get("allow_negative"),
            "description": row.get("description"),
            "description_raw": row.get("description_raw"),
        }
        entries.append(entry)
        path = row.get("image_url") or ""
        if not re.fullmatch(r"/static/images/powers/[\w-]+\.(?:webp|png)", path, re.ASCII):
            entry["status"] = "no_image"
            continue
        name = Path(path).name
        entry.update(file=name, source=ORIGIN + path)
        if name not in fetched:
            dest = assets / name
            try:
                if dest.exists() and not refresh:
                    data = dest.read_bytes()
                else:
                    time.sleep(1.05)
                    data = fetch(entry["source"])
                size = inspect_image(data)
                if refresh or not dest.exists():
                    temp = dest.with_suffix(dest.suffix + ".part")
                    temp.write_bytes(data)
                    temp.replace(dest)
                fetched[name] = {
                    "size": size,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "status": "ready",
                }
            except (OSError, ValueError) as exc:
                fetched[name] = {"status": "unavailable", "error": str(exc)}
        entry.update(fetched[name])
        if (index + 1) % 25 == 0 or index + 1 == len(records):
            print(f"[{index + 1}/{len(records)}] synced {entry['id']} ({entry['status']})", flush=True)

    by_sha = {}
    for entry in entries:
        if entry["status"] != "ready":
            continue
        if "placeholder" in entry["file"]:
            entry["status"] = "ambiguous_image"
            entry["ambiguous_reason"] = "placeholder"
            continue
        by_sha.setdefault(entry["sha256"], []).append(entry)

    for sha, group in by_sha.items():
        if len(group) <= 1:
            continue
        distinct_names = {e["name"] for e in group}
        if len(distinct_names) == 1:
            # Same visible icon and same display name (e.g. directional variants): keep first, mark rest duplicate_alias.
            for extra in group[1:]:
                extra["status"] = "duplicate_alias"
                extra["canonical_id"] = group[0]["id"]
            continue
        cjk = [e for e in group if _is_cjk_name(e["name"])]
        if len(cjk) == 1:
            # One localized power and internal untranslated helper variants sharing its sprite.
            keep = cjk[0]
            for extra in group:
                if extra is not keep:
                    extra["status"] = "duplicate_alias"
                    extra["canonical_id"] = keep["id"]
            continue
        for entry in group:
            entry["status"] = "ambiguous_image"
            entry["ambiguous_with"] = [e["id"] for e in group if e is not entry]

    manifest = {
        "revision": revision,
        "catalog": f"https://raw.githubusercontent.com/ptrlrd/spire-codex/{revision}/data/zhs/powers.json",
        "origin": ORIGIN,
        "credit": "Game art © Mega Crit Games; community data via Spire Codex",
        "entries": entries,
    }
    tmp = folder / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(folder / "manifest.json")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=REVISION, help="Spire Codex stable data commit SHA")
    parser.add_argument("--refresh", action="store_true", help="重新获取现有图片")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("需要完整的上游 commit SHA")
    url = f"https://raw.githubusercontent.com/ptrlrd/spire-codex/{args.revision}/data/zhs/powers.json"
    manifest = sync(json.loads(fetch(url)), args.revision, ROOT / "data/power-gallery", args.refresh)
    print(dict(Counter(e["status"] for e in manifest["entries"])), flush=True)
    return int(any(e["status"] == "unavailable" for e in manifest["entries"]))


if __name__ == "__main__":
    raise SystemExit(main())
