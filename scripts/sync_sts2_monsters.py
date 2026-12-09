"""Populate the local STS2 monster sprite cache from a pinned public catalog."""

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
    req = Request(url, headers={"User-Agent":"GuanYi/1.0 (local educational reference gallery)"})
    with urlopen(req, timeout=30) as response:
        body = response.read(12*1024*1024+1)
    if len(body) > 12*1024*1024:
        raise ValueError("asset is too large")
    return body


def inspect_image(data):
    with Image.open(io.BytesIO(data)) as im:
        if im.format not in ("WEBP","PNG") or im.width*im.height > 10000000:
            raise ValueError("unexpected image")
        im.load()
        return list(im.size)


def sync(records, revision, folder, refresh=False):
    assets = folder/"assets"
    assets.mkdir(parents=True, exist_ok=True)
    entries, fetched = [], {}
    for row in records:
        entry = {"id":row["id"], "name":row["name"]}
        entries.append(entry)
        path = row.get("image_url") or ""
        if not re.fullmatch(r"/static/images/monsters/[\w-]+\.(?:webp|png)", path, re.ASCII):
            entry["status"] = "no_image"
            continue
        name = Path(path).name
        entry.update(file=name, source=ORIGIN+path)
        if name not in fetched:
            dest = assets/name
            try:
                if dest.exists() and not refresh:
                    data = dest.read_bytes()
                else:
                    time.sleep(1.05)
                    data = fetch(entry["source"])
                size = inspect_image(data)
                if refresh or not dest.exists():
                    temp = dest.with_suffix(dest.suffix+".part")
                    temp.write_bytes(data)
                    temp.replace(dest)
                fetched[name] = {"size":size, "sha256":hashlib.sha256(data).hexdigest(), "status":"ready"}
            except (OSError, ValueError) as exc:
                fetched[name] = {"status":"unavailable", "error":str(exc)}
        entry.update(fetched[name])
    counts = Counter(e.get("sha256") for e in entries if e["status"] == "ready")
    for entry in entries:
        if entry["status"] == "ready" and ("placeholder" in entry["file"] or counts[entry["sha256"]] > 1):
            entry["status"] = "ambiguous_image"
    manifest = {"revision":revision, "catalog":f"https://raw.githubusercontent.com/ptrlrd/spire-codex/{revision}/data/zhs/monsters.json",
                "origin":ORIGIN, "credit":"Game art © Mega Crit Games; community data via Spire Codex",
                "entries":entries}
    tmp = folder/"manifest.json.tmp"
    tmp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    tmp.replace(folder/"manifest.json")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=REVISION, help="Spire Codex stable data commit SHA")
    parser.add_argument("--refresh", action="store_true", help="重新获取现有图片")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("需要完整的上游 commit SHA")
    url = f"https://raw.githubusercontent.com/ptrlrd/spire-codex/{args.revision}/data/zhs/monsters.json"
    manifest = sync(json.loads(fetch(url)), args.revision, ROOT/"data/monster-gallery", args.refresh)
    print(dict(Counter(e["status"] for e in manifest["entries"])))
    return int(any(e["status"]=="unavailable" for e in manifest["entries"]))


if __name__ == "__main__":
    raise SystemExit(main())
