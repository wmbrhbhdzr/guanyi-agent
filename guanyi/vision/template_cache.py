"""Rebuildable, numeric-only cache for static STS2 sprite features."""

import hashlib
import io
import struct
import tempfile
from pathlib import Path

import cv2
import numpy as np
import PIL


_LIMIT = 64 * 1024 * 1024


def _read(path, key, count, unpack):
    with path.open("rb") as stream:
        if stream.read(32) != key:
            return None
        checksum = stream.read(32)
        size = path.stat().st_size - 64
        if not 0 < size <= _LIMIT:
            return None
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).digest() != checksum:
        return None
    stream = io.BytesIO(data)
    rows = [unpack(stream) for _ in range(count)]
    if stream.read(1):
        return None
    return rows


def _write(path, key, rows, pack):
    stream = io.BytesIO()
    for variants in rows:
        pack(stream, variants)
        if stream.tell() > _LIMIT:
            return
    data = stream.getvalue()
    # Never expose a half-written file to another CLI or desktop process.
    out = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(out.name)
    try:
        with out:
            out.write(key + hashlib.sha256(data).digest())
            out.write(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def gallery_variants(entries, folder, cache, recipe, build, pack, unpack):
    """Bind ordered features to verified source bytes, never to a previous frame."""
    # Bump the corresponding recipe whenever feature extraction or layout changes.
    fingerprint = hashlib.sha256(f"{recipe}:{PIL.__version__}:{cv2.__version__}:{np.__version__}".encode())
    sources = []
    for entry in entries:
        if entry.get("status", "ready") != "ready":
            continue
        try:
            data = (folder / Path(entry["file"]).name).read_bytes()
        except OSError:
            continue
        digest = hashlib.sha256(data).digest()
        if entry.get("sha256") and digest.hex() != entry["sha256"]:
            continue
        fingerprint.update(digest)
        sources.append((entry, data))

    key = fingerprint.digest()
    rows = None
    if cache and sources:
        try:
            rows = _read(cache, key, len(sources), unpack)
        except (OSError, ValueError, struct.error):
            pass
    if rows is None:
        rows = []
        for _, data in sources:
            try:
                rows.append(build(data))
            except (OSError, ValueError, cv2.error):
                # A transient decoding error must not become a permanent cached miss.
                cache = None
                rows.append([])
        if cache and sources:
            try:
                _write(cache, key, rows, pack)
            except (OSError, ValueError, struct.error):
                pass  # Read-only deployments still use freshly computed templates.
    return [(entry, row) for (entry, _), row in zip(sources, rows) if row]
