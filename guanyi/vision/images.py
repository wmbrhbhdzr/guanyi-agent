"""Validate and normalize imported files and captured window pixels."""

import base64
import hashlib
import io
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from .config import MAX_EDGE

# Bound the decoded copy kept during same-frame reviews, even for a 40 MP input.
_MAX_CACHED_PIXELS = 4096 * 2160
_MAX_SOURCE_BYTES = 20 * 1024 * 1024


class ImageInputError(ValueError):
    pass


@dataclass(frozen=True)
class ImageFrame:
    png: bytes
    source_name: str
    original_size: tuple
    size: tuple
    source_sha256: str
    source_bytes: bytes = field(default=b"", repr=False, compare=False)
    _preview: Image.Image | None = field(default=None, repr=False, compare=False)
    _native: Image.Image | None = field(default=None, repr=False, compare=False)

    @property
    def sha256(self):
        return hashlib.sha256(self.png).hexdigest()

    @property
    def data_uri(self):
        return "data:image/png;base64," + base64.b64encode(self.png).decode("ascii")

    def metadata(self):
        return {"source_name": self.source_name, "original_size": list(self.original_size),
                "submitted_size": list(self.size), "source_sha256": self.source_sha256,
                "submitted_sha256": self.sha256, "submitted_bytes": len(self.png)}

    def submitted_image(self):
        """Independent RGB pixels of the submitted PNG, not the full-size source."""
        if self._preview is not None:
            return self._preview.copy()
        with Image.open(io.BytesIO(self.png)) as image:
            return image.convert("RGB")

    def native_image(self):
        """Same-frame RGB source, in the same EXIF orientation as the preview."""
        if self._native is not None:
            return self._native.copy()
        with Image.open(io.BytesIO(self.source_bytes or self.png)) as source:
            oriented = ImageOps.exif_transpose(source)
            if oriented.mode == "RGB":
                return oriented
            oriented = oriented.convert("RGBA")
        image = Image.new("RGB", oriented.size, "white")
        image.paste(oriented, mask=oriented.getchannel("A"))
        return image


def _validate_size(image):
    if min(image.size) < 64 or image.width * image.height > 40_000_000:
        raise ImageInputError("图片过小或像素过多，请选用清晰的游戏截图（至少64×64，最多4000万像素）")


def _validate_bytes(raw):
    if len(raw) > _MAX_SOURCE_BYTES:
        raise ImageInputError("图片超过20 MB，请裁剪为游戏区域后再识别")


def _png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _make_frame(image, name, original_size, raw, max_edge, keep_source, *, captured=False):
    native = image if keep_source and image.width * image.height <= _MAX_CACHED_PIXELS else None
    resize = max(image.size) > max_edge
    if resize:
        if native is not None:
            image = image.copy()  # thumbnail mutates in place; keep the full-resolution crop source.
        image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    extrema = image.getextrema()
    if all(high <= 8 for low, high in extrema) or all(low >= 247 for low, high in extrema):
        raise ImageInputError("图片接近纯黑或纯白，没有可识别内容，请换一张游戏截图")
    # Only a PNG we just encoded from clean RGB pixels can bypass normalization.
    png = raw if captured and not resize else _png(image)
    preview = image if keep_source and image.width * image.height <= _MAX_CACHED_PIXELS else None
    return ImageFrame(png, name, original_size, image.size, hashlib.sha256(raw).hexdigest(),
                      raw if keep_source else b"", _preview=preview, _native=native)


def prepare_capture(picture, path):
    """Save the original window pixels and prepare this same frame exactly once."""
    _validate_size(picture)
    if picture.mode != "RGB" or picture.info:
        # Non-native backends may supply transparency, orientation or PNG metadata.
        picture.save(path)
        return prepare_image(path, MAX_EDGE, keep_source=True)
    image = picture.copy()
    raw = _png(image)
    _validate_bytes(raw)
    frame = _make_frame(image, path.name, image.size, raw, MAX_EDGE, True, captured=True)
    path.write_bytes(raw)
    return frame


def prepare_image(path, max_edge=MAX_EDGE, *, keep_source=False):
    """Limit file/pixel size, apply orientation, remove metadata, encode PNG."""
    try:
        path = Path(path)
        if not path.is_file():
            raise ImageInputError("找不到截图文件，请重新选择")
        with path.open("rb") as stream:
            raw = stream.read(_MAX_SOURCE_BYTES + 1)
        _validate_bytes(raw)
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as source:
                if source.format not in ("PNG", "JPEG", "WEBP", "BMP"):
                    raise ImageInputError("请使用 PNG、JPEG、WebP 或 BMP 静态图片")
                if getattr(source, "n_frames", 1) != 1:
                    raise ImageInputError("暂不支持动画或多帧图片，请先导出一帧")
                _validate_size(source)
                original_size = source.size
                oriented = ImageOps.exif_transpose(source)
                if oriented.mode == "RGB" and not oriented.info:
                    image = oriented
                else:
                    # Flatten transparency on white and omit EXIF/text metadata.
                    rgba = oriented.convert("RGBA")
                    image = Image.new("RGB", rgba.size, "white")
                    image.paste(rgba, mask=rgba.getchannel("A"))
        return _make_frame(image, path.name, original_size, raw, max_edge, keep_source)
    except ImageInputError:
        raise
    except (OSError, ValueError, TypeError, UnidentifiedImageError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageInputError("无法读取这张图片，请检查文件是否损坏或换一张截图") from exc
