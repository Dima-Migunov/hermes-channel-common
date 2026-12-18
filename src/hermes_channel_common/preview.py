"""Bounded JPEG previews for raster images served to channel clients."""

from __future__ import annotations

import base64
import io
import os
import stat
from pathlib import Path
from typing import Optional, Union

SUPPORTED_PREVIEW_MIMES = frozenset(
    {"image/png", "image/jpeg", "image/gif", "image/webp"}
)
PREVIEW_SOURCE_MAX_BYTES = 16 * 1024 * 1024
PREVIEW_SOURCE_MAX_EDGE = 8192
PREVIEW_SOURCE_MAX_PIXELS = 16_000_000
PREVIEW_MAX_EDGE = 640
PREVIEW_MAX_JPEG_BYTES = 24 * 1024
PREVIEW_MAX_BASE64_CHARS = 32768

_QUALITY_STEPS = (80, 70, 60, 50, 40, 30, 20, 10)
_MIN_ENCODED_EDGE = 16


def image_preview_base64(
    path: Union[str, Path], mime: str
) -> Optional[str]:
    """Return a bounded standard-base64 JPEG preview, or None on any failure."""
    if not isinstance(mime, str) or mime.lower() not in SUPPORTED_PREVIEW_MIMES:
        return None
    try:
        target = Path(path)
        info = os.stat(target)
        if not stat.S_ISREG(info.st_mode):
            return None
        if info.st_size > PREVIEW_SOURCE_MAX_BYTES:
            return None
    except Exception:
        return None

    try:
        from PIL import Image, ImageOps
    except Exception:
        return None

    try:
        with Image.open(target) as source:
            width, height = source.size
            if width <= 0 or height <= 0:
                return None
            if width > PREVIEW_SOURCE_MAX_EDGE or height > PREVIEW_SOURCE_MAX_EDGE:
                return None
            if width * height > PREVIEW_SOURCE_MAX_PIXELS:
                return None
            source.seek(0)
            source.load()
            oriented = ImageOps.exif_transpose(source)
            rgba = oriented.convert("RGBA")
            flattened = Image.new("RGB", rgba.size, (255, 255, 255))
            flattened.paste(rgba, mask=rgba.getchannel("A"))
    except Exception:
        return None

    try:
        return _encode_bounded(flattened, Image.Resampling.LANCZOS)
    except Exception:
        return None


def _downscale(image, max_edge, resample):
    width, height = image.size
    longest = max(width, height)
    if longest <= max_edge:
        return image
    scale = max_edge / longest
    new_width = max(1, min(max_edge, round(width * scale)))
    new_height = max(1, min(max_edge, round(height * scale)))
    return image.resize((new_width, new_height), resample)


def _encode_bounded(image, resample) -> Optional[str]:
    target_edge = PREVIEW_MAX_EDGE
    while True:
        candidate = _downscale(image, target_edge, resample)
        for quality in _QUALITY_STEPS:
            buffer = io.BytesIO()
            candidate.save(buffer, format="JPEG", quality=quality, optimize=True)
            raw = buffer.getvalue()
            if len(raw) > PREVIEW_MAX_JPEG_BYTES:
                continue
            encoded = base64.b64encode(raw).decode("ascii")
            if len(encoded) <= PREVIEW_MAX_BASE64_CHARS:
                return encoded
        longest = max(candidate.size)
        next_edge = int(longest * 0.75)
        if next_edge < _MIN_ENCODED_EDGE or next_edge >= longest:
            return None
        target_edge = next_edge
