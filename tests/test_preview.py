"""Bounded preview helper eligibility and output checks."""

from __future__ import annotations

import base64
import io
import random
import sys
from pathlib import Path

import pytest
from PIL import Image

from hermes_channel_common.preview import (
    PREVIEW_MAX_BASE64_CHARS,
    PREVIEW_MAX_EDGE,
    PREVIEW_MAX_JPEG_BYTES,
    PREVIEW_SOURCE_MAX_BYTES,
    PREVIEW_SOURCE_MAX_EDGE,
    PREVIEW_SOURCE_MAX_PIXELS,
    image_preview_base64,
)

SUPPORTED_FORMATS = [
    ("image/png", "PNG"),
    ("image/jpeg", "JPEG"),
    ("image/gif", "GIF"),
    ("image/webp", "WEBP"),
]


def _png(path: Path, size=(32, 16), color=(255, 0, 0)) -> Path:
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def test_unsupported_mime_returns_no_preview(tmp_path: Path) -> None:
    source = _png(tmp_path / "image.png")
    assert image_preview_base64(source, "image/bmp") is None
    assert image_preview_base64(source, "application/octet-stream") is None


def test_file_over_source_size_limit_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "oversized.png"
    with source.open("wb") as handle:
        handle.truncate(PREVIEW_SOURCE_MAX_BYTES + 1)
    assert image_preview_base64(source, "image/png") is None


def test_source_edge_over_limit_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "wide.png"
    Image.new("1", (PREVIEW_SOURCE_MAX_EDGE + 1, 1)).save(source, format="PNG")
    assert image_preview_base64(source, "image/png") is None


def test_source_pixel_count_over_limit_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "pixels.png"
    height = PREVIEW_SOURCE_MAX_PIXELS // PREVIEW_SOURCE_MAX_EDGE + 1
    image = Image.new("1", (PREVIEW_SOURCE_MAX_EDGE, height))
    assert image.width * image.height > PREVIEW_SOURCE_MAX_PIXELS
    image.save(source, format="PNG")
    assert image_preview_base64(source, "image/png") is None


@pytest.mark.parametrize(("mime", "image_format"), SUPPORTED_FORMATS)
def test_supported_mime_produces_preview(
    tmp_path: Path, mime: str, image_format: str
) -> None:
    source = tmp_path / "image"
    Image.new("RGB", (32, 16), (10, 20, 30)).save(source, format=image_format)
    assert image_preview_base64(source, mime)


def _decode_preview(encoded: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(encoded)))


def test_transparent_png_is_flattened_onto_white(tmp_path: Path) -> None:
    source = tmp_path / "transparent.png"
    image = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    image.save(source, format="PNG")
    preview = _decode_preview(image_preview_base64(source, "image/png"))
    assert preview.format == "JPEG"
    assert preview.mode == "RGB"
    red, green, blue = preview.getpixel((8, 8))
    assert red > 245 and green > 245 and blue > 245


def test_jpeg_exif_orientation_is_applied(tmp_path: Path) -> None:
    source = tmp_path / "oriented.jpg"
    image = Image.new("RGB", (40, 20), (200, 50, 50))
    exif = Image.Exif()
    exif[274] = 6
    image.save(source, format="JPEG", exif=exif)
    preview = _decode_preview(image_preview_base64(source, "image/jpeg"))
    assert preview.size == (20, 40)


@pytest.mark.parametrize(("mime", "image_format"), [("image/gif", "GIF"), ("image/webp", "WEBP")])
def test_animated_image_uses_first_frame(
    tmp_path: Path, mime: str, image_format: str
) -> None:
    source = tmp_path / "animated"
    first = Image.new("RGB", (32, 32), (255, 0, 0))
    second = Image.new("RGB", (32, 32), (0, 0, 255))
    first.save(
        source,
        format=image_format,
        save_all=True,
        append_images=[second],
        duration=100,
        loop=0,
    )
    preview = _decode_preview(image_preview_base64(source, mime))
    red, green, blue = preview.convert("RGB").getpixel((16, 16))
    assert red > 180 and green < 80 and blue < 80


def _assert_bounded_jpeg(encoded: str) -> Image.Image:
    raw = base64.b64decode(encoded, validate=True)
    assert raw.startswith(b"\xff\xd8\xff")
    assert len(raw) <= PREVIEW_MAX_JPEG_BYTES
    assert len(encoded) <= PREVIEW_MAX_BASE64_CHARS
    preview = Image.open(io.BytesIO(raw))
    assert preview.format == "JPEG"
    assert max(preview.size) <= PREVIEW_MAX_EDGE
    return preview


def test_large_image_is_resized_within_output_budget(tmp_path: Path) -> None:
    source = tmp_path / "large.png"
    Image.new("RGB", (1200, 800), (30, 120, 200)).save(source, format="PNG")
    encoded = image_preview_base64(source, "image/png")
    assert encoded is not None
    preview = _assert_bounded_jpeg(encoded)
    assert preview.size == (640, 427)


def test_small_image_is_not_upscaled(tmp_path: Path) -> None:
    source = tmp_path / "small.png"
    Image.new("RGB", (32, 16), (30, 120, 200)).save(source, format="PNG")
    encoded = image_preview_base64(source, "image/png")
    assert encoded is not None
    preview = _assert_bounded_jpeg(encoded)
    assert preview.size == (32, 16)


def test_detailed_image_is_reduced_to_fit_budget(tmp_path: Path) -> None:
    width, height = 640, 480
    rng = random.Random(1)
    pixels = bytes(rng.randrange(256) for _ in range(width * height * 3))
    source = tmp_path / "detailed.png"
    Image.frombytes("RGB", (width, height), pixels).save(source, format="PNG")
    encoded = image_preview_base64(source, "image/png")
    assert encoded is not None
    preview = _assert_bounded_jpeg(encoded)
    assert max(preview.size) < width


def test_corrupt_file_returns_no_preview_and_is_unchanged(tmp_path: Path) -> None:
    source = tmp_path / "corrupt.png"
    original = b"not a readable png image"
    source.write_bytes(original)
    assert image_preview_base64(source, "image/png") is None
    assert source.read_bytes() == original


def test_missing_file_returns_no_preview(tmp_path: Path) -> None:
    assert image_preview_base64(tmp_path / "missing.png", "image/png") is None


def test_unavailable_pillow_returns_no_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _png(tmp_path / "image.png")
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "PIL.Image", None)
    assert image_preview_base64(source, "image/png") is None


def test_encoder_failure_returns_no_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _png(tmp_path / "image.png")

    def fail_save(self, *args, **kwargs):
        raise OSError("encoder failed")

    monkeypatch.setattr(Image.Image, "save", fail_save)
    assert image_preview_base64(source, "image/png") is None
