"""Safe image loading, integrity checks and perceptual hashing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

# Guard against decompression bombs while allowing large radiographs.
Image.MAX_IMAGE_PIXELS = 400_000_000


@dataclass
class ImageCheck:
    ok: bool
    width: int | None = None
    height: int | None = None
    mode: str | None = None
    format: str | None = None
    error: str | None = None


def verify_image(path: str | Path) -> ImageCheck:
    """Fully decode an image to detect truncation/corruption."""
    try:
        with Image.open(path) as im:
            im.verify()  # header/structure check
        with Image.open(path) as im:
            im.load()    # full decode (catches truncated data)
            return ImageCheck(True, im.width, im.height, im.mode, im.format)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return ImageCheck(False, error=f"{type(exc).__name__}: {exc}")


def to_uint8_rgb(im: Image.Image) -> Image.Image:
    """Convert any PIL mode (incl. 16-bit grayscale) to 8-bit RGB."""
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(im, dtype=np.float32)
        lo, hi = float(np.percentile(arr, 0.5)), float(np.percentile(arr, 99.5))
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255.0
        im = Image.fromarray(arr.astype(np.uint8), mode="L")
    return im.convert("RGB")


def _decode(path: str | Path) -> Image.Image:
    """Any PIL format, or DICOM with its display window applied (MONOCHROME1 stores bright as low)."""
    if Path(path).suffix.lower() in (".dcm", ".dicom"):
        import pydicom
        from pydicom.pixels import apply_voi_lut

        ds = pydicom.dcmread(path)
        arr = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)
        return Image.fromarray(arr.max() - arr if ds.PhotometricInterpretation == "MONOCHROME1" else arr)
    with Image.open(path) as im:
        im.load()
        return im.copy()


def load_image_rgb(path: str | Path, max_side: int | None = None) -> Image.Image:
    """Load an image as RGB, optionally downscaling so the longest side <= max_side."""
    rgb = to_uint8_rgb(_decode(path))
    if max_side and max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
    return rgb


def perceptual_hash(path: str | Path, hash_size: int = 8) -> str:
    """64-bit DCT perceptual hash (hex) of the grayscale image."""
    import imagehash

    return str(imagehash.phash(to_uint8_rgb(_decode(path)).convert("L"), hash_size=hash_size))


def hamming_hex(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")
