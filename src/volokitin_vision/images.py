"""Decode upright RGB without silently clipping high dynamic range inputs."""
from pathlib import Path

from PIL import Image, ImageOps


def _rgb(image):
    # Pillow may expose a multichannel 16-bit PNG as RGB while its decoder
    # still knows the original sample width. Check before decoding the pixels.
    raw_modes = [str(tile[3]) for tile in getattr(image, "tile", ())]
    bits = getattr(image, "tag_v2", {}).get(258, ())
    if isinstance(bits, int):
        bits = (bits,)
    if (image.mode.startswith("I") or image.mode == "F" or any(b > 8 for b in bits)
            or any(";16" in mode or ";32" in mode for mode in raw_modes)):
        raise ValueError("High bit depth or floating-point image. Convert explicitly to 8-bit RGB first.")
    return ImageOps.exif_transpose(image).convert("RGB")


def open_rgb(source):
    try:
        if isinstance(source, Image.Image):
            return _rgb(source)
        with Image.open(Path(source).expanduser()) as image:
            return _rgb(image)
    except Image.DecompressionBombError as exc:
        raise ValueError("Image exceeds Pillow's safe pixel limit. Supply a smaller source.") from exc
