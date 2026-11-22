"""Background image decoding, with the same Pillow formats used by the scanner."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps
from PySide6.QtGui import QImage, QImageReader

MAX_DECODE_BYTES = 512 * 1024 * 1024


def decode_image(path: Path) -> QImage:
    """Decode an oriented original within the viewer allocation limit, with Pillow fallback."""
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    size = reader.size()
    if size.width() * size.height() * 4 > MAX_DECODE_BYTES:
        raise OSError("Image exceeds the 512 MiB viewer decode limit")
    image = reader.read()
    if not image.isNull():
        return image
    # Qt installations do not always have TIFF/HEIF plugins. Pillow is also used for import.
    with Image.open(path) as source:
        if source.width * source.height * 4 > MAX_DECODE_BYTES:
            raise OSError("Image exceeds the 512 MiB viewer decode limit")
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
        return QImage(rgba.tobytes(), rgba.width, rgba.height, QImage.Format.Format_RGBA8888).copy()
