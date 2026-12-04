"""Encode camera images in the format expected by inference backends."""

import base64
from io import BytesIO

from PIL import Image


def encode_jpeg(image: Image.Image) -> str:
    with BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=94)
        return base64.b64encode(buffer.getvalue()).decode("ascii")
