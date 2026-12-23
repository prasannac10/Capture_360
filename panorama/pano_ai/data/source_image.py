"""Decode a source photo in the pixel orientation used by its camera model."""
from PIL import Image, ImageOps


def read_rgb(path, *, upright=False):
    with Image.open(path) as image:
        if upright:
            image = ImageOps.exif_transpose(image)
        return image.convert('RGB')
