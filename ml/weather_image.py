"""Одинаковая обработка исходных фото при очистке и при предсказании."""

from PIL import Image, ImageOps

from .weather_data import MIN_SIDE


def as_rgb(image):
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def check_size(image):
    if min(image.size) < MIN_SIDE:
        raise ValueError(f"Слишком маленькое изображение. Нужно от {MIN_SIDE} пикселей по каждой стороне.")
