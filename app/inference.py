"""Обработка загруженных фотографий для сайта."""

from PIL import Image

from ml.weather_data import ROOT
from ml.weather_image import as_rgb, check_size

MODEL = ROOT / "runs" / "course" / "model.pt"
MAX_PIXELS = 24_000_000
PHOTO_FORMATS = ("JPEG", "PNG", "WEBP")
BAD_PHOTO = "Изображение не читается. Выберите фото в формате JPG, PNG или WebP."
LARGE_PHOTO = "В изображении больше 24 мегапикселей. Уменьшите его и загрузите снова."


def classify_photo(source, model, classes):
    from ml.weather_model import predict_image

    try:
        with Image.open(source, formats=PHOTO_FORMATS) as opened:
            check_size(opened)
            if opened.width * opened.height > MAX_PIXELS:
                raise ValueError(LARGE_PHOTO)
            photo = as_rgb(opened)
    except Image.DecompressionBombError as error:
        raise ValueError(LARGE_PHOTO) from error
    except (OSError, SyntaxError) as error:
        raise ValueError(BAD_PHOTO) from error
    return photo, predict_image(model, classes, photo)
