"""Локальное веб-приложение «Погода по фото»."""

import argparse
from base64 import b64encode
from html import escape
from pathlib import Path

import gradio as gr
from PIL import Image
import torch

from ml.weather_data import LABELS, MIN_SIDE, ROOT
from ml.weather_image import as_rgb, check_size
from ml.weather_model import load_model, predict_image

APP = Path(__file__).resolve().parent
ASSETS = APP / "assets"
MODEL = ROOT / "runs" / "course" / "model.pt"
MAX_UPLOAD_SIZE = "15mb"
MAX_PIXELS = 24_000_000
PHOTO_FORMATS = ("JPEG", "PNG", "WEBP")

HEADER = """
<header id="top" class="site-header">
  <nav aria-label="Навигация">
    <a class="site-name" href="#top">Погода по фото</a>
    <a class="nav-action" href="#photo-workspace">К загрузке <span aria-hidden="true">↓</span></a>
  </nav>
</header>
<section class="hero" aria-labelledby="page-title">
  <div class="hero-inner">
    <h1 id="page-title"><span class="hero-heading">Погода</span> <span class="hero-script">по фото</span></h1>
    <p>Загрузите дневной снимок с улицы. Модель определит, какая на нём погода.</p>
  </div>
</section>
"""


def style_sheet():
    css = (APP / "style.css").read_text(encoding="utf-8")
    for token, filename in (
        ("HERO_IMAGE", "midnight-sky.webp"),
        ("DISPLAY_FONT", "robotocondensed.woff2"),
        ("SCRIPT_FONT", "caveat.woff2"),
    ):
        encoded = b64encode((ASSETS / filename).read_bytes()).decode("ascii")
        css = css.replace(token, encoded)
    return css


def percent(score):
    return f"{score * 100:.1f}".replace(".", ",") + "%"


def result_markup(scores=None, error=None):
    """Отображает пустой результат, оценки модели или ошибку загрузки."""
    heading = '<p class="result-state">Результат появится после загрузки фото.</p>'
    entries = [(label, None) for label in LABELS.values()]
    if error:
        heading = f'<p class="result-state result-error" role="alert">{escape(error)}</p>'
    elif scores:
        entries = list(scores.items())
        label, score = entries[0]
        heading = (
            '<div class="winner">'
            f'<p>Ответ модели<strong>{escape(label)}</strong></p>'
            f'<p class="winner-score">{percent(score)}</p></div>'
        )

    rows = []
    for label, score in entries:
        value = percent(score) if score is not None else "—"
        width = f"{100 * score:.4f}%" if score is not None else "0%"
        rows.append(
            f'<li><div class="score-label"><span>{escape(label)}</span><span>{value}</span></div>'
            f'<div class="score-track" aria-hidden="true"><span style="width:{width}"></span></div></li>'
        )
    return f'<div aria-live="polite">{heading}<ul class="scores">{"".join(rows)}</ul></div>'


def analyze_photo(path, model, classes):
    with Image.open(path, formats=PHOTO_FORMATS) as opened:
        check_size(opened)
        if opened.width * opened.height > MAX_PIXELS:
            raise ValueError("В изображении больше 24 мегапикселей. Уменьшите его и загрузите снова.")
        photo = as_rgb(opened)
    scores = predict_image(model, classes, photo)
    photo.thumbnail((1000, 650), Image.Resampling.LANCZOS)
    return photo, scores


def build_demo(model_path):
    model, checkpoint = load_model(model_path)
    classes = checkpoint["classes"]

    def show_upload(path):
        if not path:
            return reset()
        try:
            thumbnail, scores = analyze_photo(path, model, classes)
        except ValueError as error:
            message = str(error)
        except Image.DecompressionBombError:
            message = "Изображение слишком большое. Уменьшите его и загрузите снова."
        except (OSError, SyntaxError):
            message = "Изображение не читается. Выберите фото в формате JPG, PNG или WebP."
        else:
            return (gr.update(value=thumbnail, visible=True), gr.update(visible=False),
                    result_markup(scores), gr.update(visible=True), gr.update(label="Заменить фото"))
        return (gr.update(value=None, visible=False), gr.update(visible=True),
                result_markup(error=message), gr.update(visible=True), gr.update(label="Выбрать фото"))

    def reset():
        return (gr.update(value=None, visible=False), gr.update(visible=True),
                result_markup(), gr.update(visible=False), gr.update(value=None, label="Выбрать фото"))

    description = (
        f"JPG, PNG или WebP · от {MIN_SIDE} × {MIN_SIDE} пикселей · до 15&nbsp;МБ"
    )
    with gr.Blocks(title="Погода по фото", analytics_enabled=False, delete_cache=(3600, 3600)) as demo:
        gr.HTML(HEADER, elem_id="weather-header")
        with gr.Row(elem_id="photo-workspace", equal_height=True):
            with gr.Column(min_width=295, elem_id="upload-panel", elem_classes="haze-card"):
                gr.HTML(f'<div class="card-title"><h2>Фотография</h2><p>{description}</p></div>')
                placeholder = gr.HTML(
                    '<div class="photo-placeholder"><span class="upload-mark" aria-hidden="true">↑</span>'
                    '<p>Здесь появится загруженное фото</p></div>'
                )
                preview = gr.Image(
                    label="Загруженная фотография", show_label=False,
                    visible=False, interactive=False, height=220, format="webp", buttons=[],
                    elem_id="photo-preview",
                )
                with gr.Row(elem_classes="photo-controls"):
                    upload = gr.UploadButton("Выбрать фото", type="filepath", variant="secondary",
                                             elem_classes="light-action")
                    clear = gr.Button("Сбросить", visible=False, variant="secondary",
                                      elem_classes="light-action")
            with gr.Column(min_width=295, elem_id="result-panel", elem_classes="haze-card"):
                gr.HTML('<div class="card-title"><h2>Результат</h2></div>')
                result = gr.HTML(result_markup(), elem_id="weather-result")
        gr.HTML(
            '<footer class="site-footer"><p>Курсовой проект · ResNet‑18</p></footer>',
            elem_id="weather-footer",
        )
        outputs = [preview, placeholder, result, clear, upload]
        upload.upload(show_upload, upload, outputs, api_name="classify", trigger_mode="always_last",
                      concurrency_id="weather-photo", show_progress="minimal")
        clear.click(reset, outputs=outputs, api_visibility="private", concurrency_id="weather-photo",
                    show_progress="hidden")
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL, help="Путь к сохранённой модели")
    parser.add_argument("--port", type=int, default=7860, help="Порт локального сайта")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Файл модели не найден: {args.model}")
    if not 1024 <= args.port <= 65535:
        parser.error("Укажите порт от 1024 до 65535.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    demo = build_demo(args.model)
    demo.launch(
        server_name="127.0.0.1", server_port=args.port, share=False, ssr_mode=False,
        footer_links=[], run_history=False, max_file_size=MAX_UPLOAD_SIZE,
        css=style_sheet(),
    )


if __name__ == "__main__":
    main()
