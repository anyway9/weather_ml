"""Локальное веб-приложение «Погода по фото»."""

import argparse
from pathlib import Path

import gradio as gr
from PIL import Image
import torch

from ml.weather_data import MIN_SIDE
from ml.weather_model import load_model

from .inference import MODEL, classify_photo
from .presentation import HEADER, result_markup, style_sheet

MAX_UPLOAD_SIZE = "15mb"


def analyze_photo(path, model, classes):
    photo, scores = classify_photo(path, model, classes)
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
