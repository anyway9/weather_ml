"""ASGI-приложение для развёртывания на Vercel."""

from functools import cache
from io import BytesIO
from threading import Lock

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse

from app.inference import MODEL, classify_photo
from app.presentation import APP, HEADER, result_markup, style_sheet

MAX_UPLOAD_BYTES = 4_000_000
MODEL_LOCK = Lock()

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@cache
def load_cpu_model():
    import torch

    from ml.weather_model import load_model

    torch.set_num_threads(min(torch.get_num_threads(), 2))
    model, checkpoint = load_model(MODEL)
    return model, checkpoint["classes"]


@cache
def home_markup():
    return (
        (APP / "site.html").read_text(encoding="utf-8")
        .replace("<!-- HEADER -->", HEADER)
        .replace("<!-- STYLES -->", style_sheet())
        .replace("<!-- RESULT -->", result_markup())
        .replace("<!-- MAX_UPLOAD_BYTES -->", str(MAX_UPLOAD_BYTES))
    )


@app.get("/", response_class=HTMLResponse)
def home():
    return home_markup()


@app.get("/app.js", include_in_schema=False)
def javascript():
    return FileResponse(APP / "site.js", media_type="text/javascript")


def analyze_upload(data):
    with MODEL_LOCK:
        model, classes = load_cpu_model()
    try:
        _, scores = classify_photo(data, model, classes)
    except ValueError as error:
        return HTMLResponse(result_markup(error=str(error)), status_code=422)
    return HTMLResponse(result_markup(scores))


@app.post("/api/classify", response_class=HTMLResponse)
async def classify(request: Request):
    with BytesIO() as photo:
        async for chunk in request.stream():
            if photo.tell() + len(chunk) > MAX_UPLOAD_BYTES:
                message = "Файл больше 4 МБ. Уменьшите его и загрузите снова."
                return HTMLResponse(result_markup(error=message), status_code=413)
            photo.write(chunk)
        if not photo.tell():
            return HTMLResponse(result_markup(error="Выберите фото."), status_code=422)
        photo.seek(0)
        return await run_in_threadpool(analyze_upload, photo)
