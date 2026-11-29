"""Оформление сайта и результаты распознавания."""

from base64 import b64encode
from html import escape
from pathlib import Path

from ml.weather_data import LABELS

APP = Path(__file__).resolve().parent
ASSETS = APP / "assets"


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
