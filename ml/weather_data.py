"""Метки и общие операции с файлами для этапов курсовой."""

import csv
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
LABELS = {
    "clear": "Ясно",
    "cloudy": "Облачно",
    "fog": "Туман",
    "rain": "Дождь",
    "snow": "Снег",
}
SPLITS = ("train", "val", "test")
MIN_SIDE = 64
SOURCE_FIELDS = (
    "path", "class", "page_id", "title", "source_url", "image_url",
    "author", "license", "license_url", "collection", "query", "sha256",
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    # В Windows открытая читающая копия CSV может кратковременно блокировать замену.
    for attempt in range(6):
        try:
            temp.replace(path)
            break
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.1 * (attempt + 1))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
