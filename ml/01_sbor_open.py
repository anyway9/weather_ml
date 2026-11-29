"""Добавляет подвыборки двух лицензированных наборов к снимкам из Commons."""

import argparse
from hashlib import sha256
from pathlib import Path, PurePosixPath
import random
from zipfile import ZipFile

from .weather_data import ROOT, SOURCE_FIELDS, read_csv, write_csv

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MWD_LABELS = {"shine": "clear", "cloud": "cloudy", "rain": "rain"}
ZENODO_LABELS = {"fog_day": "fog", "rain_day": "rain", "snow_day": "snow"}
SOURCES = {
    "mwd": ("https://doi.org/10.17632/4drtyfjtfy.1", "Gbeminiyi Ajayi"),
    "zenodo": ("https://doi.org/10.5281/zenodo.20485335", "Diego Alberto Guevara Amaya, Jairo Serrano Castañeda"),
}


def import_photo(output, collection, source_name, label, content, source_url=""):
    key = f"{collection}-{sha256(source_name.encode()).hexdigest()[:16]}"
    path = f"{label}/{key}{PurePosixPath(source_name).suffix.lower()}"
    file = output / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(content)
    source, author = SOURCES[collection]
    return {
        "path": path, "class": label, "page_id": key, "title": source_name,
        "source_url": source, "image_url": source_url, "author": author,
        "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "collection": collection, "query": "", "sha256": sha256(content).hexdigest(),
    }


def append_mwd(output, archive, limit, rng):
    rows = []
    with ZipFile(archive) as files:
        paths = [PurePosixPath(name) for name in files.namelist()]
        for folder, label in MWD_LABELS.items():
            matched = sorted(path for path in paths if path.parent.name == folder
                             and path.suffix.lower() in IMAGE_EXTENSIONS)
            rng.shuffle(matched)
            for path in matched[:limit]:
                source_url = f"https://github.com/PerceptiLabs/Weather-Analysis/blob/main/{folder}/{path.name}"
                rows.append(import_photo(output, "mwd", path.as_posix(), label,
                                         files.read(path.as_posix()), source_url))
    return rows


def append_zenodo(output, extracted, limit, rng):
    rows = []
    paths = sorted(p for p in extracted.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    for folder, label in ZENODO_LABELS.items():
        matched = [path for path in paths if folder in path.relative_to(extracted).parts[:-1]]
        rng.shuffle(matched)
        for path in matched[:limit]:
            rows.append(import_photo(output, "zenodo", path.relative_to(extracted).as_posix(),
                                     label, path.read_bytes()))
    if not rows:
        raise ValueError("В распакованных материалах Zenodo не найдены дневные фото тумана, дождя и снега.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "raw")
    parser.add_argument("--output", type=Path, default=ROOT / "review" / "raw-mixed")
    parser.add_argument("--mwd", type=Path, help="ZIP-архив PerceptiLabs Weather Analysis")
    parser.add_argument("--zenodo", type=Path, help="Распакованная папка Adverse Environmental and Lighting Image Dataset")
    parser.add_argument("--limit", type=int, default=125, help="Не больше этого числа фото на класс из архива")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.resolve() == args.raw.resolve() or (not args.mwd and not args.zenodo) or args.limit < 1:
        parser.error("Укажите отдельную папку назначения, хотя бы один дополнительный источник и положительный лимит.")
    rows = read_csv(args.raw / "sources.csv")
    for row in rows:
        source = args.raw / row["path"]
        target = args.output / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    rng = random.Random(args.seed)
    imported = []
    if args.mwd:
        imported.extend(append_mwd(args.output, args.mwd, args.limit, rng))
    if args.zenodo:
        imported.extend(append_zenodo(args.output, args.zenodo, args.limit, rng))
    write_csv(args.output / "sources.csv", rows + imported, SOURCE_FIELDS)
    print(f"Commons: {len(rows)}. Добавлено из открытых наборов: {len(imported)}.")


if __name__ == "__main__":
    main()
