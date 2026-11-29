"""Проверка изображений, визуальный отбор и деление на train, val, test."""

import argparse
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError

from .weather_data import LABELS, MIN_SIDE, ROOT, SPLITS, read_csv, write_csv, write_json
from .weather_image import as_rgb

REASONS = ("broken", "too_small", "visual", "exact_duplicate", "near_duplicate", "conflict")
SIZE_LIMIT = 500
MIN_RAW_PER_CLASS = 200
MIN_CLEAN_PER_CLASS = 150
REVIEW_FIELDS = ("path", "decision", "note")
AUDIT_FIELDS = (
    "path", "class", "collection", "width", "height", "mode", "format", "md5", "dhash", "status", "note",
)


def source_rgb(image, collection):
    rgb = as_rgb(image)
    if collection == "mwd":
        # В копии PerceptiLabs красный и синий записаны в обратном порядке.
        red, green, blue = rgb.split()
        rgb = Image.merge("RGB", (blue, green, red))
    return rgb


def fingerprints(image):
    gray = image.convert("L")
    x = np.array(gray.resize((9, 8), Image.Resampling.LANCZOS))
    y = np.array(gray.resize((8, 9), Image.Resampling.LANCZOS))

    def hash_pair(horizontal, vertical):
        a = np.packbits(horizontal[:, 1:] > horizontal[:, :-1]).tobytes()
        b = np.packbits(vertical[1:, :] > vertical[:-1, :]).tobytes()
        return int.from_bytes(a + b, "big")

    colors = np.asarray(image.resize((12, 12), Image.Resampling.BOX), dtype=np.int16)
    return hash_pair(x, y), hash_pair(x[:, ::-1], y[:, ::-1]), colors


def scan(raw, sources, review):
    audit = []
    signatures = {}
    for source in sources:
        name = source["path"]
        path = raw / name
        collection = source["collection"]
        row = {"path": name, "class": source["class"], "collection": collection, "status": "ok", "note": ""}
        audit.append(row)
        try:
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != source["sha256"]:
                raise ValueError(f"Файл изменился после сбора: {path}")
            row["md5"] = hashlib.md5(content).hexdigest()
            with Image.open(BytesIO(content)) as opened:
                row.update(width=opened.width, height=opened.height, mode=opened.mode, format=opened.format)
                opened.verify()
            with Image.open(BytesIO(content)) as opened:
                opened.load()
                if min(opened.size) < MIN_SIDE:
                    row["status"] = "too_small"
                    continue
                rgb = source_rgb(opened, collection)
                dhash, mirrored, colors = fingerprints(rgb)
                row["dhash"] = f"{dhash:032x}"
            decision = review.get(name)
            if decision and decision["decision"] == "reject":
                row.update(status="visual", note=decision["note"])
                continue
            signatures[name] = dhash, mirrored, colors
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError, SyntaxError) as error:
            row.update(status="broken", note=str(error))
    return audit, signatures


def find_duplicates(audit, signatures):
    rows = [row for row in audit if row["status"] == "ok"]
    parents = list(range(len(rows)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    pairs = []
    for i, row in enumerate(rows):
        dhash, _, colors = signatures[row["path"]]
        for j in range(i):
            other = rows[j]
            if row["md5"] == other["md5"]:
                parents[root(i)] = root(j)
                continue
            other_hash, mirrored, other_colors = signatures[other["path"]]
            normal_distance = (dhash ^ other_hash).bit_count()
            mirror_distance = (dhash ^ mirrored).bit_count()
            normal_match = normal_distance <= 8 and np.abs(colors - other_colors).mean() <= 14
            mirror_match = mirror_distance <= 8 and np.abs(colors - other_colors[:, ::-1]).mean() <= 14
            if normal_match or mirror_match:
                parents[root(i)] = root(j)
                distance = min(normal_distance, mirror_distance) if normal_match and mirror_match else (
                    normal_distance if normal_match else mirror_distance
                )
                pairs.append({"first": other["path"], "second": row["path"], "distance": distance,
                              "mirrored": mirror_match and not normal_match})

    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    for group in groups.values():
        if len(group) == 1:
            continue
        if len({row["class"] for row in group}) > 1:
            for row in group:
                row.update(status="conflict", note="Группа дубликатов с разными классами")
            continue
        group.sort(key=lambda row: (-row["width"] * row["height"], row["path"]))
        keep = group[0]
        seen_md5 = {keep["md5"]}
        for row in group[1:]:
            status = "exact_duplicate" if row["md5"] in seen_md5 else "near_duplicate"
            row.update(status=status, note=keep["path"])
            seen_md5.add(row["md5"])
    return pairs


def contact_sheets(raw, audit, output):
    index = []
    for label in LABELS:
        rows = [row for row in audit if row["class"] == label and row["status"] == "ok"]
        for start in range(0, len(rows), 36):
            sheet_name = f"{label}-{start // 36 + 1:02}"
            sheet = Image.new("RGB", (990, 774), "#f7f7f6")
            draw = ImageDraw.Draw(sheet)
            for slot, row in enumerate(rows[start:start + 36]):
                x, y = slot % 6 * 165, slot // 6 * 129
                with Image.open(raw / row["path"]) as opened:
                    img = source_rgb(opened, row["collection"])
                    img.thumbnail((159, 108))
                    sheet.paste(img, (x + (165 - img.width) // 2, y + (110 - img.height) // 2))
                short_id = Path(row["path"]).stem[:17]
                draw.text((x + 5, y + 111), f"{slot + 1:02}  {short_id}", fill="#222222")
                index.append({"sheet": sheet_name, "slot": slot + 1, "path": row["path"]})
            sheet.save(output / f"{sheet_name}.jpg", quality=88)
    write_csv(output / "index.csv", index, ("sheet", "slot", "path"))


def load_review(path, sources):
    if path is None:
        return {}
    reviewed = {}
    valid_paths = {row["path"] for row in sources}
    for row in read_csv(path):
        name, decision = row["path"], row["decision"]
        if name not in valid_paths or name in reviewed:
            raise ValueError(f"Некорректная строка визуального отбора: {name}")
        if decision not in {"keep", "reject"} or (decision == "reject" and not row["note"].strip()):
            raise ValueError(f"Нужно указать keep или reject и причину удаления: {name}")
        reviewed[name] = row
    return reviewed


def make_dataset(raw, target, sources, audit, seed, allow_preview, train_only):
    if target.exists():
        raise ValueError(f"Папка {target} уже существует. Укажите новую через --data.")
    by_source = {row["path"]: row for row in sources}
    summary = []
    clean_rows = []
    rng = random.Random(seed)
    for label in LABELS:
        rows = [row for row in audit if row["class"] == label]
        counts = Counter(row["status"] for row in rows)
        kept = sorted(row["path"] for row in rows if row["status"] == "ok")
        if not allow_preview and (len(rows) < MIN_RAW_PER_CLASS or len(kept) < MIN_CLEAN_PER_CLASS):
            raise ValueError(f"{LABELS[label]}: было {len(rows)}, осталось {len(kept)}. "
                             f"Нужно минимум {MIN_RAW_PER_CLASS} и {MIN_CLEAN_PER_CLASS} соответственно.")
        if len(kept) < 3:
            raise ValueError(f"Недостаточно картинок класса {label} для трёх частей.")
        rng.shuffle(kept)
        holdout = max(1, round(len(kept) * 0.15))
        eligible = [name for name in kept if name not in train_only]
        if len(eligible) < 2 * holdout:
            raise ValueError(f"Недостаточно непросмотренных изображений класса {label} для val и test.")
        val, test = eligible[:holdout], eligible[holdout:2 * holdout]
        held_back = set(val + test)
        split_paths = ([name for name in kept if name not in held_back], val, test)
        totals = dict(zip(SPLITS, map(len, split_paths), strict=True))
        collected = sum(by_source[name]["collection"] == "commons_api" for name in kept)
        summary.append({"class": label, "before": len(rows), **{r: counts[r] for r in REASONS},
                        "after": len(kept), "collected": collected, "imported": len(kept) - collected, **totals})
        for split, paths in zip(SPLITS, split_paths, strict=True):
            for name in paths:
                new_name = f"{split}/{label}/{Path(name).stem}.jpg"
                clean_rows.append({**by_source[name], "split": split, "clean_path": new_name})
    if not allow_preview and sum(row["collected"] for row in summary) * 2 < len(clean_rows):
        raise ValueError("После очистки меньше половины датасета собрано через Commons API.")

    target.parent.mkdir(parents=True, exist_ok=True)
    # Создаём полный набор во временной папке, чтобы сбой не оставил частичный датасет.
    with TemporaryDirectory(dir=target.parent, prefix="weather-prep-") as temp_dir:
        stage = Path(temp_dir) / "data"
        for row in clean_rows:
            out = stage / row["clean_path"]
            out.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(raw / row["path"]) as opened:
                image = source_rgb(opened, row["collection"])
                image.thumbnail((SIZE_LIMIT, SIZE_LIMIT), Image.Resampling.LANCZOS)
                image.save(out, quality=95, subsampling=0)
            row["clean_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
        write_csv(stage / "manifest.csv", clean_rows, list(clean_rows[0]))
        write_csv(stage / "cleanup.csv", summary, list(summary[0]))
        write_csv(stage / "audit.csv", audit, AUDIT_FIELDS)
        write_json(stage / "dataset.json", {
            "seed": seed, "preview": allow_preview, "classes": LABELS, "train_only": sorted(train_only),
        })
        stage.rename(target)
    for row in summary:
        print(f"{LABELS[row['class']]}: {row['before']} → {row['after']} "
              f"({row['train']}/{row['val']}/{row['test']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "raw")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--prepare-review", type=Path, metavar="DIR")
    parser.add_argument("--review", type=Path, metavar="CSV")
    parser.add_argument("--train-only", type=Path, metavar="TXT",
                        help="По одному исходному пути на строку для уже использованных в пробной оценке фото.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-preview", action="store_true",
                        help="Собрать пробный набор, даже если он меньше требований или ещё не просмотрен.")
    args = parser.parse_args()
    sources = read_csv(args.raw / "sources.csv")
    train_only = set(args.train_only.read_text(encoding="utf-8-sig").splitlines()) if args.train_only else set()
    if train_only - {row["path"] for row in sources}:
        parser.error("В --train-only есть пути, отсутствующие в sources.csv.")
    review = load_review(args.review, sources)
    audit, signatures = scan(args.raw, sources, review)
    if args.prepare_review:
        output = args.prepare_review
        output.mkdir(parents=True, exist_ok=True)
        contact_sheets(args.raw, audit, output)
        candidates = [row.copy() for row in audit if row["status"] == "ok"]
        pairs = find_duplicates(audit, signatures)
        write_csv(output / "audit.csv", audit, AUDIT_FIELDS)
        write_csv(output / "similar.csv", pairs, ("first", "second", "distance", "mirrored"))
        template = output / "decisions.csv"
        previous = {row["path"]: row for row in read_csv(template)} if template.exists() else {}
        template_rows = [
            previous.get(row["path"], {"path": row["path"], "decision": "", "note": ""})
            for row in candidates
        ]
        write_csv(template, template_rows, REVIEW_FIELDS)
        print(f"Листы для визуальной проверки: {output}")
    else:
        missing = [row["path"] for row in audit if row["status"] == "ok" and row["path"] not in review]
        if missing and not args.allow_preview:
            raise ValueError(f"Осталось проверить визуально: {len(missing)}. См. --prepare-review и --review.")
        find_duplicates(audit, signatures)
        make_dataset(args.raw, args.data, sources, audit, args.seed, args.allow_preview, train_only)


if __name__ == "__main__":
    main()
