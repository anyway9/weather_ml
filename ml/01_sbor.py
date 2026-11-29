"""Собирает отдельные лицензированные фотографии через Wikimedia Commons API."""

import argparse
from collections import Counter
from contextlib import suppress
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from gzip import decompress
from hashlib import sha256
from html import unescape
from itertools import zip_longest
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

from .weather_data import LABELS, ROOT, SOURCE_FIELDS, read_csv, write_csv, write_json

API = "https://commons.wikimedia.org/w/api.php"
SEARCH = {
    "clear": (
        'intitle:"clear sky"', 'intitle:"blue sky"', 'intitle:"sunny day"',
        'intitle:"clear skies"', 'intitle:"sunny landscape"', 'intitle:"sunny weather"',
    ),
    "cloudy": (
        'incategory:"Overcast"', 'intitle:"overcast sky"', 'intitle:"cloudy sky"',
        'intitle:"cloudy day"', 'intitle:"overcast day"', 'intitle:"grey clouds"',
    ),
    "fog": (
        'intitle:"foggy morning"', 'intitle:"in the fog"', 'intitle:"in fog"',
        'intitle:"morning mist"', 'intitle:"foggy day"', 'intitle:"through the mist"',
    ),
    "rain": (
        'incategory:"Raindrops on windows"', 'incategory:"Rain showers"',
        'incategory:"Rain on water"', 'incategory:"Torrential rain"',
        'intitle:"rainy day" intitle:"street"', 'intitle:"pouring rain"',
        'intitle:"in the rain" intitle:"umbrella"', 'intitle:"rain on the road"',
    ),
    "snow": (
        'intitle:"snowfall" -incategory:"Snow in art"', 'intitle:"snowy landscape"', 'intitle:"snow covered"',
        'intitle:"snowy forest"', 'intitle:"fresh snow"', 'intitle:"snowy day"',
    ),
}
ALLOWED_LICENSE = re.compile(r"^(?:cc(?:0| by(?:-sa)?)(?: [\d.]+)?|public domain|pdm)$", re.I)
SKIP_TITLE = re.compile(
    r"\b(?:diagram|radar|satellite|painting|drawing|poster|portrait|screenshot|"
    r"map|logo|symbol|icon|graph|concert|parade|festival|football|baseball|president)\b", re.I,
)


class CollectionPaused(RuntimeError):
    pass


class Commons:
    def __init__(self, cache, contact):
        self.cache = cache
        self.user_agent = f"WeatherPhotoCourse/1.0 ({contact}) Python-urllib"
        self.robots = {}
        self.next_request = 0.0

    def request(self, url):
        # Последовательные запросы с паузой не меньше секунды между их началом.
        is_api = urlsplit(url).path == "/w/api.php"
        for attempt in range(3):
            time.sleep(max(0, self.next_request - time.monotonic()))
            start = time.monotonic()
            self.next_request = start + 1.05
            try:
                headers = {"User-Agent": self.user_agent}
                if is_api:
                    headers["Accept-Encoding"] = "gzip"
                request = Request(url, headers=headers)
                with urlopen(request, timeout=25) as response:
                    limit = 8 * 1024 * 1024
                    content = response.read(limit + 1)
                    if len(content) > limit:
                        raise ValueError(f"Ответ слишком большой: {url}")
                    if is_api and time.monotonic() - start > 1:
                        self.next_request = time.monotonic() + 5
                    if response.headers.get("Content-Encoding") == "gzip":
                        return decompress(content)
                    return content
            except HTTPError as error:
                if error.code == 429 and attempt == 2:
                    raise CollectionPaused(f"Wikimedia продолжает возвращать HTTP 429: {error.reason}") from error
                if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise
                retry_after = error.headers.get("Retry-After", "")
                delay = 5 * (2 ** attempt)
                if retry_after.isdigit():
                    delay = max(delay, int(retry_after))
                elif retry_after:
                    with suppress(ValueError, TypeError):
                        when = parsedate_to_datetime(retry_after)
                        delay = max(delay, (when - datetime.now(timezone.utc)).total_seconds())
                self.next_request = time.monotonic() + delay
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))

    def get(self, url):
        host = urlsplit(url).netloc
        if host not in {"commons.wikimedia.org", "upload.wikimedia.org"}:
            raise ValueError(f"Неизвестный источник: {host}")
        if host not in self.robots:
            robots_url = f"https://{host}/robots.txt"
            parser = RobotFileParser(robots_url)
            parser.parse(self.request(robots_url).decode("utf-8-sig").splitlines())
            self.robots[host] = parser
        # Action API имеет собственную политику и предназначен для программного доступа.
        if urlsplit(url).path != "/w/api.php" and not self.robots[host].can_fetch(self.user_agent, url):
            raise ValueError(f"robots.txt запрещает получение файла: {url}")
        return self.request(url)

    def search(self, query, limit):
        continuation = {}
        remaining = limit
        while remaining > 0:
            params = {
                "action": "query", "format": "json", "formatversion": 2, "maxlag": 5,
                "generator": "search", "gsrnamespace": 6,
                "gsrsearch": f"{query} filetype:bitmap", "gsrlimit": min(remaining, 40),
                "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": 330, "iiextmetadatafilter": "Artist|LicenseShortName|LicenseUrl",
                **continuation,
            }
            url = f"{API}?{urlencode(params)}"
            cache_path = self.cache / (sha256(url.encode()).hexdigest() + ".json")
            if cache_path.exists():
                result = json.loads(cache_path.read_text(encoding="utf-8"))
            else:
                result = json.loads(self.get(url))
                if "error" in result:
                    raise RuntimeError(result["error"])
                write_json(cache_path, result)
            pages = result.get("query", {}).get("pages", [])
            yield from sorted(pages, key=lambda page: page.get("index", 0))
            remaining -= len(pages)
            continuation = result.get("continue")
            if not continuation:
                break


def candidate(page, label, query):
    title = page["title"]
    if SKIP_TITLE.search(title.replace("_", " ")):
        return None
    info = next(iter(page.get("imageinfo", [])), {})
    ext = {"image/jpeg": ".jpg", "image/png": ".png"}.get(info.get("mime"))
    if not ext or min(info["width"], info["height"]) < 150:
        return None
    meta = info.get("extmetadata", {})
    license_name = meta.get("LicenseShortName", {}).get("value", "")
    if not ALLOWED_LICENSE.fullmatch(license_name):
        return None
    raw_author = meta.get("Artist", {}).get("value", "")
    author = " ".join(unescape(re.sub(r"<[^>]+>", " ", raw_author)).split())
    if not author and license_name.casefold().startswith("cc by"):
        return None
    page_id = str(page["pageid"])
    image_url = info.get("thumburl")
    if not image_url and info["size"] <= 8 * 1024 * 1024:
        image_url = info["url"]
    if not image_url:
        return None
    parts = urlsplit(image_url)
    # У хоста upload опубликован robots.txt, путь к миниатюре совпадает.
    host = "upload.wikimedia.org" if parts.netloc == "thumb.wikimedia.org" else parts.netloc
    image_url = urlunsplit((parts.scheme, host, parts.path, "", ""))
    return {
        "path": f"{label}/{page_id}{ext}", "class": label, "page_id": page_id,
        "title": title, "source_url": info["descriptionurl"], "image_url": image_url,
        "author": author, "license": license_name,
        "license_url": meta.get("LicenseUrl", {}).get("value", ""),
        "collection": "commons_api", "query": query, "sha256": "",
    }


def candidates(api, label, per_query):
    # Перебираем источники по кругу, чтобы один запрос не заполнил весь класс.
    def found(query):
        for page in api.search(query, per_query):
            row = candidate(page, label, query)
            if row is not None:
                yield row

    streams = [found(query) for query in SEARCH[label]]
    for group in zip_longest(*streams):
        for row in group:
            if row is not None:
                yield row


def collect(root, target, per_query, labels, contact):
    manifest = root / "sources.csv"
    rows = read_csv(manifest) if manifest.exists() else []
    for row in rows:
        path = root / row["path"]
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Отсутствует или изменён ранее сохранённый файл: {path}")
    seen = {row["page_id"] for row in rows}
    counts = Counter(row["class"] for row in rows)
    commons = Commons(root / "api_cache", contact)
    streams = {label: candidates(commons, label, per_query) for label in labels}
    failures = 0
    while streams:
        for label in list(streams):
            if counts[label] >= target:
                del streams[label]
                continue
            row = next((row for row in streams[label] if row["page_id"] not in seen), None)
            if row is None:
                del streams[label]
                continue
            seen.add(row["page_id"])
            path = root / row["path"]
            try:
                content = path.read_bytes() if path.exists() else commons.get(row["image_url"])
            except (URLError, TimeoutError, ValueError) as error:
                failures += 1
                print(f"Пропущен {row['page_id']}: {error}", flush=True)
                continue
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix(".tmp")
                temp.write_bytes(content)
                temp.replace(path)
            row["sha256"] = sha256(content).hexdigest()
            counts[label] += 1
            rows.append(row)
            write_csv(manifest, rows, SOURCE_FIELDS)
            if counts[label] in {1, target} or counts[label] % 20 == 0:
                print(f"{label}: {counts[label]}/{target}", flush=True)
    print(f"Сохранено: {dict(counts)}. Ошибок скачивания: {failures}.", flush=True)
    return all(counts[label] >= target for label in labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "raw")
    parser.add_argument("--contact", required=True, help="Публичный URL или e-mail для User-Agent Wikimedia")
    parser.add_argument("--target", type=int, default=250, help="Сколько файлов собрать на класс")
    parser.add_argument("--per-query", type=int, default=150)
    parser.add_argument("--labels", nargs="+", choices=LABELS, default=list(LABELS))
    args = parser.parse_args()
    if args.target < 1 or args.per_query < 1:
        parser.error("--target и --per-query должны быть положительными")
    if not (args.contact.startswith("https://") or "@" in args.contact) or any(c.isspace() for c in args.contact):
        parser.error("--contact должен быть URL или e-mail")
    try:
        complete = collect(args.raw, args.target, args.per_query, args.labels, args.contact)
    except CollectionPaused as error:
        parser.exit(1, f"{error}. Скачанные файлы и журнал сохранены.\n")
    raise SystemExit(0 if complete else 1)
