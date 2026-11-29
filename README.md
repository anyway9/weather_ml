# Распознавание погоды по фотографии

Модель по дневному уличному снимку выбирает один из пяти классов. Осадки или туман получают приоритет над состоянием неба. Снег на земле считается признаком снежной обстановки даже без видимого снегопада.

| Класс | Признак для разметки |
| --- | --- |
| Ясно (`clear`) | Видно чистое небо или выраженное прямое солнце. |
| Облачно (`cloudy`) | Небо преимущественно закрыто облаками, видимость обычная, осадки не читаются. |
| Туман (`fog`) | Дымка скрывает дальние объекты и снижает контраст с расстоянием. |
| Дождь (`rain`) | Видны капли, полосы дождя, брызги или сочетание мокрых поверхностей с другими признаками дождя. |
| Снег (`snow`) | Видно падающий снег или выраженный снежный покров. |

При просмотре исключаются неоднозначные кадры, иллюстрации, снимки с различимыми лицами и номерами машин. Поиск ведётся по категориям и отдельным фразам для каждого класса. Источники, авторы, лицензии и использованные запросы записываются в `ml/raw/sources.csv`. Фотографии и обученные веса хранятся локально.

## Структура проекта

- `app/` — сайт на Gradio, стили, шрифты и обложка.
- `ml/` — код сбора, очистки, обучения и распознавания погоды.
  - `ml/raw/` и `ml/review/` — исходные фотографии и материалы ручного отбора.
  - `ml/data/` — очищенный датасет с разбиением на train, val и test.
  - `ml/runs/` — обученные модели, графики и результаты тестирования.
  - `ml/weights/` — кэш предобученных весов ImageNet.

## Запуск в PowerShell

Все команды выполняются из папки курсовой. Для NVIDIA с поддержкой CUDA 12.8:

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.version.cuda)"
```

Для CPU используйте индекс `https://download.pytorch.org/whl/cpu` при установке PyTorch и параметр `--device cpu` при обучении. При первом обучении ResNet‑18 скачиваются веса ImageNet в `ml/weights/hub/checkpoints/`.

### Веб-приложение

[Gradio](https://www.gradio.app/guides/quickstart) создаёт локальный веб-интерфейс вокруг Python-функции. Для сайта используются зависимости из `requirements.txt` и готовые веса `ml/runs/course/model.pt`.

```powershell
./.venv/Scripts/python.exe -m app
```

Откройте [сайт на этом компьютере](http://127.0.0.1:7860). При загрузке JPG, PNG или WebP сайт показывает превью снимка, наиболее вероятный класс и оценки всех пяти классов. Допустимы чёрно-белые фотографии и PNG с прозрачностью, если сторона не меньше 64 пикселей. Лимиты составляют 15 МБ на файл и 24 мегапикселя на изображение. Приложение использует CPU и загружает сохранённую модель при старте. Порт можно изменить через `--port 7861`, путь к весам через `--model путь/model.pt`.

Дизайн находится в `app/style.css`. Используются локальные шрифты Roboto Condensed и Caveat. Их лицензии SIL Open Font License лежат рядом со шрифтами в `app/assets/`. Обложка `app/assets/midnight-sky.webp` создана встроенным ImageGen.

<details>
<summary>Промпт для обложки</summary>

Original wide 16:9 full-bleed website cover image, text-free. A photographic midnight-blue cloudscape above a storm, with a single sculptural translucent folded glass ribbon suspended at the right, its thick curved edges catching cool silver light and refracting the clouds. Deep ink-blue sky, luminous steel-blue clouds, subtle film grain, restrained editorial lighting. Frame the glass fully within the right half and leave the upper-left and center-left dark and relatively clear for overlaid white type. Silvery cloud structure remains visible across the bottom. No lettering, logos, layout, people, or watermark.

</details>

### Развёртывание на Vercel

Подключите репозиторий к проекту Vercel и выберите его корень как Root Directory. Vercel запускает приложение `app.server:app` из `pyproject.toml`. Сайт использует CPU и загружает готовые веса из `ml/runs/course/model.pt`, поэтому этот файл должен присутствовать в Git.

В настройках проекта задайте `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` для Preview и Production. Пакет с CPU-версией PyTorch превышает стандартный лимит сборки Python-функции.

В веб-версии на Vercel максимальный размер фото составляет 4 МБ. Обработка и распознавание проходят в рамках одного HTTP-запроса. На странице отображаются превью фотографии и оценки всех пяти классов.

### Сбор и очистка

```powershell
./.venv/Scripts/python.exe -m ml.01_sbor --target 165 --contact "https://github.com/ВАШ_ПРОФИЛЬ"
./.venv/Scripts/python.exe -m ml.01_sbor --target 205 --labels clear fog rain --contact "https://github.com/ВАШ_ПРОФИЛЬ"
```

Укажите публичный контакт оператора сборщика в соответствии с правилами Wikimedia. Повторный запуск использует сохранённые файлы и кэш запросов. Если нужно пополнить класс, увеличьте `--target` для нужного класса через `--labels`.

Из открытых наборов добавили случайные подвыборки ясных, облачных и дождливых кадров MWD и дневные кадры тумана, дождя и снега из Zenodo. Для воспроизведения положите ZIP из репозитория PerceptiLabs в `ml/review/downloads/mwd.zip` и распакуйте архив Zenodo в `ml/review/downloads/zenodo`. Для архивов используется лицензия CC BY 4.0.

- [MWD, запись в Mendeley Data](https://doi.org/10.17632/4drtyfjtfy.1)
- [Копия MWD в PerceptiLabs](https://github.com/PerceptiLabs/Weather-Analysis)
- [Adverse Environmental and Lighting Image Dataset в Zenodo](https://doi.org/10.5281/zenodo.20485335)

```powershell
./.venv/Scripts/python.exe -m ml.01_sbor_open --mwd ml/review/downloads/mwd.zip --zenodo ml/review/downloads/zenodo --limit 160
./.venv/Scripts/python.exe -m ml.02_ochistka --raw ml/review/raw-mixed --prepare-review ml/review
```

Листы `ml/review/*.jpg` показывают фото и их идентификаторы. В `ml/review/decisions.csv` отметьте `keep` для подходящего фото и `reject` с причиной в `note` для остальных. В `ml/review/similar.csv` перечислены пары, похожие по dHash и по цвету.

```powershell
./.venv/Scripts/python.exe -m ml.02_ochistka --raw ml/review/raw-mixed --review ml/review/decisions.csv --train-only ml/review/pilot-train-only.txt
```

Проверяются формат, размер, цветовой режим и загрузка пикселей. Фото приводятся к RGB с учётом ориентации EXIF. У копии MWD от PerceptiLabs поменяли местами красный и синий каналы, чтобы восстановить естественные цвета. Точные копии определяются по MD5. Почти копии, включая зеркальные, ищутся по горизонтальному и вертикальному dHash с суммарным расстоянием Хэмминга до 8 и дополнительной проверкой цветов уменьшенных изображений. В группе оставляется фото с наибольшим разрешением. Группы с противоречащими друг другу метками исключаются. Стратифицированное разбиение примерно 70/15/15 выполняется после очистки. Сводная таблица лежит в `ml/data/cleanup.csv`, полный журнал в `ml/data/audit.csv`.

Фото, использованные в пробном запуске, допускаются только в train финального эксперимента. Их исходные пути перечислены в `ml/review/pilot-train-only.txt`. При новом сборе без предварительного запуска параметр `--train-only` можно опустить.

| Класс | До очистки | После очистки | Через Commons API | Train | Val | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ясно | 365 | 164 | 88 | 114 | 25 | 25 |
| Облачно | 325 | 190 | 88 | 134 | 28 | 28 |
| Туман | 305 | 177 | 139 | 123 | 27 | 27 |
| Дождь | 465 | 195 | 67 | 137 | 29 | 29 |
| Снег | 265 | 174 | 113 | 122 | 26 | 26 |
| **Всего** | **1725** | **900** | **495** | **630** | **135** | **135** |

Из открытых наборов после очистки вошли 266 фото MWD и 139 фото Zenodo. При визуальном просмотре исключили 820 файлов, техническая проверка убрала 3 слишком маленьких фото и 2 почти дубликата.

### Обучение и предсказание

```powershell
./.venv/Scripts/python.exe -m ml.03_obuchenie train --device cuda --workers 2
./.venv/Scripts/python.exe -m ml.03_obuchenie test --device cuda
./.venv/Scripts/python.exe -m ml.predict "C:/путь/фото.jpg"
```

Базовая модель состоит из трёх блоков свёртки с ReLU и MaxPool. Для ResNet‑18, предобученной на ImageNet, сначала обучается новый выходной слой, затем дообучается последний свёрточный блок вместе с выходным слоем. Обе модели получают фото 224×224, обучаются с AdamW и кросс-энтропией. Случайное отражение, небольшие поворот, сдвиг, масштаб и изменение цвета применяются только к train.

Лучшая эпоха определяется по macro-F1 на val. При равенстве выбирается эпоха с меньшей кросс-энтропией. Для ResNet‑18 в выборе участвуют эпохи дообучения последнего блока. Этап `test` запускается после выбора весов обеих моделей. В `ml/runs/course/` сохраняются `baseline.pt`, `model.pt`, кривые и метрики валидации. В `ml/runs/course/test/` сохраняются accuracy, macro-F1, F1 по классам, матрицы ошибок и примеры неверных ответов ResNet‑18.

## Результаты

Обе модели обучены на NVIDIA GeForce RTX 5070 Ti, PyTorch 2.8.0 и CUDA 12.8. ResNet‑18 правильно распознала 118 из 135 тестовых фото, базовая CNN правильно распознала 99. Разница в accuracy составила 14,1 процентного пункта.

| Модель | Выбранная эпоха | Accuracy на val | Macro-F1 на val | Accuracy на test | Macro-F1 на test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Базовая CNN | 17 | 79,3% | 0,794 | 73,3% | 0,734 |
| ResNet‑18 | 13 | 90,4% | 0,906 | 87,4% | 0,874 |

| F1 на test | Ясно | Облачно | Туман | Дождь | Снег |
| --- | ---: | ---: | ---: | ---: | ---: |
| Базовая CNN | 0,769 | 0,745 | 0,800 | 0,593 | 0,762 |
| ResNet‑18 | 0,943 | 0,889 | 0,809 | 0,848 | 0,880 |

У ResNet‑18 труднее всего распознавался туман. Она правильно определила 19 из 27 таких снимков, а четыре отнесла к дождю. На кривых обучения качество ResNet‑18 на train приблизилось к 100%, а на val оставалось около 90%. Поэтому в файле модели сохранена выбранная валидацией эпоха 13. Девять примеров и возможные причины ошибок разобраны в `ml/runs/course/test/error_analysis.md`.

На снимках с тонкой дымкой, локальными осадками и несколькими явлениями ответ зависит от того, какая часть сцены попала в кадр. В открытых подвыборках много дорог, а также встречаются панорамы и фотографии с усиленной цветокоррекцией. Фотографии телефона в других условиях могут отличаться от этих данных.

- [Wikimedia Commons Action API](https://commons.wikimedia.org/wiki/Commons:API)
- [Правила автоматических запросов Wikimedia](https://wikitech.wikimedia.org/wiki/Robot_policy)
- [Сборки PyTorch для Windows и CUDA](https://pytorch.org/get-started/previous-versions/)

При подготовке курсовой ИИ помог разработать скрипты и веб-интерфейс, проверить запуск GPU, обработать результаты и создать обложку сайта.
