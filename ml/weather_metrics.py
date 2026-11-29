"""Метрики многоклассовой классификации и рисунки для отчёта."""

import numpy as np

from .weather_data import LABELS


def classification_metrics(targets, predictions, classes):
    count = len(classes)
    matrix = np.bincount(
        np.asarray(targets, dtype=int) * count + np.asarray(predictions, dtype=int),
        minlength=count * count,
    ).reshape((count, count))
    correct = matrix.diagonal()
    support = matrix.sum(axis=1)
    denominator = support + matrix.sum(axis=0)
    f1 = np.divide(2 * correct, denominator, out=np.zeros(count), where=denominator != 0)
    return {
        "accuracy": float(correct.sum() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "f1_by_class": dict(zip(classes, f1.tolist(), strict=True)),
        "support": dict(zip(classes, support.tolist(), strict=True)),
        "confusion_matrix": matrix.tolist(),
    }


def training_plot(history, best_epoch, title, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for axis, (field, label) in zip(
        axes, (("loss", "Кросс-энтропия"), ("accuracy", "Доля верных"), ("macro_f1", "Macro-F1")),
        strict=True,
    ):
        for split, name in (("train", "Обучение"), ("val", "Валидация")):
            axis.plot(epochs, [row[f"{split}_{field}"] for row in history], label=name)
        axis.axvline(best_epoch, color="#555555", linestyle="--", linewidth=1, label="Выбранная эпоха")
        axis.set(xlabel="Эпоха", ylabel=label)
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    figure.suptitle(title)
    figure.savefig(output, dpi=145)
    plt.close(figure)


def confusion_plot(matrix, classes, title, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [LABELS[label] for label in classes]
    figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    heatmap = axis.imshow(matrix, cmap="Blues", vmin=0)
    figure.colorbar(heatmap, ax=axis, label="Число фотографий")
    axis.set(xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=names, yticklabels=names,
             xlabel="Ответ модели", ylabel="Фактический класс", title=title)
    threshold = np.max(matrix) / 2
    for (i, j), value in np.ndenumerate(matrix):
        axis.text(j, i, str(value), ha="center", va="center", color="white" if value > threshold else "#172339")
    figure.savefig(output, dpi=145)
    plt.close(figure)


def error_plot(rows, data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    if not rows:
        return
    # Берём разные пары классов, затем дополняем выборку наиболее уверенными ошибками.
    ordered = sorted(rows, key=lambda row: row["confidence"], reverse=True)
    pairs = {}
    for row in ordered:
        pairs.setdefault((row["actual"], row["predicted"]), row)
    selected = list(pairs.values())
    selected += [row for row in ordered if row not in pairs.values()]
    selected = selected[:9]
    figure, axes = plt.subplots(3, 3, figsize=(11, 8), layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    for row, axis in zip(selected, axes.flat):
        with Image.open(data / row["path"]) as image:
            axis.imshow(image)
        axis.set_title(f"{LABELS[row['actual']]} → {LABELS[row['predicted']]} "
                       f"({row['confidence']:.0%})\n{row['path'].split('/')[-1]}", fontsize=9)
    figure.savefig(output, dpi=145)
    plt.close(figure)
