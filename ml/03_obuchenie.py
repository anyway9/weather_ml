"""Обучает базовую CNN и ResNet-18 и оценивает сохранённые модели."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from .weather_data import LABELS, ROOT, read_csv, write_csv, write_json
from .weather_metrics import classification_metrics, confusion_plot, error_plot, training_plot
from .weather_model import IMAGE_SIZE, build_model, image_transform, load_model

MODELS = {"cnn": "baseline.pt", "resnet18": "model.pt"}


def choose_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch не видит CUDA. Проверьте, что установлена сборка PyTorch с CUDA.")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    else:
        torch.set_num_threads(min(6, torch.get_num_threads()))
    return device


def make_loader(data, split, args, device):
    training = split == "train"
    dataset = ImageFolder(data / split, transform=image_transform(training))
    if dataset.classes != sorted(LABELS):
        raise ValueError(f"Классы в {split} не совпадают с ожидаемыми: {dataset.classes}")
    entries = [row for row in read_csv(data / "manifest.csv") if row["split"] == split]
    expected = {row["clean_path"]: row["clean_sha256"] for row in entries}
    observed = {Path(path).relative_to(data).as_posix(): path for path, _ in dataset.samples}
    if expected.keys() != observed.keys():
        raise ValueError(f"Фотографии в {split} не совпадают со списком в manifest.csv.")
    for name, path in observed.items():
        if sha256(Path(path).read_bytes()).hexdigest() != expected[name]:
            raise ValueError(f"Изображение изменилось после подготовки датасета: {name}")
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=training, num_workers=args.workers,
                      pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
                      generator=torch.Generator().manual_seed(args.seed))


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None, freeze_norm=False):
    training = optimizer is not None
    model.train(training)
    if training and freeze_norm:
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
    predictions, targets, probability_batches = [], [], []
    total_loss = torch.zeros((), device=device)
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.detach() * len(labels)
            predictions.extend(logits.detach().argmax(1).tolist())
            targets.extend(labels.tolist())
            if not training:
                probability_batches.append(logits.float().softmax(1).cpu().numpy())
    metrics = classification_metrics(targets, predictions, loader.dataset.classes)
    metrics["loss"] = total_loss.item() / len(targets)
    probabilities = np.concatenate(probability_batches) if probability_batches else None
    return metrics, probabilities


def phases(model, architecture, args):
    if architecture == "cnn":
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
        yield "cnn", args.cnn_epochs, optimizer
    else:
        model.requires_grad_(False)
        model.fc.requires_grad_(True)
        if args.head_epochs:
            yield "head", args.head_epochs, torch.optim.AdamW(model.fc.parameters(), lr=0.001)
        model.layer4.requires_grad_(True)
        groups = [{"params": model.layer4.parameters(), "lr": 0.0003},
                  {"params": model.fc.parameters(), "lr": 0.001}]
        yield "fine_tune", args.resnet_epochs, torch.optim.AdamW(groups, weight_decay=0.001)


def train_model(architecture, args, training, validation, device, digest):
    torch.manual_seed(args.seed)
    training.generator.manual_seed(args.seed)
    model = build_model(architecture, len(LABELS), pretrained=architecture == "resnet18").to(device)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_key = (-1.0, float("-inf"))
    best = None
    history = []
    for phase, epochs, optimizer in phases(model, architecture, args):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
        stale = 0
        for _ in range(epochs):
            epoch = len(history) + 1
            started = perf_counter()
            train_metrics, _ = run_epoch(model, training, loss_fn, device, optimizer, scaler,
                                         freeze_norm=architecture == "resnet18")
            val_metrics, _ = run_epoch(model, validation, loss_fn, device)
            history_row = {"epoch": epoch, "phase": phase, "seconds": round(perf_counter() - started, 2)}
            for split, metrics in (("train", train_metrics), ("val", val_metrics)):
                for key in ("loss", "accuracy", "macro_f1"):
                    history_row[f"{split}_{key}"] = metrics[key]
            history.append(history_row)
            write_csv(args.run / f"{architecture}_history.csv", history, list(history_row))
            quality = (val_metrics["macro_f1"], -val_metrics["loss"])
            if phase != "head" and quality > best_key:
                best_key, stale = quality, 0
                best = {"epoch": epoch, "val": val_metrics}
                checkpoint = {
                    "architecture": architecture, "classes": training.dataset.classes,
                    "image_size": IMAGE_SIZE, "epoch": epoch, "dataset_digest": digest,
                    "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
                }
                path = args.run / MODELS[architecture]
                temp = path.with_suffix(".tmp")
                torch.save(checkpoint, temp)
                temp.replace(path)
            else:
                stale += 1
            print(f"{architecture} {epoch:02} ({phase}): "
                  f"train loss={train_metrics['loss']:.3f}, "
                  f"val accuracy={val_metrics['accuracy']:.3f}, "
                  f"val macro-F1={val_metrics['macro_f1']:.3f} "
                  f"[{history_row['seconds']:.1f} с]", flush=True)
            scheduler.step()
            if phase != "head" and stale >= args.patience:
                break
    best["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    training_plot(history, best["epoch"], architecture, args.run / f"{architecture}_learning.png")
    return best


def fit(args, device, digest, preview):
    if args.run.exists():
        raise ValueError(f"Папка {args.run} уже существует. Для нового запуска укажите новый --run.")
    training = make_loader(args.data, "train", args, device)
    validation = make_loader(args.data, "val", args, device)
    args.run.mkdir(parents=True)
    torch.hub.set_dir(str(ROOT / "weights" / "hub"))
    backend = str(device)
    if device.type == "cuda":
        backend = torch.cuda.get_device_name(device)
    print(f"Устройство: {backend}. Train: {len(training.dataset)}, val: {len(validation.dataset)}.", flush=True)
    settings = {
        "dataset_digest": digest, "preview": preview, "seed": args.seed, "device": backend,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "batch_size": args.batch_size, "patience": args.patience,
        "cnn_epochs": args.cnn_epochs, "head_epochs": args.head_epochs, "resnet_epochs": args.resnet_epochs,
    }
    write_json(args.run / "training_settings.json", settings)
    results = {}
    for name in MODELS:
        results[name] = train_model(name, args, training, validation, device, digest)
        write_json(args.run / "validation_metrics.json", results)


def test(args, device, digest):
    output = args.run / "test"
    if output.exists():
        raise ValueError(f"Итоговая оценка уже записана в {output}.")
    settings = json.loads((args.run / "training_settings.json").read_text(encoding="utf-8"))
    validation = json.loads((args.run / "validation_metrics.json").read_text(encoding="utf-8"))
    if settings["dataset_digest"] != digest or validation.keys() != MODELS.keys():
        raise ValueError("Выберите тот же датасет и запуск, где полностью обучены обе модели.")
    models = {}
    for name, filename in MODELS.items():
        model, checkpoint = load_model(args.run / filename, device)
        if (checkpoint["dataset_digest"] != digest or checkpoint["architecture"] != name
                or checkpoint["epoch"] != validation[name]["epoch"]):
            raise ValueError(f"Несовпадение контрольной точки: {filename}")
        models[name] = model
    loader = make_loader(args.data, "test", args, device)
    classes = loader.dataset.classes
    loss_fn = nn.CrossEntropyLoss()
    results, predictions = {}, {}
    for name, model in models.items():
        results[name], probabilities = run_epoch(model, loader, loss_fn, device)
        rows = []
        for (path, actual), scores in zip(loader.dataset.samples, probabilities, strict=True):
            winner = int(np.argmax(scores))
            rows.append({
                "path": Path(path).relative_to(args.data).as_posix(),
                "actual": classes[actual], "predicted": classes[winner],
                "confidence": float(scores[winner]),
                **{f"p_{label}": float(value) for label, value in zip(classes, scores, strict=True)},
            })
        predictions[name] = rows
    with TemporaryDirectory(dir=args.run) as folder:
        stage = Path(folder) / "test"
        stage.mkdir()
        write_json(stage / "metrics.json", results)
        for name, metrics in results.items():
            rows = predictions[name]
            write_csv(stage / f"{name}_predictions.csv", rows, list(rows[0]))
            confusion_plot(metrics["confusion_matrix"], classes, name, stage / f"{name}_confusion.png")
            print(f"{name}: test accuracy={metrics['accuracy']:.3f}, macro-F1={metrics['macro_f1']:.3f}")
        errors = [row for row in predictions["resnet18"] if row["actual"] != row["predicted"]]
        error_plot(errors, args.data, stage / "resnet18_errors.png")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "test"))
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "course")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cnn-epochs", type=int, default=24)
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--resnet-epochs", type=int, default=18)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--allow-preview", action="store_true", help="Разрешить запуск на пробном датасете.")
    args = parser.parse_args()
    if (min(args.batch_size, args.cnn_epochs, args.resnet_epochs, args.patience) < 1
            or min(args.workers, args.head_epochs) < 0):
        parser.error("Недопустимое число эпох, размер батча или число процессов.")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "weights" / "matplotlib"))
    args.data = args.data.resolve()
    args.run = args.run.resolve()
    preview = json.loads((args.data / "dataset.json").read_text(encoding="utf-8"))["preview"]
    if preview and not args.allow_preview:
        parser.error("Это пробный датасет. Для проверки кода добавьте --allow-preview.")
    digest = sha256((args.data / "manifest.csv").read_bytes()).hexdigest()
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = choose_device(args.device)
    if args.stage == "train":
        fit(args, device, digest, preview)
    else:
        test(args, device, digest)


if __name__ == "__main__":
    main()
