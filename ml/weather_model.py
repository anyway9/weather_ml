"""Архитектуры PyTorch и предсказание с сохранёнными весами."""

import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T
from torchvision.models import ResNet18_Weights, resnet18

from .weather_data import LABELS
from .weather_image import as_rgb, check_size

IMAGE_SIZE = 224


def image_transform(training=False):
    steps = [T.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True)]
    if training:
        steps.extend([
            T.RandomHorizontalFlip(),
            T.RandomAffine(degrees=4, translate=(0.03, 0.03), scale=(0.95, 1.08),
                           interpolation=T.InterpolationMode.BILINEAR, fill=(124, 116, 104)),
            T.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10),
        ])
    steps.extend([T.ToTensor(), T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    return T.Compose(steps)


class WeatherCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        layers = []
        for input_channels, output_channels in ((3, 32), (32, 64), (64, 128)):
            layers.extend([
                nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, classes),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def build_model(architecture, classes, pretrained=False):
    if architecture == "cnn":
        return WeatherCNN(classes)
    if architecture != "resnet18":
        raise ValueError(f"Неизвестная архитектура: {architecture}")
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, classes)
    return model


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    if classes != sorted(LABELS) or checkpoint["image_size"] != IMAGE_SIZE:
        raise ValueError("Список классов или размер входа в контрольной точке не совпадает с кодом.")
    model = build_model(checkpoint["architecture"], len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


@torch.inference_mode()
def predict_image(model, classes, photo):
    check_size(photo)
    batch = image_transform()(as_rgb(photo)).unsqueeze(0)
    device = next(model.parameters()).device
    probabilities = model(batch.to(device)).softmax(dim=1)[0].tolist()
    pairs = sorted(zip(classes, probabilities, strict=True), key=lambda pair: -pair[1])
    return {LABELS[label]: probability for label, probability in pairs}


def predict_file(model, classes, path):
    if not path.is_file():
        raise ValueError(f"Файл не найден: {path}")
    try:
        with Image.open(path) as photo:
            return predict_image(model, classes, photo)
    except (OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise ValueError(f"Не удалось прочитать изображение: {path}") from error
