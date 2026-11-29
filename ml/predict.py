"""Распознаёт погоду по фотографии с помощью уже сохранённой модели."""

import argparse
from pathlib import Path

from .weather_data import ROOT
from .weather_model import load_model, predict_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "runs" / "course" / "model.pt")
    args = parser.parse_args()
    try:
        model, checkpoint = load_model(args.model)
        predictions = predict_file(model, checkpoint["classes"], args.photo)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    for label, probability in predictions.items():
        print(f"{label:8} {probability:6.1%}")


if __name__ == "__main__":
    main()
