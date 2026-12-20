"""Генерация answer.csv для тестовых диалогов."""

import argparse
import csv
import json
from dataclasses import replace
from math import isfinite
from pathlib import Path

from calibration import apply_thresholds, collect_predictions
from config import Config
from dataset import VERTICAL_NAMES
from model import AvitoModel
from train import loader_for
from validation import load_model_from_checkpoint, prepare_inference


def load_classifier(path: Path) -> dict:
    from exp_classifier import FEATURES

    classifier = json.loads(path.read_text(encoding="utf-8"))
    if classifier.get("features") != FEATURES:
        raise ValueError(f"Несовместимый набор признаков в {path}")
    weights = classifier["weights"]
    if len(weights) != len(FEATURES) or not all(isfinite(x) for x in [*weights, classifier["bias"]]):
        raise ValueError(f"Некорректные коэффициенты в {path}")
    if classifier["thresholds"].keys() != VERTICAL_NAMES.keys():
        raise ValueError(f"Нужны пороги для всех категорий в {path}")
    return classifier


def main(
    model: AvitoModel, config: Config, output: Path = Path("answer.csv"), *, classifier: dict | None = None
) -> None:
    if output.resolve() == Path(config.test_path).resolve():
        raise ValueError("Нельзя записывать ответы поверх тестовой выборки")
    if classifier is not None:
        config = replace(config, thresholds=classifier["thresholds"])
    device, tokenizer, thresholds = prepare_inference(model, config)
    test = loader_for(config.test_path, tokenizer, config)
    predictions = collect_predictions(model, test, device, config, with_features=classifier is not None)
    if classifier is not None:
        from exp_classifier import rescore

        predictions = rescore(predictions, classifier)
    answers = apply_thresholds(predictions, thresholds)
    rows = [
        (row["chat_id"], answer)
        for row, answer in zip(test.dataset.rows, answers, strict=True)
    ]
    if any(not chat_id.strip() or not answer.strip() for chat_id, answer in rows):
        raise ValueError("В ответах есть пустой chat_id или target_price")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(rows)
    print(f"{output} | диалогов {len(rows)}, найдено цен {len(rows) - answers.count('NONE')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--classifier", action="store_true",
        help="Применить логистическую регрессию из .classifier.json рядом с чекпойнтом",
    )
    parser.add_argument("--test", type=Path)
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    if args.output.resolve() == args.checkpoint.resolve():
        parser.error("Нельзя записывать ответы поверх чекпойнта")
    classifier_path = args.checkpoint.with_suffix(".classifier.json")
    if args.output.resolve() == classifier_path.resolve():
        parser.error("Нельзя записывать ответы поверх классификатора")
    classifier = None
    if args.classifier:
        if not classifier_path.is_file():
            parser.error(f"Не найден {classifier_path}. Проверь путь или запусти exp_classifier.py")
        classifier = load_classifier(classifier_path)
        print(f"Логистическая регрессия | {classifier_path}")
    model, config = load_model_from_checkpoint(args.checkpoint)
    if args.test:
        config.test_path = str(args.test)
    main(model, config, args.output, classifier=classifier)
