"""Анализ ошибок на val с фиксированными порогами за один проход модели."""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from calibration import apply_thresholds, collect_predictions, compute_metrics
from dataset import VERTICAL_NAMES
from train import loader_for
from validation import load_model_from_checkpoint, prepare_inference


def classify_error(target: str, prediction: str, span: str) -> str:
    if target == prediction:
        return "correct"
    if target == "NONE":
        return "false_positive"
    if prediction == "NONE":
        return "correct_span_rejected" if span == target else "wrong_span_rejected"

    # Эвристика по тексту. Не считаем 500 частью числа 5000.
    short, long = sorted((target, prediction), key=len)
    if re.search(r"(?<!\d)" + re.escape(short) + r"(?!\d)", long):
        return "wrong_boundaries"
    return "wrong_price"


def print_summary(counts, metrics):
    print(f"{'Тип ошибки':<26}", *(f"{v:>15}" for v in VERTICAL_NAMES))
    for label in (
        "correct", "false_positive", "false_negative",
        "  correct_span_rejected", "  wrong_span_rejected",
        "wrong_boundaries", "wrong_price",
    ):
        cells = []
        for vertical in VERTICAL_NAMES:
            c = counts[vertical]
            n = c[label.strip()]
            if label == "false_negative":
                n = c["correct_span_rejected"] + c["wrong_span_rejected"]
            cells.append(f"{n} ({n / max(c.total(), 1):.1%})")
        print(f"{label:<26}", *(f"{cell:>15}" for cell in cells))

    print("\nДоли рассчитаны от всех диалогов категории. Две строки с отступом входят в false_negative.")
    print(f"\n{'F1':<18}", *(f"{v:>12}" for v in VERTICAL_NAMES), f"{'Macro-F1':>12}")
    for name, scores in metrics.items():
        print(f"{name:<18}", *(f"{scores[v]:12.4f}" for v in (*VERTICAL_NAMES, "macro_f1")))


def analyze(rows, predictions, thresholds, output: Path):
    targets = predictions.targets
    if targets is None:
        raise ValueError("Для анализа нужна колонка target")
    answers = apply_thresholds(predictions, thresholds)
    counts = {v: Counter() for v in VERTICAL_NAMES}
    errors = []
    oracle_presence, oracle_span = [], []
    for row, target, span, score, answer in zip(
        rows, targets, predictions.spans, predictions.confidences.tolist(), answers, strict=True
    ):
        vertical = row["vertical"]
        kind = classify_error(target, answer, span)
        counts[vertical][kind] += 1

        # Идеальное решение о наличии цены сохраняет исходный кандидат модели.
        oracle_presence.append(span if target != "NONE" else "NONE")
        # Исправляем только извлечение. Все FP и FN остаются.
        oracle_span.append(target if answer != "NONE" and target != "NONE" else answer)

        if kind != "correct":
            errors.append((
                row["chat_id"], vertical, target, span, score,
                thresholds[vertical], answer, kind, row["payload"],
            ))

    metrics = {
        name: compute_metrics(values, targets, predictions.verticals)
        for name, values in (
            ("Model", answers), ("Oracle presence", oracle_presence), ("Oracle span", oracle_span)
        )
    }
    print_summary(counts, metrics)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "chat_id", "vertical", "target", "span", "confidence",
            "threshold", "prediction", "error_type", "payload",
        ])
        writer.writerows(errors)
    print(f"\nОшибок {len(errors)} из {len(rows)} | {output}")


def main(checkpoint: Path, output: Path):
    model, config = load_model_from_checkpoint(checkpoint)
    if output.resolve() in {Path(p).resolve() for p in (
        checkpoint, config.val_path, config.train_path, config.test_path, config.calibration_path
    ) if p}:
        raise ValueError("Выбери отдельный файл для отчёта")
    device, tokenizer, thresholds = prepare_inference(model, config)
    val = loader_for(config.val_path, tokenizer, config)
    predictions = collect_predictions(model, val, device, config)
    analyze(val.dataset.rows, predictions, thresholds, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/rubert_base_onemlp_weighted/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("errors.csv"))
    args = parser.parse_args()
    main(args.checkpoint, args.output)
