"""Обучить классификатор уверенности на calibration и сравнить с произведением на val."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from calibration import Predictions, collect_predictions, evaluate, print_metrics, tune_thresholds
from dataset import VERTICAL_NAMES
from train import loader_for
from validation import load_model_from_checkpoint, prepare_inference


FEATURES = ["presence", "start", "end", "span_margin", *VERTICAL_NAMES]


def feature_matrix(predictions: Predictions):
    if predictions.features is None:
        raise ValueError("Для классификатора нужен collect_predictions(..., with_features=True)")
    return np.array([
        [*features, *(vertical == name for name in VERTICAL_NAMES)]
        for features, vertical in zip(predictions.features, predictions.verticals, strict=True)
    ], dtype=np.float64)


def fit_classifier(predictions: Predictions, config):
    if predictions.targets is None:
        raise ValueError("Для обучения нужна разметка calibration")
    # Отсутствующий кандидат всё равно нельзя выдать как цену.
    valid = np.array([s != "NONE" for s in predictions.spans])
    x = feature_matrix(predictions)[valid]
    y = np.array([
        span == target for span, target in zip(predictions.spans, predictions.targets, strict=True)
    ], dtype=int)[valid]
    folds = min(5, int(np.bincount(y, minlength=2).min()))
    if folds < 2:
        raise ValueError("Нужно минимум два правильных и два ошибочных кандидата")

    # Для каждого диалога порог калибруем по прогнозу модели, не видевшей этот диалог.
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.seed)
    clf = LogisticRegression(max_iter=1000)
    scores = np.zeros(len(valid), dtype=np.float32)
    scores[valid] = cross_val_predict(clf, x, y, cv=cv, method="predict_proba")[:, 1]
    oof = replace(predictions, confidences=torch.from_numpy(scores))
    # При равном F1 выбираем порог ближе к 0.5, независимо от порогов произведения.
    thresholds, _ = tune_thresholds(oof, replace(config, thresholds={}))
    clf.fit(x, y)
    return {
        "features": FEATURES,
        "weights": clf.coef_[0].tolist(),
        "bias": float(clf.intercept_[0]),
        "thresholds": thresholds,
    }


def rescore(predictions: Predictions, classifier: dict) -> Predictions:
    logits = feature_matrix(predictions) @ classifier["weights"] + classifier["bias"]
    scores = torch.from_numpy(logits).sigmoid().float()
    scores[torch.tensor([s == "NONE" for s in predictions.spans])] = 0.0
    return replace(predictions, confidences=scores)


def main(checkpoint: Path):
    model, config = load_model_from_checkpoint(checkpoint)
    if not config.calibration_path or Path(config.calibration_path).resolve() in {
        Path(config.val_path).resolve(), Path(config.test_path).resolve()
    }:
        raise ValueError("Для обучения нужна отдельная calibration.csv")
    device, tokenizer, baseline_thresholds = prepare_inference(model, config)
    calibration = loader_for(config.calibration_path, tokenizer, config)
    candidates = collect_predictions(model, calibration, device, config, with_features=True)
    classifier = fit_classifier(candidates, config)
    output = checkpoint.with_suffix(".classifier.json")
    output.write_text(json.dumps(classifier, indent=2) + "\n", encoding="utf-8")
    print(f"Классификатор сохранён в {output}")

    val = loader_for(config.val_path, tokenizer, config)
    predictions = collect_predictions(model, val, device, config, with_features=True)
    baseline = evaluate(predictions, baseline_thresholds)
    print("Validation | произведение вероятностей")
    print_metrics(baseline_thresholds, baseline)
    thresholds = classifier["thresholds"]
    metrics = evaluate(rescore(predictions, classifier), thresholds)
    print("Validation | логистическая регрессия")
    print_metrics(thresholds, metrics)
    print(f"Изменение Macro-F1 {metrics['macro_f1'] - baseline['macro_f1']:+.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/rubert_base_onemlp_weighted/best.pt"))
    args = parser.parse_args()
    main(args.checkpoint)
