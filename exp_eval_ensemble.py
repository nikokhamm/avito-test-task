"""Сравнение двух одиночных моделей и ансамбля с калибровкой каждого варианта."""

import json
from dataclasses import replace
from pathlib import Path

from calibration import collect_predictions, evaluate, print_metrics, tune_thresholds
from ensemble import FIRST, SECOND, Ensemble
from exp_classifier import fit_classifier, rescore
from train import loader_for
from validation import load_model_from_checkpoint, prepare_inference


def check_configs(first, second):
    if first.seed == second.seed:
        raise ValueError("У двух моделей совпадает seed")
    for field in ("model_name", "max_length", "window_overlap", "max_span_length", "use_vertical"):
        if getattr(first, field) != getattr(second, field):
            raise ValueError(f"Разные настройки моделей для {field}")
    paths = ("train_path", "calibration_path", "val_path")
    for field in paths:
        if Path(getattr(first, field)).resolve() != Path(getattr(second, field)).resolve():
            raise ValueError(f"Разные выборки для {field}")
    if len({Path(getattr(first, field)).resolve() for field in paths}) != len(paths):
        raise ValueError("Для train, calibration и val нужны разные файлы")


def compare(model, calibration, val, device, config):
    candidates = collect_predictions(model, calibration, device, config, with_features=True)
    thresholds, _ = tune_thresholds(candidates, config)
    classifier = fit_classifier(candidates, config)

    predictions = collect_predictions(model, val, device, config, with_features=True)
    product = evaluate(predictions, thresholds)
    logistic = evaluate(rescore(predictions, classifier), classifier["thresholds"])
    print("Validation | произведение вероятностей")
    print_metrics(thresholds, product)
    print("Validation | логистическая регрессия")
    print_metrics(classifier["thresholds"], logistic)
    return {
        "thresholds": thresholds,
        "classifier": classifier,
        "product_f1": product,
        "classifier_f1": logistic,
    }


def main():
    first, cfg = load_model_from_checkpoint(FIRST)
    second, other = load_model_from_checkpoint(SECOND)
    check_configs(cfg, other)
    device, tokenizer, _ = prepare_inference(first, cfg)
    ensemble = Ensemble(first, second).to(device).eval()
    # Общий seed для кросс-валидации. Пороги первого чекпойнта не переносим.
    cfg = replace(cfg, thresholds={})
    calibration = loader_for(cfg.calibration_path, tokenizer, cfg)
    val = loader_for(cfg.val_path, tokenizer, cfg)
    calibration_ids = {row["chat_id"] for row in calibration.dataset.rows}
    if any(row["chat_id"] in calibration_ids for row in val.dataset.rows):
        raise ValueError("Общие chat_id между calibration и val")

    results = {}
    for name, model in (("first", first), ("second", second), ("ensemble", ensemble)):
        print(f"\nОценка {name}")
        results[name] = compare(model, calibration, val, device, cfg)

    print("\nMacro-F1 на val")
    print(f"{'Модель':<12} {'Произведение':>14} {'Регрессия':>12}")
    for name, result in results.items():
        print(f"{name:<12} {result['product_f1']['macro_f1']:>14.4f} "
              f"{result['classifier_f1']['macro_f1']:>12.4f}")
    delta = results["ensemble"]["classifier_f1"]["macro_f1"] - results["first"]["classifier_f1"]["macro_f1"]
    print(f"Ансамбль с классификатором относительно первой модели с классификатором {delta:+.4f}")

    output = SECOND.parent / "ensemble.json"
    report = {"checkpoints": [str(FIRST), str(SECOND)], "results": results}
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Пороги, классификаторы и метрики сохранены в {output}")


if __name__ == "__main__":
    main()
