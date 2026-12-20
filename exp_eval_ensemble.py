"""Сравнение ансамбля с базовыми вариантами и калибровка каждого варианта."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from calibration import collect_predictions, evaluate, print_metrics, tune_thresholds
from ensemble import FIRST, SECOND, THIRD, Ensemble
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


def load_members(paths):
    if len(paths) not in (2, 3):
        raise ValueError("Для ансамбля нужны два или три чекпойнта")
    models, configs = [], []
    for path in paths:
        model, config = load_model_from_checkpoint(path)
        for previous in configs:
            check_configs(previous, config)
        models.append(model)
        configs.append(config)
    return Ensemble(*models), configs[0]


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


def main(*, third=False):
    paths = [FIRST, SECOND, THIRD] if third else [FIRST, SECOND]
    ensemble, cfg = load_members(paths)
    device, tokenizer, _ = prepare_inference(ensemble, cfg)
    # Общий seed для кросс-валидации. Пороги первого чекпойнта не переносим.
    cfg = replace(cfg, thresholds={})
    calibration = loader_for(cfg.calibration_path, tokenizer, cfg)
    val = loader_for(cfg.val_path, tokenizer, cfg)
    calibration_ids = {row["chat_id"] for row in calibration.dataset.rows}
    if any(row["chat_id"] in calibration_ids for row in val.dataset.rows):
        raise ValueError("Общие chat_id между calibration и val")

    if third:
        baseline = "pair"
        variants = {"pair": Ensemble(ensemble.first, ensemble.second), "third": ensemble.third}
    else:
        baseline = "first"
        variants = {"first": ensemble.first, "second": ensemble.second}
    variants["ensemble"] = ensemble
    results = {}
    for name, model in variants.items():
        print(f"\nОценка {name}")
        results[name] = compare(model, calibration, val, device, cfg)

    print("\nMacro-F1 на val")
    print(f"{'Модель':<12} {'Произведение':>14} {'Регрессия':>12}")
    for name, result in results.items():
        print(f"{name:<12} {result['product_f1']['macro_f1']:>14.4f} "
              f"{result['classifier_f1']['macro_f1']:>12.4f}")
    delta = results["ensemble"]["classifier_f1"]["macro_f1"] - results[baseline]["classifier_f1"]["macro_f1"]
    print(f"Изменение Macro-F1 с классификатором относительно {baseline} {delta:+.4f}")

    output = paths[-1].parent / "ensemble.json"
    report = {"checkpoints": [str(path) for path in paths], "results": results}
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Пороги, классификаторы и метрики сохранены в {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--third", action="store_true", help="Сравнить пару, третью модель и тройку")
    main(third=parser.parse_args().third)
