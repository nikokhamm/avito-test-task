"""Валидация готовой модели на диалогах со скользящим окном."""

from pathlib import Path

import torch
from transformers import AutoTokenizer

from calibration import collect_predictions, evaluate, print_metrics, tune_thresholds
from config import Config
from inference import CONFIDENCE_METHOD
from model import AvitoModel, AvitoModelMLP, AvitoModelOneMLP
from train import loader_for


def load_model_from_checkpoint(checkpoint_path: str | Path) -> tuple[AvitoModel, Config]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("confidence_method") != CONFIDENCE_METHOD:
        raise ValueError("Формула уверенности чекпойнта отличается от текущей")
    saved = checkpoint["config"].copy()
    # В старых чекпойнтах веса категорий применялись только к start/end.
    if "vertical_weights" in saved:
        saved.setdefault("span_vertical_weights", saved.pop("vertical_weights"))
    # Старые пороги для другой степени нельзя переносить на произведение вероятностей.
    saved.pop("beta_grid", None)
    old_beta = saved.pop("beta", 1.0)
    if old_beta != 1.0 or checkpoint.get("beta", 1.0) != 1.0:
        saved["thresholds"] = {}
    config = Config(**saved)
    # В старых чекпойнтах с линейными головами нет model_class.
    classes = {cls.__name__: cls for cls in (AvitoModel, AvitoModelMLP, AvitoModelOneMLP)}
    model_cls = classes[checkpoint.get("model_class", "AvitoModel")]
    model = model_cls(config.model_name, config.dropout)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model, config


def prepare_inference(model: AvitoModel, config: Config):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(model.bert.name_or_path, use_fast=True)
    tokenizer.padding_side = "right"

    thresholds = config.thresholds
    if not thresholds:
        if not config.calibration_path or Path(config.calibration_path).resolve() in {
            Path(config.val_path).resolve(), Path(config.test_path).resolve()
        }:
            raise ValueError("Для пересчёта порогов нужна отдельная калибровочная выборка")
        print("Пересчитываем пороги на calibration для текущей формулы уверенности")
        calibration = loader_for(config.calibration_path, tokenizer, config)
        thresholds, _ = tune_thresholds(collect_predictions(model, calibration, device, config), config)

    return device, tokenizer, thresholds


def main(model: AvitoModel, config: Config) -> dict[str, float]:
    """Оценить val с фиксированными порогами."""
    device, tokenizer, thresholds = prepare_inference(model, config)
    val = loader_for(config.val_path, tokenizer, config)
    predictions = collect_predictions(model, val, device, config)
    metrics = evaluate(predictions, thresholds)
    print_metrics(thresholds, metrics)
    return metrics


if __name__ == "__main__":
    checkpoint_path = "checkpoints/rubert_tiny2_windows_weighted_mlp_calibrated/best.pt"
    model, config = load_model_from_checkpoint(checkpoint_path)
    main(model, config)
