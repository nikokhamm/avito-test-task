"""Обучение RuBERT со скользящими окнами и отдельной калибровкой."""

import math
import random
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from calibration import collect_predictions, evaluate, print_metrics, tune_thresholds
from config import Config
from dataset import WindowDataset
from inference import CONFIDENCE_METHOD, forward_batch
from model import AvitoModel, AvitoOutput


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def build_optimizer(model: AvitoModel, config: Config) -> AdamW:
    if config.freeze_encoder:
        heads = [p for p in model.parameters() if p.requires_grad]
        return AdamW(heads, lr=config.heads_lr, weight_decay=config.weight_decay)
    heads = [p for name, p in model.named_parameters() if not name.startswith("bert.")]
    return AdamW(
        [
            {"params": model.bert.parameters(), "lr": config.encoder_lr},
            {"params": heads, "lr": config.heads_lr},
        ],
        weight_decay=config.weight_decay,
    )


def loader_for(path, tokenizer, cfg, training=False):
    data = WindowDataset(path, tokenizer, cfg, training=training)
    print(f"{path} | диалогов {len(data.rows)}, окон {len(data)}, пропущено {data.skipped}")
    # Отдельный генератор для оценки, чтобы она не меняла перемешивание train.
    generator = None if training else torch.Generator().manual_seed(cfg.seed)
    return DataLoader(
        data, batch_size=cfg.batch_size, shuffle=training,
        num_workers=cfg.num_workers, generator=generator,
    )


def compute_loss(
    outputs: AvitoOutput,
    batch: dict,
    presence_weight: float = 1.0,
    start_weight: float = 0.5,
    end_weight: float = 0.5,
    span_vertical_weights: dict[str, float] | None = None,
    presence_vertical_weights: dict[str, float] | None = None,
) -> torch.Tensor:

    device = outputs.has_price_logits.device
    has_price = batch["has_price"].to(device=device, dtype=torch.float32)

    def batch_weights(vertical_weights):
        if vertical_weights is None:
            return torch.ones_like(has_price)
        return torch.tensor(
            [vertical_weights[v] for v in batch["vertical"]],
            dtype=torch.float32,
            device=device,
        )

    # Для presence учитываем все окна, включая окна без цены.
    presence_weights = batch_weights(presence_vertical_weights)
    presence_losses = F.binary_cross_entropy_with_logits(
        outputs.has_price_logits, has_price, reduction="none"
    )
    presence_loss = (presence_losses * presence_weights).sum() / presence_weights.sum()
    span_weights = batch_weights(span_vertical_weights)

    def position_loss(logits, positions):
        positions = positions.to(device=device, dtype=torch.long)
        losses = F.cross_entropy(
            logits, positions, ignore_index=-100, reduction="none"
        )
        # Окна без размеченной границы не участвуют и в знаменателе.
        valid_weights = span_weights * (positions != -100)
        return (losses * valid_weights).sum() / valid_weights.sum().clamp_min(1e-8)

    start_loss = position_loss(outputs.start_logits, batch["start_position"])
    end_loss = position_loss(outputs.end_logits, batch["end_position"])

    return presence_weight * presence_loss + start_weight * start_loss + end_weight * end_loss


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, config):
    model.train()
    if config.freeze_encoder:
        model.bert.eval()
    total_loss = 0.0
    progress = tqdm(loader, desc="Train")

    for batch in progress:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            outputs = forward_batch(model, batch, device)
            loss = compute_loss(
                outputs,
                batch,
                presence_weight=config.presence_weight,
                start_weight=config.start_weight,
                end_weight=config.end_weight,
                presence_vertical_weights=config.presence_vertical_weights,
                span_vertical_weights=config.span_vertical_weights,
            )

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"Некорректный loss: {loss_value}")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), config.max_grad_norm)

        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # При переполнении AMP пропускает шаг оптимизатора.
        if scaler.get_scale() >= old_scale:
            scheduler.step()

        total_loss += loss_value
        progress.set_postfix(loss=f"{loss_value:.4f}")

    return total_loss / len(loader)


def save_checkpoint(output, model, config, epoch, thresholds, metrics):
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_class": type(model).__name__,
        "confidence_method": CONFIDENCE_METHOD,
        "window_overlap": config.window_overlap,
        "model_state_dict": model.state_dict(),
        "thresholds": thresholds,
        "metrics_path": config.calibration_path,
        "config": asdict(replace(config, thresholds=thresholds)),
        "metrics": metrics,
    }
    temporary = output.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(output)
    print(f"Saved {output}")


def TRAIN(
    config: Config,
    model_cls: type[AvitoModel],
    checkpoint_path: str | Path | None = None,
) -> None:
    """Выбираем лучшую эпоху по calibration. На val только измеряем качество."""
    output = config.check_output(require_epochs=True)
    paths = (config.train_path, config.calibration_path, config.val_path)
    if not all(paths) or len({Path(p).resolve() for p in paths}) != 3:
        raise ValueError("Для train, calibration и val нужны три отдельных файла")

    set_seed(config.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    if checkpoint_path is not None:
        checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location="cpu", weights_only=True)
        config = replace(config, model_name=checkpoint["config"]["model_name"])

    print(f"{device} | {config.model_name} | {model_cls.__name__} | overlap={config.window_overlap}")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    tokenizer.padding_side = "right"
    model = model_cls(config.model_name, config.dropout)
    if checkpoint_path is not None:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        del checkpoint
    if config.freeze_encoder:
        model.bert.requires_grad_(False)
    model.to(device)

    train = loader_for(config.train_path, tokenizer, config, training=True)
    calibration = loader_for(config.calibration_path, tokenizer, config)
    val = loader_for(config.val_path, tokenizer, config)
    seen = set()
    for loader in (train, calibration, val):
        ids = {row["chat_id"] for row in loader.dataset.rows}
        if not seen.isdisjoint(ids):
            raise ValueError("Общие chat_id между train, calibration и val")
        seen.update(ids)

    optimizer = build_optimizer(model, config)
    steps = len(train) * config.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * config.warmup_ratio), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=config.use_amp and device.type == "cuda")

    best_score = -1.0
    # При дообучении только голов сохраняем и исходную модель, если она лучшая.
    first_epoch = 0 if config.freeze_encoder and checkpoint_path is not None else 1
    for epoch in range(first_epoch, config.epochs + 1):
        if epoch > 0:
            loss = train_one_epoch(model, train, optimizer, scheduler, scaler, device, config)
            print(f"Epoch {epoch}/{config.epochs} | train loss {loss:.4f}")
        else:
            print("Baseline")

        print("Calibration")
        predictions = collect_predictions(model, calibration, device, config)
        thresholds, metrics = tune_thresholds(predictions, config)
        print_metrics(thresholds, metrics)
        if metrics["macro_f1"] > best_score:
            best_score = metrics["macro_f1"]
            save_checkpoint(output, model, config, epoch, thresholds, metrics)

        # Оцениваем текущую эпоху, даже если на calibration она уступает лучшей.
        print("Validation")
        val_predictions = collect_predictions(model, val, device, config)
        val_metrics = evaluate(val_predictions, thresholds)
        print_metrics(thresholds, val_metrics)
