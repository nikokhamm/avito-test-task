"""Обучение второго RuBERT с теми же параметрами и независимой инициализацией."""

import torch

from config import Config
from ensemble import FIRST, SECOND, SECOND_SEED
from model import AvitoModelOneMLP
from train import TRAIN


def main():
    # Нужны только метаданные. Веса первого запуска в новую модель не загружаем.
    checkpoint = torch.load(FIRST, map_location="meta", weights_only=True)
    if checkpoint["model_class"] != AvitoModelOneMLP.__name__:
        raise ValueError(f"В {FIRST} ожидалась AvitoModelOneMLP")
    saved = checkpoint["config"]
    if saved["seed"] == SECOND_SEED:
        raise ValueError("Укажи другой SECOND_SEED в ensemble.py")
    cfg = Config(**{
        **saved,
        "seed": SECOND_SEED,
        "checkpoint_root": str(SECOND.parent.parent),
        "experiment_name": SECOND.parent.name,
        "thresholds": {},
    })
    print(f"Seed первой модели {saved['seed']}, второй {cfg.seed} | {SECOND}")
    TRAIN(cfg, model_cls=AvitoModelOneMLP, checkpoint_path=None)


if __name__ == "__main__":
    main()
