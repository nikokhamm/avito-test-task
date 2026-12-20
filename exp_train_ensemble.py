"""Обучение одного нового RuBERT с параметрами первого запуска и другим seed."""

import argparse

import torch

from config import Config
from ensemble import FIRST, SECOND, SECOND_SEED, THIRD, THIRD_SEED
from model import AvitoModelOneMLP
from train import TRAIN


def main(*, third=False):
    # Нужны только метаданные. Веса первого запуска в новую модель не загружаем.
    checkpoint = torch.load(FIRST, map_location="meta", weights_only=True)
    if checkpoint["model_class"] != AvitoModelOneMLP.__name__:
        raise ValueError(f"В {FIRST} ожидалась AvitoModelOneMLP")
    saved = checkpoint["config"]
    seed, output = (THIRD_SEED, THIRD) if third else (SECOND_SEED, SECOND)
    if seed == saved["seed"] or (third and seed == SECOND_SEED):
        raise ValueError("Для каждой модели нужен свой seed в ensemble.py")
    cfg = Config(**{
        **saved,
        "seed": seed,
        "checkpoint_root": str(output.parent.parent),
        "experiment_name": output.parent.name,
        "thresholds": {},
    })
    print(f"Seed первой модели {saved['seed']}, новой {cfg.seed} | {output}")
    TRAIN(cfg, model_cls=AvitoModelOneMLP, checkpoint_path=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--third", action="store_true", help="Обучить только третью модель")
    main(third=parser.parse_args().third)
