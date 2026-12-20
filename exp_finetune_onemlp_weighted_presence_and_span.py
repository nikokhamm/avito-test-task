"""Дообучение всей AvitoModelOneMLP ещё две эпохи с пониженной скоростью обучения."""

from dataclasses import replace
from pathlib import Path

from exp_onemlp_weighted_presence_and_span import mlp_cfg
from model import AvitoModelOneMLP
from train import TRAIN


checkpoint_path = Path(mlp_cfg.checkpoint_dir) / "best.pt"

finetune_cfg = replace(
    mlp_cfg,
    experiment_name=f"{mlp_cfg.experiment_name}_finetune",
    epochs=2,
    freeze_encoder=False,
    encoder_lr=5e-6,
    heads_lr=2e-5,
    warmup_ratio=0.05,
)

if __name__ == "__main__":
    TRAIN(finetune_cfg, model_cls=AvitoModelOneMLP, checkpoint_path=checkpoint_path)
